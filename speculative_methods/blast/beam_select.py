"""BLAST layer-set selection: beam search over the (layer, skip-count) grid,
scored by the smooth γ-weighted cosine similarity.

State (i, j) = "first i layers processed, j of them skipped". Each cell keeps
the top-B candidate (hidden vector, skip set) pairs ranked by similarity to the
target hidden state h_i at the anchor position:

    B[i][j] = Top-B( Keep(B[i-1][j]) ∪ Skip(B[i-1][j-1]) )

Keep candidates for a whole row are expanded with ONE batched layer forward
(block-diagonal attention over the candidates), so the number of layer-forward
calls stays L regardless of the beam width B.

Similarity (smooth γ-weighting): with γ the final-RMSNorm scale, define
γ̃ = |γ| / RMS(|γ|) and per-layer annealing exponent α_i = i / L. Layer-i rows
are compared by

    s_i(g) = cos( γ̃^{α_i} ⊙ g,  γ̃^{α_i} ⊙ h_i )

i.e. early layers are scored in (near-)raw geometry, late layers in the
LM-head input geometry. The per-layer weight matrix γ̃^{α_i} is computed once
per (L, device) and cached on the model.

The final skip set is argmax similarity at layer L over the B finalists in
B[L][M].
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F

from .modeling import get_layer_ops, rotary_cos_sin


def _smooth_weights(model, L: int, device) -> torch.Tensor:
    """[L+1, d] per-layer similarity weights w_i = γ̃^{i/L}; cached on the model."""
    key = (L, str(device))
    if getattr(model, "_smooth_key", None) == key:
        return model._smooth_Wm
    g = model.model.norm.weight.detach().abs().float().to(device)
    g_tilde = g / (g.pow(2).mean().sqrt() + 1e-8)
    alpha = torch.arange(L + 1, dtype=torch.float32, device=device).unsqueeze(1) / L
    Wm = g_tilde.unsqueeze(0) ** alpha  # [L+1, d]
    model._smooth_key, model._smooth_Wm = key, Wm
    return Wm


@torch.no_grad()
def beam_select(
    model,
    hidden_states: Sequence[torch.Tensor],
    num_skip: int,
    position_id: int,
    past_kv: Tuple[Tuple[torch.Tensor, torch.Tensor], ...],
    beam_width: int = 8,
):
    """Select the skip set S* (|S*| = num_skip) for the current context.

    Args:
        model: layer-skip-patched causal LM.
        hidden_states: per-layer target hidden states h_0..h_L at the anchor
            position (L+1 tensors), reused from the last verify forward.
        num_skip: skip budget M.
        position_id: anchor absolute position (for the rotary cache).
        past_kv: per-layer legacy past K/V truncated to the anchor.
        beam_width: beam width B.

    Returns:
        sorted list of the selected skip-layer indices.
    """
    layers = model.model.layers
    L = len(layers)
    M = int(num_skip)
    B = int(beam_width)
    assert 0 <= M <= L
    assert len(hidden_states) == L + 1
    assert len(past_kv) == L

    _dev0 = hidden_states[0].device   # multi-GPU: gather all target hiddens onto one device
    H = [h.reshape(-1).to(_dev0) for h in hidden_states]
    ops = get_layer_ops(model)
    device = H[0].device
    dtype = next(model.parameters()).dtype
    cos, sin = rotary_cos_sin(model, position_id, device, dtype)

    # `output_hidden_states`'s last entry is POST-final-norm; the search works in
    # raw (pre-norm) space. Replace H[L] with the raw last-layer output
    # h_L = f_{L-1}(h_{L-1}) so the final similarity compares raw-vs-raw.
    _pk, _pv = past_kv[L - 1]
    H[L] = ops.apply_layer_with_past(
        layers[L - 1], H[L - 1].to(dtype).view(1, 1, -1), cos, sin, _pk, _pv
    ).view(-1)

    Wm = _smooth_weights(model, L, device)
    T = F.normalize(torch.stack(H, dim=0).float() * Wm, dim=-1)  # [L+1, d] unit target rows

    def score_rows(rows: torch.Tensor, i: int) -> List[float]:
        # rows: [N, d] raw candidate vectors -> [N] similarity scores vs h_i.
        return (F.normalize(rows.float() * Wm[i], dim=-1) @ T[i]).tolist()

    # G[i][j] = list of (g_vec[dtype], score_at_i[float], skip_set[frozenset]),
    # sorted by score DESC, truncated to B. score_at_i unused for (0,0).
    G: List[List[List[Tuple[torch.Tensor, float, frozenset]]]] = [
        [[] for _ in range(M + 1)] for _ in range(L + 1)
    ]
    G[0][0] = [(H[0].to(dtype), float("inf"), frozenset())]

    for i in range(1, L + 1):
        li = i - 1
        layer = layers[li]
        pk, pv = past_kv[li]
        max_jp = min(i - 1, M)
        max_jc = min(i, M)
        entries: List[List[Tuple[torch.Tensor, float, frozenset]]] = [
            [] for _ in range(max_jc + 1)
        ]

        # ---- keep: g' = Layer_{li}(g), stays at same j. One batched forward over
        #      every candidate in the previous row. ----
        flat, meta = [], []
        for j in range(max_jp + 1):
            for g, _s, ss in G[i - 1][j]:
                flat.append(g.to(dtype))
                meta.append((j, ss))
        if flat:
            kout = ops.apply_layer_batched(layer, torch.stack(flat, 0).unsqueeze(0), cos, sin, pk, pv)[0]
            ks = score_rows(kout, i)
            for n, (j, ss) in enumerate(meta):
                entries[j].append((kout[n], ks[n], ss))

        # ---- skip: g carried unchanged, j -> j+1. ----
        sflat, smeta = [], []
        for j in range(max_jp + 1):
            if j + 1 > max_jc:
                continue
            for g, _s, ss in G[i - 1][j]:
                sflat.append(g.to(dtype))
                smeta.append((j + 1, ss | {li}))
        if sflat:
            ss_scores = score_rows(torch.stack(sflat, 0), i)
            for n, (tj, ss) in enumerate(smeta):
                entries[tj].append((sflat[n], ss_scores[n], ss))

        # ---- prune each cell to top-B by score DESC. Stable sort + keep inserted
        #      before skip => keep wins ties. ----
        for j in range(max_jc + 1):
            entries[j].sort(key=lambda e: e[1], reverse=True)
            G[i][j] = entries[j][:B]

    final = G[L][M]
    if not final:
        return []
    # Final selection: argmax similarity at layer L (finalists are sorted DESC).
    return sorted(final[0][2])
