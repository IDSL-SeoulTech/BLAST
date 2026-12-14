"""Sequence-parallel CLaSp DP layer selection (Chen et al. 2025, Algorithm 1).

Given the verify-pass hidden states X = (h_0, h_1, ..., h_L) at the position of
the last accepted token, find a set of M layer indices to skip such that the
resulting (skipped) forward best matches h_L (the full-model output) in raw
cosine similarity:

    D(i, j) = max{ cos(h_i, g(i-1, j-1)),                # skip layer i-1
                   cos(h_i, f_{i-1}(g(i-1, j))) }        # keep layer i-1
    g(i, j) := the argmax vector of the above

where f_{i-1} denotes running decoder layer (i-1) on its argument, using the
verify-pass past_key_values for that layer.

Parallelization: for each layer i, the keep candidates g[i-1, 0..ℓ] all share
the same absolute position and the same per-layer past K/V, so all (ℓ+1)
candidates are passed through layer i in a SINGLE forward call by concatenating
them in the sequence dimension with a block-diagonal attention mask.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .modeling import get_layer_ops, rotary_cos_sin


@torch.no_grad()
def clasp_dp_select(
    model,
    hidden_states: Sequence[torch.Tensor],
    num_skip: int,
    position_id: int,
    past_kv: Tuple[Tuple[torch.Tensor, torch.Tensor], ...],
) -> List[int]:
    """Select `num_skip` layer indices to skip via the CLaSp DP.

    Args:
        model: layer-skip-patched causal LM.
        hidden_states: length L+1 sequence; hidden_states[i] = h_i (h_0 is the
            embedding output, h_i (i>=1) the output of layer i-1).
        num_skip: M, number of layers to skip.
        position_id: absolute position of the last accepted token.
        past_kv: legacy past-KV tuple of length L, truncated to `position_id`.

    Returns:
        sorted list of the selected skip-layer indices.
    """
    layers = model.model.layers
    L = len(layers)
    M = int(num_skip)
    assert 0 <= M <= L
    assert len(hidden_states) == L + 1
    assert len(past_kv) == L

    _dev0 = hidden_states[0].device   # multi-GPU: gather all target hiddens onto one device
    H = [h.reshape(-1).to(_dev0) for h in hidden_states]

    ops = get_layer_ops(model)
    device = H[0].device
    dtype = next(model.parameters()).dtype
    cos, sin = rotary_cos_sin(model, position_id, device, dtype)

    # `output_hidden_states`'s last entry is POST-final-norm, but the DP works
    # in raw (pre-norm) space. Replace H[L] with the raw last-layer output
    # h_L = f_{L-1}(h_{L-1}) so the final cosine compares raw-vs-raw.
    _pk, _pv = past_kv[L - 1]
    H[L] = ops.apply_layer_with_past(
        layers[L - 1], H[L - 1].to(dtype).view(1, 1, -1), cos, sin, _pk, _pv
    ).view(-1)
    T = F.normalize(torch.stack(H, dim=0).float(), dim=-1)  # [L+1, d] unit target rows

    g: List[List[Optional[torch.Tensor]]] = [[None] * (M + 1) for _ in range(L + 1)]
    decision: List[List[Optional[str]]] = [[None] * (M + 1) for _ in range(L + 1)]
    g[0][0] = H[0]

    for i in range(1, L + 1):
        layer_idx = i - 1
        layer = layers[layer_idx]
        past_k, past_v = past_kv[layer_idx]

        max_j_prev = min(i - 1, M)
        max_j_cur = min(i, M)

        # ---- Batched keep candidates ----
        valid_js: List[int] = []
        cands: List[torch.Tensor] = []
        for j in range(0, max_j_prev + 1):
            if g[i - 1][j] is not None:
                valid_js.append(j)
                cands.append(g[i - 1][j].to(dtype))

        keep_cands: List[Optional[torch.Tensor]] = [None] * (M + 1)
        keep_score: List[Optional[float]] = [None] * (M + 1)
        if cands:
            stacked = torch.stack(cands, dim=0).unsqueeze(0)  # [1, N, d]
            out = ops.apply_layer_batched(layer, stacked, cos, sin, past_k, past_v)
            ks = (F.normalize(out[0].float(), dim=-1) @ T[i]).tolist()  # [N] keep scores
            for k_idx, j in enumerate(valid_js):
                keep_cands[j] = out[0, k_idx].clone()  # propagate the RAW vector
                keep_score[j] = ks[k_idx]

        # ---- Skip-candidate scores: g[i-1][jp] vs T[i], batched ----
        # Cell (i, j) skips into g[i-1][j-1], so we score the previous row's
        # stored vectors once and index by (j-1).
        skip_score: List[Optional[float]] = [None] * (M + 1)
        skip_js = [jp for jp in range(0, max_j_prev + 1) if g[i - 1][jp] is not None]
        if skip_js:
            prev = torch.stack([g[i - 1][jp].to(dtype) for jp in skip_js], dim=0)  # [P, d]
            ss = (F.normalize(prev.float(), dim=-1) @ T[i]).tolist()
            for idx, jp in enumerate(skip_js):
                skip_score[jp] = ss[idx]

        # ---- Fill g[i][j] (keep wins ties, matching the sequential DP) ----
        if keep_cands[0] is not None:
            g[i][0] = keep_cands[0]
            decision[i][0] = "keep"

        for j in range(1, max_j_cur + 1):
            keep_cand = keep_cands[j] if j <= max_j_prev else None
            skip_cand = g[i - 1][j - 1]

            best_action = None
            best_score = -float("inf")
            best_vec = None

            if keep_cand is not None:
                cos_k = keep_score[j]
                if cos_k > best_score:
                    best_score = cos_k
                    best_action = "keep"
                    best_vec = keep_cand
            if skip_cand is not None:
                cos_s = skip_score[j - 1]
                if cos_s > best_score:
                    best_score = cos_s
                    best_action = "skip"
                    best_vec = skip_cand

            if best_action is not None:
                g[i][j] = best_vec
                decision[i][j] = best_action

    # Backtrack
    skip_set: List[int] = []
    i, j = L, M
    while i > 0:
        act = decision[i][j]
        if act == "skip":
            skip_set.append(i - 1)
            j -= 1
        i -= 1
        if j < 0:
            break

    return sorted(skip_set)
