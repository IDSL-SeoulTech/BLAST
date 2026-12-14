"""Token-tree draft + verify on transformers 4.57 (sdpa).

draft_tree : autoregressively run the layer-skipped model, collecting the
             top-k tokens (tree branching) and top-1 confidence at each depth.
verify_tree: run the FULL model over the tree's candidate tokens in a single
             forward, injecting the tree's 4D attention mask (4.57 passes a
             pre-made 4D mask straight through to attention).

KV-cache commit of the accepted path is done by `commit_tree_path`.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F

from .modeling import set_skip_set, to_dynamic_cache, to_legacy
from .tree import TOPK


@torch.no_grad()
def draft_tree(
    model,
    seed_token_id: int,
    past_kv,                       # legacy tuple at length L_0
    skip_set,
    max_step: int,
    stop_threshold: float,
    device,
    topk: int = TOPK,
) -> Tuple[torch.Tensor, List[float], int]:
    """Autoregressive layer-skip draft collecting top-k per depth.

    Returns:
        draft_topk: [steps, topk] long — top-k tokens at each draft depth.
        top1_prob:  list[float] of length `steps` — top-1 softmax prob per depth.
        L_0:        the past length the draft started from.
    """
    set_skip_set(model, skip_set)

    L_0 = None
    skip_idx = set(int(i) for i in skip_set)
    for i, (k, _) in enumerate(past_kv):
        if k is not None and k.numel() > 0 and i not in skip_idx:
            L_0 = k.shape[2]
            break
    if L_0 is None:
        L_0 = past_kv[0][0].shape[2]
    cache_obj = to_dynamic_cache(past_kv)
    cur_tok = seed_token_id
    topk_tokens: List[torch.Tensor] = []
    top1_prob: List[float] = []

    for step in range(max_step):
        pos = L_0 + step
        out = model(
            input_ids=torch.tensor([[cur_tok]], device=device, dtype=torch.long),
            past_key_values=cache_obj,
            position_ids=torch.arange(pos, pos + 1, device=device).unsqueeze(0),
            cache_position=torch.arange(pos, pos + 1, device=device),
            use_cache=True,
            return_dict=True,
        )
        logits = out.logits[0, -1, :]
        cache_obj = out.past_key_values
        probs = F.softmax(logits.float(), dim=-1)
        top = torch.topk(logits, topk, dim=-1)
        topk_tokens.append(top.indices)
        p1 = float(probs[top.indices[0]].item())
        top1_prob.append(p1)
        cur_tok = int(top.indices[0].item())
        if p1 < stop_threshold:
            break

    set_skip_set(model, set())
    draft_topk = torch.stack(topk_tokens, dim=0)  # [steps, topk]
    return draft_topk, top1_prob, L_0


@torch.no_grad()
def verify_tree(
    model,
    tree_candidates: torch.Tensor,   # [n] long
    past_kv,                         # legacy tuple at length L_0
    tree_attn_mask: torch.Tensor,    # [1,1,n,n] (1=attend, 0=not)
    tree_position_ids: torch.Tensor, # [n] depth per node
    L_0: int,
    device,
    need_hidden: bool = True,   # hidden states only needed on layer re-selection cycles
):
    """Full-model verify over the n tree nodes in one forward.

    Returns:
        node_logits: [n, V]
        node_hidden: tuple of (L+1) tensors, each [1, n, d] (None entries if
            need_hidden=False)
        new_pkv:     legacy tuple at length L_0 + n
    """
    from .profiling import section as _sec
    set_skip_set(model, set())
    n = tree_candidates.shape[0]
    input_ids = tree_candidates.view(1, n)
    # RoPE positions: root at L_0, depth-d node at L_0 + d
    position_ids = (tree_position_ids.view(1, n) + L_0).long()
    cache_position = torch.arange(L_0, L_0 + n, device=device)

    with _sec("V.mask"):
        # Build the additive 4D mask [1,1,n, L_0+n]: attend to all past + tree ancestors.
        min_val = torch.finfo(model.dtype).min
        full = torch.zeros(1, 1, n, L_0 + n, dtype=model.dtype, device=device)
        tree_block = torch.where(
            tree_attn_mask[0, 0].bool(),
            torch.zeros(n, n, dtype=model.dtype, device=device),
            torch.full((n, n), min_val, dtype=model.dtype, device=device),
        )
        full[0, 0, :, L_0:] = tree_block  # past columns stay 0 (attend to all past)

    with _sec("V.wrap"):
        cache_in = to_dynamic_cache(past_kv)
    with _sec("V.fwd"):
        out = model(
            input_ids=input_ids,
            past_key_values=cache_in,
            position_ids=position_ids,
            cache_position=cache_position,
            attention_mask=full,
            use_cache=True,
            output_hidden_states=need_hidden,
            return_dict=True,
        )
    with _sec("V.unwrap"):
        ret = out.logits[0], out.hidden_states, to_legacy(out.past_key_values)
    return ret


def commit_tree_path(verify_pkv, L_0: int, accepted_nodes: List[int]):
    """Gather the accepted path's KV out of the post-verify cache.

    Keeps past positions [0, L_0) plus the cache slots of the accepted tree
    nodes (slot of node nd = L_0 + nd). `accepted_nodes` includes the root
    (node 0 = the seed). Returns a legacy tuple at length L_0 + len(accepted_nodes).
    """
    device = verify_pkv[0][0].device
    keep = list(range(L_0)) + [L_0 + int(nd) for nd in accepted_nodes]
    idx = torch.tensor(keep, device=device, dtype=torch.long)
    out = []
    for k, v in verify_pkv:
        _idx = idx.to(k.device)   # multi-GPU: per-layer KV lives on its own shard
        out.append((k.index_select(2, _idx), v.index_select(2, _idx)))
    return tuple(out)
