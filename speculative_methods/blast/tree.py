"""Token-tree (Medusa/SWIFT-style) buffers and candidate machinery.

Everything here is pure torch/python and version-agnostic (no transformers
internals). Path acceptance is match-based: greedy argmax match
(`evaluate_posterior_greedy`) or nucleus-sampling match
(`evaluate_posterior_sampling`).

A *tree* is a list of `choices` — nested lists of child indices, e.g.
[[0],[1],[2],[0,0],[0,1],...]. `build_tree_buffers` turns it into:
  - attn_mask     [1,1,n,n]  : tree node i attends to itself + its ancestors + root
  - tree_indices  [n]        : maps the flat [root]+draft-topk array to tree nodes
  - position_ids  [n]        : depth of each node (0 for the root/seed)
  - retrieve_indices [P, D]  : tree-node indices for each root-to-leaf path (padded -1)
where n = len(choices)+1 (nodes incl. the root seed) and P = #leaf paths.
"""
from __future__ import annotations

from typing import List

import torch

TOPK = 10  # branching factor of the draft top-k


def get_choices_list(top1_prob: List[float]) -> List[list]:
    """Adaptive tree: wider branching where the draft is less confident."""
    candidate_set = [3, 5, 8, 10]
    choices_list: List[list] = []
    for idx, p in enumerate(top1_prob):
        if p > 0.95:
            num = candidate_set[0]
        elif p > 0.8:
            num = candidate_set[1]
        elif p > 0.5:
            num = candidate_set[2]
        else:
            num = candidate_set[3]
        choices_list.extend([[0] * idx + [i] for i in range(num)])
    return choices_list


def _pad(path: list, length: int, pad_value: int = -1) -> list:
    return path + [pad_value] * (length - len(path))


def build_tree_buffers(choices: List[list], device) -> dict:
    """Port of SWIFT's generate_swift_buffers, greedy-only."""
    sorted_choices = sorted(choices, key=lambda x: (len(x), x))
    n = len(sorted_choices) + 1  # + root (seed) node

    # depth_counts[d] = number of nodes at depth d+1
    depth_counts: List[int] = []
    prev_depth = 0
    for path in sorted_choices:
        depth = len(path)
        if depth != prev_depth:
            depth_counts.append(0)
        depth_counts[depth - 1] += 1
        prev_depth = depth

    # ---- attention mask: each node sees the root, itself, and its ancestors ----
    attn_mask = torch.eye(n, n)
    attn_mask[:, 0] = 1
    start = 0
    for i in range(len(depth_counts)):
        for j in range(depth_counts[i]):
            cur = sorted_choices[start + j]
            if len(cur) == 1:
                continue
            ancestor_idx = [sorted_choices.index(cur[:c + 1]) + 1 for c in range(len(cur) - 1)]
            attn_mask[j + start + 1, ancestor_idx] = 1
        start += depth_counts[i]

    # ---- tree_indices: map [root] + flat(draft topk per depth) to tree nodes ----
    tree_indices = torch.zeros(n, dtype=torch.long)
    start = 0
    for i in range(len(depth_counts)):
        for j in range(depth_counts[i]):
            cur = sorted_choices[start + j]
            tree_indices[start + j + 1] = cur[-1] + TOPK * i + 1
        start += depth_counts[i]

    # ---- position ids (depth) ----
    position_ids = torch.zeros(n, dtype=torch.long)
    start = 0
    for i in range(len(depth_counts)):
        position_ids[start + 1: start + depth_counts[i] + 1] = i + 1
        start += depth_counts[i]

    # ---- retrieve_indices: tree-node indices for each leaf path ----
    retrieve_nest: List[list] = []
    retrieve_paths: List[list] = []
    for i in range(len(sorted_choices)):
        cur = sorted_choices[-i - 1]
        if cur in retrieve_paths:
            continue
        indice = []
        for c in range(len(cur)):
            indice.append(sorted_choices.index(cur[:c + 1]))
            retrieve_paths.append(cur[:c + 1])
        retrieve_nest.append(indice)
    max_len = max(len(x) for x in retrieve_nest)
    retrieve = [_pad(p, max_len) for p in retrieve_nest]
    retrieve = torch.tensor(retrieve, dtype=torch.long)
    # +1 to shift past the root, then prepend the root column (0)
    retrieve = retrieve + 1
    retrieve = torch.where(retrieve == 0, torch.full_like(retrieve, -1), retrieve)  # keep pads as -1
    retrieve = torch.cat([torch.zeros((retrieve.shape[0], 1), dtype=torch.long), retrieve], dim=1)

    return {
        "attn_mask": attn_mask.unsqueeze(0).unsqueeze(0).to(device),
        "tree_indices": tree_indices.to(device),
        "position_ids": position_ids.to(device),
        "retrieve_indices": retrieve.to(device),
        "num_nodes": n,
    }


def generate_tree_candidates(draft_topk: torch.Tensor, seed_token: int, buffers: dict):
    """Build the per-node candidate tokens and the cartesian (path) candidates.

    Args:
        draft_topk: [steps, TOPK] long — top-k draft tokens at each draft depth.
        seed_token: the root token (verified bonus from the previous cycle).
    Returns:
        tree_candidates: [n] long — token at each tree node.
        cart_candidates: [P, D] long — token sequences for each root-to-leaf path.
    """
    device = draft_topk.device
    flat = torch.cat(
        [torch.tensor([seed_token], device=device, dtype=torch.long), draft_topk.reshape(-1)], dim=0
    )
    tree_candidates = flat[buffers["tree_indices"]]                       # [n]
    # pad slot holds -1 (an impossible token id) so padded path positions can
    # never spuriously match the model argmax during posterior evaluation.
    ext = torch.cat([tree_candidates, torch.full((1,), -1, dtype=torch.long, device=device)], dim=0)
    ri = buffers["retrieve_indices"].clone()
    ri_safe = torch.where(ri < 0, torch.full_like(ri, tree_candidates.shape[0]), ri)  # -1 -> ext pad slot
    cart_candidates = ext[ri_safe]                                        # [P, D]
    return tree_candidates, cart_candidates


def evaluate_posterior_greedy(logits: torch.Tensor, cart_candidates: torch.Tensor):
    """Greedy longest-accepted-path selection over the tree.

    Args:
        logits: [P, D, V] — verify logits reordered to cartesian paths.
        cart_candidates: [P, D] — the candidate tokens per path.
    Returns:
        best_path: int, accept_length: int (# accepted draft tokens, excl. root),
        node_argmax: the argmax token at the last accepted position (the bonus).
    """
    # node token vs the model's argmax at the previous position
    posterior = (cart_candidates[:, 1:].to(logits.device) == torch.argmax(logits[:, :-1], dim=-1)).int()
    accept_lens = torch.cumprod(posterior, dim=1).sum(dim=1)  # [P]
    accept_length = int(accept_lens.max().item())
    if accept_length == 0:
        best_path = 0
    else:
        best_path = int(torch.argmax(accept_lens).item())
    bonus = int(torch.argmax(logits[best_path, accept_length]).item())
    return best_path, accept_length, bonus


def _filter_and_sample(logits, temperature, top_k, top_p, generator):
    """Nucleus sampling: logits[..., V] -> sampled token id [...]."""
    logits = logits.float() / max(float(temperature), 1e-6)
    V = logits.shape[-1]
    if top_k and int(top_k) > 0:
        k = min(int(top_k), V)
        kth = torch.topk(logits, k, dim=-1).values[..., -1:]
        logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sl, si = torch.sort(logits, descending=True, dim=-1)
        cp = torch.softmax(sl, dim=-1).cumsum(dim=-1)
        rm = cp > float(top_p)
        rm[..., 1:] = rm[..., :-1].clone()
        rm[..., 0] = False
        rm_unsorted = torch.zeros_like(rm).scatter(-1, si, rm)
        logits = logits.masked_fill(rm_unsorted, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    flat = probs.reshape(-1, V)
    samp = torch.multinomial(flat, 1, generator=generator).reshape(logits.shape[:-1])
    return samp


def evaluate_posterior_sampling(node_logits, ri_safe, cart, temperature, top_k, top_p, generator):
    """Match-based sampling accept over the token tree (non-lossless).

    Samples the target token ONCE per tree node (consistent across paths that
    share it), then accepts the longest path whose draft child tokens equal the
    target's samples.

    Args:
        node_logits: [N, V] verify logits per node.
        ri_safe: [P, D] node index per path (pad=N).
        cart: [P, D] candidate tokens per path.
    Returns:
        (best_path, accept_length, bonus)
    """
    node_samp = _filter_and_sample(node_logits, temperature, top_k, top_p, generator)   # [N]
    node_samp_ext = torch.cat([node_samp, node_samp.new_zeros(1)], dim=0)               # pad idx N -> 0
    sampled = node_samp_ext[ri_safe]                                                    # [P, D] target sample per node
    posterior = (cart[:, 1:].to(sampled.device) == sampled[:, :-1]).int()
    accept_lens = torch.cumprod(posterior, dim=1).sum(dim=1)                            # [P]
    accept_length = int(accept_lens.max().item())
    best_path = int(torch.argmax(accept_lens).item()) if accept_length > 0 else 0
    bonus = int(sampled[best_path, accept_length].item())
    return best_path, accept_length, bonus
