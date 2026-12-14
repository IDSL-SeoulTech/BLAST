"""BLAST generation loop: layer-skipped self-drafting with token-tree
draft/verify, and periodic layer-set re-selection via beam search.

Cycle:
  1. Draft: run the layer-skipped model autoregressively, collecting top-k
     tokens per depth (tree branching) until the draft confidence drops below
     `stop_threshold` or `max_draft_tokens` is reached.
  2. Verify: run the FULL model over the token tree in one forward with a 4D
     tree attention mask; accept the longest matching path (greedy argmax
     match, or match-based nucleus sampling when do_sample).
  3. Every `loi` cycles: re-select the skip set with `beam_select`, reusing the
     verify-pass hidden states at the last accepted token (no extra forward).
"""
from __future__ import annotations

from functools import partial
from typing import List

import torch

from .modeling import patch_model_for_layer_skip, set_skip_set, to_legacy, truncate_past_kv
from .beam_select import beam_select
from .profiling import section
from .tree import (build_tree_buffers, generate_tree_candidates, evaluate_posterior_greedy,
                   evaluate_posterior_sampling, _filter_and_sample, get_choices_list)
from .tree_decode import draft_tree, verify_tree, commit_tree_path


def blast_forward(
    inputs,
    model,
    tokenizer,
    max_new_tokens: int,
    *,
    num_skip_layers: int = 14,
    max_draft_tokens: int = 25,
    loi: int = 128,
    stop_threshold: float = 0.8,
    beam_width: int = 8,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    do_sample: bool = False,
    samp_seed: int = 42,
    **kwargs,
):
    """Spec-Bench-compatible forward function.

    Returns:
        output_ids: tensor [1, prompt_len + new_tokens]
        new_token: int — number of newly generated tokens
        step: int — number of draft-verify cycles
        accept_length_list: list[int] — tokens committed per cycle (>= 1)
    """
    patch_model_for_layer_skip(model)
    device = model.device if hasattr(model, "device") else next(model.parameters()).device
    input_ids = inputs.input_ids.to(device)
    prompt_len = input_ids.shape[1]
    # EOS: generation_config may define multiple stop tokens (e.g. Qwen
    # <|im_end|>). generate() stops on any of them, so this loop does too.
    _gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(_gc_eos, (list, tuple)):
        eos_ids = set(int(x) for x in _gc_eos)
    elif _gc_eos is not None:
        eos_ids = {int(_gc_eos)}
    else:
        eos_ids = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))

    # ----- Prefill -----
    set_skip_set(model, set())
    with torch.no_grad():
        prefill = model(input_ids, use_cache=True, output_hidden_states=True, return_dict=True)
    past_kv = to_legacy(prefill.past_key_values)

    # ----- Sampling setup (match-based nucleus sampling; greedy when do_sample=False) -----
    do_sample = bool(do_sample) or (temperature is not None and float(temperature) > 0)
    samp_k = int(top_k or 0)
    _gen = torch.Generator(device=device)
    _gen.manual_seed(int(samp_seed))

    if do_sample:
        seed_tok = int(_filter_and_sample(prefill.logits[0, -1], temperature, samp_k, top_p, _gen).item())
    else:
        seed_tok = int(prefill.logits[0, -1].argmax())

    select_fn = partial(beam_select, beam_width=beam_width)

    # Initial layer-set selection from the prefill hidden states.
    if num_skip_layers > 0:
        last_idx = prompt_len - 1
        X = [h[0, last_idx, :].clone() for h in prefill.hidden_states]
        sel_past = truncate_past_kv(past_kv, last_idx)
        skip_set = set(select_fn(model, hidden_states=X, num_skip=num_skip_layers,
                                 position_id=last_idx, past_kv=sel_past))
    else:
        skip_set = set()

    new_tokens: List[int] = [seed_tok]
    accept_length_list: List[int] = []
    # Acceptance-rate bookkeeping (SWIFT/Spec-Bench convention):
    #   numerator   = accepted DRAFT tokens (excludes the always-committed bonus)
    #   denominator = tokens actually drafted this cycle (the draft-chain depth)
    draft_token_num = 0
    total_acc_num = 0
    cycles = 0

    while len(new_tokens) < max_new_tokens:
        cycles += 1

        # --- Tree draft (layer-skipped, top-k per depth) ---
        with section("Draft"):
            draft_topk, top1_prob, L_0 = draft_tree(
                model, seed_tok, past_kv, skip_set, max_draft_tokens,
                stop_threshold, device)

            choices = get_choices_list(top1_prob)
            buffers = build_tree_buffers(choices, device)
            tree_cand, cart = generate_tree_candidates(draft_topk, seed_tok, buffers)

        # --- Tree verify (full model + 4D tree mask) ---
        with section("Verify"):
            _need_hidden = (num_skip_layers > 0 and cycles % loi == 0)  # layer re-selection this cycle
            node_logits, node_hidden, verify_pkv = verify_tree(
                model, tree_cand, past_kv, buffers["attn_mask"], buffers["position_ids"], L_0, device,
                need_hidden=_need_hidden)

        with section("Other"):
            # --- Posterior over cartesian paths (greedy argmax-match / sampling match) ---
            retrieve = buffers["retrieve_indices"]
            n_nodes = node_logits.shape[0]
            ri_safe = torch.where(retrieve < 0, torch.full_like(retrieve, n_nodes), retrieve)
            if do_sample:
                best_path, accept_length, bonus = evaluate_posterior_sampling(
                    node_logits, ri_safe, cart, temperature, samp_k, top_p, _gen)
            else:
                logits_ext = torch.cat(
                    [node_logits, torch.zeros(1, node_logits.shape[1], device=device, dtype=node_logits.dtype)], dim=0)
                cart_logits = logits_ext[ri_safe]            # [P, D, V]
                best_path, accept_length, bonus = evaluate_posterior_greedy(cart_logits, cart)

            accepted_nodes = [int(x) for x in retrieve[best_path][:accept_length + 1].tolist()]  # incl. root
            committed = [int(tree_cand[nd].item()) for nd in accepted_nodes[1:]] + [bonus]
            new_tokens.extend(committed)
            accept_length_list.append(accept_length + 1)
            draft_token_num += len(top1_prob)   # tokens drafted this cycle (chain depth)
            total_acc_num += accept_length      # of those, how many verify accepted

            # --- Commit accepted path to KV cache (seed + accepted drafts) ---
            past_kv = commit_tree_path(verify_pkv, L_0, accepted_nodes)
            last_node = accepted_nodes[accept_length]
            last_pos = L_0 + accept_length

        # --- Layer-set re-selection (reuse verify hidden states; no extra forward) ---
        if num_skip_layers > 0 and (cycles % loi == 0):
            with section("Opt"):
                X = [h[0, last_node, :].clone() for h in node_hidden]
                sel_past = truncate_past_kv(past_kv, last_pos)
                skip_set = set(select_fn(model, hidden_states=X, num_skip=num_skip_layers,
                                         position_id=last_pos, past_kv=sel_past))

        seed_tok = bonus
        if eos_ids and eos_ids.intersection(committed):
            break
        if len(new_tokens) >= max_new_tokens:
            break

    new_tokens = new_tokens[:max_new_tokens]
    # Expose draft stats so the eval driver can record the acceptance rate.
    model._draft_token_num = draft_token_num
    model._accepted_draft_num = total_acc_num
    out = torch.tensor([input_ids[0].tolist() + new_tokens], device=device, dtype=input_ids.dtype)
    return out, len(new_tokens), cycles, accept_length_list
