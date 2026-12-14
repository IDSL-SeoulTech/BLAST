"""LLaMA architecture layer-ops for the BLAST layer search (transformers 4.57.x).

Owns the *manual single-layer forward* primitives used by the DP layer
selection. Factored out of ``dp.py`` / ``dp_parallel.py`` so each architecture
(llama / qwen2 / qwen3) provides its own ``apply_layer_with_past`` and
``apply_layer_batched`` with an identical signature; ``modeling.get_layer_ops``
dispatches on ``model.config.model_type``.

LLaMA attention: q/k/v projections (no QK-norm), RoPE, GQA repeat_kv.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def apply_layer_with_past(
    layer,
    hidden_state: torch.Tensor,   # [B, 1, d]
    cos: torch.Tensor,            # [1, 1, head_dim]
    sin: torch.Tensor,            # [1, 1, head_dim]
    past_k: torch.Tensor,         # [B, n_kv_heads, P, head_dim]
    past_v: torch.Tensor,         # [B, n_kv_heads, P, head_dim]
) -> torch.Tensor:
    """Run a single LlamaDecoderLayer manually with explicit past K/V (q_len=1).

    The past K/V are concatenated with the current token's K/V before attention;
    the resulting K/V are NOT persisted. Returns the layer output, shape [B,1,d].
    """
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

    attn = layer.self_attn
    bsz, q_len, _ = hidden_state.shape
    assert q_len == 1, f"DP expects single-token forward, got q_len={q_len}"

    # --- multi-GPU (pipeline-parallel): compute on the layer's own device,
    #     return on the caller's device so gathered hiddens stay on one device.
    #     Unconditional .to(_dev) (no-op if already there): cos/sin come from
    #     rotary_emb's device, which need NOT match the layer's device. ---
    _dev = layer.input_layernorm.weight.device
    _in_dev = hidden_state.device
    hidden_state = hidden_state.to(_dev)
    cos = cos.to(_dev); sin = sin.to(_dev)
    past_k = past_k.to(_dev); past_v = past_v.to(_dev)

    n_heads = attn.config.num_attention_heads
    n_kv = attn.config.num_key_value_heads
    hd = attn.head_dim

    residual = hidden_state
    h = layer.input_layernorm(hidden_state)

    q = attn.q_proj(h).view(bsz, q_len, n_heads, hd).transpose(1, 2)
    k = attn.k_proj(h).view(bsz, q_len, n_kv, hd).transpose(1, 2)
    v = attn.v_proj(h).view(bsz, q_len, n_kv, hd).transpose(1, 2)

    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    # Concat with past
    k = torch.cat([past_k, k], dim=2)
    v = torch.cat([past_v, v], dim=2)

    # GQA expansion
    k = repeat_kv(k, attn.num_key_value_groups)
    v = repeat_kv(v, attn.num_key_value_groups)

    # Single-query attention: causal mask trivially satisfied (q is rightmost)
    attn_weights = torch.matmul(q, k.transpose(2, 3)) * attn.scaling
    attn_weights = torch.softmax(attn_weights.float(), dim=-1).to(q.dtype)
    out = torch.matmul(attn_weights, v)
    out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
    out = attn.o_proj(out)

    h = residual + out

    # MLP
    residual = h
    h = layer.post_attention_layernorm(h)
    h = layer.mlp(h)
    h = residual + h

    return h.to(_in_dev)


@torch.no_grad()
def apply_layer_batched(
    layer,
    hidden_states_batch: torch.Tensor,  # [1, N, d]
    cos: torch.Tensor,                  # [1, 1, head_dim] (same position for all N)
    sin: torch.Tensor,                  # [1, 1, head_dim]
    past_k: torch.Tensor,               # [1, n_kv, P, head_dim]
    past_v: torch.Tensor,               # [1, n_kv, P, head_dim]
) -> torch.Tensor:
    """Run one decoder layer on N candidate hidden states at the same position.

    Returns: [1, N, d] — layer output, one row per candidate.
    """
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

    attn = layer.self_attn
    bsz, N, _ = hidden_states_batch.shape
    assert bsz == 1, "batch dim must be 1; parallelisation is along the sequence dim"

    # --- multi-GPU (pipeline-parallel): compute on the layer's own device,
    #     return on the caller's device so gathered hiddens stay on one device.
    #     Unconditional .to(_dev) (no-op if already there): cos/sin come from
    #     rotary_emb's device, which need NOT match the layer's device. ---
    _dev = layer.input_layernorm.weight.device
    _in_dev = hidden_states_batch.device
    hidden_states_batch = hidden_states_batch.to(_dev)
    cos = cos.to(_dev); sin = sin.to(_dev)
    past_k = past_k.to(_dev); past_v = past_v.to(_dev)

    n_heads = attn.config.num_attention_heads
    n_kv = attn.config.num_key_value_heads
    hd = attn.head_dim

    residual = hidden_states_batch
    h = layer.input_layernorm(hidden_states_batch)

    q = attn.q_proj(h).view(bsz, N, n_heads, hd).transpose(1, 2)
    k = attn.k_proj(h).view(bsz, N, n_kv, hd).transpose(1, 2)
    v = attn.v_proj(h).view(bsz, N, n_kv, hd).transpose(1, 2)

    # RoPE: all N tokens at the same absolute position → single cos/sin broadcasts
    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    P = past_k.shape[-2]
    k = torch.cat([past_k, k], dim=2)  # [1, n_kv, P+N, head_dim]
    v = torch.cat([past_v, v], dim=2)
    k = repeat_kv(k, attn.num_key_value_groups)
    v = repeat_kv(v, attn.num_key_value_groups)

    scores = torch.matmul(q, k.transpose(2, 3)) * attn.scaling  # [1, n_heads, N, P+N]

    # Identity-style mask: candidate i attends to past[0..P-1] + new[P+i].
    neg_inf = torch.finfo(scores.dtype).min
    mask = torch.full((N, P + N), neg_inf, dtype=scores.dtype, device=scores.device)
    mask[:, :P] = 0.0
    diag_idx = torch.arange(N, device=scores.device)
    mask[diag_idx, P + diag_idx] = 0.0
    mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, N, P+N]
    scores = scores + mask

    probs = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
    out = torch.matmul(probs, v)  # [1, n_heads, N, head_dim]
    out = out.transpose(1, 2).contiguous().reshape(bsz, N, -1)
    out = attn.o_proj(out)

    h = residual + out

    residual = h
    h = layer.post_attention_layernorm(h)
    h = layer.mlp(h)
    h = residual + h
    return h.to(_in_dev)
