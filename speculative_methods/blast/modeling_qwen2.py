"""Qwen2 / Qwen2.5 architecture layer-ops for the BLAST layer search (transformers 4.57.x).

Same manual single-layer forward as ``modeling_llama`` — Qwen2 shares LLaMA's
attention shape (RoPE + GQA, NO QK-norm). The only differences are absorbed
transparently by the layer's own modules:
  * q/k/v projections carry a bias (``config.attention_bias``) — applied
    automatically inside ``attn.{q,k,v}_proj``.
  * ``apply_rotary_pos_emb`` / ``repeat_kv`` are imported from the qwen2 module
    (mathematically identical to llama's, kept separate for clarity).

``head_dim`` is read from ``attn.head_dim`` (Qwen2 may set ``config.head_dim``
independently of ``hidden_size // num_attention_heads``).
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
    """Run a single Qwen2DecoderLayer manually with explicit past K/V (q_len=1)."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

    # Multi-GPU (device_map): align ALL inputs to this layer's shard (cos/sin may come
    # from the rotary module on another shard), return on caller device. .to(dev) is a
    # no-op when already on dev.
    dev = layer.input_layernorm.weight.device
    in_dev = hidden_state.device
    hidden_state = hidden_state.to(dev)
    cos = cos.to(dev); sin = sin.to(dev)
    past_k = past_k.to(dev); past_v = past_v.to(dev)

    attn = layer.self_attn
    bsz, q_len, _ = hidden_state.shape
    assert q_len == 1, f"DP expects single-token forward, got q_len={q_len}"

    n_heads = attn.config.num_attention_heads
    n_kv = attn.config.num_key_value_heads
    hd = attn.head_dim

    residual = hidden_state
    h = layer.input_layernorm(hidden_state)

    q = attn.q_proj(h).view(bsz, q_len, n_heads, hd).transpose(1, 2)
    k = attn.k_proj(h).view(bsz, q_len, n_kv, hd).transpose(1, 2)
    v = attn.v_proj(h).view(bsz, q_len, n_kv, hd).transpose(1, 2)

    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    k = torch.cat([past_k, k], dim=2)
    v = torch.cat([past_v, v], dim=2)

    k = repeat_kv(k, attn.num_key_value_groups)
    v = repeat_kv(v, attn.num_key_value_groups)

    attn_weights = torch.matmul(q, k.transpose(2, 3)) * attn.scaling
    attn_weights = torch.softmax(attn_weights.float(), dim=-1).to(q.dtype)
    out = torch.matmul(attn_weights, v)
    out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
    out = attn.o_proj(out)

    h = residual + out

    residual = h
    h = layer.post_attention_layernorm(h)
    h = layer.mlp(h)
    h = residual + h

    return h.to(in_dev)


@torch.no_grad()
def apply_layer_batched(
    layer,
    hidden_states_batch: torch.Tensor,  # [1, N, d]
    cos: torch.Tensor,                  # [1, 1, head_dim] (same position for all N)
    sin: torch.Tensor,                  # [1, 1, head_dim]
    past_k: torch.Tensor,               # [1, n_kv, P, head_dim]
    past_v: torch.Tensor,               # [1, n_kv, P, head_dim]
) -> torch.Tensor:
    """Run one Qwen2 decoder layer on N candidates at the same position → [1, N, d]."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

    # Multi-GPU (device_map): align ALL inputs to this layer's shard (cos/sin may come
    # from the rotary module on another shard), return on caller device. .to(dev) is a
    # no-op when already on dev.
    dev = layer.input_layernorm.weight.device
    in_dev = hidden_states_batch.device
    hidden_states_batch = hidden_states_batch.to(dev)
    cos = cos.to(dev); sin = sin.to(dev)
    past_k = past_k.to(dev); past_v = past_v.to(dev)

    attn = layer.self_attn
    bsz, N, _ = hidden_states_batch.shape
    assert bsz == 1, "batch dim must be 1; parallelisation is along the sequence dim"

    n_heads = attn.config.num_attention_heads
    n_kv = attn.config.num_key_value_heads
    hd = attn.head_dim

    residual = hidden_states_batch
    h = layer.input_layernorm(hidden_states_batch)

    q = attn.q_proj(h).view(bsz, N, n_heads, hd).transpose(1, 2)
    k = attn.k_proj(h).view(bsz, N, n_kv, hd).transpose(1, 2)
    v = attn.v_proj(h).view(bsz, N, n_kv, hd).transpose(1, 2)

    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    P = past_k.shape[-2]
    k = torch.cat([past_k, k], dim=2)
    v = torch.cat([past_v, v], dim=2)
    k = repeat_kv(k, attn.num_key_value_groups)
    v = repeat_kv(v, attn.num_key_value_groups)

    scores = torch.matmul(q, k.transpose(2, 3)) * attn.scaling

    neg_inf = torch.finfo(scores.dtype).min
    mask = torch.full((N, P + N), neg_inf, dtype=scores.dtype, device=scores.device)
    mask[:, :P] = 0.0
    diag_idx = torch.arange(N, device=scores.device)
    mask[diag_idx, P + diag_idx] = 0.0
    mask = mask.unsqueeze(0).unsqueeze(0)
    scores = scores + mask

    probs = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
    out = torch.matmul(probs, v)
    out = out.transpose(1, 2).contiguous().reshape(bsz, N, -1)
    out = attn.o_proj(out)

    h = residual + out

    residual = h
    h = layer.post_attention_layernorm(h)
    h = layer.mlp(h)
    h = residual + h
    return h.to(in_dev)
