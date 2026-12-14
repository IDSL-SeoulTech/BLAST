"""Layer-skip wrapper for LLaMA-family models.  (transformers 4.57.x)

Approach: monkey-patch each decoder layer's forward to check a per-layer
`_skip` flag. When `_skip=True`, the layer is bypassed:
  - hidden_states pass through unchanged
  - the layer's KV-cache slot is NOT updated (its DynamicLayer keeps its prior
    length while non-skipped layers grow)

The `_skip` flag is controlled centrally via `set_skip_set(model, skip_set)`.

Notes for transformers 4.57
---------------------------
* `DecoderLayer.forward` returns a *single tensor* (the hidden states), so the
  skip wrapper returns `hidden_states` directly.
* The KV cache is a `Cache` object whose per-layer `DynamicLayer.update` is
  keyed by `layer_idx` (called from inside attention). Skipping a layer simply
  means its `update` is never invoked.
* Position handling is driven by `cache_position`, computed by default from
  `past_key_values.get_seq_length()` (which reads layer 0). Because layer 0 may
  be skipped, every incremental forward in this package passes `cache_position`
  explicitly (see tree_decode.py).

This package keeps KV caches in the *legacy tuple* format
    ((k0, v0), (k1, v1), ..., (k_{L-1}, v_{L-1}))
and only converts to/from `DynamicCache` at `model.forward` boundaries via
`to_dynamic_cache` / `to_legacy`. This keeps `truncate_past_kv` (slicing
views, non-destructive) and per-layer indexing simple.
"""
from typing import Iterable, List, Optional, Tuple

import torch

from transformers.cache_utils import DynamicCache


# ---------------------------------------------------------------------------
# Architecture dispatch for the manual single-layer forward (search layer ops)
# ---------------------------------------------------------------------------

def get_layer_ops(model):
    """Return the architecture-specific layer-ops module for `model`.

    The returned module exposes ``apply_layer_with_past`` and
    ``apply_layer_batched`` with a uniform signature. Dispatch is keyed on
    ``model.config.model_type`` so the search code stays model-agnostic. Add a
    new ``modeling_<arch>.py`` + branch here to extend.
    """
    mt = getattr(model.config, "model_type", None)
    if mt == "llama":
        from . import modeling_llama as ops
    elif mt == "qwen2":            # Qwen2 / Qwen2.5 share the qwen2 architecture
        from . import modeling_qwen2 as ops
    else:
        raise ValueError(
            f"BLAST: unsupported model_type={mt!r}. "
            "Add a blast/modeling_<arch>.py and a branch in get_layer_ops()."
        )
    return ops


# ---------------------------------------------------------------------------
# Rotary (cos, sin) helper for the manual layer forward
# ---------------------------------------------------------------------------

@torch.no_grad()
def rotary_cos_sin(model, position_id: int, device, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (cos, sin) of shape [1, 1, head_dim] for a single absolute position."""
    x_dummy = torch.zeros(1, 1, model.config.hidden_size, dtype=dtype, device=device)
    pos = torch.tensor([[int(position_id)]], device=device, dtype=torch.long)
    cos, sin = model.model.rotary_emb(x_dummy, pos)  # [1, 1, head_dim]
    return cos, sin


# ---------------------------------------------------------------------------
# Layer-skip patching
# ---------------------------------------------------------------------------

def patch_model_for_layer_skip(model) -> None:
    """Replace each decoder layer's forward with a skip-aware version.

    Idempotent: layers are tagged `_blast_patched=True` after wrapping.
    """
    layers = model.model.layers
    for idx, layer in enumerate(layers):
        if getattr(layer, "_blast_patched", False):
            continue
        layer._skip = False
        layer._layer_idx = idx
        _orig_forward = layer.forward

        def _skip_forward(
            hidden_states,
            *args,
            _orig=_orig_forward,
            _self=layer,
            **kwargs,
        ):
            if _self._skip:
                # Bypass: pass hidden states through untouched and do not update
                # this layer's KV slot. 4.57 layers return a bare tensor.
                return hidden_states
            return _orig(hidden_states, *args, **kwargs)

        layer.forward = _skip_forward
        layer._blast_patched = True


def set_skip_set(model, skip_set: Iterable[int]) -> None:
    """Activate the given layer indices to be skipped on subsequent forwards."""
    s = set(int(i) for i in skip_set)
    for idx, layer in enumerate(model.model.layers):
        layer._skip = idx in s


# ---------------------------------------------------------------------------
# Legacy-tuple <-> DynamicCache conversion (4.57)
# ---------------------------------------------------------------------------

def to_dynamic_cache(past_key_values: Optional[Tuple]) -> Optional[DynamicCache]:
    """Wrap a legacy past-KV tuple into a DynamicCache for `model.forward`.

    Non-destructive: `DynamicCache.from_legacy_cache` re-`update`s each layer,
    and the model's in-place `torch.cat` reassigns each layer's `.keys`/`.values`
    to fresh tensors, so the original tuple's tensors are left untouched.
    """
    if past_key_values is None:
        return None
    return DynamicCache.from_legacy_cache(past_key_values)


def to_legacy(cache) -> Optional[Tuple]:
    """Convert a Cache (or already-legacy tuple) back to the legacy tuple format."""
    if cache is None:
        return None
    if isinstance(cache, tuple):
        return cache
    return cache.to_legacy_cache()


# ---------------------------------------------------------------------------
# Legacy-tuple helpers
# ---------------------------------------------------------------------------

def truncate_past_kv(
    past_key_values: Optional[Tuple],
    length: int,
) -> Optional[Tuple]:
    """Truncate every layer's KV cache to `length` along the sequence dim.

    Operates on the legacy tuple format; slicing returns views (no copy), so
    this is non-destructive w.r.t. the source tensors.
    """
    if past_key_values is None:
        return None
    out: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for k, v in past_key_values:
        if k is None or v is None or k.numel() == 0:
            out.append((k, v))
            continue
        if k.shape[2] > length:
            k = k[:, :, :length, :]
            v = v[:, :, :length, :]
        out.append((k, v))
    return tuple(out)
