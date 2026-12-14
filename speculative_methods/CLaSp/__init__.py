"""CLaSp baseline (Chen et al. 2025): training-free self-speculative decoding
with DP layer selection over raw cosine similarity. Reimplementation on
transformers 4.57, sharing the draft/verify infrastructure of this repo."""
from .runner_tree import clasp_forward

__all__ = ["clasp_forward"]
