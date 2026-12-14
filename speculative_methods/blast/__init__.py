"""BLAST: training-free self-speculative decoding via beam search over layer
sets with scaling-aware (smooth γ-weighted) similarity."""
from .runner_tree import blast_forward

__all__ = ["blast_forward"]
