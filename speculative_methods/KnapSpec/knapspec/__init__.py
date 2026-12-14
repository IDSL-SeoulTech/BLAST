"""KnapSpec self-speculative decoding, ported behind the Spec-Bench harness.

Public surface mirrors CLaSp's `clasp` package: a `*_forward` callable
that the Spec-Bench evaluation loop drives, plus the underlying algorithm.
"""
from .runner import knapspec_forward
from .generator import KnapspecGenerator
from .knapspec import Knapspec

__all__ = ["knapspec_forward", "KnapspecGenerator", "Knapspec"]
