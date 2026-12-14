"""Minimal per-phase latency profiler for the CLaSp decode loop.

Splits each decoding cycle into Draft / Verify / Opt / Other and accumulates
wall-clock ms across the whole run (all questions). Off by default; enabling adds
``cuda.synchronize()`` around each section, so use it for the breakdown, NOT for
throughput numbers.

Usage:
    from .profiling import PROF, section
    PROF.reset(enabled=True)          # once, before the eval loop
    with section("Draft"):
        ...
    print(PROF.summary())             # after the loop
"""
from __future__ import annotations

import time

import torch


class _Profiler:
    def __init__(self):
        self.enabled = False
        self.totals = {}   # phase -> accumulated ms
        self.counts = {}   # phase -> number of sections entered

    def reset(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self.totals = {}
        self.counts = {}

    def add(self, phase: str, ms: float):
        self.totals[phase] = self.totals.get(phase, 0.0) + ms
        self.counts[phase] = self.counts.get(phase, 0) + 1

    def summary(self) -> dict:
        order = ["Draft", "Verify", "Opt", "Other"]
        phases = order + [p for p in self.totals if p not in order]
        total = sum(self.totals.values())
        return {
            "phase_ms": {p: round(self.totals.get(p, 0.0), 3) for p in phases if p in self.totals},
            "phase_pct": {
                p: round(100.0 * self.totals.get(p, 0.0) / total, 2)
                for p in phases if p in self.totals
            } if total else {},
            "total_ms": round(total, 3),
            "counts": {p: self.counts[p] for p in phases if p in self.counts},
        }


PROF = _Profiler()


class section:
    """Context manager timing one phase into ``PROF`` (no-op when disabled)."""

    __slots__ = ("phase", "_t0")

    def __init__(self, phase: str):
        self.phase = phase

    def __enter__(self):
        if PROF.enabled and torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if PROF.enabled:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            PROF.add(self.phase, (time.perf_counter() - self._t0) * 1000.0)
        return False
