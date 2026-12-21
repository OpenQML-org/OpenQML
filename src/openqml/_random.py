"""Randomness for routines that require an integer stream identifier."""

from __future__ import annotations

import secrets


def resolve_seed(seed: int | None) -> int:
    """Draw an independent stream when the caller omitted a seed, preserving explicit zero."""
    return secrets.randbits(32) if seed is None else seed
