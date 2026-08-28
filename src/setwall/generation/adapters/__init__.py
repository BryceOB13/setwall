"""Provider adapters.

Each adapter turns a :class:`~..registry.ModelProfile` plus already-transported
images into a provider call. Adapters stay thin because everything that merely
*differs* between providers — capacity, cost, argument names, supported shapes —
lives in ``providers.toml`` rather than in code.
"""

from __future__ import annotations

from .fal import FalAdapter
from .higgsfield import HiggsfieldAdapter
from .runway import RunwayAdapter

__all__ = ["FalAdapter", "HiggsfieldAdapter", "RunwayAdapter"]
