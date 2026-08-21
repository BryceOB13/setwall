"""Choosing which reference images to send, in what order, and learning from it.

Selection is the product. Everything else — scraping, embedding, transport —
exists to make this step possible, and generation happens on someone else's
GPUs afterwards.
"""

from __future__ import annotations

from . import propensity
from .facets import Facet, MultiSelection, allocate, select_across_facets
from .feedback import ImageReputation, ProjectPreference
from .ranking import OrderStrategy, ScoredImage, Selection, select_references

__all__ = [
    "Facet",
    "ImageReputation",
    "MultiSelection",
    "OrderStrategy",
    "ProjectPreference",
    "ScoredImage",
    "Selection",
    "allocate",
    "propensity",
    "select_across_facets",
    "select_references",
]
