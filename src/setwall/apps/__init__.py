"""Human-facing surfaces rendered from tool payloads.

Everything else in this package tree talks to models. This one talks to
people: it takes a payload a tool already returned and renders it as something
a director can look at. Nothing here calls a provider, spends a credit, or
touches the database — a surface that can fail is a surface nobody trusts to
show a client, so these functions are pure and synchronous by design.
"""

from __future__ import annotations

from .contact_sheet import default_filename, render_contact_sheet, slate_line

__all__ = ["default_filename", "render_contact_sheet", "slate_line"]
