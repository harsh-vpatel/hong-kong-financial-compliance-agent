"""Query router for temporal version selection, regulator scoping, and multi-hop hints."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.retriever import RetrievalFilter

_HISTORICAL_RE = re.compile(
    r"\b(201\d|2020|2021|2022|superseded|previous\s+version|old\s+version|prior\s+version|before\s+2023|did\s+the\s+.*2021)\b",
    re.IGNORECASE,
)
_OUT_OF_SCOPE_RE = re.compile(
    r"\b(hkex|listing\s+rule(?:s)?|main\s+board\s+rules|gem\s+rules)\b",
    re.IGNORECASE,
)
_CIRCULAR_RE = re.compile(r"\b(\d{2}ec\d+)\b", re.IGNORECASE)
_CAP_RE = re.compile(r"\bcap\.?\s*(\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class QueryRoute:
    """Routing decision produced for a compliance query."""

    filters: RetrievalFilter
    include_superseded: bool
    likely_out_of_scope: bool
    out_of_scope_reason: str | None
    mentioned_circulars: tuple[str, ...]
    mentioned_caps: tuple[str, ...]


def route_query(query: str, *, force_include_superseded: bool = False) -> QueryRoute:
    """Analyze a compliance query and produce metadata filters and routing hints."""
    include_superseded = force_include_superseded or bool(_HISTORICAL_RE.search(query))
    statuses = ("current", "superseded") if include_superseded else ("current",)

    oos_match = _OUT_OF_SCOPE_RE.search(query)
    likely_oos = bool(oos_match)
    oos_reason = (
        f"Query references '{oos_match.group(0)}', which is outside the ingested SFC/HKMA/HK Ordinance corpus."
        if oos_match
        else None
    )

    circulars = tuple(dict.fromkeys(m.upper() for m in _CIRCULAR_RE.findall(query)))
    caps = tuple(dict.fromkeys(_CAP_RE.findall(query)))

    return QueryRoute(
        filters=RetrievalFilter(statuses=statuses, exclude_toc=True),
        include_superseded=include_superseded,
        likely_out_of_scope=likely_oos,
        out_of_scope_reason=oos_reason,
        mentioned_circulars=circulars,
        mentioned_caps=caps,
    )
