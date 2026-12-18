"""Sequential application of a fixed chain of transformations (common/docs/PLAN.md
phase 5's "Sequential application of transformation chains, checking
applicability at each step" item).

Applying transformation *i* can change which sites transformation *i+1* would
find -- add a candidate (a `MINUS` block gives a later transformation a new
`GroupGraphPattern` to walk into), remove one (`C1` consumes the one
temporal property `_typed_candidates` found, so re-offering it later would
either duplicate a fact already stated or need re-deriving a fresh variable
name from a query `apply_chain`'s caller never sees), or leave the count the
same but change *which* site is which (indices into `group.elements` shift
once an element is appended). So a chain can't precompute every step's sites
against the original query the way a single transformation's own tests do --
each step's `applicable()` has to run against the query *as of that step*.

This module owns only that sequencing. Picking *which* site to use when a
step's `applicable()` returns more than one (a fixed choice, a random one, or
one dictated by an exhaustive/directed traversal) is deliberately left to a
caller-supplied `choose_site`, and choosing the chain itself is left to
`traversal.py` (`common/docs/PLAN.md`'s "Traversal strategies" item) --
baking one particular strategy in here would make swapping it out this
module's problem instead of the traversal code's.
"""

from __future__ import annotations

from typing import Callable, NamedTuple, Sequence

from sparql_common import ast_nodes as ast
from .transformations.base import Site, Transformation

SiteChooser = Callable[[Transformation, list[Site]], "Site | None"]


def first_site(transformation: Transformation, sites: list[Site]) -> "Site | None":
    """Default `choose_site`: the first site `applicable()` returns, or
    `None` if it returned none. Deterministic, so a chain run twice against
    the same query produces the same mutant -- the property a future
    traversal strategy would want to override, not one it has to."""

    return sites[0] if sites else None


class ChainStep(NamedTuple):
    """One transformation actually applied, in order -- the provenance
    `common/docs/PLAN.md` phase 6's export format needs ("transformation chain,
    semantic tag")."""

    transformation: str
    semantic_tag: str


class ChainResult(NamedTuple):
    query: ast.Query
    applied: tuple[ChainStep, ...]
    skipped: tuple[str, ...]


def apply_chain(
    query: ast.Query,
    transformations: Sequence[Transformation],
    choose_site: SiteChooser = first_site,
) -> ChainResult:
    """Apply each of `transformations` in order onto `query`, re-running
    `applicable()` against the query as it stands *after* every prior step.

    A step whose `applicable()` finds nothing (or whose `choose_site` returns
    `None`) is skipped, not an error: a chain is a fixed sequence of
    transformation *kinds* decided ahead of time (e.g. by a traversal
    strategy), and by the time execution reaches step *i* the query may no
    longer have anything left for it to add -- the same way a second `C1` in
    a chain finds no second temporal property left once the first `C1`
    already consumed the only one a fake schema provider offers. `skipped`
    records which steps that happened to, so a caller can tell a chain that
    silently did less than requested from one that did everything asked.
    """

    current = query
    applied: list[ChainStep] = []
    skipped: list[str] = []
    for transformation in transformations:
        sites = transformation.applicable(current)
        site = choose_site(transformation, sites)
        if site is None:
            skipped.append(transformation.name)
            continue
        current = transformation.apply(current, site)
        applied.append(ChainStep(transformation.name, transformation.semantic_tag))
    return ChainResult(query=current, applied=tuple(applied), skipped=tuple(skipped))
