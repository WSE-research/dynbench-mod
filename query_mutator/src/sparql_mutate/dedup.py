"""Mutant deduplication (common/docs/PLAN.md phase 5's "Mutant deduplication (AST
canonicalization before comparison)" item): `traversal.py`'s bulk chain
generators can, and empirically do, reach the exact same query via more than
one transformation order -- e.g. applying `C1` then `C2` vs. `C2` then `C1`
onto two independent properties produces the same set of added triples, just
appended in the other order, and (for `C1`) a `FILTER` element that lands
before vs. after `C2`'s appended `MINUS` block depending on which ran first.
`canonicalize()` gives such mutants the exact same `ast.Query` (already
`==`/hash-comparable, being frozen dataclasses), so they can be deduplicated
by plain set membership instead of a bespoke equivalence check.

Scope is deliberately narrower than "check semantic equivalence": only two
kinds of difference are normalized away, each traceable to something this
project already established elsewhere, not a new claim invented for this
module:
- **Variable renaming.** Every variable is renamed to a canonical `v0`,
  `v1`, ... by first occurrence in the (already reordered, see below)
  canonical tree. Alpha-equivalent queries always denote the same thing,
  and a query's own printed variable names carry no semantic weight; this
  is always safe, regardless of the query's shape.
- **Reordering *within* an unordered position**: a `TriplesBlock`'s own
  `triples` tuple, a `TriplesSameSubject`'s own `property_list`, and a
  `VerbObjects`' own `objects` tuple -- `S5`'s own precondition/tag
  (`common/docs/JOURNAL.md` 2026-09-18): reordering the conjuncts of a BGP, or the
  values under one predicate, is join-order-independent by definition, the
  same reasoning `S5` itself relies on for its unhedged `equiv` tag. Also,
  moving every `FilterPattern` in a `GroupGraphPattern.elements` to a fixed
  trailing position (sorted among themselves) -- this project's own `F4`
  entry already established `FILTER`'s scope is the whole enclosing group
  "regardless of where it's written", so this is a repositioning, never a
  semantic change.

**Deliberately NOT reordered**: anything else in `GroupGraphPattern.
elements` -- a `TriplesBlock` relative to `OPTIONAL`/`MINUS`/`UNION`/
`GRAPH`, or any of those relative to each other. Unlike `FILTER`, `MINUS`/
`OPTIONAL` really can be position-sensitive in general SPARQL (the textbook
"OPTIONAL scoping" subtlety: folding a `MINUS`/`OPTIONAL` in before vs.
after a later join can see a different set of already-bound variables) --
`S5` itself never reorders across that boundary either, for the same
reason. A real, general proof that this project's *own* transformations
never produce that specific edge case would be needed before widening this
-- not attempted here, so two mutants differing only in, say, a `MINUS`
block's position relative to a `TriplesBlock` are NOT deduplicated. A false
negative (treating two identical mutants as distinct) rather than a false
positive is the conservative direction to err in for a dedup step feeding a
benchmark corpus.
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

from sparql_common import ast_nodes as ast
from .engine import ChainResult


def _shape_key(node: object):
    """A totally-ordered, hashable key describing `node`'s *shape* -- like
    `node` itself, except every `ast.Var`'s specific name is collapsed to a
    fixed placeholder. Used only to pick a canonical *order* among
    otherwise-unordered siblings (`_sort_unordered`) -- never to decide
    whether two variables refer to the same binding, which is
    `_canonicalize_var_names`'s separate job, run only after sorting.
    Every branch returns a tuple whose first element is a string, so
    differently-shaped siblings (e.g. a `Var` vs. an `IRI` as two `Term`s in
    the same `objects` tuple) are always safely comparable -- Python stops
    at the first differing element, never has to compare, say, a tuple
    against a bare `None`."""

    if isinstance(node, ast.Var):
        return ("Var",)
    if dataclasses.is_dataclass(node):
        return (type(node).__name__,) + tuple(
            _shape_key(getattr(node, f.name)) for f in dataclasses.fields(node)
        )
    if isinstance(node, tuple):
        return ("tuple", len(node)) + tuple(_shape_key(item) for item in node)
    return (repr(node),)


def _sort_unordered(node):
    """Recursively rebuild `node`, sorting every position this module
    considers safely unordered (see the module docstring for the exact,
    deliberately narrow scope) by `_shape_key`, leaving everything else's
    relative order untouched."""

    if isinstance(node, ast.VerbObjects):
        objects = tuple(_sort_unordered(o) for o in node.objects)
        return dataclasses.replace(node, objects=tuple(sorted(objects, key=_shape_key)))
    if isinstance(node, ast.TriplesSameSubject):
        plist = tuple(_sort_unordered(vo) for vo in node.property_list)
        return dataclasses.replace(node, property_list=tuple(sorted(plist, key=_shape_key)))
    if isinstance(node, ast.TriplesBlock):
        triples = tuple(_sort_unordered(tss) for tss in node.triples)
        return dataclasses.replace(node, triples=tuple(sorted(triples, key=_shape_key)))
    if isinstance(node, ast.GroupGraphPattern):
        elements = [_sort_unordered(e) for e in node.elements]
        filters = sorted((e for e in elements if isinstance(e, ast.FilterPattern)), key=_shape_key)
        rest = tuple(e for e in elements if not isinstance(e, ast.FilterPattern))
        return dataclasses.replace(node, elements=rest + tuple(filters))
    if dataclasses.is_dataclass(node):
        changes = {f.name: _sort_unordered(getattr(node, f.name)) for f in dataclasses.fields(node)}
        return dataclasses.replace(node, **changes)
    if isinstance(node, tuple):
        return tuple(_sort_unordered(item) for item in node)
    return node


def _collect_var_names_in_order(node: object, order: list[str], seen: set[str]) -> None:
    if isinstance(node, ast.Var):
        if node.name not in seen:
            seen.add(node.name)
            order.append(node.name)
        return
    if dataclasses.is_dataclass(node):
        for f in dataclasses.fields(node):
            _collect_var_names_in_order(getattr(node, f.name), order, seen)
        return
    if isinstance(node, tuple):
        for item in node:
            _collect_var_names_in_order(item, order, seen)


def _rename_vars(node, mapping: dict[str, str]):
    if isinstance(node, ast.Var):
        return ast.Var(name=mapping[node.name])
    if dataclasses.is_dataclass(node):
        changes = {f.name: _rename_vars(getattr(node, f.name), mapping) for f in dataclasses.fields(node)}
        return dataclasses.replace(node, **changes)
    if isinstance(node, tuple):
        return tuple(_rename_vars(item, mapping) for item in node)
    return node


def canonicalize(query: ast.Query) -> ast.Query:
    """The canonical form used to detect duplicate mutants: reorder every
    position this module considers safely unordered (`_sort_unordered`),
    *then* rename every variable to `v0`, `v1`, ... by first occurrence in
    that now-reordered tree -- sorting first matters: two mutants that
    differ only in which order two conditions were appended in would
    otherwise also tend to differ in which fresh variable name ("date" vs.
    "date1") got assigned to which role, defeating the point of
    canonicalizing at all. Two mutants map to the same (`==`/hash-
    comparable) result if and only if this function currently considers
    them "the same query" under reordering-within-scope plus renaming --
    see the module docstring for exactly what's in and out of scope."""

    return _canonicalize_var_names(_sort_unordered(query))


def _canonicalize_var_names(query: ast.Query) -> ast.Query:
    order: list[str] = []
    _collect_var_names_in_order(query, order, set())
    mapping = {name: f"v{i}" for i, name in enumerate(order)}
    return _rename_vars(query, mapping)


def deduplicate(results: Sequence[ChainResult]) -> list[ChainResult]:
    """Keep only the first `ChainResult` reaching each distinct canonical
    query, in `results`' own order -- e.g. straight from `traversal.
    enumerate_chains`, whose own module docstring names this exact
    duplication as expected, not a bug to fix there. Pass `results`
    pre-sorted (e.g. by `len(r.applied)`, shortest first) if a particular
    one of several routes to the same mutant should be kept over the
    others -- this function itself has no opinion about that, only about
    never emitting the same canonical mutant twice."""

    seen: set[ast.Query] = set()
    kept: list[ChainResult] = []
    for result in results:
        key = canonicalize(result.query)
        if key in seen:
            continue
        seen.add(key)
        kept.append(result)
    return kept
