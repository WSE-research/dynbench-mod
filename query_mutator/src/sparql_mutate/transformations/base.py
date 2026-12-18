"""Shared transformation interface and AST-navigation helpers (common/docs/PLAN.md
phase 3; interface draft in docs/TRANSFORMATIONS.md).

A `Site` locates one spot in the query where a transformation could apply. Since
`ast_nodes` is all frozen dataclasses, a `Site` doesn't hold a mutable reference —
it holds the immediate `GroupGraphPattern` containing the spot plus a `rebuild`
closure that, given a *replacement* `GroupGraphPattern`, returns a whole new
`Query` with that one group swapped in (everything above it in the tree copied via
`dataclasses.replace`, everything below and beside it shared unchanged). This is
the standard immutable-tree "zipper" trick, kept minimal: only as general as the
transformations implemented so far actually need.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from typing import Callable, Iterator, Literal

from sparql_common import ast_nodes as ast

SemanticTag = Literal["equiv", "subset", "superset", "unknown"]

Rebuild = Callable[[ast.GroupGraphPattern], ast.Query]


@dataclasses.dataclass(frozen=True)
class Site:
    """A `GroupGraphPattern` in which the transformation found something to act
    on, plus how to splice a modified copy of it back into the whole query."""

    group: ast.GroupGraphPattern
    rebuild: Rebuild


@dataclasses.dataclass(frozen=True)
class IndexedSite(Site):
    """A `Site` that additionally records which element of `group.elements`
    the transformation found something to act on. Covers the common
    "locate one element in a GroupGraphPattern" shape shared by most
    Structural/Filter transformations (delete it, unwrap it, etc.)."""

    index: int


class Transformation(ABC):
    """Interface every elementary transformation implements (see
    docs/TRANSFORMATIONS.md for the catalog and semantic-tag meanings)."""

    name: str
    semantic_tag: SemanticTag

    @abstractmethod
    def applicable(self, query: ast.Query) -> list[Site]:
        """Find all places in the query where this transformation could apply."""

    @abstractmethod
    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        """Return a new query with the transformation applied at `site`."""


def merge_adjacent_triples_blocks(
    elements: tuple[ast.GraphPatternElt, ...]
) -> tuple[ast.GraphPatternElt, ...]:
    """Collapse consecutive `TriplesBlock` elements into one.

    The grammar's `triples_block` rule greedily consumes every
    `triples_same_subject` it can before the next non-triples element (see
    `grammar.lark`), so `parse()` never produces two adjacent `TriplesBlock`
    elements in the same `GroupGraphPattern` — it always merges them into one.
    Any transformation that splices element tuples together (e.g. unwrapping
    an `OPTIONAL`) must restore that invariant, or its output won't
    round-trip: `parse(serialize(mutant)) != mutant`, even though the text is
    perfectly valid SPARQL.
    """

    merged: list[ast.GraphPatternElt] = []
    for elt in elements:
        if (
            merged
            and isinstance(elt, ast.TriplesBlock)
            and isinstance(merged[-1], ast.TriplesBlock)
        ):
            merged[-1] = dataclasses.replace(
                merged[-1], triples=merged[-1].triples + elt.triples
            )
        else:
            merged.append(elt)
    return tuple(merged)


def all_var_names(node: object) -> set[str]:
    """Every variable name occurring anywhere under `node` (usually a whole
    `Query`) — in triples, `FILTER`/`BIND`-style expressions, the select
    clause, `ORDER BY`/`GROUP BY`, everywhere. Walks generically over
    dataclass fields and tuples rather than special-casing each AST node
    type, so it can't silently miss a new field/node type added later the way
    a hand-maintained per-node-type walk could.

    Needed to generate a variable name that's actually fresh (e.g. `S6`'s
    `GRAPH ?g { ... }`): reusing a name already bound elsewhere in the query
    would silently change the query's semantics via unintended variable
    capture, not just its shape.
    """

    names: set[str] = set()

    def visit(n: object) -> None:
        if isinstance(n, ast.Var):
            names.add(n.name)
        elif dataclasses.is_dataclass(n):
            for field in dataclasses.fields(n):
                visit(getattr(n, field.name))
        elif isinstance(n, (tuple, list)):
            for item in n:
                visit(item)

    visit(node)
    return names


def fresh_var_name(used: set[str], prefix: str = "g") -> str:
    """The shortest `prefix`, `prefix1`, `prefix2`, ... not in `used`."""
    if prefix not in used:
        return prefix
    i = 1
    while f"{prefix}{i}" in used:
        i += 1
    return f"{prefix}{i}"


def resolve_iri(iri: ast.IRI, prologue: ast.Prologue) -> str:
    """The full IRI text `iri` denotes, using the query's *own* `PREFIX`
    declarations -- the same job `RdflibSchemaProvider._resolve` does against
    a graph's bound namespaces, done here against the query's own prologue
    instead. Moved here from `textualize.py` (2026-09-20) once
    `conditions.py`'s own `_used_predicate_texts` needed it too (the same
    "promote once ≥2 need it" pattern `_typed_candidates`'s own docstring
    already names) -- comparing a schema-provided predicate (always a full
    IRI) against a query's own *unresolved* prefixed text silently never
    matches, which is exactly the bug that motivated the move (see
    `_used_predicate_texts`'s docstring)."""

    if iri.kind == "full":
        return iri.text
    prefix, local = iri.text.split(":", 1)
    for decl in prologue.prefixes:
        if decl.prefix == f"{prefix}:":
            return decl.iri + local
    raise ValueError(f"prefix {prefix!r} not declared in this query's prologue")


def contains_aggregate(node: object) -> bool:
    """Whether `node` has a `COUNT(...)` anywhere inside it. Walks dataclass
    fields and tuples generically, like `all_var_names`. Moved here from
    `conditions.py` (2026-09-25) along with `is_aggregate_query` once
    `aggregates.CountAnswers` needed the same check as
    `AddSuperlativeCondition`."""
    if isinstance(node, (ast.CountCall, ast.CountStarCall)):
        return True
    if dataclasses.is_dataclass(node):
        return any(contains_aggregate(getattr(node, f.name)) for f in dataclasses.fields(node))
    if isinstance(node, (tuple, list)):
        return any(contains_aggregate(item) for item in node)
    return False


def is_aggregate_query(select_query: ast.SelectQuery) -> bool:
    """`GROUP BY`, or an aggregate in the projection (an implicit single
    group). Only the query's own `SELECT` clause counts: an aggregate inside
    a nested sub-`SELECT` in `WHERE` doesn't group the outer query."""
    if select_query.modifier.group_by is not None:
        return True
    clause = select_query.select_clause
    return isinstance(clause, ast.SelectClauseItems) and any(
        isinstance(item, ast.SelectExprAsVar) and contains_aggregate(item.expr)
        for item in clause.items
    )


def _root_group_and_rebuild(query: ast.Query) -> tuple[ast.GroupGraphPattern, Rebuild]:
    if isinstance(query.form, ast.SelectQuery):
        select_query = query.form

        def rebuild(new_group: ast.GroupGraphPattern, select_query=select_query) -> ast.Query:
            new_form = dataclasses.replace(select_query, where=new_group)
            return dataclasses.replace(query, form=new_form)

        return select_query.where, rebuild

    ask_query = query.form
    assert isinstance(ask_query, ast.AskQuery)

    def rebuild(new_group: ast.GroupGraphPattern, ask_query=ask_query) -> ast.Query:
        new_form = dataclasses.replace(ask_query, where=new_group)
        return dataclasses.replace(query, form=new_form)

    return ask_query.where, rebuild


def iter_group_patterns(query: ast.Query) -> Iterator[tuple[ast.GroupGraphPattern, Rebuild]]:
    """Yield every `GroupGraphPattern` reachable from `query` (the top-level
    `WHERE` clause, and every group nested under `OPTIONAL`/`UNION`/`MINUS`/
    `GRAPH`), each paired with a `rebuild` closure that splices a replacement for
    that exact group back into a full `Query`."""

    root_group, root_rebuild = _root_group_and_rebuild(query)
    yield from _walk(root_group, root_rebuild)


def replace_element(
    group: ast.GroupGraphPattern, index: int, new_elt: ast.GraphPatternElt
) -> ast.GroupGraphPattern:
    """Return a copy of `group` with the element at `index` swapped for
    `new_elt`. Shared by `_walk` below and by transformations that modify one
    element in place (e.g. shrinking a `UNION`'s branch tuple) rather than
    deleting or splicing whole elements."""

    new_elements = tuple(
        new_elt if i == index else elt for i, elt in enumerate(group.elements)
    )
    return dataclasses.replace(group, elements=new_elements)


def _walk(
    group: ast.GroupGraphPattern, rebuild: Rebuild
) -> Iterator[tuple[ast.GroupGraphPattern, Rebuild]]:
    yield group, rebuild

    for index, elt in enumerate(group.elements):
        if isinstance(elt, ast.OptionalPattern):

            def child_rebuild(
                new_inner: ast.GroupGraphPattern,
                elt=elt,
                index=index,
                group=group,
                rebuild=rebuild,
            ) -> ast.Query:
                new_elt = dataclasses.replace(elt, pattern=new_inner)
                return rebuild(replace_element(group, index, new_elt))

            yield from _walk(elt.pattern, child_rebuild)

        elif isinstance(elt, ast.MinusPattern):

            def child_rebuild(
                new_inner: ast.GroupGraphPattern,
                elt=elt,
                index=index,
                group=group,
                rebuild=rebuild,
            ) -> ast.Query:
                new_elt = dataclasses.replace(elt, pattern=new_inner)
                return rebuild(replace_element(group, index, new_elt))

            yield from _walk(elt.pattern, child_rebuild)

        elif isinstance(elt, ast.GraphPattern):

            def child_rebuild(
                new_inner: ast.GroupGraphPattern,
                elt=elt,
                index=index,
                group=group,
                rebuild=rebuild,
            ) -> ast.Query:
                new_elt = dataclasses.replace(elt, pattern=new_inner)
                return rebuild(replace_element(group, index, new_elt))

            yield from _walk(elt.pattern, child_rebuild)

        elif isinstance(elt, ast.GroupOrUnionPattern):
            for branch_index, branch in enumerate(elt.branches):

                def child_rebuild(
                    new_inner: ast.GroupGraphPattern,
                    elt=elt,
                    branch_index=branch_index,
                    index=index,
                    group=group,
                    rebuild=rebuild,
                ) -> ast.Query:
                    new_branches = tuple(
                        new_inner if i == branch_index else b
                        for i, b in enumerate(elt.branches)
                    )
                    new_elt = dataclasses.replace(elt, branches=new_branches)
                    return rebuild(replace_element(group, index, new_elt))

                yield from _walk(branch, child_rebuild)
