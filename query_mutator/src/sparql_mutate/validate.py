"""Mutant validation (common/docs/PLAN.md phase 5's "Mutant validation: (a)
parses; (b) executes on the chosen engine without errors" item) -- the last
real check standing between `traversal.py`'s bulk chain generators and a
benchmark corpus a caller can trust.

(a) is the same round-trip invariant every transformation's own tests
already check one mutant at a time (`parse(serialize(mutant)) == mutant`)
-- this just generalizes it into a standalone, reusable check for a whole
batch generated in bulk, rather than checked by hand per transformation.

(b) is checked against "the chosen engine" `common/docs/PLAN.md` phase 0 settled
on -- rdflib in-memory -- but this module takes any object with rdflib's
own `.query(str) -> Iterable` shape rather than importing rdflib itself,
the same "accept the graph the caller already has, don't add a new
dependency just to check it" choice `RdflibSchemaProvider` already makes
for its own constructor.

Neither check tells you a mutant is *interesting* (a genuine subset of the
baseline, not 0 or everything) -- that's real-data-specific and already
demonstrated case by case in `kg_provider/tests/test_rdflib_schema_provider.py`; these
two only rule out mutants that are outright broken.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Protocol

from sparql_common import ast_nodes as ast
from .parser import parse
from .serializer import serialize


class _QueryableGraph(Protocol):
    def query(self, query_text: str) -> Any: ...


def parses(query: ast.Query) -> bool:
    """True if serializing `query` then reparsing it yields an AST equal to
    the original -- the round-trip invariant every transformation's own
    tests already check one at a time, generalized here for a batch. Also
    catches a `query` too structurally broken to even serialize (e.g. a
    hand-built or buggily-transformed AST with a missing/invalid field) --
    that's a validation failure too, not a crash to propagate."""

    try:
        return parse(serialize(query)) == query
    except Exception:
        return False


def executes(query: ast.Query, graph: _QueryableGraph) -> bool:
    """True if `query` (its own `serialize()` text) runs against `graph`
    without raising -- doesn't inspect the *result*, just that the chosen
    engine (common/docs/PLAN.md phase 0: rdflib in-memory, or anything else
    offering the same `.query(str)` shape) accepts and can evaluate the
    mutant at all."""

    try:
        list(graph.query(serialize(query)))
        return True
    except Exception:
        return False


class ValidationResult(NamedTuple):
    parses: bool
    executes: "bool | None"  # None: not checked (parsing failed, or no graph given)


def validate(query: ast.Query, graph: "_QueryableGraph | None" = None) -> ValidationResult:
    """Both checks in one call. `executes` is only attempted once `parses`
    is `True`: an unparseable mutant can't be serialized into anything an
    engine would even see, so a caller gets an honest `executes=None`
    ("not checked") rather than a misleading pass/fail for a query that was
    never actually submitted to the engine."""

    ok_parses = parses(query)
    if not ok_parses or graph is None:
        return ValidationResult(parses=ok_parses, executes=None)
    return ValidationResult(parses=True, executes=executes(query, graph))
