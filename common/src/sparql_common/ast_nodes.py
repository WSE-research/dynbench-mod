"""AST for the SPARQL subset defined in grammar.lark.

Design choice (docs/PLAN.md phase 1): every leaf term (IRI, literal, variable)
stores its original lexical form, not a resolved/canonical one. This makes
round-tripping (parse -> serialize -> parse) trivially exact by construction,
and keeps prefix-vs-full-IRI choices intact for phase 2 transformations to make
deliberately rather than lose by accident.

All nodes are frozen dataclasses so equality (used by the round-trip test) and
hashing come for free, and so transformations (phase 2) build new trees instead
of mutating shared ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Union


# --- Terms -------------------------------------------------------------

@dataclass(frozen=True)
class Var:
    name: str  # without the leading '?'


@dataclass(frozen=True)
class IRI:
    """An IRI as written: either `<...>` (kind="full") or `prefix:local`
    (kind="prefixed"). `text` is the raw lexeme without surrounding `<>` for
    "full", or the whole "prefix:local" string for "prefixed"."""

    kind: Literal["full", "prefixed"]
    text: str


@dataclass(frozen=True)
class RdfTypeAbbrev:
    """The `a` shorthand for rdf:type, kept distinct from IRI so the
    serializer prints `a` rather than expanding it."""


@dataclass(frozen=True)
class Literal_:
    """A string-based RDF literal. `datatype` and `langtag` are mutually
    exclusive, matching the grammar."""

    value: str  # raw string content, quotes stripped
    quote: str  # the quote character used ('"' or "'"), for round-tripping
    datatype: "IRI | None" = None
    langtag: "str | None" = None  # including the leading '@'


Term = Union[Var, IRI, Literal_]


# --- Property paths ------------------------------------------------------

@dataclass(frozen=True)
class PathIRI:
    iri: IRI


@dataclass(frozen=True)
class PathInverse:
    path: "Path"


@dataclass(frozen=True)
class PathGroup:
    """An explicitly parenthesized path, e.g. `(p/q)`."""

    path: "Path"


@dataclass(frozen=True)
class PathMod:
    path: "Path"
    mod: Literal["*", "+", "?"]


@dataclass(frozen=True)
class PathSeq:
    left: "Path"
    right: "Path"


@dataclass(frozen=True)
class PathAlt:
    left: "Path"
    right: "Path"


Path = Union[PathIRI, PathInverse, PathGroup, PathMod, PathSeq, PathAlt]

Verb = Union[Path, RdfTypeAbbrev]


# --- Triples ---------------------------------------------------------------

@dataclass(frozen=True)
class VerbObjects:
    verb: Verb
    objects: tuple[Term, ...]


@dataclass(frozen=True)
class TriplesSameSubject:
    subject: Term
    property_list: tuple[VerbObjects, ...]


@dataclass(frozen=True)
class TriplesBlock:
    triples: tuple[TriplesSameSubject, ...]


# --- Expressions -------------------------------------------------------

@dataclass(frozen=True)
class VarExpr:
    var: Var


@dataclass(frozen=True)
class LiteralExpr:
    literal: Literal_


@dataclass(frozen=True)
class ParenExpr:
    inner: "Expression"


@dataclass(frozen=True)
class NotExpr:
    operand: "Expression"


@dataclass(frozen=True)
class BinaryExpr:
    op: str  # "||", "&&", "=", "!=", "<", ">", "<=", ">=", and the arithmetic "+", "-" (2026-11-12, AgeCondition)
    left: "Expression"
    right: "Expression"


@dataclass(frozen=True)
class BoundCall:
    var: Var


@dataclass(frozen=True)
class CountCall:
    distinct: bool
    arg: "Expression"


@dataclass(frozen=True)
class CountStarCall:
    distinct: bool


@dataclass(frozen=True)
class FuncCall:
    """A built-in function of one argument: YEAR, MONTH, DAY (2026-11-12, AgeCondition's date arithmetic)."""
    name: str  # upper case
    arg: "Expression"


Expression = Union[
    VarExpr, LiteralExpr, ParenExpr, NotExpr, BinaryExpr, BoundCall,
    CountCall, CountStarCall, FuncCall,
]


# --- Graph patterns ------------------------------------------------------

@dataclass(frozen=True)
class OptionalPattern:
    pattern: "GroupGraphPattern"


@dataclass(frozen=True)
class GroupOrUnionPattern:
    """One bracketed group (len(branches) == 1) or a UNION of several
    (len(branches) > 1)."""

    branches: tuple["GroupGraphPattern", ...]


@dataclass(frozen=True)
class MinusPattern:
    pattern: "GroupGraphPattern"


@dataclass(frozen=True)
class GraphPattern:
    graph: Term  # Var or IRI
    pattern: "GroupGraphPattern"


@dataclass(frozen=True)
class FilterPattern:
    constraint: Expression


@dataclass(frozen=True)
class BindPattern:
    """`BIND(expr AS ?var)`. Added in phase 3 (docs/JOURNAL.md) for the `M4`
    transformation — not present in the original phase 1 grammar."""

    expr: Expression
    var: Var


@dataclass(frozen=True)
class SubSelectPattern:
    """A nested `{ SELECT ... }` sub-query used as a graph-pattern element,
    joined into the enclosing pattern by whatever variable(s) it projects and
    the outer pattern also uses. Added in phase 3 (docs/PLAN.md's "Entity
    resolution via nested query" item) for `D1`-style descriptions: bind a
    fresh variable to an entity via a *different* property than the one the
    original triple used. `query` reuses `SelectQuery` as-is (a sub-query has
    no `prologue` of its own in this grammar -- prefixes are declared once,
    at the top level)."""

    query: "SelectQuery"


GraphPatternElt = Union[
    TriplesBlock, OptionalPattern, GroupOrUnionPattern, MinusPattern,
    GraphPattern, FilterPattern, BindPattern, SubSelectPattern,
]


@dataclass(frozen=True)
class GroupGraphPattern:
    elements: tuple[GraphPatternElt, ...]


# --- Select clause / solution modifiers ---------------------------------

@dataclass(frozen=True)
class SelectVar:
    var: Var


@dataclass(frozen=True)
class SelectExprAsVar:
    expr: Expression
    var: Var


SelectItem = Union[SelectVar, SelectExprAsVar]


@dataclass(frozen=True)
class SelectClauseAll:
    """`SELECT *`."""


@dataclass(frozen=True)
class SelectClauseItems:
    items: tuple[SelectItem, ...]


SelectClause = Union[SelectClauseAll, SelectClauseItems]


@dataclass(frozen=True)
class OrderCondition:
    direction: "Literal['ASC', 'DESC'] | None"
    expr: Expression


@dataclass(frozen=True)
class SolutionModifier:
    group_by: "tuple[Var, ...] | None" = None
    order_by: "tuple[OrderCondition, ...] | None" = None
    limit: "int | None" = None
    offset: "int | None" = None
    having: "Expression | None" = None  # HAVING(...) after GROUP BY (2026-11-12, ExactlyN)


# --- Query ------------------------------------------------------------

@dataclass(frozen=True)
class PrefixDecl:
    prefix: str  # includes trailing ':', e.g. "foaf:"
    iri: str  # raw IRIREF content, without surrounding <>


@dataclass(frozen=True)
class Prologue:
    prefixes: tuple[PrefixDecl, ...]


@dataclass(frozen=True)
class SelectQuery:
    distinct: bool
    select_clause: SelectClause
    where: GroupGraphPattern
    modifier: SolutionModifier


@dataclass(frozen=True)
class AskQuery:
    where: GroupGraphPattern


QueryForm = Union[SelectQuery, AskQuery]


@dataclass(frozen=True)
class Query:
    prologue: Prologue
    form: QueryForm
