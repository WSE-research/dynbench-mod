"""Graph exploration: what a KG holds, and how much of it, before a SPARQL
query is written against it.

Writing a query that really returns something needs a few facts about the
graph that the `SchemaProvider` interface doesn't give: how big a class is,
which of its subclasses are narrow enough to be a useful subject type,
which predicates its instances actually use (the *productive* ones, see
`PredicateStats`), which values those predicates take and how often, and
how many results a finished query returns. `GraphExplorer` answers these,
over the same `EndpointProfile` + transport pair as
`SparqlEndpointSchemaProvider` -- so it works against the live DBpedia and
Wikidata endpoints and, through `GraphTransport`, against the local mirrors.

Result-size rule for queries built from this exploration: a query must
return at least one result (zero only when the caller asks for it,
`allow_empty=True`), and not too many -- `bound_results` counts a query's
results up to a cap and adds or lowers a `LIMIT` when there are more than
`max_results`.

Cost on a live KG: a count over a single triple pattern (`class_size`,
`predicate_usage`) is answered from the endpoint's index on both DBpedia
and Wikidata, whatever the size. Anything wider looks at a sample of
`sample_size` instances (`predicates_of_class`), or aggregates over the
whole class only when the class is small enough (`top_values`,
`aggregate_limit`). `largest_classes` groups every typed resource and is
fine on DBpedia but too heavy for Wikidata, where `subclasses` of a known
root is the way in.

Run as `kg-explore` (or `python -m kg_provider.graph_explorer`) for a JSON
report on the command line; see `main`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Literal

from sparql_common import ast_nodes as ast

from .schema_provider import XSD_ORDERABLE_DATATYPE_LOCAL_NAMES
from .sparql_endpoint_schema_provider import (
    DBPEDIA,
    WIKIDATA,
    GraphTransport,
    SparqlEndpointSchemaProvider,
    Transport,
    _VALUES_CHUNK,
)

#: Variable the counting wrapper binds; unlikely to clash with a caller's own.
_COUNT_VAR = "polybench_count"

#: `PREFIX`/`BASE` declarations and comments before the query form.
_PROLOGUE_RE = re.compile(
    r"\A(?:\s+|#[^\n]*(?:\n|\Z)|PREFIX\s+[^\s:]*:\s*<[^>]*>|BASE\s*<[^>]*>)*", re.IGNORECASE
)
_LIMIT_RE = re.compile(r"\bLIMIT\s+(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class Count:
    """A result or instance count. `exact=False`: the counting stopped at a
    cap, and there are at least `value`."""

    value: int
    exact: bool = True


@dataclass(frozen=True)
class ValueCount:
    """A value of a predicate, and how many subjects have it."""

    value: ast.Term
    subjects: int


@dataclass(frozen=True)
class ValueDistribution:
    """The most frequent values of a predicate among a class's instances.
    `exact`: counted over all `population` instances of the class; else
    over a sample of `population` of them, so a count only says the value
    is common, not how many instances of the whole class have it."""

    values: tuple[ValueCount, ...]
    exact: bool
    population: int


@dataclass(frozen=True)
class PredicateStats:
    """How the sampled instances of a class use one predicate.

    `coverage`: share of the sample that has it. `distinct_values` and
    `top_values` are over the sample too; `shared_by` is the largest number
    of sampled instances sharing one value. `datatypes`: the literal
    datatypes seen; `range_classes`: classes of the IRI values seen, most
    frequent first.

    `productive`: usable to build a query restriction that returns
    something -- at least `min_coverage` of the instances have it, and it
    either has a value several instances share (`?s p value` narrows the
    class without emptying it) or an orderable literal datatype (`ORDER BY`,
    a comparison `FILTER`)."""

    predicate: ast.IRI
    coverage: float
    subjects: int
    values_per_subject: float
    distinct_values: int
    shared_by: int
    datatypes: tuple[ast.IRI, ...]
    range_classes: tuple[ast.IRI, ...]
    top_values: tuple[ValueCount, ...]
    productive: bool


@dataclass(frozen=True)
class PredicateUsage:
    """A predicate over the whole KG: how many triples use it, and the
    classes of a sample of its subjects and objects, most frequent first."""

    predicate: ast.IRI
    triples: Count
    subject_classes: tuple[ast.IRI, ...]
    object_classes: tuple[ast.IRI, ...]


@dataclass(frozen=True)
class BoundedQuery:
    """`bound_results`' answer: `count` is the original query's result
    count (up to the cap), `text` the query to use -- the original, or with
    a `LIMIT` added or lowered (`limited`)."""

    text: str
    count: Count
    limited: bool


class EmptyResultError(ValueError):
    """The query returns no results and the caller didn't allow that."""


class GraphExplorer:
    """Exploration queries over the KG behind `provider`.

    `aggregate_limit`: `top_values` counts over a whole class only up to this
    many instances, over a sample above it. `min_coverage`: the coverage a
    predicate needs to be `productive`. The sample is the provider's own
    (`provider.sample_size` instances)."""

    def __init__(
        self,
        provider: SparqlEndpointSchemaProvider,
        *,
        aggregate_limit: int = 100_000,
        min_coverage: float = 0.1,
    ):
        self.provider = provider
        self.profile = provider.profile
        self.aggregate_limit = aggregate_limit
        self.min_coverage = min_coverage

    # --- helpers ----------------------------------------------------------------

    def _count(self, where: str) -> int:
        rows = self.provider._select(f"SELECT (COUNT(*) AS ?{_COUNT_VAR}) WHERE {{ {where} }}")
        return int(rows[0][_COUNT_VAR]["value"]) if rows else 0

    def _in_class_namespace(self, var: str) -> str:
        test = " || ".join(f'STRSTARTS(STR({var}), "{ns}")' for ns in self.profile.class_namespaces)
        return f"FILTER({test or 'false'})"

    def _typed(self, var: str, cls: ast.IRI) -> str:
        return f"{var} <{self.profile.type_predicate}> {self.provider._sparql_iri(cls)} ."

    def _sample(self, cls: ast.IRI) -> list[str]:
        return self.provider._sample_subjects(self._typed("?s", cls))

    def _classes_of(self, iris: list[str]) -> dict[str, list[str]]:
        """The profile-namespace classes of each of `iris`."""

        classes: dict[str, list[str]] = defaultdict(list)
        for start in range(0, len(iris), _VALUES_CHUNK):
            values = " ".join(f"<{iri}>" for iri in iris[start : start + _VALUES_CHUNK])
            rows = self.provider._select(
                f"SELECT DISTINCT ?x ?t WHERE {{ VALUES ?x {{ {values} }}"
                f" ?x <{self.profile.type_predicate}> ?t . {self._in_class_namespace('?t')} }}"
            )
            for row in rows:
                classes[row["x"]["value"]].append(row["t"]["value"])
        return classes

    @staticmethod
    def _term_key(value: dict) -> tuple:
        return (value["type"], value["value"], value.get("datatype"), value.get("xml:lang"))

    # --- classes -------------------------------------------------------------------

    def class_size(self, cls: ast.IRI) -> Count:
        """How many instances `cls` has (direct `type_predicate` facts only,
        no subclass closure) -- a single-pattern count, cheap on any
        endpoint."""

        return Count(self._count(self._typed("?s", cls)))

    def subclasses(self, cls: ast.IRI, *, limit: int = 50) -> list[tuple[ast.IRI, Count]]:
        """Direct subclasses of `cls` in the profile's class namespace, with
        their sizes, largest first -- the way down from a class too broad to
        query (`dbo:Person`) to a narrower one (`dbo:Writer`)."""

        rows = self.provider._select(
            f"SELECT DISTINCT ?c WHERE {{ ?c <{self.profile.subclass_predicate}>"
            f" {self.provider._sparql_iri(cls)} . {self._in_class_namespace('?c')} }}"
            f" ORDER BY ?c LIMIT {limit}"
        )
        subclasses = [ast.IRI(kind="full", text=row["c"]["value"]) for row in rows]
        sized = [(c, self.class_size(c)) for c in subclasses]
        return sorted(sized, key=lambda item: (-item[1].value, item[0].text))

    def largest_classes(self, *, limit: int = 30) -> list[tuple[ast.IRI, Count]]:
        """The most populated classes in the profile's class namespace.
        Groups every typed resource: fine on DBpedia, times out on Wikidata
        (use `subclasses` of a known root there)."""

        rows = self.provider._select(
            f"SELECT ?c (COUNT(*) AS ?{_COUNT_VAR}) WHERE {{ ?s <{self.profile.type_predicate}> ?c ."
            f" {self._in_class_namespace('?c')} }} GROUP BY ?c ORDER BY DESC(?{_COUNT_VAR}) ?c"
            f" LIMIT {limit}"
        )
        return [
            (ast.IRI(kind="full", text=row["c"]["value"]), Count(int(row[_COUNT_VAR]["value"])))
            for row in rows
        ]

    # --- predicates ------------------------------------------------------------------

    def predicates_of_class(self, cls: ast.IRI, *, top: int = 5) -> list[PredicateStats]:
        """Every fact predicate (the profile's filter, `type_predicate`
        itself left out) used by a sample of `cls`'s instances, with how
        they use it (`PredicateStats`): productive predicates first, then by
        coverage. `top`: how many of each predicate's most frequent values
        to report. A predicate only rarer instances have can be missed, and
        on a live KG the sample is whatever the endpoint lists first."""

        subjects = self._sample(cls)
        if not subjects:
            return []
        provider = self.provider
        values: dict[str, dict[tuple, dict]] = defaultdict(dict)
        subjects_with: dict[str, Counter] = defaultdict(Counter)
        users: dict[str, set[str]] = defaultdict(set)
        triples: Counter = Counter()
        for start in range(0, len(subjects), _VALUES_CHUNK):
            chunk = " ".join(f"<{s}>" for s in subjects[start : start + _VALUES_CHUNK])
            rows = provider._select(
                f"SELECT ?s ?p ?o WHERE {{ VALUES ?s {{ {chunk} }} ?s ?p ?o ."
                f" {provider._predicate_filter('?p')} {provider._language_filter('?o')} }}"
            )
            for row in rows:
                if row["o"]["type"] == "bnode":
                    continue
                p, key = row["p"]["value"], self._term_key(row["o"])
                values[p][key] = row["o"]
                subjects_with[p][key] += 1
                users[p].add(row["s"]["value"])
                triples[p] += 1

        # Classes of each predicate's most frequent IRI values, in one pass.
        top_iris = {
            p: [key[1] for key, _ in counts.most_common() if key[0] == "uri"][:10]
            for p, counts in subjects_with.items()
        }
        classes_of = self._classes_of(sorted({iri for iris in top_iris.values() for iri in iris}))

        stats = []
        for p, counts in subjects_with.items():
            ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][1]))
            datatypes = sorted(
                {v["datatype"] for v in values[p].values() if "datatype" in v and "xml:lang" not in v}
            )
            range_counts = Counter(t for iri in top_iris[p] for t in classes_of.get(iri, ()))
            coverage = len(users[p]) / len(subjects)
            shared_by = ranked[0][1] if ranked else 0
            orderable = any(
                dt.rsplit("#", 1)[-1] in XSD_ORDERABLE_DATATYPE_LOCAL_NAMES for dt in datatypes
            )
            stats.append(
                PredicateStats(
                    predicate=ast.IRI(kind="full", text=p),
                    coverage=round(coverage, 3),
                    subjects=len(users[p]),
                    values_per_subject=round(triples[p] / len(users[p]), 2),
                    distinct_values=len(counts),
                    shared_by=shared_by,
                    datatypes=tuple(ast.IRI(kind="full", text=dt) for dt in datatypes),
                    range_classes=tuple(
                        ast.IRI(kind="full", text=t)
                        for t, _ in sorted(range_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
                    ),
                    top_values=tuple(
                        ValueCount(provider._to_ast_term(values[p][key]), n) for key, n in ranked[:top]
                    ),
                    productive=coverage >= self.min_coverage and (shared_by >= 2 or orderable),
                )
            )
        return sorted(stats, key=lambda s: (not s.productive, -s.coverage, s.predicate.text))

    def productive_predicates(self, cls: ast.IRI) -> list[PredicateStats]:
        """`predicates_of_class`, productive ones only."""

        return [s for s in self.predicates_of_class(cls) if s.productive]

    def predicate_usage(self, predicate: ast.IRI) -> PredicateUsage:
        """How many triples use `predicate` over the whole KG, and what
        kinds of things are at each end (the provider's sampled
        `types_at`)."""

        p = self.provider._sparql_iri(predicate)
        return PredicateUsage(
            predicate=ast.IRI(kind="full", text=self.provider._full(predicate)),
            triples=Count(self._count(f"?s {p} ?o .")),
            subject_classes=tuple(self.provider.types_at(predicate, "subject")[:10]),
            object_classes=tuple(self.provider.types_at(predicate, "object")[:10]),
        )

    def top_values(self, cls: ast.IRI, predicate: ast.IRI, *, limit: int = 10) -> ValueDistribution:
        """The most frequent values of `predicate` among `cls`'s instances:
        counted over the whole class if it has at most `aggregate_limit`
        instances, else over the sample. An exact count `n` for a value `v`
        is the result count of `?s a cls ; predicate v`."""

        provider = self.provider
        p = provider._sparql_iri(predicate)
        size = self.class_size(cls)
        if size.value <= self.aggregate_limit:
            rows = provider._select(
                f"SELECT ?o (COUNT(DISTINCT ?s) AS ?{_COUNT_VAR}) WHERE {{ {self._typed('?s', cls)}"
                f" ?s {p} ?o . {provider._language_filter('?o')} FILTER(!isBlank(?o)) }}"
                f" GROUP BY ?o ORDER BY DESC(?{_COUNT_VAR}) ?o LIMIT {limit}"
            )
            counted = [(row["o"], int(row[_COUNT_VAR]["value"])) for row in rows]
            return ValueDistribution(
                values=tuple(ValueCount(provider._to_ast_term(o), n) for o, n in counted),
                exact=True,
                population=size.value,
            )

        subjects = self._sample(cls)
        counts: Counter = Counter()
        seen: dict[tuple, dict] = {}
        for start in range(0, len(subjects), _VALUES_CHUNK):
            chunk = " ".join(f"<{s}>" for s in subjects[start : start + _VALUES_CHUNK])
            rows = provider._select(
                f"SELECT DISTINCT ?s ?o WHERE {{ VALUES ?s {{ {chunk} }} ?s {p} ?o ."
                f" {provider._language_filter('?o')} FILTER(!isBlank(?o)) }}"
            )
            for row in rows:
                key = self._term_key(row["o"])
                seen[key] = row["o"]
                counts[key] += 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][1]))[:limit]
        return ValueDistribution(
            values=tuple(ValueCount(provider._to_ast_term(seen[key]), n) for key, n in ranked),
            exact=False,
            population=len(subjects),
        )

    # --- result size of a finished query ------------------------------------------------

    def count_results(self, query_text: str, *, cap: int = 1000) -> Count:
        """How many rows the `SELECT` query `query_text` returns (with its
        own modifiers, `LIMIT` included), counting at most `cap + 1` of them
        so a huge result doesn't cost a full count: above `cap`, the answer
        is `Count(cap + 1, exact=False)`."""

        prologue, body = _split_prologue(query_text)
        wrapped = (
            f"{prologue}SELECT (COUNT(*) AS ?{_COUNT_VAR}) WHERE {{ SELECT * WHERE {{ {{ {body} }} }}"
            f" LIMIT {cap + 1} }}"
        )
        rows = self.provider._select(wrapped)
        n = int(rows[0][_COUNT_VAR]["value"]) if rows else 0
        return Count(n, exact=n <= cap)

    def bound_results(
        self, query_text: str, *, max_results: int = 100, allow_empty: bool = False
    ) -> BoundedQuery:
        """Checks the result-size rule (module docstring) on a `SELECT`
        query: raises `EmptyResultError` if it returns nothing and
        `allow_empty` is false; if it returns more than `max_results`, adds
        (or lowers) a `LIMIT max_results`. Which rows a `LIMIT` keeps is up
        to the endpoint unless the query has an `ORDER BY`."""

        count = self.count_results(query_text, cap=max_results)
        if count.value == 0 and not allow_empty:
            raise EmptyResultError("the query returns no results")
        if count.exact:
            return BoundedQuery(text=query_text, count=count, limited=False)
        return BoundedQuery(text=_with_limit(query_text, max_results), count=count, limited=True)


def _split_prologue(query_text: str) -> tuple[str, str]:
    """`(prologue, rest)`; `rest` must be a `SELECT` query -- the only form
    whose results can be counted and limited."""

    prologue = _PROLOGUE_RE.match(query_text).group(0)
    body = query_text[len(prologue) :]
    if not re.match(r"SELECT\b", body, re.IGNORECASE):
        raise ValueError("only SELECT queries have a result count to check")
    return prologue, body


def _with_limit(query_text: str, limit: int) -> str:
    """`query_text` with its outermost `LIMIT` set to `limit`: the solution
    modifiers are whatever follows the last `}` (a trailing `VALUES` block
    is not supported)."""

    end = query_text.rstrip()
    tail_start = end.rfind("}") + 1
    head, tail = end[:tail_start], end[tail_start:]
    if _LIMIT_RE.search(tail):
        return head + _LIMIT_RE.sub(f"LIMIT {limit}", tail, count=1)
    return f"{end}\nLIMIT {limit}"


# --- command line --------------------------------------------------------------------------

_PROFILES = {"dbpedia": DBPEDIA, "wikidata": WIKIDATA}


def _parse_iri(text: str) -> ast.IRI:
    if text.startswith("<") and text.endswith(">"):
        return ast.IRI(kind="full", text=text[1:-1])
    if "://" in text:
        return ast.IRI(kind="full", text=text)
    return ast.IRI(kind="prefixed", text=text)


class _Printer:
    """Turns the explorer's answers into JSON-ready values, with IRIs
    compacted by the profile's prefixes."""

    def __init__(self, prefixes: dict[str, str]):
        # Longest namespace first; on a tie the first-declared alias wins.
        self._prefixes = sorted(prefixes.items(), key=lambda kv: -len(kv[1]))

    def iri(self, text: str) -> str:
        for prefix, ns in self._prefixes:
            local = text[len(ns) :]
            if text.startswith(ns) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", local):
                return f"{prefix}:{local}"
        return f"<{text}>"

    def __call__(self, value):
        if isinstance(value, ast.IRI):
            return self.iri(value.text)
        if isinstance(value, ast.Literal_):
            text = json.dumps(value.value, ensure_ascii=False)
            if value.langtag:
                return text + value.langtag
            if value.datatype is not None:
                return f"{text}^^{self.iri(value.datatype.text)}"
            return text
        if isinstance(value, Count):
            return value.value if value.exact else f">={value.value}"
        if isinstance(value, (list, tuple)):
            return [self(v) for v in value]
        if isinstance(value, dict):
            return {key: self(v) for key, v in value.items()}
        if hasattr(value, "__dataclass_fields__"):
            return {name: self(getattr(value, name)) for name in value.__dataclass_fields__}
        return value


def main(argv: list[str] | None = None) -> int:
    """`kg-explore [--kg dbpedia|wikidata] [--mirror FILE.ttl] COMMAND ...`,
    printing JSON. Commands: `classes`, `class CLASS`, `predicate PRED`,
    `values CLASS PRED`, `check [QUERY_FILE]` (stdin by default). `--mirror`
    runs the same queries on a local Turtle file instead of the live
    endpoint."""

    parser = argparse.ArgumentParser(prog="kg-explore", description=__doc__.split("\n\n")[0])
    parser.add_argument("--kg", choices=sorted(_PROFILES), default="dbpedia")
    parser.add_argument("--mirror", help="a local Turtle file to query instead of the live endpoint")
    parser.add_argument("--sample-size", type=int, default=100)
    commands = parser.add_subparsers(dest="command", required=True)
    classes = commands.add_parser("classes", help="the most populated classes")
    classes.add_argument("--limit", type=int, default=30)
    cls = commands.add_parser("class", help="size, subclasses and predicates of a class")
    cls.add_argument("cls")
    cls.add_argument("--all", action="store_true", help="also list the unproductive predicates")
    pred = commands.add_parser("predicate", help="usage of a predicate over the whole KG")
    pred.add_argument("predicate")
    values = commands.add_parser("values", help="most frequent values of a predicate in a class")
    values.add_argument("cls")
    values.add_argument("predicate")
    values.add_argument("--limit", type=int, default=10)
    check = commands.add_parser("check", help="result count of a SELECT query, LIMIT added if needed")
    check.add_argument("query_file", nargs="?")
    check.add_argument("--max-results", type=int, default=100)
    check.add_argument("--allow-empty", action="store_true")
    args = parser.parse_args(argv)

    profile = _PROFILES[args.kg]
    transport: Transport | None = None
    if args.mirror:
        import rdflib

        graph = rdflib.Graph()
        graph.parse(args.mirror, format="turtle")
        transport = GraphTransport(graph)
    provider = SparqlEndpointSchemaProvider(profile, transport, sample_size=args.sample_size)
    explorer = GraphExplorer(provider)
    show = _Printer(dict(profile.prefixes))

    def iri(text: str) -> ast.IRI:
        return ast.IRI(kind="full", text=provider._full(_parse_iri(text)))

    if args.command == "classes":
        report = [{"class": c, "size": n} for c, n in explorer.largest_classes(limit=args.limit)]
    elif args.command == "class":
        cls_iri = iri(args.cls)
        predicates = explorer.predicates_of_class(cls_iri)
        report = {
            "class": cls_iri,
            "size": explorer.class_size(cls_iri),
            "subclasses": [{"class": c, "size": n} for c, n in explorer.subclasses(cls_iri)],
            "predicates": [s for s in predicates if args.all or s.productive],
        }
    elif args.command == "predicate":
        report = explorer.predicate_usage(iri(args.predicate))
    elif args.command == "values":
        report = explorer.top_values(iri(args.cls), iri(args.predicate), limit=args.limit)
    else:
        text = open(args.query_file).read() if args.query_file else sys.stdin.read()
        try:
            report = explorer.bound_results(
                text, max_results=args.max_results, allow_empty=args.allow_empty
            )
        except EmptyResultError as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            return 1
    print(json.dumps(show(report), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
