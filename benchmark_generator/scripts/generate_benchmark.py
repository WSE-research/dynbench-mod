#!/usr/bin/env python3
"""Fully automatic benchmark corpus generation (common/docs/PLAN.md phase 6's
"Export format for the mutant corpus" item, requested in the design
2026-09-20): mines real, schema-typed base SPARQL queries out of a local KG
mirror, applies the existing `C1`/`C2`/`C3`/`Superlative` transformations to
each (one mutation, then two chained), and pairs every surviving mutant with
a real English question via `textualize()`.
No hand-written seed queries and no per-family branching anywhere in this
pipeline -- the same "schema drives everything" discipline the rest of the
project already established for `C1`-`C3`/`textualize.py`.

Pipeline, one stage per section below:
  1. Mine `?uri a <Type> [; <predicate> <object>]` base queries -- exactly
     the query *shape* every `C1`-`C3` real-data test already hand-wrote
     (`kg_provider/tests/test_rdflib_schema_provider.py`), never one the
     mirror doesn't attest -- with at least `MIN_BASELINE` answers and a
     `<Type>` outside the too-broad `EXCLUDED_SUBJECT_CLASSES`. Two miners
     (`--miner`):
     - `explore` (default), `_explore_base_queries`: asks
       `kg_provider.graph_explorer.GraphExplorer` for the largest classes
       and their *productive* predicates, builds a query from each
       frequent IRI value of those, and keeps it only if
       `GraphExplorer.bound_results` accepts it (at least one result, a
       `LIMIT` added above `--max-results`). Of two candidates with the
       same `<predicate> <object>` and the same answers under different
       classes (`dbo:City` / `dbo:Settlement`), only the one with the
       smaller class is kept. The same result-size rule then applies to the mutants: one with no results is dropped unless
       `--allow-empty`, one with more than `--max-results` is dropped.
     - `scan`, `_mine_base_queries`: the original miner -- every
       `(rdf:type)` and `(rdf:type, predicate, IRI-object)` combination in
       the mirror, however rare the predicate, and no result-size rule on
       the mutants (a 0-result mutant may fill a slot).
  2. For each candidate, in descending order of how many rows it returns
     (richer base queries are more likely to have enough real headroom for
     both mutation counts below): build 2-3 single-mutation variants, then
     2-3 two-mutation variants (`_generate_variants`, called once per
     mutation count), each validated (`validate.parses`, executed to
     confirm it doesn't raise) and deduplicated (`dedup.canonicalize`) the
     same way any other bulk mutant batch in this project is, then ranked
     genuinely-informative-first (`_generate_variants`'s own docstring) so a
     benchmark row isn't a degenerate 0-result query whenever a real
     non-trivial one was also available. A candidate that can't reach at
     least 2 of *each* is dropped -- not every mined shape has enough real
     structure to demonstrate two mutation counts, and forcing it would
     mean inventing data the mirror doesn't have. Mining continues until
     `TARGET_BASE_QUERIES` candidates succeed or the candidate list is
     exhausted.
  3. `textualize()` each surviving query into its English question.
  4. Write every base query's baseline plus all its variants as one JSON
     object per line to `benchmark/dataset.jsonl` -- each row carries its own
     `base_query` (the pre-mutation SPARQL text, added 2026-09-20 per user
     request) alongside `query` (the row's own, possibly-mutated text), so a
     mutant row is self-contained and doesn't need a join back to its
     `__baseline` sibling by `base_query_id` just to see what it started
     from.

**`D1` (`ResolveEntityViaNestedQuery`) is deliberately excluded from the
mutation pool.** `textualize.py` doesn't render a `D1`-added `SubSelectPattern`
yet (common/docs/PLAN.md's own noted gap, "Immediate next steps" item 2): the fresh
variable `D1` binds via a nested `{ SELECT ... }` is an unconstrained `Var` as
far as `_build_tree` is concerned, so the fact it replaces is silently
*dropped* from the question text -- not just left untranslated, but actually
missing, which would make the paired (query, question) unfaithful (the SPARQL
still filters on it; the English text would no longer mention it at all).
Including `D1` here would need that compiler extension first.

Determinism: every stage (mining order, site order, chain order) iterates in
a fixed order over fixed inputs, so re-running this script against the same
`kg_provider/data/dbpedia/dbpedia.ttl` reproduces the exact same `benchmark/dataset.jsonl`
byte-for-byte -- no randomness anywhere, matching `engine.first_site`'s own
"deterministic by default" stance.

Usage (from benchmark_generator/, with this package installed -- its
dependencies pull in kg-provider[data] and text-generator):
    python scripts/generate_benchmark.py [--miner explore|scan]
        [--max-results N] [--allow-empty]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

try:
    import rdflib
except ImportError:
    sys.exit("This script needs rdflib: pip install -e '../kg_provider[data]'")

MODULE_ROOT = Path(__file__).parent.parent  # benchmark_generator/
POLY_ROOT = MODULE_ROOT.parent  # the polybench checkout, parent of every module dir

from kg_provider.graph_explorer import EmptyResultError, GraphExplorer
from kg_provider.rdflib_schema_provider import RdflibSchemaProvider
from kg_provider.sparql_endpoint_schema_provider import GraphTransport, dbpedia_schema_provider
from sparql_common import ast_nodes as ast
from sparql_mutate import dedup, validate
from sparql_mutate.parser import parse
from sparql_mutate.serializer import serialize
from sparql_mutate.transformations import (
    AddOccupationCondition,
    AddSpatialCondition,
    AddSuperlativeCondition,
    AddTemporalCondition,
)
from sparql_mutate.transformations.base import Transformation
from text_generator.textualize import textualize

# data/ lives in kg_provider.
DBPEDIA_TTL = POLY_ROOT / "kg_provider" / "data" / "dbpedia" / "dbpedia.ttl"
OUTPUT_PATH = MODULE_ROOT / "benchmark" / "dataset.jsonl"

DBO = "http://dbpedia.org/ontology/"
DBR = "http://dbpedia.org/resource/"
RDFS_LABEL = rdflib.URIRef("http://www.w3.org/2000/01/rdf-schema#label")

#: A base query candidate needs at least this many matching subjects to be
#: worth mining at all -- fewer than that, a mutation could only ever narrow
#: it to 0 or 1 results, which isn't a useful benchmark case (`C1`-`C3`'s own
#: real-data tests all pick base queries well above this, e.g. 28/9/5 rows).
MIN_BASELINE = 2

#: Stop mining once this many base queries have each produced enough
#: variants -- a floor ("minimum 10 base queries", the design requirement),
#: not a hard cap: if fewer candidates clear `MIN_BASELINE`, this script
#: reports however many it found instead of inventing more.
TARGET_BASE_QUERIES = 10

#: Classes never used as a base query's subject type: too broad to say
#: anything about the answer ("What places are in ...?"). per the design
#: request (2026-09-27), a base query types its subject with a narrower class
#: instead (dbo:Writer, dbo:Politician, dbo:Country, ...), which the mirror
#: attests with live-verified `rdf:type` facts. Live DBpedia sizes at the
#: time: dbo:Person 5,056,927, dbo:Place 1,642,816.
EXCLUDED_SUBJECT_CLASSES = frozenset({DBO + "Person", DBO + "Place"})

#: Result-size rule of the `explore` miner (`GraphExplorer.bound_results`):
#: a base query or mutant with more answers than this is too broad -- a base
#: query gets a `LIMIT`, a mutant is dropped (`--max-results`).
MAX_RESULTS = 100

#: How many of the mirror's largest classes the `explore` miner looks at,
#: and how many of each productive predicate's most frequent values it
#: tries as a base query's object.
EXPLORED_CLASSES = 50
VALUES_PER_PREDICATE = 20

#: How many single-mutation / two-mutation variants to keep per base query,
#: once deduplicated and validated -- "2-3 new queries" per the design
#: request. A base query that can't reach the floor in *both* groups is
#: dropped (see module docstring).
VARIANTS_PER_GROUP_MIN = 2
VARIANTS_PER_GROUP_MAX = 3

#: The same KG-wide anchor classes already established, real-data-verified,
#: by `kg_provider/tests/test_rdflib_schema_provider.py` -- not re-derived here, since
#: they're a property of this specific mirror's ontology usage, not
#: something a mining pass could safely guess.
PERSON_CLASS = ast.IRI(kind="prefixed", text="dbo:Person")
PLACE_CLASS = ast.IRI(kind="prefixed", text="dbo:Country")
OCCUPATION_CLASS = ast.IRI(kind="prefixed", text="dbo:Profession")
#: Never a `Superlative` sort key: the year duplicates the date, and both
#: rendered as "is the oldest" / "died most recently" for two different
#: queries (2026-10-03 decision).
SUPERLATIVE_EXCLUDED = frozenset({DBO + "birthYear", DBO + "deathYear"})


#: `grammar.lark`'s own `PNAME` terminal (`[A-Za-z][A-Za-z0-9_-]*:[A-Za-z_]
#: [A-Za-z0-9_.-]*`) is stricter than real SPARQL's `PN_LOCAL` -- no
#: parentheses, commas, or non-ASCII, all of which real DBpedia resource
#: names routinely contain (e.g. `dbr:Democratic_Party_(United_States)`).
#: `_prefixed` falls back to the full `<...>` form (always valid wherever a
#: prefixed one is, per `grammar.lark`'s `iri` rule) for exactly the names
#: this project's own grammar can't write in prefixed form -- not a mining
#: bug, a real, expected shape of real DBpedia IRIs.
_PNAME_LOCAL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*$")


def _prefixed(uri: str) -> str:
    """`http://dbpedia.org/ontology/Foo` -> `dbo:Foo`, the mirror's own two
    namespaces only (mirrors this project's own convention throughout
    `tests/` -- there is no third namespace among this mirror's classes,
    predicates, or IRI objects, checked once when this mining pass was
    designed) -- or `<full IRI>` if the local name isn't valid in this
    project's own prefixed-name grammar (see `_PNAME_LOCAL_RE`). Raises for
    an unrecognized namespace entirely, which no candidate this mirror can
    produce should ever hit -- a mining bug, not a real-data edge case."""

    for prefix, ns in (("dbo", DBO), ("dbr", DBR)):
        if uri.startswith(ns):
            local = uri[len(ns):]
            return f"{prefix}:{local}" if _PNAME_LOCAL_RE.match(local) else f"<{uri}>"
    raise ValueError(f"unsupported namespace for benchmark mining: {uri}")


def _local_slug(prefixed: str) -> str:
    """A filesystem/id-safe slug from `_prefixed`'s output -- handles both
    forms it can return (`dbo:Foo` and `<http://.../Foo (bar)>`)."""

    local = prefixed.split(":", 1)[1] if not prefixed.startswith("<") else prefixed.rsplit("/", 1)[-1].rstrip(">")
    return re.sub(r"[^a-z0-9]+", "_", local.lower()).strip("_")


class BaseQuery(NamedTuple):
    id: str
    text: str
    baseline_count: int


def _mine_base_queries(graph: rdflib.Graph) -> list[BaseQuery]:
    """Every `?uri a <Type>` and `?uri a <Type> ; <predicate> <object>` shape
    the mirror itself attests, with at least `MIN_BASELINE` matching
    subjects and a `<Type>` outside `EXCLUDED_SUBJECT_CLASSES` -- see the
    module docstring's step 1. Ordered by descending
    baseline size (a richer base query has more real headroom for two
    independent mutation counts), tie-broken by id for full determinism."""

    types_of: dict[rdflib.term.Node, set[rdflib.term.Node]] = defaultdict(set)
    for s, o in graph.subject_objects(rdflib.RDF.type):
        if str(o) not in EXCLUDED_SUBJECT_CLASSES:
            types_of[s].add(o)

    candidates: dict[str, tuple[str, int]] = {}

    class_counts: Counter = Counter()
    for types in types_of.values():
        class_counts.update(types)
    for cls, count in class_counts.items():
        if count < MIN_BASELINE:
            continue
        try:
            cls_p = _prefixed(str(cls))
        except ValueError:
            continue
        qid = f"{_local_slug(cls_p)}_all"
        text = f"PREFIX dbo: <{DBO}>\nSELECT ?uri WHERE {{ ?uri a {cls_p} . }}"
        candidates[qid] = (text, count)

    combo_subjects: dict[tuple, set] = defaultdict(set)
    for s, p, o in graph:
        if p == rdflib.RDF.type or not isinstance(o, rdflib.URIRef):
            continue
        for t in types_of.get(s, ()):
            combo_subjects[(t, p, o)].add(s)
    for (cls, pred, obj), subs in combo_subjects.items():
        if len(subs) < MIN_BASELINE:
            continue
        try:
            cls_p, pred_p, obj_p = _prefixed(str(cls)), _prefixed(str(pred)), _prefixed(str(obj))
        except ValueError:
            continue
        qid = f"{_local_slug(cls_p)}_{_local_slug(pred_p)}_{_local_slug(obj_p)}"
        text = (
            f"PREFIX dbo: <{DBO}>\nPREFIX dbr: <{DBR}>\n"
            f"SELECT ?uri WHERE {{ ?uri a {cls_p} ; {pred_p} {obj_p} . }}"
        )
        candidates[qid] = (text, len(subs))

    ordered = sorted(candidates.items(), key=lambda kv: (-kv[1][1], kv[0]))
    return [BaseQuery(id=qid, text=text, baseline_count=count) for qid, (text, count) in ordered]


def _explore_base_queries(graph: rdflib.Graph, *, max_results: int = MAX_RESULTS) -> list[BaseQuery]:
    """The `explore` miner (module docstring, step 1): for each of the
    `EXPLORED_CLASSES` largest classes outside `EXCLUDED_SUBJECT_CLASSES`,
    `?uri a <Type>` plus one `?uri a <Type> ; <predicate> <object>` per
    productive predicate (`GraphExplorer.predicates_of_class`) and each of
    its most frequent IRI values shared by at least `MIN_BASELINE`
    instances. Each candidate goes through `bound_results`: kept only with
    at least `MIN_BASELINE` answers, given a `LIMIT max_results` if it has
    more (its `baseline_count` is then `max_results`).

    Duplicates across classes are dropped: when the same `<predicate>
    <object>` returns exactly the same answers under two classes, only the
    one with the smaller class is kept (ties: the smaller id). On the
    mirror every `dbo:City` query had a `dbo:Settlement` twin, since its
    cities are typed as both and the mirror has no `rdfs:subClassOf` link
    between the two to tell which is narrower. Same ids, text and ordering
    as `_mine_base_queries`, so the two are interchangeable."""

    explorer = GraphExplorer(dbpedia_schema_provider(GraphTransport(graph)))
    candidates: dict[str, tuple[str, int]] = {}
    #: `(predicate, object)` -> `(class size, id, answers)` of each candidate.
    restricted: dict[tuple[str, str], list[tuple[int, str, frozenset]]] = defaultdict(list)

    def add(qid: str, text: str, restriction: tuple[str, str] | None = None, class_size: int = 0) -> None:
        try:
            bounded = explorer.bound_results(text, max_results=max_results)
        except EmptyResultError:
            return
        count = min(bounded.count.value, max_results)
        if count < MIN_BASELINE:
            return
        candidates[qid] = (bounded.text, count)
        if restriction is not None:
            answers = frozenset(term.text for row in explorer.provider.query(bounded.text) for term in row.values())
            restricted[restriction].append((class_size, qid, answers))

    for cls, size in explorer.largest_classes(limit=EXPLORED_CLASSES):
        if cls.text in EXCLUDED_SUBJECT_CLASSES or size.value < MIN_BASELINE:
            continue
        try:
            cls_p = _prefixed(cls.text)
        except ValueError:
            continue
        add(f"{_local_slug(cls_p)}_all", f"PREFIX dbo: <{DBO}>\nSELECT ?uri WHERE {{ ?uri a {cls_p} . }}")

        for stats in explorer.predicates_of_class(cls, top=VALUES_PER_PREDICATE):
            if not stats.productive:
                continue
            for value in stats.top_values:
                if not isinstance(value.value, ast.IRI) or value.subjects < MIN_BASELINE:
                    continue
                try:
                    pred_p, obj_p = _prefixed(stats.predicate.text), _prefixed(value.value.text)
                except ValueError:
                    continue
                add(
                    f"{_local_slug(cls_p)}_{_local_slug(pred_p)}_{_local_slug(obj_p)}",
                    f"PREFIX dbo: <{DBO}>\nPREFIX dbr: <{DBR}>\n"
                    f"SELECT ?uri WHERE {{ ?uri a {cls_p} ; {pred_p} {obj_p} . }}",
                    restriction=(pred_p, obj_p),
                    class_size=size.value,
                )

    for group in restricted.values():
        kept: set[frozenset] = set()
        for _, qid, answers in sorted(group, key=lambda item: item[:2]):
            if answers in kept:
                del candidates[qid]
            else:
                kept.add(answers)

    ordered = sorted(candidates.items(), key=lambda kv: (-kv[1][1], kv[0]))
    return [BaseQuery(id=qid, text=text, baseline_count=count) for qid, (text, count) in ordered]


class ChainStep(NamedTuple):
    transformation: str
    semantic_tag: str
    kind: str


class Variant(NamedTuple):
    chain: tuple[ChainStep, ...]
    query: ast.Query
    result_count: int


def _site_kind(site) -> str:
    kind = getattr(site, "kind", None)
    return kind if kind is not None else getattr(site, "direction")


#: A safety valve on how many valid `depth`-step chains `_generate_variants`
#: will fully explore before ranking and truncating to `limit` -- the same
#: "bounded, not exhaustive" stance `D1`'s combination search and
#: `traversal.py`'s `enumerate_chains` already take for their own search
#: spaces. `pool` (4 transformations) and each step's own site count both
#: stay small on this mirror, so this is never expected to bind in practice;
#: it exists so a much larger future mirror can't make this silently slow
#: rather than silently degenerate.
MAX_VARIANTS_EXPLORED = 200


def _generate_variants(
    query: ast.Query,
    pool: list[Transformation],
    graph: rdflib.Graph,
    depth: int,
    limit: int,
    *,
    min_results: int = 0,
    max_results: int | None = None,
) -> list[Variant]:
    """Every valid, deduplicated `depth`-step chain over `pool` (up to
    `MAX_VARIANTS_EXPLORED`), ranked with genuinely informative ones first
    and truncated to `limit` -- `depth=1` is "one mutation", `depth=2` is
    "two". Built by plain recursion since `pool` and each step's site count
    are both small enough that this never needs `traversal.py`'s own
    exponential-growth safety valve beyond the flat cap above. A two-step
    chain never repeats the same transformation twice (`t in used`, checked
    by identity since `pool` holds one instance per kind) -- two *different*
    condition kinds is what "two mutations" means for this corpus; the same
    kind applied twice would need a second, already-consumed candidate
    property to mean anything.

    **Ranking, not just the first `limit` found** (added 2026-09-20
    question: "why is result_count 0 for most rows"): `C1`-`C3`'s own
    threshold/place/occupation sampling (`RdflibSchemaProvider.sample_values`)
    scans *every* entity of the relevant type across the whole mirror, not
    just this query's own small candidate set -- so the first applicable
    site a plain depth-first search finds is often a real but accidental
    boundary or an unrelated value, and intersecting it with a 2-9-entity
    population lands on 0 far more often than not (`common/docs/JOURNAL.md`'s
    entry has the traced example: a "before" threshold that happens to be
    the *earliest* birth date in the very population being asked about).
    Every valid candidate is executed once here (needed anyway to confirm it
    doesn't raise) and its real result count kept on the `Variant` -- sorted
    genuinely-informative-first (`0 < result_count < baseline_count`, this
    project's own established "neither 0 nor all" bar, e.g.
    `test_c2_real_case_hovercraft_companies_splits_into_a_real_subset`'s own
    comment), degenerate ones only filling out any remaining slots up to
    `limit` rather than being dropped outright -- a real base query
    genuinely might not have `limit` non-trivial mutants available, and a
    degenerate one is still real, valid data, just less interesting.
    `sorted()` is stable, so within each group (non-trivial / degenerate)
    the original deterministic discovery order is preserved.

    `min_results`/`max_results`: a variant whose result count falls outside
    them is dropped, not ranked last -- the `explore` miner's result-size
    rule (module docstring)."""

    baseline_count = len(list(graph.query(serialize(query))))

    seen: set[ast.Query] = set()
    candidates: list[Variant] = []

    def recurse(current: ast.Query, chain: tuple[ChainStep, ...], used: tuple[Transformation, ...]) -> None:
        if len(candidates) >= MAX_VARIANTS_EXPLORED:
            return
        if len(chain) == depth:
            if not validate.parses(current):
                return
            canon = dedup.canonicalize(current)
            if canon in seen:
                return
            try:
                result_count = len(list(graph.query(serialize(current))))
            except Exception:
                return
            seen.add(canon)
            if result_count < min_results or (max_results is not None and result_count > max_results):
                return
            candidates.append(Variant(chain=chain, query=current, result_count=result_count))
            return
        for t in pool:
            if t in used:
                continue
            for site in t.applicable(current):
                if len(candidates) >= MAX_VARIANTS_EXPLORED:
                    return
                mutant = t.apply(current, site)
                step = ChainStep(t.name, t.semantic_tag, _site_kind(site))
                recurse(mutant, chain + (step,), used + (t,))

    recurse(query, (), ())

    def rank(variant: Variant) -> int:
        non_trivial = 0 < variant.result_count < baseline_count
        return 0 if non_trivial else 1

    return sorted(candidates, key=rank)[:limit]


def _label_of(graph: rdflib.Graph):
    """The `rdfs:label` of an IRI in the mirror (else its local name), a literal's own value."""

    def label(term: ast.Term) -> str:
        if isinstance(term, ast.Literal_):
            return term.value
        assert isinstance(term, ast.IRI)
        full = term.text if term.kind == "full" else DBR + term.text.split(":", 1)[1]
        literals = list(graph.objects(rdflib.URIRef(full), RDFS_LABEL))
        return str(literals[0]) if literals else term.text.split(":", 1)[-1].replace("_", " ")

    return label


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate benchmark/dataset.jsonl from the DBpedia mirror.")
    parser.add_argument(
        "--miner",
        choices=("explore", "scan"),
        default="explore",
        help="explore: productive predicates + result-size rule (default); scan: the original mirror scan",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=MAX_RESULTS,
        help="explore only: LIMIT for a larger base query; a larger mutant is dropped",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="explore only: keep mutants with no results",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    graph = rdflib.Graph()
    graph.parse(str(DBPEDIA_TTL), format="turtle")
    schema = RdflibSchemaProvider(graph)
    label_of = _label_of(graph)
    var = ast.Var(name="uri")

    pool: list[Transformation] = [
        AddTemporalCondition(schema),
        AddSpatialCondition(schema, place_class=PLACE_CLASS),
        AddOccupationCondition(schema, person_class=PERSON_CLASS, occupation_class=OCCUPATION_CLASS),
        AddSuperlativeCondition(schema, excluded_predicates=SUPERLATIVE_EXCLUDED),
    ]

    if args.miner == "explore":
        bases = _explore_base_queries(graph, max_results=args.max_results)
        bounds = {"min_results": 0 if args.allow_empty else 1, "max_results": args.max_results}
    else:
        bases = _mine_base_queries(graph)
        bounds = {}

    rows: list[dict] = []
    accepted = 0
    for base in bases:
        if accepted >= TARGET_BASE_QUERIES:
            break
        query = parse(base.text)

        singles = _generate_variants(query, pool, graph, depth=1, limit=VARIANTS_PER_GROUP_MAX, **bounds)
        doubles = _generate_variants(query, pool, graph, depth=2, limit=VARIANTS_PER_GROUP_MAX, **bounds)
        if len(singles) < VARIANTS_PER_GROUP_MIN or len(doubles) < VARIANTS_PER_GROUP_MIN:
            continue  # not enough real structure for both mutation counts -- skip, don't force it

        try:
            baseline_question = textualize(query, var, schema, label_of)
        except Exception:
            continue  # unrenderable base query -- same "only export what's real" stance

        accepted += 1
        rows.append(
            {
                "id": f"{base.id}__baseline",
                "base_query_id": base.id,
                "base_query": base.text,
                "mutation_count": 0,
                "chain": [],
                "query": base.text,
                "question": baseline_question,
                "result_count": base.baseline_count,
            }
        )

        for group_name, variants in (("m1", singles), ("m2", doubles)):
            for i, variant in enumerate(variants, start=1):
                try:
                    question = textualize(variant.query, var, schema, label_of)
                except Exception:
                    continue
                mutant_text = serialize(variant.query)
                rows.append(
                    {
                        "id": f"{base.id}__{group_name}_{i}",
                        "base_query_id": base.id,
                        "base_query": base.text,
                        "mutation_count": len(variant.chain),
                        "chain": [step._asdict() for step in variant.chain],
                        "query": mutant_text,
                        "question": question,
                        "result_count": variant.result_count,
                    }
                )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"{args.miner} miner: {accepted} base queries, {len(rows)} total rows"
        f" -> {OUTPUT_PATH.relative_to(MODULE_ROOT)}"
    )
    return 0 if accepted >= VARIANTS_PER_GROUP_MIN else 1


if __name__ == "__main__":
    raise SystemExit(main())
