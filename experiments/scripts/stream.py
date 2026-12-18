#!/usr/bin/env python3
"""Complexity experiment 2: an end-to-end stream of base queries over many
predicates, each with a chain of up to `MAX_DEPTH` (5) mutations, run until
stopped.

For every base query, one after another (its question is never "Which
entities ...?": `untyped_head_of` names what all its answers are, or the
base query is skipped):
  1. a base query `SELECT ?uri WHERE { ?uri <P> <O> . }`: `P` cycles through
     the `dbo:` predicates `textualize` has a clause for, `O` is a frequent
     IRI value of `P` on live DBpedia (`Candidates`); the base query must
     return `MIN_BASE` .. `MAX_BASE` answers. When all its answers share
     one class, `AnswerType` can't change them and the other mutations need
     a typed answer, so no chain starts; the base query is then typed with
     the most specific class that keeps every answer (`?uri a <C> .` added,
     `base_class` in the output) and the search starts again from it;
  2. its answers from live DBpedia (`compare_results.run`, through the
     shared cache `experiments/dbpedia-cache.jsonl`);
  3. its question (`textualize`);
  4. a chain of mutations (`AnswerType`, `DateCondition`, `PlaceCondition`,
     `OccupationCondition`, `Superlative`; the code calls the middle three
     `C1`/`C2`/`C3`), each step checked against the step before it only:
     the mutant must parse, render a question that differs from the
     previous one, run on live DBpedia, and return a non-empty answer set
     that differs from the previous one. A transformation may be applied
     more than once (on different properties). An `AnswerType` step must
     keep at least `MIN_TYPE_SHARE` of the answers. Search: depth first, the
     `BRANCH` most promising mutants per level, at most `BUDGET` mutants
     run per base query; the longest chain found wins;
  5. for every level (0 = the base query), a SPARQL query from the local
     LLM (`kgqa_ollama.py`'s prompt, no KG in it), run on live DBpedia and
     scored against the level's answers (`compare_results.scores`).

The search is batched (2026-10-08): per level, `FocusedProvider._profile`
asks three queries about the focus for all predicates at once, every
candidate mutant is built and phrased first, and `predict` counts the
answers of all of them in a few `UNION` queries; only the mutants that
would change the answers are run, best first, until `--branch` of them
pass (`bases.jsonl`: `mutants_run`, `mutants_predicted`).

The mutations' values come from the current answers, not from the whole
class (`FocusedProvider`): the schema provider's own `sample_values` returns
the first values it finds anywhere in DBpedia, and a condition on such a
value almost never changes the answer set of one query.

Output, in this directory (appended; a restart skips the base queries
already done):
  - `levels.jsonl`: one row per level -- query, question, chain, answers,
    the generated query, its answers and P/R/F1;
  - `bases.jsonl`: one row per base query tried, with the chain length or
    the reason it was skipped;
  - `schema-cache.jsonl`: the schema provider's DBpedia answers.

Stop: `touch experiments/complexity-2/STOP` (the current base query is
finished first), or kill the process. `run.sh` restarts it after a crash. `report.py` summarizes `levels.jsonl`.

`--allow-unchanged` relaxes step 4 to a non-empty answer set only: a step
may keep the previous answers (and an `AnswerType` step any share of them),
no typed base query is needed, and `FocusedProvider` also offers classes
under `MIN_TYPE_SHARE` and values that split nothing. Each step records `answers` and
`changed`. `--reload-lexicon` re-imports `textualize.py` before a base query
when the file changed (the lexicon grows while the stream runs; every row
records `lexicon`, a hash of the file) and lists in `bases.jsonl` the
lexicon entries the base query's mutants lacked (`lexicon_misses`).
A label loses its parenthesized disambiguator ("James Outram
(mountaineer)" -> "James Outram"); a row whose query names such an entity
says so in `label_notes`.
`--limit K` (2026-10-08): a level with more than K answers (no
Superlative) is asked with `LIMIT K` ("Name a few ...", `limited_query`),
must return K answers that its check query (`check_query`: the query with
`?uri` bound by `VALUES`) all accepts (`checked`), and the LLM's answer to
it is right if it has more than one answer and the check query accepts
them all (`list_scores`; a generated query without `LIMIT` is wrong,
unchecked); `query` and `gold` stay the full query and its
answers. With it, `occupation` is no longer skipped, and `--max-base`
(at most 9999: DBpedia returns 10000 rows) admits large base queries.
A mutant with more than `MAX_NEGATIVE` (1) `MINUS` is not run.
`--bases P=O ...` runs only the given base queries.
`--branch N` tries N mutants further per level (`BRANCH`, 2, by default).
`--max-depth N` searches for chains of up to N mutations; `--min-depth N`
drops a base query whose longest chain is shorter (no levels and no LLM
calls; its `bases.jsonl` row says `skipped`); `--target N` stops (and
touches `STOP`) once N base queries have been kept.
`--out DIR` writes `levels.jsonl`, `bases.jsonl` and `STOP` there
instead of this directory (the schema cache stays here).
`--siblings` (complexity-5, 2026-10-26): no chain; the base query and
its one-step mutants that pass the step rules, at most `--per-kind` (2)
per transformation and kind (ids `<base>__s<k>`); with `--max-depth 1`
(a Superlative is then allowed). `--no-ask`: no LLM call, the levels
have no generated query (complexity-5 asks them with its own `ask.py`).
`--only T ...`: only mutants of these transformations; `--answer-class C`:
only base queries whose answers are of the class C (complexity-5's
Occupation run, 2026-10-27: `--only OccupationCondition --answer-class Person`).
`--pairs SRC` (complexity-5 phase 2, 2026-11-03): the kept base queries
of the `--siblings` run in SRC, their siblings and two-step mutants, one
per pair of step types (ids `<base>__p<k>`, `parent`); see `pairs`.
`--plain STYLE` (2026-11-07): questions by `textualize(plain=...)`: `and`
the uniform structure, `listed-a` that with uniform-1 v4's negation wording.

Usage (repo root, venv active, llama-server running on the LXD host):
    python experiments/complexity-2/stream.py [--model Qwen3.8-Flash-Next-UD-Q4_K_XL] [--out DIR] [--allow-unchanged]
"""
from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "benchmark_generator" / "scripts"))
sys.path.insert(0, str(HERE))
from paths import DATA  # noqa: E402


import compare_results as cr  # noqa: E402
import generate_benchmark as gb  # noqa: E402
import kgqa_ollama as kq  # noqa: E402
from _llm import LLMError, chat  # noqa: E402
from kg_provider.blacklist import entity_blacklist  # noqa: E402
from kg_provider.schema_provider import ClassRange, LiteralRange, PropertyRange  # noqa: E402
from kg_provider.sparql_endpoint_schema_provider import (  # noqa: E402
    DBPEDIA,
    XSD_STRING,
    HttpTransport,
    SparqlEndpointSchemaProvider,
)
from sparql_common import ast_nodes as ast  # noqa: E402
from sparql_mutate import validate  # noqa: E402
from sparql_mutate.parser import parse  # noqa: E402
from sparql_mutate.serializer import serialize  # noqa: E402
from sparql_mutate.transformations.base import resolve_iri  # noqa: E402
from sparql_mutate.transformations.harder import (  # noqa: E402
    AddAgeCondition, AddDecadeCondition, AliveWhenDied, ExactlyValues, MostValues, ThirdSuperlative, AddMultiValueCondition, AddSameValueCondition, DescribeTwice, ExactAnswers,
    RelativeDateCondition, SecondSuperlative)
from sparql_mutate.transformations import (  # noqa: E402
    AddOccupationCondition,
    AddSpatialCondition,
    AddSuperlativeCondition,
    AddTemporalCondition,
    CountAnswers,
    DescribeEntityViaRelation,
    GeneralizePlace,
    ResolveEntityViaNestedQuery,
    RestrictAnswerType,
)
import importlib  # noqa: E402
import hashlib  # noqa: E402

import text_generator.textualize as tx  # noqa: E402
from text_generator.textualize import PREDICATE_LEXICON  # noqa: E402

TEXTUALIZE_PATH = Path(tx.__file__)


def lexicon_rev() -> str:
    """A short hash of `textualize.py`, recorded with every level: the
    lexicon grows while the stream runs (`--reload-lexicon`)."""
    return hashlib.sha1(TEXTUALIZE_PATH.read_bytes()).hexdigest()[:8]

MAX_DEPTH = 5
MIN_BASE, MAX_BASE = 10, 300  # answers of a base query
BRANCH = 2  # mutants tried further per level
BUDGET = 120  # mutants run on DBpedia per base query
MAX_NEGATIVE = 1  # `MINUS` conditions a query may have: several read badly (2026-10-08 decision)
MIN_TYPE_SHARE = 0.1  # answers an `AnswerType` step must keep: a rarer class is noise ("What beverages grow Chardonnay?")
MAJORITY_SHARE = 0.5  # answers a base query's class must cover when no class covers all (`head_of_answers`)
PROFILE_CHUNK = 100  # values per classes query (`FocusedProvider._profile`); 200 passed DBpedia's 16 KB POST limit (HTTP 405, 2026-10-26)
PREDICT_CHUNK = 10  # mutants per answer-count query (`predict`)
VALUES_CHUNK = 100  # answers per `VALUES` block in `head_of_answers` and check queries; 500 passed DBpedia's 16 KB POST limit (HTTP 405, 2026-10-26)
FOCUS = 100  # answers the mutations' values are taken from
PAGE = 10000  # triples per page when looking for frequent objects
ANSWER = ast.Var(name="uri")
BLACKLIST = entity_blacklist("dbpedia")  # entities never used as a value in a query
_NODE_RE = re.compile(r"__\d+$")  # DBpedia nodes of one entity's role: `dbr:<Person>__PersonFunction__1`
SEED = 20261002

#: D2x2's relations (both hops): geographic only. With any lexicon relation the first chain was "born in the
#: capital of the movement of Angel Maxine" (a movement value dbr:Ghana, 2026-11-12).
GEO_RELATIONS = {gb.DBO + p for p in ("capital", "largestCity", "birthPlace", "deathPlace", "hometown", "residence",
                                      "headquarter", "country", "city", "location")}

#: Event pages typed dbo:Person in DBpedia ("born before Murder of Reet Jurvetson was born", chains-1): never a
#: RelativeDate reference.
EVENT_PAGE = re.compile(r"(Murder|Death|Killing|Assassination|Disappearance|Execution|Lynching|Shooting)_of_")

#: The names reports use (memory: mutation-report-names).
REPORT_NAMES = {"C1": "DateCondition", "C2": "PlaceCondition", "C3": "OccupationCondition",
                "D1": "EntitySubquery", "D2": "EntityByRelation"}

#: `dbo:` predicates with a lexicon clause that make no sense as a base query
#: (`?uri <P> <O>`). `occupation`: thousands of answers per frequent value
#: ("Who is an actor?", 8773; 2026-10-03 decision) -- back once a base
#: query can carry a `LIMIT` (common/docs/PLAN.md, "Immediate next steps").
SKIP_PREDICATES = {"wikiPageRedirects", "type", "class", "title", "alias", "abbreviation", "website",
                   "birthName", "areaCode", "leaderName", "occupation"}


def jsonl_lines(path: Path) -> list[str]:
    """The non-empty lines of a JSONL file, split at `\\n` only:
    `str.splitlines` also splits at `\\x85` and `\\u2028`, which
    `json.dumps(..., ensure_ascii=False)` leaves in a string, and a DBpedia
    literal with `\\x85` broke the schema cache's reader (2026-10-08)."""

    return [line for line in path.read_text().split("\n") if line.strip()]


DATE_TYPES = {"http://www.w3.org/2001/XMLSchema#" + t for t in ("date", "dateTime", "gYear", "gYearMonth")}

#: Predicates whose base query object must have a class other than
#: `owl:Thing`: `dbo:education` also points to degrees, and "people who
#: were educated at Doctor of Philosophy" was a base query (2026-10-08);
#: degrees have no class, schools do (if only a UMBEL one).
TYPED_OBJECT_PREDICATES = {gb.DBO + "education", gb.DBO + "almaMater"}

#: Predicates no mutation uses: `dbp:date`, an infobox field of any kind of
#: date, read "people ... were dated before 2018-10-10" and "songs ... were
#: dated before 2021-01-09" (2026-10-08).
MUTATION_EXCLUDED = {"http://dbpedia.org/property/date"}

#: 2026-11-07: the anchor of `PlaceCondition` is `dbo:Place`; until then it was `gb.PLACE_CLASS`
#: (`dbo:Country`, from the benchmark generator's mirror tests), so only country-valued properties
#: (nationality, stateOfOrigin, country) ever got a place condition. A mutant on a property whose
#: values are places but not countries (birthPlace, deathPlace, residence, ...) is the separate
#: kind `LocationCondition` (`mutant_name`); a country-valued one stays `PlaceCondition`.
SPATIAL_ANCHOR = ast.IRI(kind="full", text="http://dbpedia.org/ontology/Place")
COUNTRY_CLASS = ast.IRI(kind="full", text="http://dbpedia.org/ontology/Country")
LOCATION_CLASS = "http://dbpedia.org/ontology/Location"


class CachingTransport(HttpTransport):
    """`HttpTransport` with a cache by query text, so a restart doesn't ask
    DBpedia the schema questions again: the common store
    (`sparql_common.kgcache`, kind `raw`: the endpoint's SPARQL JSON result;
    until 2026-11-05 a JSONL file)."""

    def __init__(self, cache, **kwargs):
        super().__init__(**kwargs)
        self.cache = cache

    def __call__(self, endpoint_url: str, query: str) -> dict:
        result = self.cache.get(query, endpoint=endpoint_url, kind="raw")
        if result is None:
            result = super().__call__(endpoint_url, query)
            self.cache.put(query, result, endpoint=endpoint_url, kind="raw")
        return result


class FocusedProvider(SparqlEndpointSchemaProvider):
    """The live DBpedia provider, with `properties_of_type` and
    `sample_values` taken from `focus` -- (a sample of) the answers of the
    query being mutated -- when it is set:
    - `properties_of_type`: the predicates these answers have;
    - `property_range`: from these answers' values (see there);
    - `types_at` (`AnswerType`'s candidate classes): these answers' classes
      (see there);
    - `sample_values`: their values of the predicate, the one that splits
      the answers that have the predicate best first -- the median for a
      literal (so "before" and "after" both keep some of them), the value
      closest to half of them for an IRI (so "at" and "elsewhere" both do);
      nothing if no value splits them."""

    focus: list[str] = []
    #: `types_at` with a focus: "split" -- classes at least `MIN_TYPE_SHARE` of the answers
    #: have; "cover" -- classes all of them have (`typed_base`).
    type_mode = "split"
    #: `--allow-unchanged`: no class share minimum in `types_at`, and
    #: `sample_values` also returns values that split nothing (see there).
    allow_unchanged = False
    #: How the answers' classes are asked for: the typing verb and the
    #: namespace a class must be in (Wikidata: `wdt:P31`, `wd:`).
    type_verb = "a"
    class_namespace = gb.DBO

    def _values(self) -> str:
        return " ".join(f"<{s}>" for s in self.focus)

    def types_at(self, predicate, position, other_end=None) -> list[ast.IRI]:
        """The `dbo:` classes of `focus`, for `AnswerType`. Its own sample is
        of the whole predicate, and it keeps only the most specific of the
        classes found, so it offered "Medician" and "Building" for the 57
        people "known for World War II" but not "Person". "split": classes
        with at least `MIN_TYPE_SHARE` of the answers, commonest first (one
        all the sampled answers have may still drop some of the rest: 265
        of the 267 Beatles answers are songs; running the mutant decides),
        one class per sub-/superclass family (so `AnswerType`'s own
        most-specific filter drops nothing): the subclass if it has at least
        half of the superclass's answers; "cover": every class all the
        answers have."""

        if not self.focus:
            return super().types_at(predicate, position, other_end)
        rows = self._select(
            f"SELECT ?t (COUNT(DISTINCT ?s) AS ?n) WHERE {{ VALUES ?s {{ {self._values()} }} ?s {self.type_verb} ?t ."
            f" FILTER(STRSTARTS(STR(?t), \"{self.class_namespace}\")) }} GROUP BY ?t"
        )
        counted = sorted(((int(r["n"]["value"]), r["t"]["value"]) for r in rows), key=lambda nt: (-nt[0], nt[1]))
        iri = lambda c: ast.IRI(kind="full", text=c)  # noqa: E731
        total = len(self.focus)
        if self.type_mode == "cover":
            return [iri(t) for n, t in counted if n == total]
        kept: list[tuple[int, str]] = []
        for n, t in counted:
            if n < (0 if self.allow_unchanged else MIN_TYPE_SHARE) * total:
                continue
            related = [i for i, (m, k) in enumerate(kept)
                       if self.is_subclass_of(iri(t), iri(k)) or self.is_subclass_of(iri(k), iri(t))]
            if not related:
                kept.append((n, t))
            elif (len(related) == 1 and 2 * n >= kept[related[0]][0]
                  and self.is_subclass_of(iri(t), iri(kept[related[0]][1]))):
                # A subclass with at least half of the class's answers replaces
                # it: Person, not Animal (the same answers); Politician (88%),
                # not Person (100%, which changes nothing).
                kept[related[0]] = (n, t)
        return [iri(t) for _, t in kept[:8]]

    def property_range(self, predicate: ast.IRI) -> PropertyRange:
        """From the predicate's values among `focus`: the commonest datatype
        if most values are literals, else the most specific of the classes
        the most values have. The provider's own guess types five arbitrary
        objects and keeps the first class it sees (live: `dbo:nationality`
        -> `dbo:Event`, `dbo:occupation` -> `dbo:PersonFunction`), so
        `PlaceCondition` and `OccupationCondition` never applied."""

        if not self.focus:
            return super().property_range(predicate)
        full = self._full(predicate)
        literals, iris, classes = self._ranges().get(full, (Counter(), 0, Counter()))
        if sum(literals.values()) > iris:
            datatype = literals.most_common(1)[0][0]
            return LiteralRange(datatype=ast.IRI(kind="full", text=datatype or XSD_STRING))
        # No class range when at most half of the distinct IRI values have a
        # class: the `dbo:movement` values of painters are mostly untyped
        # (art movements), a few are people or countries, and
        # `PlaceCondition` asked "... do not belong to the movement the
        # Soviet Union" (2026-10-08).
        if not classes:
            return LiteralRange(datatype=ast.IRI(kind="full", text=XSD_STRING))
        # dbo:Location is no subclass of dbo:Place in DBpedia, yet nearly every place has both
        # (London: City, Place, Location): the tie went to Location (sorted first), and
        # birthPlace/deathPlace/residence never counted as places (2026-11-07).
        if LOCATION_CLASS in classes and SPATIAL_ANCHOR.text in classes:
            classes = Counter({c: n for c, n in classes.items() if c != LOCATION_CLASS})
        top = max(classes.values())
        tied = sorted(c for c, n in classes.items() if n == top)
        iri = lambda c: ast.IRI(kind="full", text=c)  # noqa: E731
        specific = [c for c in tied if all(c == d or self.is_subclass_of(iri(c), iri(d)) for d in tied)]
        found = iri((specific or tied)[0])
        # An occupation range needs no typed majority: most occupations
        # have no class (`dbr:Singer`, `dbr:Rapper`; 94 of the 203
        # `dbo:occupation` values of guitarists have one), so
        # `OccupationCondition` applied to 5 of 34 Person base queries
        # (complexity-5, 2026-10-27).
        values, _, classes_of = self._profile()
        iris = [t.text for t, _ in values.get(full, []) if isinstance(t, ast.IRI)]
        if (2 * sum(1 for o in set(iris) if classes_of.get(o)) <= len(set(iris))
                and not self.is_subclass_of(found, gb.OCCUPATION_CLASS)):
            return LiteralRange(datatype=ast.IRI(kind="full", text=XSD_STRING))
        return ClassRange(class_iri=found)

    def _profile(self) -> tuple[dict[str, list[tuple[ast.Term, int]]], dict[str, int], dict[str, set[str]]]:
        """What the mutations ask about `focus`, for all predicates at once,
        in two queries per focus (2026-10-08 request: batch the
        mutant search; it was up to four queries per predicate):
        - per predicate, its values among `focus` and how many answers have
          each (literals in a profile language or untagged), and how many
          answers have it at all -- from one query for the triples;
        - the `class_namespace` classes of those values (`VALUES ?o`, in
          chunks).
        Only the predicates `textualize` has wording for: a mutant on any
        other one has no question (`FILTER(?p IN (...))`). Counted here,
        not with `GROUP BY ?p ?o`: DBpedia bound `?o` wrongly in the grouped
        form -- every `dbo:birthDate` value of Yale alumni came back as
        `dbr:University_of_Virginia_School_of_Law`, every value of the
        people from India as "2006" (2026-10-08) -- and the classes query
        joined to the triples took over 30 s."""

        key = tuple(self.focus)
        if getattr(self, "_profile_key", None) != key:
            predicates = ", ".join(f"<{p}>" for p in sorted(set(tx.PREDICATE_LEXICON) | set(tx.SUPERLATIVE_LEXICON))
                                   if p.startswith("http") and p not in MUTATION_EXCLUDED)
            # The triples themselves, counted here: `GROUP BY ?p ?o` on DBpedia
            # bound `?o` to one value ("2006") in every row for the people
            # from India (2026-10-08), with `VALUES ?p` and `FILTER IN` alike.
            subjects_of: dict[tuple[str, str], set[str]] = {}
            terms: dict[tuple[str, str], ast.Term] = {}
            holders_of: dict[str, set[str]] = {}

            def triples(chunk: list[str]) -> None:
                rows = self._select(
                    f"SELECT ?s ?p ?o WHERE {{ VALUES ?s {{ {' '.join(f'<{x}>' for x in chunk)} }} ?s ?p ?o ."
                    f" FILTER(?p IN ({predicates})) }}"
                )
                if len(rows) >= 10000 and len(chunk) > 1:  # DBpedia's row limit: halves
                    triples(chunk[: len(chunk) // 2])
                    triples(chunk[len(chunk) // 2 :])
                    return
                for row in rows:
                    p, subject = row["p"]["value"], row["s"]["value"]
                    holders_of.setdefault(p, set()).add(subject)
                    o = row["o"]
                    if o["type"] not in ("uri", "literal", "typed-literal"):
                        continue
                    # A DBpedia node of one person's role, not a value:
                    # `dbr:Gerry_Harvey__PersonFunction__1`, the `dbo:occupation`
                    # of one Australian; its class `PersonFunction` outvoted
                    # `Profession` in `property_range` (2026-10-27).
                    if o["type"] == "uri" and _NODE_RE.search(o["value"]):
                        continue
                    if "xml:lang" in o and self.profile.languages and o["xml:lang"] not in self.profile.languages:
                        continue
                    key = (p, json.dumps(o, sort_keys=True))
                    if key not in terms:
                        term = self._to_ast_term(o)
                        if term is None:
                            continue
                        terms[key] = term
                    subjects_of.setdefault(key, set()).add(subject)

            triples(list(self.focus))
            values: dict[str, list[tuple[ast.Term, int]]] = {}
            for (p, _), subjects_with in subjects_of.items():
                values.setdefault(p, []).append((terms[(p, _)], len(subjects_with)))
            holders = {p: len(subjects_with) for p, subjects_with in holders_of.items()}
            classes: dict[str, set[str]] = {}
            iris = sorted({t.text for counted in values.values() for t, _ in counted if isinstance(t, ast.IRI)})
            for i in range(0, len(iris), PROFILE_CHUNK):
                chunk = " ".join(f"<{o}>" for o in iris[i : i + PROFILE_CHUNK])
                for row in self._select(
                    f"SELECT DISTINCT ?o ?t WHERE {{ VALUES ?o {{ {chunk} }} ?o {self.type_verb} ?t ."
                    f" FILTER(STRSTARTS(STR(?t), \"{self.class_namespace}\")) }}"
                ):
                    classes.setdefault(row["o"]["value"], set()).add(row["t"]["value"])
            self._profile_key, self._profile_found = key, (values, holders, classes)
            # who holds each value (RelativeDateCondition's reference entity, 2026-11-12)
            self._holders_of_value = {(p, terms[(p, o)]): sorted(subjects) for (p, o), subjects in subjects_of.items()}
        return self._profile_found

    def holder_of(self, predicate: ast.IRI, value: ast.Term) -> ast.IRI | None:
        """One answer of `focus` with this value of `predicate` (the first by IRI), or None."""
        self._profile()
        holders = [h for h in getattr(self, "_holders_of_value", {}).get((self._full(predicate), value), [])
                   if not EVENT_PAGE.match(h.rsplit("/", 1)[-1])]
        return ast.IRI(kind="full", text=holders[0]) if holders else None

    def _ranges(self) -> dict[str, tuple[Counter, int, Counter]]:
        """Per predicate of `focus` (`_profile`): its literal values by
        datatype, its IRI values, and how many of those have each class --
        each value counted once per answer that has it."""

        values, _, classes_of = self._profile()
        found: dict[str, tuple[Counter, int, Counter]] = {}
        for p, counted in values.items():
            literals, iris, classes = Counter(), 0, Counter()
            for term, n in counted:
                if isinstance(term, ast.IRI):
                    iris += n
                    classes.update(classes_of.get(term.text, ()))
                else:
                    literals[term.datatype.text if term.datatype is not None else None] += n
            found[p] = (literals, iris, classes)
        return found

    def _of_range(self, predicate: ast.IRI, counted: list[tuple[ast.Term, int]]) -> list[tuple[ast.Term, int]]:
        """`counted` without the IRI values that have a class of
        `class_namespace` but none in the predicate's range
        (`property_range`): `dbr:Americans`, a `dbo:EthnicGroup`, is a value of
        `dbo:nationality`, whose values are mostly countries, and
        `PlaceCondition` asked "... are not citizens of Americans"
        (2026-10-08 finding). An untyped value stays (many values,
        occupations, have no class at all), unless the range is a place:
        `dbr:Demographics_of_Kenya`, untyped, gave "... are not citizens of
        Demographics of Kenya" (2026-10-08)."""

        prop_range = self.property_range(predicate)
        if not isinstance(prop_range, ClassRange):
            return counted
        classes = self._profile()[2]
        iri = lambda c: ast.IRI(kind="full", text=c)  # noqa: E731
        in_range = lambda cs: any(c == prop_range.class_iri.text or self.is_subclass_of(iri(c), prop_range.class_iri)  # noqa: E731
                                  for c in cs)
        place = iri(gb.DBO + "Place")
        strict = prop_range.class_iri.text == place.text or self.is_subclass_of(prop_range.class_iri, place)
        return [(t, n) for t, n in counted
                if not isinstance(t, ast.IRI) or (t.text not in classes and not strict)
                or in_range(classes.get(t.text, ()))]

    def properties_of_type(self, type_iri: ast.IRI) -> list[ast.IRI]:
        if not self.focus:
            return super().properties_of_type(type_iri)
        return [ast.IRI(kind="full", text=p) for p in sorted(self._profile()[1])]

    def sample_values(self, subject_type: ast.IRI | None, predicate: ast.IRI) -> list[ast.Term]:
        if not self.focus:
            return super().sample_values(subject_type, predicate)
        values, holders_of, _ = self._profile()
        full = self._full(predicate)
        counted = [(t, n) for t, n in values.get(full, []) if not (isinstance(t, ast.IRI) and t.text in BLACKLIST)]
        if not counted:
            return []
        # A condition must split the answers that *have* the property: one
        # that only drops the answers without it says nothing new ("lakes in
        # Glacier National Park located in the United States" kept 6 of 102
        # lakes, all of them in the US, because 96 have no `dbo:country`).
        # With `allow_unchanged` such values come too, after the splitting ones.
        literals = [t for t, _ in counted if isinstance(t, ast.Literal_)]
        if len(literals) == len(counted):
            # A year before 1000 is an infobox slip, not a date: military
            # units "became active after 0018" (2026-10-08).
            literals = [t for t in literals if not (t.datatype is not None and t.datatype.text in DATE_TYPES
                                                    and re.match(r"-|0", t.value))]
            if len(literals) < 2 and not self.allow_unchanged:
                return []
            ordered = sorted(literals, key=lambda t: t.value)
            middle = ordered[len(ordered) // 2]
            return [middle] + [t for t in ordered if t is not middle]
        counted = self._of_range(predicate, counted)
        if not counted:
            return []
        holders = holders_of.get(full, 0)
        splitting = [(t, n) for t, n in counted if n < holders or self.allow_unchanged]
        ranked = sorted(splitting, key=lambda tn: (tn[1] >= holders, abs(tn[1] - holders / 2), str(tn[0])))
        return [t for t, _ in ranked]


@dataclass
class Level:
    chain: tuple
    query: ast.Query
    text: str
    question: str
    answers: frozenset
    seen: set = field(default_factory=set)
    limited_text: str | None = None  # `--limit`: the query asked, with `LIMIT k`
    checked: tuple = ()  # the answers of `limited_text`, all accepted by the check query


_RESOURCE_RE = re.compile(r"<(http://dbpedia\.org/resource/[^>]+)>|\bdbr:([^\s;,)]+)")
_LITERAL_RE = re.compile(r'"([^"]*)"\^\^')
_CLASS_RE = re.compile(r"\?uri a <http://dbpedia\.org/ontology/([^>]+)>")
_PERSON_HEAD_RE = re.compile(r"(Who|(Which|What) (people|person))\b")
_GENERIC_PERSON_CLASSES = {"Person", "Agent", "Animal", "Eukaryote", "Species"}


def unfaithful(query_text: str, question: str, label_of) -> list[str]:
    """The values of the query (resources, typed literals) whose label the
    question doesn't contain, and the answer class if the question names
    none. `textualize` renders one `MINUS` per
    predicate: with two ("not a businessperson", "not a judge") it dropped
    the first without an error, and the changed question passed the
    "differs from the previous one" check (2026-10-03, Terengganu)."""

    lowered = question.lower()
    missing = []
    # A Person subclass without a noun of its own renders as "Who" /
    # "people": "Who were influenced by John Maynard Keynes?" for
    # `?uri a dbo:Economist` asks about more than the query does.
    typed = _CLASS_RE.search(query_text)
    if typed and typed.group(1) not in _GENERIC_PERSON_CLASSES and _PERSON_HEAD_RE.match(question):
        missing.append(typed.group(1))
    for full, short in _RESOURCE_RE.findall(query_text):
        iri = ast.IRI(kind="full", text=full or gb.DBR + short)
        label = label_of(iri)
        if label.lower() not in lowered:
            missing.append(label)
    for value in _LITERAL_RE.findall(query_text):
        # a Decade bound ("1950-01-01" .. "1960-01-01") is said as "the 1950s" (2026-11-12)
        decade = re.fullmatch(r"(\d{3}0)-01-01", value)
        if decade and (f"{decade.group(1)}s" in lowered or f"{int(decade.group(1)) - 10}s" in lowered):
            continue
        # an ExactlyN count ("2"^^xsd:integer) is said as a word: "exactly two" (2026-11-12)
        if value.isdigit() and f"exactly {tx.NUMBER_WORDS.get(int(value), value)}" in lowered:
            continue
        if value.lower() not in lowered:
            missing.append(value)
    return missing


def focus_of(answers) -> list[str]:
    """A fixed random sample of `FOCUS` answers (the first ones in order
    would be biased: 100 of the 267 Beatles answers were all songs)."""

    ordered = sorted(answers)
    return ordered if len(ordered) <= FOCUS else sorted(random.Random(SEED).sample(ordered, FOCUS))


def site_kind_of(query: ast.Query) -> str | None:
    """The class of the `?uri a <C>` triple `typed_base` added."""

    match = re.search(r"\?uri a <[^>]*/([^/>]+)>", serialize(query))
    return match.group(1) if match else None


def step_name(transformation: str) -> str:
    return REPORT_NAMES.get(transformation, transformation)


def site_kind(site) -> str:
    type_iri = getattr(site, "type_iri", None)
    if type_iri is not None:
        return type_iri.text.rsplit("/", 1)[-1]
    if not hasattr(site, "kind") and not hasattr(site, "direction"):
        return "all"  # one site per query and no kind of its own (`Count`)
    return gb._site_kind(site)


def split_query(text: str) -> tuple[str, str, str]:
    """`... SELECT ... WHERE {` / the group's body / what follows its `}`."""

    start = text.index("{", text.upper().index("WHERE")) + 1
    depth = 1
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[:start], text[start:i], text[i + 1:]
    raise ValueError(text)


def _distinct_head(text: str) -> str:
    return re.sub(r"SELECT\s+(DISTINCT\s+)?", "SELECT DISTINCT ", split_query(text)[0], count=1)


def is_superlative(text: str) -> bool:
    return bool(re.search(r"ORDER\s+BY", split_query(text)[2], re.I))


def limited(text: str, k: int) -> str:
    """The query (no Superlative) with `LIMIT k`: any k of its answers
    (`--limit`; the question asks for "a few" of them)."""

    head, body, tail = split_query(text)  # the tail: a GROUP BY ... HAVING (ExactlyN, 2026-11-12), else empty
    return f"{_distinct_head(text)}{body}}}{' ' + tail.strip() if tail.strip() else ''} LIMIT {k}"


def check_query(text: str, candidates) -> str:
    """The check query of a limited query: `text` with `?uri` bound to the
    candidates (`VALUES`), so its answers are those of them that answer
    `text` (experiments/wikidata-1/limit_check.py)."""

    values = " ".join(f"<{c}>" for c in candidates)
    _, body, tail = split_query(text)  # keeps a GROUP BY ... HAVING (ExactlyN)
    return f"{_distinct_head(text)} VALUES ?uri {{ {values} }} {body} }}{' ' + tail.strip() if tail.strip() else ''}"


class Candidates:
    """Base queries `?uri <P> <O>`: round-robin over the predicates, a page
    of `PAGE` triples of `P` at a time, its most frequent IRI objects. With
    `subjects`, also `<S> <P> ?uri` for the predicates with an
    `inverse_clause` (yielded as the predicate "^P"), the most frequent
    subjects of a page, each after the object form of its predicate.
    `prefer_subjects` (a callable, `--subject-quota`): while it returns true
    and a "^P" predicate has pages left, only the "^P" predicates are tried."""

    def __init__(self, provider: SparqlEndpointSchemaProvider, done: set[str], subjects: bool = False,
                 prefer_subjects=None):
        self.provider, self.done = provider, done
        self.prefer_subjects = prefer_subjects
        predicates = sorted(
            p for p, entry in PREDICATE_LEXICON.items()
            if p.startswith(gb.DBO) and "clause" in entry and p[len(gb.DBO):] not in SKIP_PREDICATES
        )
        random.Random(SEED).shuffle(predicates)
        if subjects:
            predicates = [q for p in predicates
                          for q in ([p, "^" + p] if "inverse_clause" in PREDICATE_LEXICON[p] else [p])]
        self.pages = {p: 0 for p in predicates}
        self.pending: dict[str, list[str]] = {p: [] for p in predicates}

    def __iter__(self):
        """One object per predicate per round."""

        while self.pages:
            for p in list(self.pages):
                if (self.prefer_subjects is not None and not p.startswith("^") and self.prefer_subjects()
                        and any(q.startswith("^") for q in self.pages)):
                    continue
                o = self._next(p)
                if o is None:
                    del self.pages[p]
                    continue
                self.done.add((p, o))
                yield p, o

    def _next(self, p: str) -> str | None:
        while True:
            while self.pending[p]:
                o = self.pending[p].pop(0)
                if (p, o) not in self.done:
                    return o
            if not self._fill(p):
                return None

    def _fill(self, p: str) -> bool:
        """Queue the frequent objects of the next page of `p`; false at the end."""

        page = self.pages[p]
        try:
            if p.startswith("^"):  # the subjects with the most IRI objects
                rows = self.provider._select(
                    f"SELECT ?s (COUNT(?o) AS ?n) WHERE {{ {{ SELECT ?s ?o WHERE {{ ?s <{p[1:]}> ?o ."
                    f" FILTER(isIRI(?o) && STRSTARTS(STR(?s), \"{gb.DBR}\")) }} LIMIT {PAGE} OFFSET {page * PAGE} }} }}"
                    f" GROUP BY ?s ORDER BY DESC(?n) LIMIT 5"
                )
                rows = [{"o": row["s"]} for row in rows]
            else:
                rows = self.provider._select(
                    f"SELECT ?o (COUNT(?s) AS ?n) WHERE {{ {{ SELECT ?s ?o WHERE {{ ?s <{p}> ?o ."
                    f" FILTER(isIRI(?o) && STRSTARTS(STR(?o), \"{gb.DBR}\")) }} LIMIT {PAGE} OFFSET {page * PAGE} }} }}"
                    f" GROUP BY ?o ORDER BY DESC(?n) LIMIT 5"
                )
        except RuntimeError as exc:
            print(f"page {p} {page}: {exc}", file=sys.stderr)
            rows = []
        self.pages[p] = page + 1
        self.pending[p] = [row["o"]["value"] for row in rows if row["o"]["value"] not in BLACKLIST]
        return bool(rows)


def closest_label(iri: str, labels: list[str]) -> str:
    """The label nearest to `iri`'s local name: an entity can carry wrong
    labels ("Cascade Alpine Guide", a book title, is one of the four English
    labels of `dbr:Fred_Beckey`, 2026-10-03), and the local name is the
    name DBpedia is surest of. The local name itself when there is no
    label."""

    name = unquote(iri.rsplit("/", 1)[-1]).replace("_", " ").lower()
    if not labels:
        return unquote(iri.rsplit("/", 1)[-1]).replace("_", " ")
    return max(sorted(labels), key=lambda label: difflib.SequenceMatcher(None, label.lower(), name).ratio())


_DISAMBIGUATOR_RE = re.compile(r"[\s_]*\([^()]*\)[\s_]*")


def strip_disambiguator(label: str) -> tuple[str, str | None]:
    """`label` without its parenthesized parts and the spaces/underscores
    around them, and the removed parts (`None` if none): "James Outram
    (mountaineer)" -> ("James Outram", "(mountaineer)"). The parentheses
    hold Wikipedia's disambiguator, which no one asking a question would
    write (2026-10-03 decision)."""

    removed = [m.group(0).strip(" _") for m in _DISAMBIGUATOR_RE.finditer(label)]
    if not removed:
        return label, None
    return _DISAMBIGUATOR_RE.sub(" ", label).strip(" _"), " ".join(removed)


def question_label(full: str, labels: list[str], provider) -> tuple[str, str | None]:
    """The label a question uses for the resource `full`: its closest English
    label without the disambiguator (`strip_disambiguator`), unless the
    shortened label is ambiguous -- another resource (not a redirect to
    `full`) is labelled so, or `dbr:` + the shortened label exists -- then the
    whole label: "members of the Labour Party (Norway)", not "... the Labour
    Party", which also names dbr:Labour_Party_(Netherlands) (2026-11-07,
    user decision; slicetest-1 with all slices merged). Returns (label,
    removed part or None). TODO (for later): a natural form instead of
    the parentheses ("the Norwegian Labour Party")."""

    label = closest_label(full, labels)
    short, removed = strip_disambiguator(label)
    if removed is None:
        return label, None
    lit = short.replace("\\", "\\\\").replace('"', '\\"')
    same = gb.DBR + quote(short.replace(" ", "_"), safe="_(),'-.&!:")
    rows = provider._select(
        f"SELECT DISTINCT ?s WHERE {{ {{ ?s <http://www.w3.org/2000/01/rdf-schema#label> \"{lit}\"@en }} UNION "
        f"{{ BIND(<{same}> AS ?s) ?s ?p ?o }} "
        f"FILTER(?s != <{full}>) "
        f"FILTER NOT EXISTS {{ ?s <http://dbpedia.org/ontology/wikiPageRedirects> <{full}> }} }} LIMIT 3")
    if rows:
        return label, None
    return short, removed


def head_of_answers(
    provider: SparqlEndpointSchemaProvider,
    answers: frozenset,
    range_class: str | None = None,
    answer_noun: str | None = None,
) -> tuple[str, str | None] | None:
    """The question head for the untyped base query and the class to
    type it with, from the classes all its answers have: ("Who",
    `dbo:Person`) for people only -- an organisation is a "what": "Who
    was founded by ...?" is wrong, "Who" asks for the founder, not for
    what was founded (2026-10-03 finding) -- else ("What <noun>",
    C) for the most
    specific class C with a `CLASS_LEXICON` noun, else `None` -- the
    base query is skipped rather than asked as "Which entities ...?"
    (2026-10-03 finding). Typing the base query with C keeps its
    answers (all have C) and lets the other mutations apply (they need
    a typed answer); an `AnswerType` step to C would only repeat the
    question.

    `range_class`, the declared range of the predicate the answers are
    objects of, is the fallback when no class covers them all because an
    answer has no `dbo:` type (`dbr:Martin_Boysen`, a first ascender of
    Changabang, 2026-10-03): its head, but no class to type the query with,
    which would lose the untyped answers. `answer_noun`, the plural noun for
    the values of that predicate (`ANSWER_CLASS_LEXICON`: "launch sites"),
    comes before it: `dbo:Building`, the range of `dbo:launchSite`, does
    not fit Kennedy Space Center.

    Last, the most frequent class with a noun that at least
    `MAJORITY_SHARE` of the answers have: the base query is typed with it
    and keeps only those answers. The things launched from Cape Canaveral
    are 77 rockets and 26 launch pads (DBpedia gives a pad the site that
    contains it), so "What rockets were launched from ...?" asks for the
    77 (2026-10-03)."""

    # In chunks: Virtuoso rejects a `VALUES` of thousands of IRIs ("Too many
    # arguments"), as for the 8619 actors of `dbo:occupation dbr:Actor`
    # (2026-10-03). Each answer is in one chunk, so the counts add up.
    ordered = sorted(answers)
    counts: dict[str, int] = {}
    for i in range(0, len(ordered), VALUES_CHUNK):
        values = " ".join(f"<{a}>" for a in ordered[i : i + VALUES_CHUNK])
        for r in provider._select(
            f"SELECT ?t (COUNT(DISTINCT ?s) AS ?n) WHERE {{ VALUES ?s {{ {values} }} ?s a ?t ."
            f" FILTER(STRSTARTS(STR(?t), \"{gb.DBO}\")) }} GROUP BY ?t"
        ):
            counts[r["t"]["value"]] = counts.get(r["t"]["value"], 0) + int(r["n"]["value"])
    cover = {c for c, n in counts.items() if n == len(answers)}
    if gb.DBO + "Person" in cover:
        return "Who", gb.DBO + "Person"
    # The most specific: the class with the most superclasses among the
    # covering ones. Not "no covering subclass": `dbo:Mountain` is not a
    # subclass of `dbo:Location`, so both would pass that test.
    iri = lambda c: ast.IRI(kind="full", text=c)  # noqa: E731
    depth = {c: sum(1 for d in cover if d != c and provider.is_subclass_of(iri(c), iri(d))) for c in cover}
    # A superclass of `dbo:Person` (`dbo:Animal`, `dbo:Species`) is no head
    # for people: 12 of the 8785 `dbo:occupation dbr:Actor` subjects lack
    # `dbo:Person`, so `dbo:Animal` covered them all and the question read
    # "What animals are actors?" (2026-10-03).
    person = gb.DBO + "Person"
    above_person = lambda c: c != person and provider.is_subclass_of(iri(person), iri(c))  # noqa: E731
    nouned = sorted((c for c in cover if c in tx.CLASS_LEXICON and not above_person(c)), key=lambda c: (-depth[c], c))
    if nouned:
        return f"What {tx.CLASS_LEXICON[nouned[0]]}", nouned[0]
    if range_class == gb.DBO + "Person":
        return "Who", None
    if answer_noun is not None:
        return f"What {answer_noun}", None
    if range_class in tx.CLASS_LEXICON:
        return f"What {tx.CLASS_LEXICON[range_class]}", None
    major = sorted((c for c, n in counts.items()
                    if (c in tx.CLASS_LEXICON or c == person) and not above_person(c) and n >= MAJORITY_SHARE * len(answers)),
                   key=lambda c: (-counts[c], c))
    if major:
        return ("Who" if major[0] == person else f"What {tx.CLASS_LEXICON[major[0]]}"), major[0]
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=kq.DEFAULT_MODEL)
    parser.add_argument("--delay", type=float, default=1.5, help="seconds between answer queries to DBpedia")
    parser.add_argument("--out", type=Path, required=True, help="directory for levels.jsonl, bases.jsonl and STOP")
    parser.add_argument("--reload-lexicon", action="store_true",
                        help="reload textualize.py before a base query when it changed; log lexicon misses")
    parser.add_argument("--allow-unchanged", action="store_true",
                        help="a step needs a non-empty answer set only, not a changed one")
    parser.add_argument("--subject-bases", action="store_true",
                        help="also base queries with a fixed subject, <S> P ?uri, for predicates with an inverse_clause")
    parser.add_argument("--dbpedia-interval", type=float, default=1.0, metavar="S",
                        help="at least S seconds between two (uncached) DBpedia requests (2026-11-09)")
    parser.add_argument("--subject-quota", type=int, default=0, metavar="N",
                        help="with --subject-bases: until N kept base queries have a fixed subject (counting those "
                             "already in bases.jsonl), only fixed-subject candidates are tried (2026-11-08)")
    parser.add_argument("--branch", type=int, default=BRANCH, help="mutants tried further per level")
    parser.add_argument("--max-depth", type=int, default=MAX_DEPTH, help="the longest chain searched for")
    parser.add_argument("--min-depth", type=int, default=0,
                        help="a shorter chain is dropped: no levels, a `bases.jsonl` row with `skipped`")
    parser.add_argument("--target", type=int, default=0,
                        help="stop once this many base queries have a chain of --min-depth (0: never)")
    parser.add_argument("--limit", type=int, default=0,
                        help="a level with more answers is asked with LIMIT k (\"Name a few ...\") and a check query")
    parser.add_argument("--max-base", type=int, default=MAX_BASE, help="the most answers a base query may have")
    parser.add_argument("--siblings", action="store_true",
                        help="no chain: the base query and its one-step mutants (complexity-5)")
    parser.add_argument("--per-kind", type=int, default=2,
                        help="--siblings: the most mutants per transformation and kind")
    parser.add_argument("--any-namespace", action="store_true",
                        help="conditions on dbp: properties too, no reuse of dbo:occupation (before 2026-11-07)")
    parser.add_argument("--require", nargs="+", default=[], metavar="T",
                        help="--siblings: a base query only if it has a one-step mutant of each T (e.g. PlaceCondition);"
                             " checked on DBpedia (T's applicable sites) before the other mutants are scored")
    parser.add_argument("--exclude-place-predicate", nargs="*", default=[], metavar="NAME",
                        help="PlaceCondition never on these dbo: properties (local names, e.g. stateOfOrigin country)")
    parser.add_argument("--no-ask", action="store_true", help="no LLM call: levels without a generated query")
    parser.add_argument("--extra", nargs="+", default=[], choices=["Count", "D2", "PlaceGeneralization", "MultiValue", "Superlative2", "RelativeDate", "D1",
                                                                 "Exact", "SameValue", "Decade", "D2x2", "Age",
                                                                 "MultiValue3", "Superlative3", "Alive", "Exactly", "Most"],
                        metavar="T",
                        help="add these transformations to the pool (2026-11-12, harder kinds): Count (how many), "
                             "D2 (\"born in the capital of Ghana\": same answers, relations of "
                             "textualize.RELATION_NOUN_LEXICON only), PlaceGeneralization (\"born in Ghana or a "
                             "place in Ghana\": UNION over dbo:country), MultiValue (\"have at least two "
                             "occupations listed\": textualize.MULTI_VALUE_LEXICON), Superlative2 (\"is the second "
                             "oldest\": OFFSET 1), RelativeDate (\"born before Kwame Nkrumah was born\": "
                             "textualize.RELATIVE_EVENT_LEXICON), D1 (\"born in the place that is located in Ghana "
                             "and ...\": a sub-query, same answers; textualize.SUBQUERY_HEAD_LEXICON), Exact (a "
                             "control: the base asked for all its answers, no LIMIT), SameValue (\"died in the place "
                             "where they were born\"), Decade (\"were born in the 1950s\"), D2x2 (\"born in the "
                             "capital of the country where Kofi Annan died\": two D2 hops), Age (\"died before the age of 50\": "
                             "YEAR/MONTH/DAY arithmetic on birth and death dates), MultiValue3 (\"at least three occupations\"), "
                             "Superlative3 (\"the third oldest\": OFFSET 2), Alive (\"were alive when X died\"), Exactly (\"have received exactly two awards\": "
                             "GROUP BY + HAVING(COUNT(DISTINCT) = N), N = 2, 3 as the site kind), Most (\"has received the most awards\": GROUP BY + ORDER BY COUNT, ties dropped)")
    parser.add_argument("--only", nargs="+", metavar="T",
                        help="only mutants of these transformations (report names, e.g. OccupationCondition)")
    parser.add_argument("--answer-class", metavar="C",
                        help="only base queries whose answer class is the dbo: class C or a subclass of it")
    parser.add_argument("--pairs", type=Path, metavar="SRC",
                        help="two-step mutants of the siblings of a --siblings run in SRC (complexity-5 phase 2)")
    parser.add_argument("--exclude-pair", nargs="+", default=[], metavar="A+B",
                        help="--pairs: no pairs of these step names, e.g. OccupationCondition+OccupationCondition")
    parser.add_argument("--kinds", nargs="+", default=[], metavar="NAME:KIND",
                        help="--siblings: keep only one-step mutants of these kinds, e.g. DateCondition:after Count:all "
                             "LocationCondition:elsewhere (2026-11-21, controlled-1: the ladder kinds only)")
    parser.add_argument("--per-mutation", action="store_true",
                        help="--siblings: --per-kind counts per mutation (class + predicate), so every predicate of "
                             "a class gets its mutants on the same base (2026-11-22, mutation ladder)")
    parser.add_argument("--budget", type=int, default=BUDGET, help="--siblings: mutants run per base at most")
    parser.add_argument("--exclude-kinds", nargs="+", default=[], metavar="NAME:KIND",
                        help="--siblings: no one-step mutants of these kinds (2026-11-22, controlled-2: every kind "
                             "but the controlled-1 ladder kinds)")
    parser.add_argument("--objects", type=int, default=1,
                        help="value-taking conditions (date, place, occupation and the ones built on them): the first "
                             "N sample values, one mutant each (formula-1 one-axis probing, 2026-11-23); with "
                             "--per-mutation use --per-kind >= N")
    parser.add_argument("--pair-budget", type=int, default=BUDGET,
                        help="--pairs: mutants run per first step A (default BUDGET; formula-1 2026-11-23: 8)")
    parser.add_argument("--pair-max", type=int, default=0,
                        help="--pairs: at most this many pairs per base query (0: no limit; formula-1: 60)")
    parser.add_argument("--pair-kinds", nargs="+", default=[], metavar="NAME:KIND",
                        help="--pairs: both steps of a pair from these kinds only, e.g. Alive:all "
                             "LocationCondition:elsewhere (2026-11-20, pairs of the ladder kinds)")
    parser.add_argument("--plain", metavar="STYLE",
                        help="questions by textualize(plain=STYLE): 'and' (one structure, 2026-11-06), a negation "
                             "style, e.g. listed-a (uniform-1 v4), or 'nokg' ('and' with no KG wording: MultiValue "
                             "without 'listed', 2026-11-21)")
    parser.add_argument("--mirror", metavar="SNAPSHOT",
                        help="answer trusted queries from this frozen mirror snapshot (mirror_endpoint.py), doubtful "
                             "ones from live DBpedia (2026-11-22); a series keeps one snapshot")
    parser.add_argument("--bases", nargs="+", metavar="P=O",
                        help="only these base queries (full or dbo:/dbr: IRIs), in this order")
    args = parser.parse_args(argv)
    if args.objects != 1:
        from sparql_mutate.transformations import conditions as _conditions
        _conditions.VALUES_PER_SITE = args.objects
    if args.limit:  # `occupation` was skipped for its thousands of answers only
        SKIP_PREDICATES.discard("occupation")

    cache = cr.open_cache()
    transport = CachingTransport(cache, min_interval=args.dbpedia_interval)
    if args.mirror:  # 2026-11-22: trusted queries from the frozen mirror snapshot, doubtful ones live
        import atexit
        import mirror_endpoint as me
        endpoint = me.MirrorEndpoint(args.mirror, args.delay)
        transport = me.MirrorTransport(endpoint, cache, transport)
        atexit.register(lambda: print(endpoint.report(), file=sys.stderr, flush=True))
    else:
        endpoint = cr.Endpoint(cr.ENDPOINT, args.delay)
    provider = FocusedProvider(DBPEDIA, transport)
    provider.allow_unchanged = args.allow_unchanged
    # `cache` (the common answer store) is opened above, with the schema transport
    # 2026-11-07: conditions on ontology (dbo:) properties only -- a dbp: twin reads the same in the
    # question (dbp:occupation, dbp:country, dbp:birthDate), and a second occupation condition reuses
    # dbo:occupation instead of falling back to dbp:occupation. --any-namespace: the earlier behaviour.
    dbo_only = None if args.any_namespace else (lambda iri: iri.startswith("http://dbpedia.org/ontology/"))
    # 2026-11-07 (classes-1 extension): "come from X" (stateOfOrigin) and "are associated with X" (country)
    # read as birthPlace/nationality -- a surface difficulty; --exclude-place-predicate leaves them out.
    no_place = {"http://dbpedia.org/ontology/" + n for n in args.exclude_place_predicate}
    place_ok = dbo_only if not no_place else (lambda iri: iri not in no_place and (dbo_only is None or dbo_only(iri)))
    pool = [
        RestrictAnswerType(provider),
        AddTemporalCondition(provider, predicate_ok=dbo_only),
        AddSpatialCondition(provider, place_class=SPATIAL_ANCHOR, predicate_ok=place_ok),
        AddOccupationCondition(provider, person_class=gb.PERSON_CLASS, occupation_class=gb.OCCUPATION_CLASS,
                               predicate_ok=dbo_only, reuse_predicate=not args.any_namespace),
        AddSuperlativeCondition(provider, excluded_predicates=gb.SUPERLATIVE_EXCLUDED, predicate_ok=dbo_only),
    ] + ([CountAnswers()] if "Count" in args.extra else []) \
      + ([DescribeEntityViaRelation(provider)] if "D2" in args.extra else []) \
      + ([GeneralizePlace(provider, links=(ast.IRI(text=gb.DBO + "country", kind="full"),))]
         if "PlaceGeneralization" in args.extra else []) \
      + ([AddMultiValueCondition(tuple(tx.MULTI_VALUE_LEXICON))] if "MultiValue" in args.extra else []) \
      + ([SecondSuperlative(provider, excluded_predicates=gb.SUPERLATIVE_EXCLUDED,  # dates only: years tie
                            predicate_ok=lambda iri: iri in (gb.DBO + "birthDate", gb.DBO + "deathDate"))]
         if "Superlative2" in args.extra else []) \
      + ([RelativeDateCondition(provider, predicate_ok=lambda iri: iri in tx.RELATIVE_EVENT_LEXICON)]
         if "RelativeDate" in args.extra else []) \
      + ([ResolveEntityViaNestedQuery(provider)] if "D1" in args.extra else []) \
      + ([ExactAnswers()] if "Exact" in args.extra else []) \
      + ([AddSameValueCondition(tuple(tx.SAME_VALUE_LEXICON))] if "SameValue" in args.extra else []) \
      + ([AddDecadeCondition(provider, predicate_ok=lambda iri: iri in tx.DECADE_LEXICON)]
         if "Decade" in args.extra else []) \
      + ([DescribeTwice(provider, relation_ok=lambda iri: iri in GEO_RELATIONS)]  # "the capital of the movement of X"
         if "D2x2" in args.extra else []) \
      + ([AddAgeCondition(provider, predicate_ok=lambda iri: iri in (gb.DBO + "birthDate", gb.DBO + "deathDate"))]
         if "Age" in args.extra else []) \
      + ([AddMultiValueCondition(tuple(tx.MULTI_VALUE_LEXICON), k=3)] if "MultiValue3" in args.extra else []) \
      + ([ThirdSuperlative(provider, excluded_predicates=gb.SUPERLATIVE_EXCLUDED,
                           predicate_ok=lambda iri: iri in (gb.DBO + "birthDate", gb.DBO + "deathDate"))]
         if "Superlative3" in args.extra else []) \
      + ([AliveWhenDied(provider, predicate_ok=lambda iri: iri in (gb.DBO + "birthDate", gb.DBO + "deathDate"))]
         if "Alive" in args.extra else []) \
      + ([ExactlyValues(tuple(tx.MULTI_VALUE_LEXICON), ns=(2, 3))] if "Exactly" in args.extra else []) \
      + ([MostValues(tuple(tx.MULTI_VALUE_LEXICON))] if "Most" in args.extra else [])

    labels: dict[str, str] = {}
    trimmed: dict[str, str] = {}  # IRI -> the part `strip_disambiguator` removed from its label
    misses: set[str] = set()  # the lexicon entries the current base query's mutants lacked
    head: list[str | None] = [None]  # the current base query's `untyped_head_of`

    def untyped_head_of(answers: frozenset) -> tuple[str, str | None] | None:
        return head_of_answers(provider, answers)

    def label_of(term: ast.Term) -> str:
        if isinstance(term, ast.Literal_):
            return term.value
        full = term.text if term.kind == "full" else gb.DBR + term.text.split(":", 1)[1]
        if full not in labels:
            rows = provider._select(
                f"SELECT DISTINCT ?l WHERE {{ <{full}> <http://www.w3.org/2000/01/rdf-schema#label> ?l ."
                f" FILTER(lang(?l) = \"en\") }}"
            )
            labels[full], removed = question_label(full, [r["l"]["value"] for r in rows], provider)
            if removed:
                trimmed[full] = removed
        return labels[full]

    def label_notes(query_text: str) -> list[str]:
        """A note per entity of `query_text` whose label lost a part
        (`strip_disambiguator`), so a reader knows the question shortens it."""

        found = {full or gb.DBR + short for full, short in _RESOURCE_RE.findall(query_text)}
        return [f"label of <{iri}> shortened to {labels[iri]!r}: removed {trimmed[iri]!r}"
                for iri in sorted(found) if iri in trimmed]

    def question(query: ast.Query) -> str | None:
        """The question, or `None` if it can't be built or leaves out a
        value of the query (`unfaithful`)."""

        try:
            plain = {None: False, "and": True}.get(args.plain, args.plain)
            text = tx.textualize(query, ANSWER, provider, label_of, untyped_head=head[0], plain=plain)
        except Exception as exc:
            if str(exc).startswith("no ") and "LEXICON" in str(exc):
                misses.add(str(exc))
            return None
        missing = unfaithful(serialize(query), text, label_of)
        typed = _CLASS_RE.search(serialize(query))
        if typed and typed.group(1) in missing:  # a Person subclass with no noun: "Who"
            misses.add(f"no CLASS_LEXICON entry for person class {gb.DBO + typed.group(1)!r}")
        return None if missing else text

    def answers(text: str) -> frozenset | None:
        result = cr.run(endpoint, text, cache)
        if result["error"] is not None:
            return None
        columns = result["columns"]
        # a `Count` query projects its count, not ?uri: its one value is the answer
        return frozenset(columns.get(ANSWER.name, next(iter(columns.values()), []) if len(columns) == 1 else []))

    def asked(query: ast.Query, text: str, total: int) -> tuple[str | None, str | None]:
        """The question of a level with `total` answers and the limited
        query it asks (`None` if not limited): with `--limit k`, a query
        with more than k answers (no Superlative) is asked with `LIMIT k`."""

        if args.limit and total > args.limit and not is_superlative(text):
            text = limited(text, args.limit)
            return question(parse(text)), text
        return question(query), None

    def verify(level: Level) -> str | None:
        """For a limited level: its limited query returns k answers and the
        check query accepts all of them. Why it fails, or `None`."""

        if level.limited_text is None:
            return None
        got = answers(level.limited_text)
        if got is None or len(got) != args.limit:
            return f"limited query: {None if got is None else len(got)} answers"
        accepted = answers(check_query(level.text, sorted(got)))
        if accepted != got:
            return f"check query accepted {None if accepted is None else len(accepted & got)} of {len(got)}"
        level.checked = tuple(sorted(got))
        return None

    mutants_run = [0]  # mutants run on DBpedia for the current base query (both searches)
    predicted = [0]  # mutants whose answer count `predict` asked for

    def predict(texts: list[str]) -> list[int | None]:
        """The answer counts of the mutants `texts`, `PREDICT_CHUNK` of them
        per query: a `UNION` of their groups, each tagged with its index
        (`BIND`), counted per tag. A Superlative's count is at most 1 (its
        `LIMIT 1`). `None` where the query failed. Every mutation adds a
        condition to the query, so a count says whether the mutant would be
        empty or unchanged without running it (2026-10-08 request:
        batch the mutant search)."""

        counts: list[int | None] = [None] * len(texts)

        def count(chunk: list[tuple[int, str]]) -> None:
            prologue = chunk[0][1][: chunk[0][1].upper().index("SELECT")]
            if any(t[: t.upper().index("SELECT")] != prologue for _, t in chunk):
                return
            if len(chunk) == 1:
                # One mutant, no tag: DBpedia answered `{ <group> BIND(0 AS ?k) }
                # GROUP BY ?k` for a group with `dbp:years` with "SQ200: index of
                # column in order by out of range" (2026-10-08).
                i, t = chunk[0]
                query = f"{prologue}SELECT (0 AS ?k) (COUNT(DISTINCT ?uri) AS ?n) WHERE {{ {split_query(t)[1]} }}"
            else:
                branches = " UNION ".join(f"{{ {split_query(t)[1]} BIND({i} AS ?k) }}" for i, t in chunk)
                query = f"{prologue}SELECT ?k (COUNT(DISTINCT ?uri) AS ?n) WHERE {{ {branches} }} GROUP BY ?k"
            try:
                rows = provider._select(query)
            except RuntimeError as exc:
                # DBpedia answered one chunk with HTTP 500 (2026-10-08): halves, down to one mutant.
                print(f"  predict, {len(chunk)} mutants: {exc}", file=sys.stderr, flush=True)
                if len(chunk) > 1:
                    count(chunk[: len(chunk) // 2])
                    count(chunk[len(chunk) // 2 :])
                return
            found = {int(r["k"]["value"]): int(r["n"]["value"]) for r in rows if "k" in r}
            if len(chunk) == 1:
                found = {chunk[0][0]: int(rows[0]["n"]["value"])} if rows else {}
            for i, t in chunk:
                n = found.get(i, 0)
                # a Superlative has at most one answer (LIMIT 1); the second place (OFFSET 1) needs two
                off = re.search(r"OFFSET\s+(\d+)\b", t, re.I)  # the n-th place (Superlative2/3) needs n answers
                counts[i] = (min(max(n - int(off.group(1)), 0), 1) if off else min(n, 1)) \
                    if is_superlative(t) else n

        indexed = list(enumerate(texts))
        for start in range(0, len(indexed), PREDICT_CHUNK):
            count(indexed[start : start + PREDICT_CHUNK])
        return counts

    def scored_mutants(current: Level) -> list[tuple]:
        """The mutants of `current` worth running, `((transformation, site,
        predicate, mutant, text, question), predicted count)`, best first:
        each parses, is phrased differently, and (by `predict`) is neither
        empty nor, without `--allow-unchanged`, unchanged (`AnswerType`:
        keeps at least `MIN_TYPE_SHARE` of the answers)."""

        provider.focus = focus_of(current.answers)
        candidates: list[tuple] = []  # (transformation, site, predicate, mutant, text, question)
        for t in pool:
            if args.only and step_name(t.name) not in args.only:
                continue
            # One superlative per query: `Superlative` itself skips a query with an
            # `ORDER BY`/`LIMIT`; this keeps that rule even if the mutation changes.
            if t.name == "Superlative" and any(s["transformation"] == t.name for s in current.chain):
                continue
            # With `--min-depth`, a Superlative only as the last step: its one
            # answer leaves the next steps nothing to change, and as the
            # commonest fresh step it took the second level of most chains
            # (2026-10-08: 0 of 35 base queries kept, 18 chains ending
            # "DateCondition -> Superlative").
            if t.name == "Superlative" and args.min_depth and len(current.chain) + 1 < args.max_depth:
                continue
            try:
                sites = t.applicable(current.query)
            except Exception as exc:  # a live schema query failed
                print(f"  {t.name}: {exc}", file=sys.stderr)
                continue
            for site in sites:
                if t.name == "D2" and resolve_iri(site.fact.predicate, current.query.prologue) not in tx.RELATION_NOUN_LEXICON:
                    continue  # a relation with no noun ("the X of Y") to phrase it
                predicate = getattr(getattr(site, "predicate", None), "text", None)
                # A second DateCondition on a predicate in the same direction only
                # narrows the first ("died before 2017-06-11, ... died before 2009",
                # 2026-10-08); the other direction makes a range and stays.
                # A date and a year of one event count as one predicate
                # ("died before 2017-06-11, ... died before 2009": deathDate, deathYear).
                event = lambda iri: iri and re.sub(r"(Date|Year)$", "", iri)  # noqa: E731
                if t.name == "C1" and any(event(s.get("predicate")) == event(predicate) and s["kind"] == site_kind(site)
                                          for s in current.chain if s["transformation"] == t.name):
                    continue
                # A value the query already names says nothing new ("military units
                # in the United States ..., and are located in the United States",
                # `dbo:country` and `dbo:location`, 2026-10-08).
                value = getattr(site, "place", None) or getattr(site, "occupation", None)
                if value is not None and t.name != "PlaceGeneralization" and (  # it widens the named place itself
                        value.text in current.text or gb._prefixed(value.text) in current.text):
                    continue
                mutant = t.apply(current.query, site)
                if not validate.parses(mutant):
                    continue
                text = serialize(mutant)
                if len(re.findall(r"\bMINUS\b", text)) > MAX_NEGATIVE:
                    continue
                q = question(mutant)
                if q is None or q == current.question:
                    continue
                candidates.append((t, site, predicate, mutant, text, q))
        # The answer counts of all candidates, a few queries for all of them
        # (`predict`): the ones that would come back empty, unchanged or
        # (`AnswerType`) with under `MIN_TYPE_SHARE` of the answers are never run.
        total = len(current.answers)
        scored = []
        for candidate, n in zip(candidates, predict([c[4] for c in candidates])):
            predicted[0] += 1
            if candidate[0].name == "Exactly":  # HAVING: the group's count says nothing, run it
                scored.append((candidate, None))
                continue
            if candidate[0].name == "Count":  # one number, always a new answer: no count to predict
                scored.append((candidate, 1))
                continue
            if candidate[0].name in ("D1", "D2", "D2x2", "Exact") and n:  # same answers by design ("the capital of Ghana")
                scored.append((candidate, n))
                continue
            if n is not None and (n == 0 or (not args.allow_unchanged and (
                    n == total or (candidate[0] is pool[0] and n < MIN_TYPE_SHARE * total)))):
                continue
            scored.append((candidate, n))
        used = Counter(s["transformation"] for s in current.chain)
        # Fresh transformations first, then the mutant that keeps most answers.
        scored.sort(key=lambda cn: (used[cn[0][0].name], -(cn[1] if cn[1] is not None else 0)))
        return scored

    def mutant_name(t, site) -> str:
        """The step name of a mutant: `PlaceCondition` splits into a country-valued property
        (`PlaceCondition`) and any other place (`LocationCondition`); by `property_range` on
        the current focus (the base query's answers with --siblings)."""

        name = step_name(t.name)
        if name == "PlaceCondition":
            r = provider.property_range(site.predicate)
            if not (isinstance(r, ClassRange) and provider.is_subclass_of(r.class_iri, COUNTRY_CLASS)):
                return "LocationCondition"
        return name

    def tied_top(text: str) -> bool:
        """`Most`: whether the top two counts of `GROUP BY ?uri ORDER BY DESC(COUNT(DISTINCT ?m))` are equal
        (or the check fails)."""
        m = re.search(r"COUNT\(DISTINCT (\?\w+)\)", text)
        prologue = text[: text.upper().index("SELECT")]
        check = (f"{prologue}SELECT ?uri (COUNT(DISTINCT {m.group(1)}) AS ?n) WHERE {{ {split_query(text)[1]} }} "
                 f"GROUP BY ?uri ORDER BY DESC(?n) LIMIT 2")
        try:
            rows = provider._select(check)
        except RuntimeError:
            return True
        ns = [int(r["n"]["value"]) for r in rows]
        return len(ns) == 2 and ns[0] == ns[1]

    def run_mutant(current: Level, candidate: tuple, n: int | None) -> Level | None:
        """The level `candidate` makes of `current`, run on DBpedia, or
        `None` if it fails the step rules (non-empty; changed answers and
        the `AnswerType` share unless `--allow-unchanged`; a phrased
        limited question and a passing check query with `--limit`)."""

        t, site, predicate, mutant, text, q = candidate
        total = len(current.answers)
        got = answers(text)
        if got is not None and n is not None and len(got) != n:
            print(f"  {step_name(t.name)}: predicted {n} answers, got {len(got)}", file=sys.stderr, flush=True)
        if not got:
            return None
        if t.name == "Most" and tied_top(text):  # a tie for the first place: no single answer (2026-11-12)
            print("  Most: tie for the first place", file=sys.stderr, flush=True)
            return None
        if not args.allow_unchanged and t.name not in ("D1", "D2", "D2x2", "Exact"):  # these keep the answers by design
            if got == current.answers:
                return None
            if t is pool[0] and len(got) < MIN_TYPE_SHARE * total:
                return None
        limited_text = None
        if args.limit and len(got) > args.limit and t.name != "Exact":  # Exact asks for all the answers
            q, limited_text = asked(mutant, text, len(got))
            if q is None or q == current.question:
                return None
        step = {"transformation": t.name, "name": mutant_name(t, site), "kind": site_kind(site),
                "predicate": predicate, "answers": len(got), "changed": got != current.answers}
        nxt = Level(current.chain + (step,), mutant, text, q, got, limited_text=limited_text)
        if (why := verify(nxt)) is not None:
            print(f"  {nxt.chain[-1]['name']}: {why}", file=sys.stderr, flush=True)
            return None
        return nxt

    def siblings(base: Level) -> list[Level]:
        """`--siblings`: `base` and its one-step mutants (complexity-5), at
        most `--per-kind` per transformation and kind, best first, at most
        `BUDGET` run."""

        kept, per_kind, run = [base], Counter(), 0
        # --require (2026-11-07): ask DBpedia first whether T applies at all (its sites on the base
        # query's answers); a base query without one costs no scoring of the other mutants.
        for t in pool:
            if step_name(t.name) in args.require:
                provider.focus = focus_of(base.answers)
                try:
                    sites = t.applicable(base.query)
                except Exception as exc:  # a live schema query failed: no site
                    print(f"  {t.name}: {exc}", file=sys.stderr)
                    sites = []
                if not sites:
                    print(f"  no {step_name(t.name)} site", file=sys.stderr, flush=True)
                    return kept
        for candidate, n in scored_mutants(base):
            key = (mutant_name(candidate[0], candidate[1]), site_kind(candidate[1]))
            # --per-mutation (2026-11-22): the quota per mutation = class + predicate, not per class
            pkey = key + ((candidate[2] or "-"),) if args.per_mutation else key
            if per_kind[pkey] >= args.per_kind:
                continue
            if args.kinds and f"{key[0]}:{key[1]}" not in args.kinds:  # --kinds: only these one-step kinds
                continue
            if f"{key[0]}:{key[1]}" in args.exclude_kinds:  # --exclude-kinds: never these
                continue
            if run == args.budget:
                break
            run += 1
            if (nxt := run_mutant(base, candidate, n)) is not None:
                per_kind[pkey] += 1
                kept.append(nxt)
        mutants_run[0] += run
        print(f"  {len(kept) - 1} siblings, {run} mutants run, {predicted[0]} predicted", file=sys.stderr, flush=True)
        return kept

    def search(base: Level) -> list[Level]:
        budget = [BUDGET]
        best = [[base]]

        def extend(levels: list[Level]) -> bool:
            if len(levels) > len(best[0]):
                best[0] = levels
            if len(levels) == args.max_depth + 1:
                return True
            current = levels[-1]
            scored = scored_mutants(current)
            tried = 0
            for candidate, n in scored:
                if tried == args.branch or budget[0] <= 0:
                    break
                budget[0] -= 1
                if (nxt := run_mutant(current, candidate, n)) is None:
                    continue
                tried += 1
                if extend(levels + [nxt]):
                    return True
            return False

        extend([base])
        mutants_run[0] += BUDGET - budget[0]
        print(f"  depth {len(best[0]) - 1}, {BUDGET - budget[0]} mutants run, {predicted[0]} predicted",
              file=sys.stderr, flush=True)
        return best[0]

    def typed_base(base: Level) -> Level | None:
        """`base` with the `AnswerType` class that keeps all its answers."""

        provider.focus = focus_of(base.answers)
        provider.type_mode = "cover"
        try:
            sites = pool[0].applicable(base.query)
        except Exception:
            return None
        finally:
            provider.type_mode = "split"
        for site in sites:
            mutant = pool[0].apply(base.query, site)
            text = serialize(mutant)
            if answers(text) != base.answers:
                continue
            q, limited_text = asked(mutant, text, len(base.answers))
            typed = Level((), mutant, text, q, base.answers, limited_text=limited_text)
            if q is not None and verify(typed) is None:
                return typed
        return None

    def list_scores(text: str, generated: str, gold: frozenset, columns: dict[str, list[str]], failed: bool) -> dict:
        """The scores of an answer to a list question ("Name a few ..."): it
        is wrong if the `generated` query has no `LIMIT` (no check query is
        run; `no_limit`), else right if it has more than one answer and the check query of
        `text` accepts all of them (2026-10-08 decision); `f1` and
        `recall` are 1 or 0, `precision` the accepted share. The best
        column wins. `check_agrees` compares the check query's verdict with
        the gold set (all answers of `text`, known here)."""

        best = {"column": None, "precision": 0.0, "recall": 0.0, "f1": 0.0, "returned": 0, "accepted": 0}
        if failed:
            return best
        # The question asks for few answers: a query without a top-level
        # `LIMIT` is wrong, unchecked (2026-10-08 decision).
        try:
            tail = split_query(generated)[2]
        except ValueError:
            tail = generated
        if not re.search(r"\bLIMIT\s+\d+", tail, re.I):
            return {**best, "no_limit": True}
        # The best column; a wrong answer keeps its counts ("returned 10,
        # accepted 0", not "0 of 0").
        chosen: dict | None = None
        for name, values in (columns or {"": []}).items():
            returned = set(values)
            iris = sorted(v for v in returned if v.startswith(("http://", "https://")))
            accepted: set[str] = set()
            check_failed = False  # a check query failed: its candidates count as rejected
            for i in range(0, len(iris), VALUES_CHUNK):
                got = answers(check_query(text, iris[i : i + VALUES_CHUNK]))
                check_failed |= got is None
                accepted |= got or set()
            ok = len(returned) > 1 and accepted == returned
            entry = {"column": name or None, "precision": len(accepted) / len(returned) if returned else 0.0,
                     "recall": float(ok), "f1": float(ok), "returned": len(returned), "accepted": len(accepted),
                     "check_agrees": accepted == returned & gold, "check_failed": check_failed}
            if chosen is None or (entry["f1"], entry["precision"], entry["returned"]) > (
                    chosen["f1"], chosen["precision"], chosen["returned"]):
                chosen = entry
        return chosen or best

    def generate(row: dict, gold: frozenset, check_text: str | None = None) -> None:
        """The LLM's query for `row`'s question and its scores: against
        `gold`, or for a limited level (`check_text`, the unlimited query)
        by `list_scores`."""

        prompt = kq.PROMPT.format(question=row["question"], answer_form=kq.ANSWER_FORM)
        started = time.monotonic()
        # llama-server may be loading the model, or its model process may
        # have died ("CUDA error: an illegal memory access", 2026-10-03):
        # retry, the router restarts it.
        for attempt in range(5):
            try:
                raw, error = chat(args.model, prompt, json_mode=False, timeout=1800), None
                break
            except LLMError as exc:
                raw, error = "", str(exc)
                print(f"  llm, attempt {attempt + 1}: {exc}", file=sys.stderr, flush=True)
                time.sleep(30 * (attempt + 1))
        sparql = kq.extract_sparql(raw) if raw else ""
        row.update(model=args.model, raw=raw, generated_query=sparql, llm_seconds=round(time.monotonic() - started, 1),
                   llm_error=error)
        if not sparql:
            result, repairs, prepared = {"error": error or "no query", "rows": 0, "columns": {}}, [], ""
        else:
            prepared, repairs = cr.prepare(sparql)
            result = cr.run(endpoint, prepared, cache)
        failed = result["error"] is not None
        row.update(prepared_query=prepared, repairs=repairs, generated=result,
                   **(list_scores(check_text, prepared, gold, result["columns"], failed) if check_text is not None
                      else cr.scores(set(gold), result["columns"], failed)))

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    bases_path, levels_path = out / "bases.jsonl", out / "levels.jsonl"
    done: set = set()
    if bases_path.exists():
        for line in jsonl_lines(bases_path):
            entry = json.loads(line)
            done.add((entry["predicate"], entry["object"]))
    if levels_path.exists():  # drop the levels of a base query interrupted before its `bases.jsonl` row
        finished = {json.loads(line)["id"] for line in jsonl_lines(bases_path)} if bases_path.exists() else set()
        kept = [line for line in jsonl_lines(levels_path) if json.loads(line)["base_id"] in finished]
        levels_path.write_text("".join(line + "\n" for line in kept))

    def chain_names(levels: list[Level]) -> list[str]:
        """The steps of a chain, or with `--siblings` the step of each sibling."""
        steps = [lv.chain[-1] for lv in levels[1:]] if args.siblings else levels[-1].chain
        return [f"{s['name']}:{s['kind']}" for s in steps]

    def level_of(row: dict) -> Level:
        return Level(tuple(row["chain"]), parse(row["query"]), row["query"], row["question"],
                     frozenset(row["gold"]), limited_text=row.get("limited_query"),
                     checked=tuple(row.get("checked", ())))

    def pairs(src: Path) -> int:
        """`--pairs SRC` (complexity-5 phase 2, 2026-11-03): for each kept
        base query of SRC (a `--siblings` run), its base query and siblings
        as they are, and two-step mutants: each sibling A (no Superlative)
        with one more step B that passes the step rules. One pair per
        unordered pair of step types {A, B} (name:kind) per base query; a B
        that a sibling of the same base query already took (same name, kind
        and predicate) is tried first (`second_is_sibling`), so h(AB) can be
        set against h(A) and h(B) of the same base query. `--exclude-pair A+B`
        (2026-11-04): no pairs of these step names (their candidates do not
        count against the budget). Ids
        `<base>__p<k>`, `parent` the id of A. Touches `STOP` when done."""

        src_rows = [json.loads(line) for line in jsonl_lines(src / "levels.jsonl")]
        src_bases = [json.loads(line) for line in jsonl_lines(src / "bases.jsonl")]
        finished = {json.loads(line)["id"] for line in jsonl_lines(bases_path)} if bases_path.exists() else set()
        for entry in src_bases:
            base_id = entry["id"]
            if "depth" not in entry or "skipped" in entry or base_id in finished:
                continue
            if (out / "STOP").exists():
                print("STOP found, stopping", flush=True)
                return 0
            started = time.monotonic()
            mutants_run[0] = predicted[0] = 0
            misses.clear()
            head[0] = entry.get("head")
            rows = [r for r in src_rows if r["base_id"] == base_id]
            step_of = lambda s: (s["name"], s["kind"])  # noqa: E731
            excluded = {tuple(x.split("+", 1)) for x in args.exclude_pair}
            excluded |= {(b, a) for a, b in excluded}
            allowed = set(args.pair_kinds)
            sibling_steps = {(s["name"], s["kind"], s["predicate"]) for r in rows if r["mutation_count"] == 1
                             for s in r["chain"][-1:]}
            taken: set = set()
            made: list[tuple[dict, Level, bool]] = []
            first_rows = [r for r in rows if r["mutation_count"] == 1]
            random.Random(base_id).shuffle(first_rows)  # --pair-max: not always the same first steps
            for row in first_rows:
                if args.pair_max and len(made) >= args.pair_max:
                    break
                if row["mutation_count"] != 1 or row["chain"][-1]["name"] == "Superlative":
                    continue
                ta = step_of(row["chain"][-1])
                if allowed and f"{ta[0]}:{ta[1]}" not in allowed:
                    continue
                # --pair-max (2026-11-23): at most 3 pairs whose first step has this name:kind, so the pairs of a
                # base spread over the first steps (birthplace__odesa: 60 pairs, all Exactly:3 + B)
                if args.pair_max and sum(1 for a, _, _ in made if step_of(a["chain"][-1]) == ta) >= 3:
                    continue
                first = level_of(row)
                scored = scored_mutants(first)
                key_of = lambda c: (step_name(c[0].name), site_kind(c[1]))  # noqa: E731
                # A second step the base query has as a sibling first (stable sort).
                scored.sort(key=lambda cn: (*key_of(cn[0]), cn[0][2]) not in sibling_steps)
                run = 0
                for candidate, n in scored:
                    tb = key_of(candidate)
                    if allowed:  # by the reported name (PlaceCondition on a non-country property: LocationCondition)
                        tb = (mutant_name(candidate[0], candidate[1]), tb[1])
                        if f"{tb[0]}:{tb[1]}" not in allowed:
                            continue
                    pair_key = tuple(sorted((ta, tb)))
                    if pair_key in taken or (ta[0], tb[0]) in excluded:
                        continue
                    if run == args.pair_budget or (args.pair_max and len(made) >= args.pair_max) or (
                            args.pair_max and sum(1 for a, _, _ in made if step_of(a["chain"][-1]) == ta) >= 3):
                        break
                    run += 1
                    if (nxt := run_mutant(first, candidate, n)) is not None:
                        taken.add(pair_key)
                        made.append((row, nxt, (*tb, candidate[2]) in sibling_steps))
                mutants_run[0] += run
            entry_out = {k: entry[k] for k in ("id", "predicate", "object", "head", "base_class", "answers")}
            entry_out.update(source=str(src), siblings=entry["chain"],
                             pairs=[f"{a['chain'][-1]['name']}:{a['chain'][-1]['kind']} + "
                                    f"{lv.chain[-1]['name']}:{lv.chain[-1]['kind']}" for a, lv, _ in made],
                             seconds=round(time.monotonic() - started, 1), mutants_run=mutants_run[0],
                             mutants_predicted=predicted[0], lexicon=rev, lexicon_misses=sorted(misses))
            if not made:
                entry_out["skipped"] = "no pairs"
            else:
                entry_out["depth"] = 2
                with levels_path.open("a") as f:
                    for row in rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    for k, (parent, lv, second_is_sibling) in enumerate(made):
                        new = {key: parent[key] for key in ("base_id", "predicate", "base_class", "fixed")}
                        new.update(id=f"{base_id}__p{k + 1}", parent=parent["id"], second_is_sibling=second_is_sibling,
                                   lexicon=rev, mutation_count=2, chain=list(lv.chain), query=lv.text,
                                   question=lv.question, gold_count=len(lv.answers), gold=sorted(lv.answers))
                        if lv.limited_text is not None:
                            new.update(limited_query=lv.limited_text, checked=list(lv.checked),
                                       check_query=check_query(lv.text, ["$CANDIDATES"]).replace(
                                           "<$CANDIDATES>", "$CANDIDATES"))
                        if label_notes(lv.text):
                            new["label_notes"] = label_notes(lv.text)
                        f.write(json.dumps(new, ensure_ascii=False) + "\n")
            with bases_path.open("a") as f:
                f.write(json.dumps(entry_out, ensure_ascii=False) + "\n")
            print(f"{base_id}: {len(made)} pairs [{' | '.join(entry_out['pairs'])}], "
                  f"{mutants_run[0]} mutants run, {entry_out['seconds']} s", flush=True)
        (out / "STOP").touch()
        print("all base queries done", flush=True)
        return 0

    kept_entries = [b for b in map(json.loads, jsonl_lines(bases_path))
                    if "depth" in b and "skipped" not in b] if bases_path.exists() else []
    kept_bases = len(kept_entries)
    kept_subject = [sum(1 for b in kept_entries if b["predicate"].startswith("^"))]
    if args.subject_quota:
        if not args.subject_bases:
            parser.error("--subject-quota needs --subject-bases")
        print(f"{kept_subject[0]} fixed-subject base queries kept, quota {args.subject_quota}", flush=True)
    prefer = (lambda: kept_subject[0] < args.subject_quota) if args.subject_quota else None
    rev = lexicon_rev()
    if args.pairs:
        return pairs(args.pairs)
    full = lambda term: term if term.startswith("http") else (  # noqa: E731
        (gb.DBO if term.startswith("dbo:") else gb.DBR) + term.split(":", 1)[1])
    # "^P=S": a fixed subject (`<S> P ?uri`), kept as the predicate "^P".
    given = [(("^" if pair.startswith("^") else "") + full(pair.lstrip("^").split("=", 1)[0]),
              full(pair.split("=", 1)[1])) for pair in args.bases or []]
    for predicate, obj in ([po for po in given if po not in done] if given else Candidates(provider, done, args.subject_bases, prefer)):
        if (out / "STOP").exists():
            print("STOP found, stopping", flush=True)
            break
        if args.target and kept_bases >= args.target:
            print(f"{kept_bases} base queries kept, target reached", flush=True)
            (out / "STOP").touch()
            break
        if args.reload_lexicon and lexicon_rev() != rev:
            try:
                importlib.reload(tx)
                rev = lexicon_rev()
                print(f"textualize reloaded, lexicon {rev}", file=sys.stderr, flush=True)
            except Exception as exc:  # a half-written edit: keep the loaded lexicon
                print(f"textualize reload failed: {exc}", file=sys.stderr, flush=True)
        misses.clear()
        # A predicate "^P": the base query has a fixed subject, `<obj> P ?uri`
        # (`Candidates` with `--subject-bases`, or `--bases ^P=S`).
        inverse = predicate.startswith("^")
        p_short, o_short = gb._prefixed(predicate.lstrip("^")), gb._prefixed(obj)
        base_id = (gb._local_slug(o_short) + "__" + gb._local_slug(p_short) if inverse
                   else gb._local_slug(p_short) + "__" + gb._local_slug(o_short))
        pattern = f"{o_short} {p_short} ?uri ." if inverse else f"?uri {p_short} {o_short} ."
        text = f"PREFIX dbo: <{gb.DBO}>\nPREFIX dbr: <{gb.DBR}>\nSELECT ?uri WHERE {{ {pattern} }}"
        entry = {"id": base_id, "predicate": predicate, "object": obj, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        started = time.monotonic()
        base_answers = answers(text)
        if not inverse and predicate in TYPED_OBJECT_PREDICATES and not provider._ask(
                f"ASK {{ <{obj}> a ?t . FILTER(?t != <http://www.w3.org/2002/07/owl#Thing>) }}"):
            base_answers = frozenset()  # skipped below as "0 answers"
            entry["skipped_object"] = "untyped object"
        # DBpedia returns at most 10000 rows: a larger answer set would be cut.
        ok = base_answers is not None and MIN_BASE <= len(base_answers) <= min(args.max_base, 9999)
        if ok and inverse and not all(a.startswith("http") for a in base_answers):
            ok = False  # literal objects: no mutation applies to them
        found = untyped_head_of(base_answers) if ok else None
        head[0], base_class = found if found else (None, None)
        if base_class is not None:
            text = (f"PREFIX dbo: <{gb.DBO}>\nPREFIX dbr: <{gb.DBR}>\n"
                    + (f"SELECT ?uri WHERE {{ ?uri a <{base_class}> . {pattern} }}" if inverse
                       else f"SELECT ?uri WHERE {{ ?uri a <{base_class}> ; {p_short} {o_short} . }}"))
            # A majority class (`head_of_answers`) drops the answers without
            # it: the gold set is the typed query's (`dbr:Boo_&_Gotti`, a duo
            # born in Chicago, is no `dbo:Person`; 2026-10-08).
            base_answers = answers(text)
            ok = bool(base_answers)
        wrong_class = ok and args.answer_class is not None and not (base_class and provider.is_subclass_of(
            ast.IRI(kind="full", text=base_class), ast.IRI(kind="full", text=gb.DBO + args.answer_class)))
        if wrong_class:
            ok = False
        q, limited_text = asked(parse(text), text, len(base_answers)) if ok and head[0] is not None else (None, None)
        base = Level((), parse(text), text, q, base_answers, limited_text=limited_text) if q is not None else None
        why = verify(base) if base is not None else None
        if base_answers is None:
            entry["skipped"] = "query failed"
        elif wrong_class:
            entry["skipped"] = f"answer class not {args.answer_class}"
        elif not ok:
            entry["skipped"] = f"{len(base_answers)} answers"
        elif head[0] is None:
            entry["skipped"] = "no answer class"
        elif q is None:
            entry["skipped"] = "no question"
        elif why is not None:
            entry["skipped"] = why
        entry["head"] = head[0]
        entry["base_class"] = base_class and base_class[len(gb.DBO):]
        if "skipped" in entry:
            if misses:
                entry["lexicon_misses"] = sorted(misses)
            with bases_path.open("a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            continue

        print(f"{base_id}: {len(base_answers)} answers", file=sys.stderr, flush=True)
        mutants_run[0] = predicted[0] = 0
        provider.focus = []
        grow = siblings if args.siblings else search
        chain = grow(base)
        base_class = entry["base_class"]
        if len(chain) == 1 and not args.allow_unchanged and (typed := typed_base(chain[0])) is not None:
            base_class = typed.query and site_kind_of(typed.query)
            chain = grow(typed)
        provider.focus = []
        missing = [t for t in args.require  # by transformation: PlaceCondition also covers LocationCondition
                   if not any(lv.chain and step_name(lv.chain[-1]["transformation"]) == t for lv in chain[1:])]
        if args.siblings and missing:
            entry.update(answers=len(base_answers), base_class=base_class, depth=len(chain) - 1,
                         chain=chain_names(chain), skipped=f"no {' '.join(missing)}",
                         seconds=round(time.monotonic() - started, 1), mutants_run=mutants_run[0],
                         mutants_predicted=predicted[0], lexicon=rev, lexicon_misses=sorted(misses))
            with bases_path.open("a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(f"{base_id}: {len(base_answers)} answers, no {' '.join(missing)}, dropped", flush=True)
            continue
        if len(chain) - 1 < args.min_depth:
            entry.update(answers=len(base_answers), base_class=base_class, depth=len(chain) - 1,
                         chain=chain_names(chain),
                         skipped=f"depth {len(chain) - 1} < {args.min_depth}",
                         seconds=round(time.monotonic() - started, 1), mutants_run=mutants_run[0], mutants_predicted=predicted[0], lexicon=rev,
                         lexicon_misses=sorted(misses))
            with bases_path.open("a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(f"{base_id}: {len(base_answers)} answers, depth {len(chain) - 1}, dropped", flush=True)
            continue
        kept_bases += 1
        if inverse:
            kept_subject[0] += 1
            if args.subject_quota and kept_subject[0] == args.subject_quota:
                print(f"{kept_subject[0]} fixed-subject base queries kept, quota reached", flush=True)
        for k, lv in enumerate(chain):
            # `--siblings`: level k > 0 is the k-th one-step mutant of the base query.
            row = {"id": f"{base_id}__{'s' if args.siblings and k else 'm'}{k}", "base_id": base_id,
                   "predicate": p_short, "base_class": base_class,
                   "fixed": "subject" if inverse else "object",
                   "lexicon": rev, "mutation_count": len(lv.chain),
                   "chain": list(lv.chain), "query": lv.text, "question": lv.question,
                   "gold_count": len(lv.answers), "gold": sorted(lv.answers)}
            if lv.limited_text is not None:
                row.update(limited_query=lv.limited_text, checked=list(lv.checked),
                           check_query=check_query(lv.text, ["$CANDIDATES"]).replace("<$CANDIDATES>", "$CANDIDATES"))
            if label_notes(lv.text):
                row["label_notes"] = label_notes(lv.text)
            if not args.no_ask:
                generate(row, lv.answers, lv.text if lv.limited_text is not None else None)
            with levels_path.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        entry.update(answers=len(base_answers), base_class=base_class, depth=len(chain) - 1,
                     chain=chain_names(chain),
                     seconds=round(time.monotonic() - started, 1), mutants_run=mutants_run[0], mutants_predicted=predicted[0], lexicon=rev,
                         lexicon_misses=sorted(misses))
        with bases_path.open("a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"{base_id}: {len(base_answers)} answers, depth {len(chain) - 1}"
              f" [{(' | ' if args.siblings else ' -> ').join(entry['chain'])}]"
              + ("" if args.no_ask else ", F1 " + " ".join(
                  f"{json.loads(l)['f1']:.2f}" for l in jsonl_lines(levels_path)[-len(chain):])),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
