"""A `SchemaProvider` backed by a live SPARQL endpoint (common/docs/PLAN.md
phase 4): every method is one SPARQL query sent over HTTP, instead of a
lookup in a local `rdflib.Graph` (`RdflibSchemaProvider`).

Standard library only (`urllib`), no `rdflib`. The class itself is
KG-agnostic; everything KG-specific lives in an `EndpointProfile`, and two
profiles ship with it: `DBPEDIA` (https://dbpedia.org/sparql) and `WIKIDATA`
(https://query.wikidata.org/sparql), with the factories
`dbpedia_schema_provider()` / `wikidata_schema_provider()`.

What the profile carries, and why a live KG needs it where the local mirrors
didn't:

- the typing vocabulary: `rdf:type`/`rdfs:subClassOf` on DBpedia,
  `wdt:P31`/`wdt:P279` on Wikidata;
- which predicates count as facts at all: a live entity has hundreds of
  triples, most of them bookkeeping (`dbo:wikiPageWikiLink`,
  `dbo:wikiPageID`, Wikidata external identifiers, `rdf:type` to YAGO/UMBEL
  classes). The mirrors only ever held hand-picked facts, so
  `RdflibSchemaProvider` has no such filter;
- which class namespace `property_range` should report (`dbo:City`, not
  `owl:Thing`), so `is_subclass_of(range, dbo:Place)` means something;
- the prefixes a prefixed `ast.IRI` is resolved with (`dbo:`, `res:`, ...).

Every type-wide question (`properties_of_type`, `alternate_predicates`)
looks at a bounded sample of subjects, not the whole class: `dbo:Person`
or `wd:Q5` has millions of instances, and a full scan times out. Every
per-entity list is capped too (`max_facts`). Results are cached per
provider instance by query text, and the transport is throttled and
retried, since the transformations ask the same questions many times.

Besides the `SchemaProvider` methods, `query(text)` runs any query and
returns rows the way `rdflib`'s result does (a list of bindings for
`SELECT`, `[bool]` for `ASK`), so the provider also fits
`sparql_mutate.validate`'s `.query(str)` graph shape.

Known limits (live runs, 2026-09-25): candidate facts from a live KG are
noisier than the mirror's hand-picked ones -- DBpedia has intermediate
nodes such as `dbr:Erik_Biering__MilitaryService__1`, Wikidata has property
entities (`wd:P1948`) as subjects of `wdt:` triples. Every such fact still
goes through `resolves_uniquely`, so `D1`/`D2` stay correct, just less
natural. And since the transformations only look at the first dozen
candidates, a good description ("the capital of Germany" for Berlin) can
lose out to a rarer, odder one.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Literal, Mapping

from sparql_common import ast_nodes as ast

from .schema_provider import (
    ClassRange,
    Fact,
    IncomingFact,
    LiteralRange,
    PropertyRange,
    SchemaProvider,
)

RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
RDFS_SUBCLASS_OF = "http://www.w3.org/2000/01/rdf-schema#subClassOf"
OWL_CLASS = "http://www.w3.org/2002/07/owl#Class"
RDFS_CLASS = "http://www.w3.org/2000/01/rdf-schema#Class"
XSD_STRING = "http://www.w3.org/2001/XMLSchema#string"

#: `(endpoint_url, query_text) -> SPARQL 1.1 JSON results document`.
Transport = Callable[[str, str], dict]


@dataclass(frozen=True)
class EndpointProfile:
    """Everything KG-specific `SparqlEndpointSchemaProvider` needs. All IRIs
    are full IRI strings.

    `predicate_namespaces`: a predicate is a fact only if it starts with one
    of these, or is `type_predicate` with an object in `class_namespaces`.
    `excluded_predicate_prefixes`: then dropped if it starts with one of
    these (a single predicate is just a full-IRI prefix of itself).
    `predicate_constraint`: optional extra SPARQL group-pattern text about
    `{p}` (the predicate variable), e.g. Wikidata's "not an external
    identifier" check. `class_marker_types`: types that mark a resource as a
    class outright (`owl:Class`); empty on Wikidata, which has none.
    `incoming_by_predicate`: how `incoming_properties` gathers facts (see
    there) -- only for endpoints where `SELECT DISTINCT ?p` over a popular
    entity's incoming triples is fast.
    `min_call_interval`: the least number of seconds between two calls the
    provider's transport may make to this endpoint; the provider raises a
    throttled transport's own `min_interval` to it, never lowers it."""

    name: str
    endpoint_url: str
    prefixes: Mapping[str, str]
    type_predicate: str
    subclass_predicate: str
    predicate_namespaces: tuple[str, ...]
    class_namespaces: tuple[str, ...]
    excluded_predicate_prefixes: tuple[str, ...] = ()
    predicate_constraint: str = ""
    class_marker_types: tuple[str, ...] = ()
    languages: tuple[str, ...] = ("en",)
    incoming_by_predicate: bool = False
    min_call_interval: float = 0.0


_DBO = "http://dbpedia.org/ontology/"
_DBR = "http://dbpedia.org/resource/"
_DBP = "http://dbpedia.org/property/"

_COMMON_PREFIXES = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "foaf": "http://xmlns.com/foaf/0.1/",
    "dct": "http://purl.org/dc/terms/",
}

DBPEDIA = EndpointProfile(
    name="dbpedia",
    endpoint_url="https://dbpedia.org/sparql",
    # `res:`/`onto:`/`prop:` are QALD-9-plus's own aliases for `dbr:`/`dbo:`/`dbp:`.
    prefixes={
        **_COMMON_PREFIXES,
        "dbo": _DBO,
        "onto": _DBO,
        "dbr": _DBR,
        "res": _DBR,
        "dbp": _DBP,
        "prop": _DBP,
        "dbc": "http://dbpedia.org/resource/Category:",
        "yago": "http://dbpedia.org/class/yago/",
    },
    type_predicate=RDF_TYPE,
    subclass_predicate=RDFS_SUBCLASS_OF,
    predicate_namespaces=(_DBO,),
    class_namespaces=(_DBO,),
    excluded_predicate_prefixes=(
        _DBO + "wikiPage",
        _DBO + "abstract",
        _DBO + "thumbnail",
    ),
    class_marker_types=(OWL_CLASS, RDFS_CLASS),
    incoming_by_predicate=True,
)

_WD = "http://www.wikidata.org/entity/"
_WDT = "http://www.wikidata.org/prop/direct/"

WIKIDATA = EndpointProfile(
    name="wikidata",
    endpoint_url="https://query.wikidata.org/sparql",
    prefixes={
        **_COMMON_PREFIXES,
        "wd": _WD,
        "wdt": _WDT,
        "p": "http://www.wikidata.org/prop/",
        "ps": "http://www.wikidata.org/prop/statement/",
        "pq": "http://www.wikidata.org/prop/qualifier/",
        "wikibase": "http://wikiba.se/ontology#",
        "schema": "http://schema.org/",
    },
    type_predicate=_WDT + "P31",
    subclass_predicate=_WDT + "P279",
    # Direct ("truthy") claims only: `p:`/`ps:` statement nodes are IRIs
    # too, but they are reification, not facts about the entity.
    predicate_namespaces=(_WDT,),
    class_namespaces=(_WD,),
    # An external identifier (VIAF, GND, ...) names the entity back rather
    # than saying anything about it -- same reason `D1` drops labels; a
    # Commons file or a URL (an image, a video, the official website) is
    # no fact to describe an entity by either.
    predicate_constraint=(
        "FILTER NOT EXISTS { ?_prop <http://wikiba.se/ontology#directClaim> {p} ;"
        " <http://wikiba.se/ontology#propertyType> ?_type ."
        " FILTER(?_type IN (<http://wikiba.se/ontology#ExternalId>,"
        " <http://wikiba.se/ontology#CommonsMedia>, <http://wikiba.se/ontology#Url>)) }"
    ),
    # WDQS is a shared public service; two seconds between calls at the
    # very least (decision, 2026-10-04).
    min_call_interval=2.0,
)


#: Longer URL-encoded queries go by `POST`. `GET` is the default because the
#: live DBpedia endpoint's front proxy answered long `POST`s with HTTP 405,
#: and a `GET` over about 7000 characters with 400 (2026-09-25) -- so the
#: provider keeps its own queries short (`_VALUES_CHUNK`, `_UNION_CHUNK`).
_MAX_GET_QUERY_LENGTH = 6000

#: Rows `distinguishing_properties` reads before `_round_robin` cuts them to
#: `max_facts`.
_OUTGOING_SAMPLE_SIZE = 500

#: Subjects per `VALUES` block in `SparqlEndpointSchemaProvider._predicates_of`.
_VALUES_CHUNK = 25

#: Predicates per `UNION` query in `incoming_properties`.
_UNION_CHUNK = 8


class HttpTransport:
    """Sends a query (`GET`, or `POST` if long) and returns the parsed JSON
    results.
    Throttled (`min_interval` seconds between calls, per transport) and
    retried with backoff on network errors, 5xx, 429 and 405 -- the live DBpedia
    endpoint was seen (2026-09-19, `scripts/_dbpedia_live.py`) to refuse
    connections for a while under back-to-back calls, and WDQS answers a
    transient 502 now and then. Other 4xx (a malformed query) fail at once.

    `user_agent`: WDQS rejects clients without a descriptive one
    (https://meta.wikimedia.org/wiki/User-Agent_policy); pass one with
    contact details for heavy use."""

    def __init__(
        self,
        user_agent: str = "polybench-kg-provider/0.1 (research benchmark generator)",
        *,
        timeout: float = 60.0,
        retries: int = 5,
        min_interval: float = 0.4,
    ):
        self.user_agent = user_agent
        self.timeout = timeout
        self.retries = retries
        self.min_interval = min_interval
        self._last_call_at = 0.0

    def __call__(self, endpoint_url: str, query: str) -> dict:
        encoded = urllib.parse.urlencode({"query": query})
        headers = {"Accept": "application/sparql-results+json", "User-Agent": self.user_agent}
        if len(encoded) <= _MAX_GET_QUERY_LENGTH:
            url, body = f"{endpoint_url}?{encoded}", None
        else:
            url, body = endpoint_url, encoded.encode()
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        last_error: Exception | None = None
        for attempt in range(self.retries):
            wait = self.min_interval - (time.monotonic() - self._last_call_at)
            if wait > 0:
                time.sleep(wait)
            request = urllib.request.Request(url, data=body, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as exc:
                # 405: DBpedia's proxy also answers short queries with it now and
                # then, and a repeat passes (2026-10-26).
                if exc.code < 500 and exc.code not in (405, 429):
                    detail = exc.read().decode("utf-8", "replace")[:500]
                    raise RuntimeError(
                        f"{endpoint_url} rejected the query (HTTP {exc.code}): {detail}"
                    ) from exc
                last_error = exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
            finally:
                self._last_call_at = time.monotonic()
            if attempt + 1 < self.retries:
                time.sleep(min(3.0 * (attempt + 1), 20.0))
        raise RuntimeError(
            f"{endpoint_url} failed after {self.retries} attempts: {last_error}"
        ) from last_error


class GraphTransport:
    """A `Transport` that evaluates the query on a local `rdflib.Graph`
    instead of sending it anywhere, returning the same SPARQL 1.1 JSON
    document an endpoint would -- so a provider (or a `GraphExplorer`) can
    run against the local mirrors (`data/dbpedia/dbpedia.ttl`, ...) with
    the queries it would send to the live endpoint."""

    def __init__(self, graph):
        self.graph = graph

    def __call__(self, endpoint_url: str, query: str) -> dict:
        return json.loads(self.graph.query(query).serialize(format="json"))


def _escape_literal(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


class SparqlEndpointSchemaProvider(SchemaProvider):
    """Answers `SchemaProvider` questions with SPARQL against a live
    endpoint described by `profile`. `transport` defaults to an
    `HttpTransport`; tests pass one that evaluates the query locally.

    A prefixed `ast.IRI` is resolved with `profile.prefixes`, not the
    query's own prologue -- the same limitation `RdflibSchemaProvider` has
    with its graph's namespaces. Callers that know the prologue can pass
    full IRIs. Every IRI this provider returns is a full one."""

    def __init__(
        self,
        profile: EndpointProfile,
        transport: Transport | None = None,
        *,
        sample_size: int = 100,
        max_facts: int = 50,
        incoming_sample_size: int = 2000,
    ):
        self.profile = profile
        self.transport = transport if transport is not None else HttpTransport()
        if hasattr(self.transport, "min_interval"):
            self.transport.min_interval = max(self.transport.min_interval, profile.min_call_interval)
        self.sample_size = sample_size
        self.max_facts = max_facts
        self.incoming_sample_size = incoming_sample_size
        self._cache: dict[str, dict] = {}

    # --- raw queries ------------------------------------------------------------

    def _run(self, query: str) -> dict:
        if query not in self._cache:
            self._cache[query] = self.transport(self.profile.endpoint_url, query)
        return self._cache[query]

    def _select(self, query: str) -> list[dict]:
        return self._run(query)["results"]["bindings"]

    def _ask(self, query: str) -> bool:
        return bool(self._run(query)["boolean"])

    def query(self, query_text: str) -> list:
        """Runs any `SELECT`/`ASK` query: a list of `{var: ast.Term}` rows
        (unbound and blank-node values left out), or `[bool]` for `ASK` --
        the same iteration shape as an `rdflib` result."""

        result = self._run(query_text)
        if "boolean" in result:
            return [bool(result["boolean"])]
        rows = []
        for binding in result["results"]["bindings"]:
            row = {}
            for var, value in binding.items():
                term = self._to_ast_term(value)
                if term is not None:
                    row[var] = term
            rows.append(row)
        return rows

    # --- term conversion ----------------------------------------------------------

    def _full(self, iri: ast.IRI) -> str:
        if iri.kind == "full":
            return iri.text
        prefix, local = iri.text.split(":", 1)
        namespace = self.profile.prefixes.get(prefix)
        if namespace is None:
            raise ValueError(f"prefix {prefix!r} is not known to the {self.profile.name} profile")
        return namespace + local

    def _sparql_iri(self, iri: ast.IRI) -> str:
        return f"<{self._full(iri)}>"

    def _sparql_term(self, term: ast.Term) -> str | None:
        if isinstance(term, ast.IRI):
            return self._sparql_iri(term)
        if isinstance(term, ast.Literal_):
            text = f'"{_escape_literal(term.value)}"'
            if term.langtag:
                return text + term.langtag
            if term.datatype is not None:
                return f"{text}^^{self._sparql_iri(term.datatype)}"
            return text
        return None

    @staticmethod
    def _to_ast_term(value: dict) -> ast.Term | None:
        kind = value["type"]
        if kind == "uri":
            return ast.IRI(kind="full", text=value["value"])
        if kind in ("literal", "typed-literal"):
            datatype = value.get("datatype")
            lang = value.get("xml:lang")
            return ast.Literal_(
                value=value["value"],
                quote='"',
                datatype=ast.IRI(kind="full", text=datatype) if datatype and not lang else None,
                langtag=f"@{lang}" if lang else None,
            )
        return None  # blank node: can't be written back into a query

    @staticmethod
    def _iri_of(value: dict) -> ast.IRI:
        return ast.IRI(kind="full", text=value["value"])

    # --- query fragments ------------------------------------------------------------

    def _fact_filter(self, p: str, o: str) -> str:
        """Keeps `?p ?o` only if it is a fact in the profile's sense (see
        `EndpointProfile`), and a literal `?o` only in a profile language or
        untagged."""

        profile = self.profile
        allowed = [f'STRSTARTS(STR({p}), "{ns}")' for ns in profile.predicate_namespaces]
        typed_class = " || ".join(f'STRSTARTS(STR({o}), "{ns}")' for ns in profile.class_namespaces)
        allowed.append(f"({p} = <{profile.type_predicate}> && ({typed_class or 'false'}))")
        parts = [f"FILTER({' || '.join(allowed)})"]
        for prefix in profile.excluded_predicate_prefixes:
            parts.append(f'FILTER(!STRSTARTS(STR({p}), "{prefix}"))')
        if profile.languages:
            parts.append(self._language_filter(o))
        if profile.predicate_constraint:
            parts.append(profile.predicate_constraint.replace("{p}", p))
        return " ".join(parts)

    def _language_filter(self, o: str) -> str:
        """Keeps a literal `o` only in a profile language or untagged; empty
        if the profile names no languages."""

        if not self.profile.languages:
            return ""
        langs = ", ".join(f'"{lang}"' for lang in self.profile.languages)
        return f'FILTER(!isLiteral({o}) || lang({o}) = "" || lang({o}) IN ({langs}))'

    def _predicate_filter(self, p: str) -> str:
        """`_fact_filter` for a predicate on its own, `rdf:type` excluded."""

        profile = self.profile
        allowed = " || ".join(f'STRSTARTS(STR({p}), "{ns}")' for ns in profile.predicate_namespaces)
        parts = [f"FILTER({allowed or 'false'})", f"FILTER({p} != <{profile.type_predicate}>)"]
        for prefix in profile.excluded_predicate_prefixes:
            parts.append(f'FILTER(!STRSTARTS(STR({p}), "{prefix}"))')
        if profile.predicate_constraint:
            parts.append(profile.predicate_constraint.replace("{p}", p))
        return " ".join(parts)

    def _sample_subjects(self, pattern: str) -> list[str]:
        rows = self._select(
            f"SELECT DISTINCT ?s WHERE {{ {pattern} FILTER(isIRI(?s)) }} LIMIT {self.sample_size}"
        )
        return [row["s"]["value"] for row in rows]

    def _predicates_of(self, subjects: list[str], extra_filter: str = "") -> list[ast.IRI]:
        """The fact predicates (`_predicate_filter`) used by `subjects`.

        Two steps (`_sample_subjects`, then this with `VALUES`) rather than
        one query with a `LIMIT`ed sub-select: WDQS timed out (60 s) on the
        sub-select form even with no filter at all, and answered the
        `VALUES` form in about a second (2026-09-25). Chunked so each query
        stays a short `GET`."""

        found: set[str] = set()
        for start in range(0, len(subjects), _VALUES_CHUNK):
            values = " ".join(f"<{s}>" for s in subjects[start : start + _VALUES_CHUNK])
            rows = self._select(
                f"SELECT DISTINCT ?p WHERE {{ VALUES ?s {{ {values} }} ?s ?p ?o . {extra_filter}"
                f" {self._predicate_filter('?p')} }}"
            )
            found.update(row["p"]["value"] for row in rows)
        return [ast.IRI(kind="full", text=p) for p in sorted(found)]

    # --- original needs: P2, V3 -------------------------------------------------------

    def alternate_predicates(self, predicate: ast.IRI) -> list[ast.IRI]:
        """Predicates co-occurring with `predicate` on a sample of
        `sample_size` of its subjects -- `RdflibSchemaProvider`'s
        co-occurrence notion of "similar", over a sample."""

        p = self._sparql_iri(predicate)
        subjects = self._sample_subjects(f"?s {p} ?o .")
        return self._predicates_of(subjects, f"FILTER(?p != {p})")

    def sample_values(self, subject_type: ast.IRI | None, predicate: ast.IRI) -> list[ast.Term]:
        p = self._sparql_iri(predicate)
        typed = (
            f"?s <{self.profile.type_predicate}> {self._sparql_iri(subject_type)} ."
            if subject_type is not None
            else ""
        )
        rows = self._select(
            f"SELECT ?o WHERE {{ {typed} ?s {p} ?o . {self._language_filter('?o')} }} LIMIT 20"
        )
        terms = [self._to_ast_term(row["o"]) for row in rows]
        return [t for t in terms if t is not None]

    # --- type/property introspection: C1, C2, C3 -----------------------------------

    def properties_of_type(self, type_iri: ast.IRI) -> list[ast.IRI]:
        """Predicates used by a sample of `sample_size` instances of
        `type_iri` -- a predicate only rarer instances have can be missed."""

        t = self._sparql_iri(type_iri)
        subjects = self._sample_subjects(f"?s <{self.profile.type_predicate}> {t} .")
        return self._predicates_of(subjects)

    def property_range(self, predicate: ast.IRI) -> PropertyRange:
        """From five sampled objects, as `RdflibSchemaProvider` does: the
        first literal datatype, else the first object's type in the
        profile's class namespace, else `xsd:string`."""

        p = self._sparql_iri(predicate)
        objects = [row["o"] for row in self._select(f"SELECT ?o WHERE {{ ?s {p} ?o . }} LIMIT 5")]
        for o in objects:
            if o["type"] in ("literal", "typed-literal") and "datatype" in o:
                return LiteralRange(datatype=ast.IRI(kind="full", text=o["datatype"]))
        iris = [o["value"] for o in objects if o["type"] == "uri"]
        if iris:
            class_filter = " || ".join(
                f'STRSTARTS(STR(?t), "{ns}")' for ns in self.profile.class_namespaces
            )
            values = " ".join(f"<{iri}>" for iri in iris)
            rows = self._select(
                f"SELECT ?o ?t WHERE {{ VALUES ?o {{ {values} }}"
                f" ?o <{self.profile.type_predicate}> ?t . FILTER({class_filter or 'false'}) }}"
            )
            types = {}
            for row in rows:
                types.setdefault(row["o"]["value"], row["t"]["value"])
            for iri in iris:
                if iri in types:
                    return ClassRange(class_iri=ast.IRI(kind="full", text=types[iri]))
        return LiteralRange(datatype=ast.IRI(kind="full", text=XSD_STRING))

    def types_at(
        self,
        predicate: ast.IRI,
        position: Literal["subject", "object"],
        other_end: ast.Term | None = None,
    ) -> list[ast.IRI]:
        """Classes (in the profile's class namespace) of a sample of
        `sample_size` terms at `position`, by how many of them have each --
        the same two steps as `_predicates_of`: `dbr:United_States` alone
        is the `dbo:country` of hundreds of thousands of subjects."""

        p = self._sparql_iri(predicate)
        end = self._sparql_term(other_end) if other_end is not None else "?_end"
        pattern = f"?s {p} {end} ." if position == "subject" else f"{end} {p} ?s ."
        terms = self._sample_subjects(pattern)
        class_filter = " || ".join(
            f'STRSTARTS(STR(?t), "{ns}")' for ns in self.profile.class_namespaces
        )
        counts: dict[str, int] = {}
        for start in range(0, len(terms), _VALUES_CHUNK):
            values = " ".join(f"<{t}>" for t in terms[start : start + _VALUES_CHUNK])
            rows = self._select(
                f"SELECT DISTINCT ?s ?t WHERE {{ VALUES ?s {{ {values} }}"
                f" ?s <{self.profile.type_predicate}> ?t . FILTER({class_filter or 'false'}) }}"
            )
            for row in rows:
                counts[row["t"]["value"]] = counts.get(row["t"]["value"], 0) + 1
        ranked = sorted(counts, key=lambda t: (-counts[t], t))
        return [ast.IRI(kind="full", text=t) for t in ranked]

    def chain_exists(self, predicate: ast.IRI, link: ast.IRI, end: ast.Term) -> bool:
        e = self._sparql_term(end)
        if e is None:
            return False
        return self._ask(
            f"ASK {{ ?s {self._sparql_iri(predicate)} ?x . ?x {self._sparql_iri(link)} {e} ."
            f" FILTER(?x != {e}) }}"
        )

    def is_subclass_of(self, candidate_type: ast.IRI, base_type: ast.IRI) -> bool:
        c = self._full(candidate_type)
        b = self._full(base_type)
        if c == b:
            return True
        return self._ask(f"ASK {{ <{c}> <{self.profile.subclass_predicate}>* <{b}> . }}")

    # --- class-vs-instance: textualize.py -------------------------------------------

    def is_class(self, entity: ast.IRI) -> bool:
        """A class marker type (`owl:Class`/`rdfs:Class`), an instance of
        it, or a superclass of its own."""

        e = self._sparql_iri(entity)
        profile = self.profile
        branches = [f"{{ {e} <{profile.type_predicate}> <{marker}> . }}" for marker in profile.class_marker_types]
        branches.append(f"{{ ?x <{profile.type_predicate}> {e} . }}")
        branches.append(f"{{ {e} <{profile.subclass_predicate}> ?y . }}")
        return self._ask(f"ASK {{ {' UNION '.join(branches)} }}")

    # --- reverse/distinguishing lookup: D1, D2 --------------------------------------

    def distinguishing_properties(
        self, entity: ast.IRI, exclude_predicate: ast.IRI | None = None
    ) -> list[tuple[ast.IRI, ast.Term]]:
        e = self._sparql_iri(entity)
        exclude = (
            f"FILTER(?p != {self._sparql_iri(exclude_predicate)})"
            if exclude_predicate is not None
            else ""
        )
        rows = self._select(
            f"SELECT ?p ?o WHERE {{ {e} ?p ?o . {exclude} {self._fact_filter('?p', '?o')} }}"
            f" ORDER BY ?p ?o LIMIT {_OUTGOING_SAMPLE_SIZE}"
        )

        def make(predicate: str, value: dict):
            term = self._to_ast_term(value)
            return None if term is None else (ast.IRI(kind="full", text=predicate), term)

        return self._round_robin([(row["p"]["value"], row["o"]) for row in rows], make)

    def incoming_properties(
        self, entity: ast.IRI, exclude_predicate: ast.IRI | None = None
    ) -> list[IncomingFact]:
        """At most `max_facts` facts, spread over as many predicates as
        possible (round-robin by predicate). A plain `LIMIT` is not enough
        on a live KG: a city has tens of thousands of incoming triples from
        people born or dead there, and the endpoint returns them grouped by
        predicate, so the first 1000 incoming triples of `dbr:Berlin` were
        all `dbo:deathPlace` and "the capital of Germany" never showed up
        (2026-09-25). No `ORDER BY` either: sorting millions of incoming
        triples (a country) before the `LIMIT` times out.

        How the facts are gathered depends on `incoming_by_predicate` in the
        profile: list the predicates first, then take a few subjects per
        predicate (DBpedia, where `SELECT DISTINCT ?p` answers in well under
        a second), or take one larger unordered sample (Wikidata, where the
        same `DISTINCT` over `wd:Q30`'s incoming triples hit the 60-second
        timeout, while a raw 2000-row sample came back in about 3 s with
        about 30 predicates for `wd:Q64`)."""

        e = self._sparql_iri(entity)
        exclude = (
            f"FILTER(?p != {self._sparql_iri(exclude_predicate)})"
            if exclude_predicate is not None
            else ""
        )
        where = f"?s ?p {e} . FILTER(isIRI(?s)) {exclude} {self._predicate_filter('?p')}"
        if self.profile.incoming_by_predicate:
            predicates = [
                row["p"]["value"]
                for row in self._select(f"SELECT DISTINCT ?p WHERE {{ {where} }} LIMIT {self.max_facts}")
            ]
            if not predicates:
                return []
            # At least 3 per predicate, so the count says which ones are rare.
            per_predicate = max(3, -(-self.max_facts // len(predicates)))
            predicates.sort()
            rows = []
            for start in range(0, len(predicates), _UNION_CHUNK):
                branches = " UNION ".join(
                    f"{{ {{ SELECT ?s WHERE {{ ?s <{p}> {e} . FILTER(isIRI(?s)) }}"
                    f" LIMIT {per_predicate} }} BIND(<{p}> AS ?p) }}"
                    for p in predicates[start : start + _UNION_CHUNK]
                )
                rows += self._select(f"SELECT ?s ?p WHERE {{ {branches} }}")
        else:
            rows = self._select(f"SELECT ?s ?p WHERE {{ {where} }} LIMIT {self.incoming_sample_size}")

        return self._round_robin(
            [(row["p"]["value"], row["s"]["value"]) for row in rows],
            lambda p, s: IncomingFact(
                subject=ast.IRI(kind="full", text=s), predicate=ast.IRI(kind="full", text=p)
            ),
        )

    def _round_robin(self, pairs: list[tuple[str, object]], make: Callable) -> list:
        """At most `max_facts` of `pairs` (predicate first), taking one per
        predicate in turn before any predicate gets a second, so a
        many-valued predicate (everyone who died in a city; a city's
        boroughs) doesn't take up the whole cap. Rarest predicate first
        (fewest pairs; ties keep query order): a predicate seen once is the
        likeliest to pin the entity down ("the capital of Germany" rather
        than "the death place of X"), and the transformations only look at
        the first dozen candidates (`conditions._MAX_CANDIDATE_FACTS`).
        `make(predicate, other)` builds each fact, or returns `None` to skip
        it (for a fact with a blank-node value)."""

        by_predicate: dict[str, list] = {}
        for predicate, other in pairs:
            by_predicate.setdefault(predicate, []).append(other)
        ordered = sorted(by_predicate.items(), key=lambda item: len(item[1]))
        facts: list = []
        for depth in range(max((len(v) for v in by_predicate.values()), default=0)):
            for predicate, others in ordered:
                if depth < len(others) and len(facts) < self.max_facts:
                    fact = make(predicate, others[depth])
                    if fact is not None:
                        facts.append(fact)
        return facts

    def resolves_uniquely(self, facts: tuple[Fact, ...], expected: ast.IRI) -> bool:
        assert facts, "resolves_uniquely needs at least one fact"
        patterns = []
        for fact in facts:
            if isinstance(fact, IncomingFact):
                patterns.append(
                    f"{self._sparql_iri(fact.subject)} {self._sparql_iri(fact.predicate)} ?x ."
                )
            else:
                predicate, value = fact
                v = self._sparql_term(value)
                if v is None:
                    return False
                patterns.append(f"?x {self._sparql_iri(predicate)} {v} .")
        rows = self._select(f"SELECT DISTINCT ?x WHERE {{ {' '.join(patterns)} }} LIMIT 2")
        return (
            len(rows) == 1
            and rows[0]["x"]["type"] == "uri"
            and rows[0]["x"]["value"] == self._full(expected)
        )


def dbpedia_schema_provider(transport: Transport | None = None, **kwargs) -> SparqlEndpointSchemaProvider:
    """A provider for the live DBpedia endpoint."""

    return SparqlEndpointSchemaProvider(DBPEDIA, transport, **kwargs)


def wikidata_schema_provider(transport: Transport | None = None, **kwargs) -> SparqlEndpointSchemaProvider:
    """A provider for the live Wikidata Query Service."""

    return SparqlEndpointSchemaProvider(WIKIDATA, transport, **kwargs)
