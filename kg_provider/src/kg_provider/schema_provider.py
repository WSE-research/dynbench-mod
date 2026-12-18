"""Schema introspection interface (common/docs/PLAN.md phase 4).

Exists to keep the project KG-agnostic (common/docs/PLAN.md phase 0): transformations
that need to invent a term not present in the query go through this interface
instead of hardcoding a vocabulary. Two implementations:
`RdflibSchemaProvider` (`rdflib_schema_provider.py`) answers every method
with real SPARQL against any `rdflib.Graph`, in practice the real KG mirrors
(`data/dbpedia/dbpedia.ttl`, `data/wikidata/wikidata.ttl`), which is what
`C1`/`C2`/`C3` are actually developed and tested against
(common/docs/JOURNAL.md); `SparqlEndpointSchemaProvider`
(`sparql_endpoint_schema_provider.py`, 2026-09-25) sends the same questions
to the live DBpedia or Wikidata endpoint.

The `C1`-`C4`/`D1` condition-addition family (query_mutator/docs/TRANSFORMATIONS.md) needs
"what predicates exist for a *type* at all, and what kind of thing does each
one point to" (`C1`-`C3`), and "what other facts identify this specific
entity" (`D1`). Designed the methods below generically (type/property
introspection, not per-condition-kind methods) rather than adding one bespoke
method per `C1`/`C2`/`C3`: whether a property counts as "temporal" or
"spatial" is a classification a *caller* can make from `property_range`'s
answer (an XSD datatype is a fixed, KG-agnostic standard; "is this class a
kind of Place" needs `is_subclass_of` plus a KG-specific anchor class
supplied by the caller/config, not hardcoded here) — keeping this interface
itself free of C1/C2/C3-specific vocabulary, the same discipline
`common/docs/PLAN.md` phase 0 already applies to the transformations themselves.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Union

from sparql_common.ast_nodes import IRI, Term


@dataclass(frozen=True)
class LiteralRange:
    """A property's range is a literal datatype (e.g. `xsd:gYear`, `xsd:date`,
    plain `rdfs:Literal` for untyped strings like `dbo:title`)."""

    datatype: IRI


@dataclass(frozen=True)
class ClassRange:
    """A property's range is a class of resources (e.g. `dbo:City` for
    `dbo:birthPlace`, `foaf:Person` for `dbo:author`)."""

    class_iri: IRI


PropertyRange = Union[LiteralRange, ClassRange]


@dataclass(frozen=True)
class IncomingFact:
    """A fact pointing *to* the entity being described: `subject predicate
    ?x` (e.g. `dbr:Germany dbo:capital ?x` for `dbr:Berlin`, "the capital
    of Germany"). The outgoing direction, `?x predicate value`, stays a
    plain `(predicate, value)` tuple, as `distinguishing_properties` has
    always returned it."""

    subject: IRI
    predicate: IRI


#: One fact about an unknown `?x`: outgoing `(predicate, value)`, or
#: incoming `IncomingFact`.
Fact = Union[tuple[IRI, Term], IncomingFact]

#: Fixed W3C XSD calendar/temporal datatypes. Deliberately *not* a
#: `SchemaProvider` method: unlike "which property is a birth date", this is a
#: closed, KG-agnostic standard, so a `C1`-style caller can classify a
#: `LiteralRange.datatype` against this set directly rather than asking the
#: schema. Local names only, matched against `IRI.text` on either kind
#: (sparql_common/ast_nodes.py's `IRI.kind`) by the caller, since the same datatype can
#: be written as a full IRI or a `xsd:`-prefixed name depending on the query's
#: own prologue.
XSD_TEMPORAL_DATATYPE_LOCAL_NAMES = frozenset(
    {"date", "dateTime", "gYear", "gYearMonth", "gMonthDay", "gDay", "gMonth"}
)

#: Fixed W3C XSD numeric datatypes -- the same "closed, KG-agnostic standard"
#: reasoning as `XSD_TEMPORAL_DATATYPE_LOCAL_NAMES` above, for the
#: superlative-condition transformation's broader "orderable" check (a
#: population figure or an elevation is just as sortable as a date, but
#: isn't temporal).
XSD_NUMERIC_DATATYPE_LOCAL_NAMES = frozenset(
    {
        "integer",
        "decimal",
        "float",
        "double",
        "nonNegativeInteger",
        "nonPositiveInteger",
        "positiveInteger",
        "negativeInteger",
        "long",
        "int",
        "short",
        "byte",
        "unsignedLong",
        "unsignedInt",
        "unsignedShort",
        "unsignedByte",
    }
)

#: Anything `ORDER BY` can meaningfully rank on: temporal or numeric --
#: both fixed XSD standards, so (like the two sets above) this is a
#: caller-side classification of `property_range`'s answer, not a new
#: `SchemaProvider` method.
XSD_ORDERABLE_DATATYPE_LOCAL_NAMES = (
    XSD_TEMPORAL_DATATYPE_LOCAL_NAMES | XSD_NUMERIC_DATATYPE_LOCAL_NAMES
)

#: Predicates whose only job is restating an entity's own display name/label
#: -- fixed, standard, cross-KG vocabulary (RDFS/SKOS/FOAF), the same "closed,
#: KG-agnostic standard" reasoning the XSD sets above already use, not a new
#: `SchemaProvider` method. `D1`-style entity resolution (`conditions.py`'s
#: `ResolveEntityViaNestedQuery`) excludes any `distinguishing_properties`
#: candidate whose predicate is in this set: "the entity labeled X" is not a
#: real periphrastic description of a fact about the entity, it's just an
#: alternate way of writing the same name back — genuinely tautological, not
#: a mutant that exercises anything about the data (found via real user
#: feedback on an early `rdfs:label`-only version of this transformation,
#: common/docs/JOURNAL.md). Full IRIs, since `distinguishing_properties`'s real
#: implementation (`RdflibSchemaProvider`) always reports predicates in
#: `kind="full"` form.
NAME_LABEL_PREDICATE_IRIS = frozenset(
    {
        "http://www.w3.org/2000/01/rdf-schema#label",
        "http://www.w3.org/2004/02/skos/core#prefLabel",
        "http://www.w3.org/2004/02/skos/core#altLabel",
        "http://xmlns.com/foaf/0.1/name",
    }
)


class SchemaProvider(ABC):
    """Answers questions a transformation needs to invent a term not already
    in the query, without any transformation hardcoding a vocabulary. All
    methods are read-only lookups against whatever data/endpoint a concrete
    implementation wraps; none of them inspect or modify a `Query` AST — that
    stays the caller's (the `Transformation`'s) job.
    """

    # --- original needs: P2, V3 -------------------------------------------

    @abstractmethod
    def alternate_predicates(self, predicate: IRI) -> list[IRI]:
        """Predicates observed with a domain/range similar to `predicate` —
        candidates for `P2`'s `p|q` alternation. "Similar" is left to the
        implementation (e.g. same domain class, or just co-occurring on the
        same subjects in the data); this interface only fixes the question,
        not how it's answered.
        """

    @abstractmethod
    def sample_values(self, subject_type: IRI | None, predicate: IRI) -> list[Term]:
        """Plausible values seen at the object position of `predicate`, for
        subjects of `subject_type` if known (`None` if the calling
        transformation has no type information for the subject). Backs `V3`
        (specialize a variable to a sampled constant): the query already
        names the position via `subject_type`/`predicate`, this just samples
        real values observed there. Also the right shape for `C1`-`C3` to
        request a value for a *newly introduced* property once they've
        chosen it via `properties_of_type`/`property_range` below — nothing
        C-specific needed here, the same method serves both.
        """

    # --- type/property introspection: C1, C2, C3 ---------------------------

    @abstractmethod
    def properties_of_type(self, type_iri: IRI) -> list[IRI]:
        """Every predicate observed as used by at least one instance of
        `type_iri` (e.g. `foaf:Person` -> `[dbo:birthPlace, dbo:almaMater,
        foaf:knows, foaf:name, ...]`). `C1`-`C3` each filter this list by
        `property_range` (see below) to find a temporal/spatial/occupation
        candidate for a variable whose type the query already asserts (via
        an `a`/`rdf:type` triple) — this method doesn't do that filtering
        itself, to keep C1/C2/C3-specific classification out of the
        interface (see the module docstring).
        """

    @abstractmethod
    def property_range(self, predicate: IRI) -> PropertyRange:
        """What `predicate` points to: a literal datatype (`LiteralRange`) or
        a class of resources (`ClassRange`). A `C1`-style caller checks
        `LiteralRange.datatype` against `XSD_TEMPORAL_DATATYPE_LOCAL_NAMES`
        to find date-like properties; a `C2`/`C3`-style caller checks
        `ClassRange.class_iri` against a KG-specific anchor class (e.g. is it
        a kind of "Place"?) via `is_subclass_of` below — this method just
        reports the range, the classification is the caller's.
        """

    @abstractmethod
    def is_subclass_of(self, candidate_type: IRI, base_type: IRI) -> bool:
        """Whether `candidate_type` is `base_type` or a (transitive)
        `rdfs:subClassOf` descendant of it. Lets `C2`/`C3` ask "is this
        property's range a kind of Place/Occupation" generically, given an
        anchor class the *caller* supplies — this interface has no built-in
        notion of "Place" or "Occupation" (those are KG-specific choices,
        e.g. `dbo:Place` on DBpedia vs. a different IRI on another KG), so
        picking the anchor is out of scope here, same as `alternate_predicates`
        leaves "similar" undefined.
        """

    @abstractmethod
    def types_at(
        self,
        predicate: IRI,
        position: Literal["subject", "object"],
        other_end: Term | None = None,
    ) -> list[IRI]:
        """Classes of the terms found at `position` of `?s predicate ?o`
        triples, most frequent first: `types_at(dbo:education, "object",
        dbr:Barack_Obama)` asks what kinds of things Obama studied at
        (`[dbo:University, dbo:Organisation]`), `types_at(dbo:country,
        "subject", dbr:United_States)` what kinds of things are in the U.S.
        `other_end` fixes the triple's other position; `None` leaves it
        open. Backs `AnswerType` ("*in which city* ..."). Uses the KG's own
        type predicate (`rdf:type`, `wdt:P31`, ...); a live implementation
        may answer from a sample rather than every matching triple.
        """

    @abstractmethod
    def chain_exists(self, predicate: IRI, link: IRI, end: Term) -> bool:
        """Whether the data has some `?s predicate ?x . ?x link end` with
        `?x` other than `end`: `chain_exists(dbo:birthPlace, dbo:country,
        dbr:Germany)` asks whether anyone was born in a place located in
        Germany. Backs `PlaceGeneralization` ("born in Germany" also
        matching births in German cities), which offers the second hop only
        where it adds something."""

    # --- class-vs-instance: textualize.py -----------------------------------

    @abstractmethod
    def is_class(self, entity: IRI) -> bool:
        """Whether `entity` itself denotes a class/type (something other
        resources can be instances of), rather than a single named
        individual — e.g. `dbr:Hovercraft` (the general vehicle type a
        `dbo:product` triple points to) vs. `dbr:Jack_Kerouac` (a specific
        person). Needed by `textualize.py`: a class-denoting object should
        be rendered as a lowercase, pluralized common noun ("hovercrafts"),
        not linearized as-is like a proper name ("Hovercraft"). Answered
        from the data itself (does anything use `entity` as an `rdf:type`,
        or is it explicitly asserted `owl:Class`/`rdfs:Class`?), not a
        hardcoded vocabulary, the same KG-agnostic discipline every other
        method here already follows.
        """

    # --- reverse/distinguishing lookup: D1 ----------------------------------

    @abstractmethod
    def distinguishing_properties(
        self, entity: IRI, exclude_predicate: IRI | None = None
    ) -> list[tuple[IRI, Term]]:
        """Other `(predicate, value)` facts known about `entity`, for
        building `D1`'s periphrastic description (e.g. for `res:Germany`:
        `[(dbo:neighboringCountry, res:France), (dbo:neighboringCountry,
        res:Poland), ...]`). `exclude_predicate` lets `D1` avoid trivially
        reusing the very property the original triple already uses. Returns
        candidate facts only — does **not** claim any of them, alone or
        combined, uniquely identifies `entity`; that's `resolves_uniquely`'s
        job, checked per candidate before `D1` commits to a tag stronger than
        `unknown` (query_mutator/docs/TRANSFORMATIONS.md's `D1` entry).
        """

    @abstractmethod
    def incoming_properties(
        self, entity: IRI, exclude_predicate: IRI | None = None
    ) -> list[IncomingFact]:
        """Facts pointing *to* `entity`: every `subject predicate entity`
        triple with an IRI subject, as `IncomingFact`s (e.g. for
        `dbr:Berlin`: `[IncomingFact(dbr:Germany, dbo:capital), ...]`) --
        the mirror of `distinguishing_properties`, which only sees facts
        with `entity` as subject. Backs `D2` ("the capital of Germany") and
        `D1`'s incoming candidates. `exclude_predicate` has the same job as
        there. Candidates only: whether a fact pins `entity` down is
        `resolves_uniquely`'s job.
        """

    @abstractmethod
    def resolves_uniquely(
        self, facts: tuple[Fact, ...], expected: IRI
    ) -> bool:
        """Whether the conjunction `{ ?x p1 v1 . s2 p2 ?x . ... }` (built from
        `facts`, a non-empty tuple of outgoing `(predicate, value)` pairs
        and/or `IncomingFact`s, all about the same, single unbound `?x`)
        has exactly one solution in the data, and that solution is
        `expected`. A real data check, not a
        schema-shape check (unlike every other method here) — this is what
        lets `D1` claim its `equiv` tag for a *specific* chosen description
        rather than assuming `distinguishing_properties` already guarantees
        uniqueness.

        Takes a *combination* of facts, not just one, because a single
        distinguishing fact is often not unique by itself (e.g. "borders
        France" alone matches several countries) even though a small
        combination of them is ("borders France" + "borders Poland" matches
        only Germany) — `D1` searches increasing combination sizes and calls
        this once per candidate combination, committing to the smallest one
        that passes (query_mutator/docs/TRANSFORMATIONS.md's `D1` entry). A single-fact
        check is just `resolves_uniquely(((p, v),), expected)`; "`s p` has
        exactly one value, `expected`" (`D2`'s functional-hop check) is
        `resolves_uniquely((IncomingFact(s, p),), expected)`.
        """
