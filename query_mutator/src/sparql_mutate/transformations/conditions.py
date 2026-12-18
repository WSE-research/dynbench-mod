"""Schema-aware condition-addition transformations (docs/TRANSFORMATIONS.md,
"Condition additions & entity descriptions" table).

Built to fix a real problem the retired `F1` (add `FILTER(BOUND(?x))`) had: on
a query where `?x` is already guaranteed bound by a required triple, `F1`'s
"condition" carries no information at all (`text_generator/docs/GF_PILOT_PLAN.md`'s
"Revision" section). `C1` here adds a *genuinely new* restriction instead — a
real property the query doesn't already use, with a real sampled value to
compare against — which is why, unlike a self-contained AST rewrite, it needs
a `SchemaProvider` (`kg_provider/src/kg_provider/schema_provider.py`) and can't be built
with no constructor arguments.
"""

from __future__ import annotations

import dataclasses
import itertools
import re

from sparql_common import ast_nodes as ast
from kg_provider.schema_provider import (
    ClassRange,
    Fact,
    IncomingFact,
    LiteralRange,
    NAME_LABEL_PREDICATE_IRIS,
    SchemaProvider,
    XSD_ORDERABLE_DATATYPE_LOCAL_NAMES,
    XSD_TEMPORAL_DATATYPE_LOCAL_NAMES,
)
from .base import (
    IndexedSite,
    Site,
    Transformation,
    all_var_names,
    fresh_var_name,
    is_aggregate_query,
    iter_group_patterns,
    resolve_iri,
)



#: Values per site of the value-taking conditions (date threshold, place, occupation): the first N sample
#: values, one site each (2026-11-23, formula-1 one-axis probing: the same mutation with different objects;
#: stream.py --objects N). 1 = the behaviour before (the first sample value only).
VALUES_PER_SITE = 1

def _xsd_local_name(iri: ast.IRI) -> str:
    """The bare local name of a datatype IRI, regardless of whether it was
    written `xsd:gYear` (`kind="prefixed"`) or
    `<http://www.w3.org/2001/XMLSchema#gYear>` (`kind="full"`) — both forms
    occur in the seed corpus (`s04` uses the full form), and
    `XSD_TEMPORAL_DATATYPE_LOCAL_NAMES` is defined against local names so a
    caller doesn't have to handle both spellings itself."""

    return re.split(r"[/#:]", iri.text)[-1]


def _rdf_type_of(subject: ast.Term, block: ast.TriplesBlock) -> ast.IRI | None:
    """If `block` asserts `subject a <Type>` (the `RdfTypeAbbrev` verb) in
    any of its `TriplesSameSubject` entries, return `<Type>` — the only way
    this module infers a variable's type, since nothing else in the AST
    states it. Scoped to `block` only, the same "this group's own triples
    only" scoping `filters._vars_in_own_triples` already uses for `F1`: a
    type asserted in a different/nested group doesn't count here."""

    for tss in block.triples:
        if tss.subject != subject:
            continue
        for vo in tss.property_list:
            if isinstance(vo.verb, ast.RdfTypeAbbrev) and len(vo.objects) == 1:
                obj = vo.objects[0]
                if isinstance(obj, ast.IRI):
                    return obj
    return None


def _best_effort_resolve(iri: ast.IRI, prologue: ast.Prologue) -> str:
    """`resolve_iri`, but falls back to `iri.text` unresolved if its own
    prefix isn't declared in `prologue` instead of raising. Every real,
    round-trippable query declares whatever prefix it uses, so this fallback
    is only ever reached by test fixtures that skip declaring one for
    brevity (this package's own test suite does this throughout) — for
    those, both sides of a comparison fail to resolve the same way and stay
    comparable on raw text, exactly reproducing the behavior before
    `_used_predicate_texts` started resolving at all. A real, resolvable
    query never takes this fallback path."""

    try:
        return resolve_iri(iri, prologue)
    except ValueError:
        return iri.text


def _used_predicate_texts(tss: ast.TriplesSameSubject, prologue: ast.Prologue) -> set[str]:
    """Every plain-IRI predicate already used in `tss`'s own property list
    (ignoring `a`/`RdfTypeAbbrev` and property-path verbs — a temporal
    property is expected to be a plain IRI, the same expectation `P1`'s
    "predicate is a plain IRI" precondition already makes elsewhere),
    resolved to full IRI text via `_best_effort_resolve`.

    **Real bug, found and fixed 2026-09-20** (benchmark-generation work,
    `common/docs/JOURNAL.md`): this used to collect `vo.verb.iri.text` raw, without
    resolving a prefixed IRI (e.g. `"dbo:occupation"`) against the query's
    own prologue first. Every caller below compares this set against a
    candidate predicate from `SchemaProvider.properties_of_type`, which can
    likewise be prefixed or full depending on the provider (`_FakeSchemaProvider`
    in this project's own tests uses prefixed IRIs; `RdflibSchemaProvider`
    uses full ones) — so on a real query, where every predicate is written
    in prefixed form, the raw-text comparison against a full-IRI candidate
    silently never matched, and "already used" excluded nothing at all. In
    practice this meant `C3` could offer to add `dbo:occupation
    dbr:Novelist` again to a query that already required exactly that fact —
    a tautological restatement, precisely the class of do-nothing mutation
    `docs/TRANSFORMATIONS.md`'s own module docstring says this whole family
    exists to avoid (the original `F1` problem). Caught by
    `benchmark_generator/scripts/generate_benchmark.py` producing "Which people that are a
    Novelist ... are a Novelist?". Every call site below resolves the
    candidate predicate the same way before comparing (`_best_effort_resolve
    (predicate, query.prologue) in used`), so both sides always land on the
    same representation."""

    texts: set[str] = set()
    for vo in tss.property_list:
        if isinstance(vo.verb, ast.PathIRI):
            texts.add(_best_effort_resolve(vo.verb.iri, prologue))
    return texts


def _iris_in(node, prologue: ast.Prologue) -> set[str]:
    """Every IRI anywhere in `node` (an AST subtree), resolved to full text."""

    found: set[str] = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, ast.IRI):
            found.add(_best_effort_resolve(n, prologue))
        elif dataclasses.is_dataclass(n) and not isinstance(n, type):
            stack.extend(getattr(n, f.name) for f in dataclasses.fields(n))
        elif isinstance(n, (list, tuple)):
            stack.extend(n)
    return found


def _predicate_allowed(predicate_ok, predicate, prologue: ast.Prologue) -> bool:
    """`predicate_ok` (a constructor option: None = every predicate) on the
    candidate's full IRI. The experiments pass "ontology properties only"
    (2026-11-07): a dbp: twin of a dbo: property (dbp:occupation,
    dbp:country, dbp:birthDate) reads the same in a question, and a query
    mixing the two (`dbo:occupation dbr:Actor ; dbp:occupation
    dbr:Film_director`) is not a meaningful condition."""

    return predicate_ok is None or predicate_ok(_best_effort_resolve(predicate, prologue))


def _typed_candidates(query: ast.Query, *, root_only: bool = False):
    """Yield `(group, rebuild, index, tss_index, tss, type_iri)` for every
    `TriplesSameSubject` whose subject is typed via `a <Type>` in its own
    `TriplesBlock` — the shared precondition scaffolding `C1`, `C2`, and `C3`
    all start `applicable()` from (see `_rdf_type_of`). Promoted here once a
    third consumer (`C3`) needed the identical loop, the same "promote once
    ≥2 need it" pattern this package already uses elsewhere (e.g.
    `filters._filter_sites`).

    `root_only=True` (added for `AddSuperlativeCondition`) restricts the
    search to just the query's top-level `WHERE` group, skipping every
    nested `OPTIONAL`/`UNION`/`MINUS`/`GRAPH` group `iter_group_patterns`
    would otherwise also walk into — needed when whatever the site attaches
    to must be visible outside that group entirely (a top-level `ORDER BY`
    can't meaningfully sort by a variable bound only inside a `MINUS`, which
    never exports its bindings to its enclosing group in the first place),
    unlike `C1`-`C3`'s own `FILTER`/triple additions, which only ever need
    to be visible in the same group they attach to."""

    groups = [next(iter_group_patterns(query))] if root_only else iter_group_patterns(query)
    for group, rebuild in groups:
        for index, elt in enumerate(group.elements):
            if not isinstance(elt, ast.TriplesBlock):
                continue
            for tss_index, tss in enumerate(elt.triples):
                type_iri = _rdf_type_of(tss.subject, elt)
                if type_iri is None:
                    continue
                yield group, rebuild, index, tss_index, tss, type_iri


def _apply_iri_valued_condition(
    query: ast.Query,
    *,
    group: ast.GroupGraphPattern,
    rebuild,
    index: int,
    tss_index: int,
    subject: ast.Term,
    predicate: ast.IRI,
    kind: str,
    value: ast.IRI,
    var_prefix: str,
) -> ast.Query:
    """Shared by `C2` (`AddSpatialCondition`) and `C3`
    (`AddOccupationCondition`): both add a condition requiring (`kind="at"`)
    or excluding (`kind="elsewhere"`) one specific `IRI`-valued fact, via the
    same two AST shapes forced by the same grammar gap — this project's
    `Expression` grammar has no bare-IRI term (`grammar.lark`'s `primary_expr`
    only allows `var`/`literal`/parenthesized/built-in), so `FILTER(?x = <iri>)`
    can't be written at all. `"at"` requires `value` directly as a triple
    object (no variable, no `FILTER`); `"elsewhere"` binds a fresh variable
    and appends `MINUS { subject predicate value }` — `MINUS`-as-inequality,
    reusing `S7`'s established machinery rather than inventing IRI
    comparison. `"elsewhere"` also makes a non-aggregate `SELECT` `DISTINCT`
    (`_distinct_select`): the fresh variable matches every other value of the
    property, so without it an entity with three other values is answered
    three times."""

    block = group.elements[index]
    assert isinstance(block, ast.TriplesBlock)

    if kind == "at":
        new_vo = ast.VerbObjects(verb=ast.PathIRI(iri=predicate), objects=(value,))
        new_triples = tuple(
            dataclasses.replace(tss, property_list=tss.property_list + (new_vo,))
            if i == tss_index
            else tss
            for i, tss in enumerate(block.triples)
        )
        new_block = dataclasses.replace(block, triples=new_triples)
        new_elements = tuple(new_block if i == index else e for i, e in enumerate(group.elements))
        new_group = dataclasses.replace(group, elements=new_elements)
        return rebuild(new_group)

    assert kind == "elsewhere"
    fresh = fresh_var_name(all_var_names(query), prefix=var_prefix)
    new_vo = ast.VerbObjects(verb=ast.PathIRI(iri=predicate), objects=(ast.Var(name=fresh),))
    new_triples = tuple(
        dataclasses.replace(tss, property_list=tss.property_list + (new_vo,))
        if i == tss_index
        else tss
        for i, tss in enumerate(block.triples)
    )
    new_block = dataclasses.replace(block, triples=new_triples)

    excluding_vo = ast.VerbObjects(verb=ast.PathIRI(iri=predicate), objects=(value,))
    excluding_tss = ast.TriplesSameSubject(subject=subject, property_list=(excluding_vo,))
    minus_pattern = ast.MinusPattern(
        pattern=ast.GroupGraphPattern(elements=(ast.TriplesBlock(triples=(excluding_tss,)),))
    )
    new_elements = tuple(
        new_block if i == index else e for i, e in enumerate(group.elements)
    ) + (minus_pattern,)
    new_group = dataclasses.replace(group, elements=new_elements)
    return _distinct_select(rebuild(new_group))


def _distinct_select(query: ast.Query) -> ast.Query:
    """`query` with `SELECT DISTINCT`, unless it's an `ASK` or an aggregate
    query (there `DISTINCT` would apply to the aggregated rows, not to the
    answers being counted)."""

    form = query.form
    if not isinstance(form, ast.SelectQuery) or form.distinct or is_aggregate_query(form):
        return query
    return dataclasses.replace(query, form=dataclasses.replace(form, distinct=True))


@dataclasses.dataclass(frozen=True)
class _TemporalConditionSite(IndexedSite):
    """`index` locates the `TriplesBlock` element; `tss_index` locates the
    specific `TriplesSameSubject` within it whose property list the new
    triple attaches to (tracked by index, not by re-matching `subject`, so
    two `TriplesSameSubject` entries that happen to share an equal subject
    term can't be confused with each other). `predicate`/`kind`/`threshold`
    carry everything `apply()` needs to build the new triple and `FILTER`
    without asking the schema provider again."""

    tss_index: int
    subject: ast.Term
    predicate: ast.IRI
    kind: str  # "before" | "after"
    threshold: ast.Literal_


class AddTemporalCondition(Transformation):
    """C1: add a temporal condition (before/after a sampled year/date) via a
    date-typed property of a variable whose type the query already asserts
    with `a <Type>`. Schema-aware (common/docs/PLAN.md phase 0): which property
    counts as date-typed for a given type, and what value to compare
    against, come from a `SchemaProvider`, never a hardcoded vocabulary.

    Precondition: the candidate subject is typed via `a <Type>` in the same
    `TriplesBlock` (see `_rdf_type_of`); the schema provider reports at least
    one property of that type whose range is a literal with an XSD
    calendar/temporal datatype (`XSD_TEMPORAL_DATATYPE_LOCAL_NAMES` —
    genuinely KG-agnostic, a fixed W3C standard, unlike "which property is a
    birth date"); that property isn't already used in the subject's own
    property list (adding a second binding of an already-used predicate
    under a fresh variable would be a near-duplicate mutant, not a
    meaningfully new one — same "don't offer a trivial restatement" reasoning
    `F1` already applies to an already-`BOUND`-filtered variable); and the
    schema provider can sample at least one literal value of the range's
    datatype to compare against (an untyped or differently typed sample is
    skipped).

    Tag: `subset` — the new triple can only exclude solutions where the
    subject lacks that property entirely, and the comparison only excludes
    further on top of that. True for both `kind`s ("before" and "after" both
    narrow, unlike `M3`'s `LIMIT`/`OFFSET` kinds, which point in opposite
    directions) — so, unlike `M3`, one uniform tag is correct here without
    needing `unknown`."""

    name = "C1"
    semantic_tag = "subset"

    def __init__(self, schema: SchemaProvider, predicate_ok=None):
        self.schema = schema
        self.predicate_ok = predicate_ok

    def applicable(self, query: ast.Query) -> list[Site]:
        sites: list[Site] = []
        for group, rebuild, index, tss_index, tss, type_iri in _typed_candidates(query):
            used = _used_predicate_texts(tss, query.prologue)
            for predicate in self.schema.properties_of_type(type_iri):
                if _best_effort_resolve(predicate, query.prologue) in used:
                    continue
                if not _predicate_allowed(self.predicate_ok, predicate, query.prologue):
                    continue
                prop_range = self.schema.property_range(predicate)
                if not isinstance(prop_range, LiteralRange):
                    continue
                if _xsd_local_name(prop_range.datatype) not in XSD_TEMPORAL_DATATYPE_LOCAL_NAMES:
                    continue
                # Only a literal typed like the property's range: an untyped
                # "1947-08-14" (the mirror has such `dbo:birthDate` values)
                # compared with an `xsd:date` isn't a date comparison, and the
                # `FILTER` then keeps every answer.
                range_local_name = _xsd_local_name(prop_range.datatype)
                thresholds = [
                    v
                    for v in self.schema.sample_values(type_iri, predicate)
                    if isinstance(v, ast.Literal_)
                    and v.datatype is not None
                    and _xsd_local_name(v.datatype) == range_local_name
                ]
                if not thresholds:
                    continue
                for threshold in thresholds[:VALUES_PER_SITE]:
                    for kind in ("before", "after"):
                        sites.append(
                            _TemporalConditionSite(
                                group=group,
                                rebuild=rebuild,
                                index=index,
                                tss_index=tss_index,
                                subject=tss.subject,
                                predicate=predicate,
                                kind=kind,
                                threshold=threshold,
                            )
                        )
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _TemporalConditionSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)

        fresh = fresh_var_name(all_var_names(query), prefix="date")
        new_vo = ast.VerbObjects(
            verb=ast.PathIRI(iri=site.predicate), objects=(ast.Var(name=fresh),)
        )
        new_triples = tuple(
            dataclasses.replace(tss, property_list=tss.property_list + (new_vo,))
            if i == site.tss_index
            else tss
            for i, tss in enumerate(block.triples)
        )
        new_block = dataclasses.replace(block, triples=new_triples)

        op = "<" if site.kind == "before" else ">"
        new_filter = ast.FilterPattern(
            constraint=ast.BinaryExpr(
                op=op,
                left=ast.VarExpr(var=ast.Var(name=fresh)),
                right=ast.LiteralExpr(literal=site.threshold),
            )
        )
        new_elements = tuple(
            new_block if i == site.index else e for i, e in enumerate(site.group.elements)
        ) + (new_filter,)
        new_group = dataclasses.replace(site.group, elements=new_elements)
        return site.rebuild(new_group)


@dataclasses.dataclass(frozen=True)
class _SpatialConditionSite(IndexedSite):
    """Same shape as `_TemporalConditionSite` (`index`/`tss_index` locate the
    `TriplesBlock`/`TriplesSameSubject` to attach to), but `place` is an `IRI`
    (a resource, not a literal) and `kind` picks between two structurally
    *different* AST shapes rather than two operators — see `AddSpatialCondition`
    for why a `FILTER` comparison isn't available here at all."""

    tss_index: int
    subject: ast.Term
    predicate: ast.IRI
    kind: str  # "at" | "elsewhere"
    place: ast.IRI


class AddSpatialCondition(Transformation):
    """C2: add a spatial condition (require a location-typed property to
    equal, or not equal, a sampled place) via a variable whose type the query
    already asserts with `a <Type>`. Schema-aware (common/docs/PLAN.md phase 0):
    which property counts as location-typed for a given type, and which
    place to compare against, come from a `SchemaProvider`.

    Unlike `C1`, "is this property spatial" isn't a fixed, KG-agnostic check
    (an XSD datatype is a closed W3C standard; "is this class a kind of
    Place" is KG-specific — DBpedia's anchor is `dbo:Place`, another KG might
    use a different IRI). `schema_provider.py`'s `is_subclass_of` deliberately
    leaves picking that anchor to the caller rather than hardcoding one, so
    this transformation takes it as a constructor argument (`place_class`)
    alongside `schema` — a second way a schema-aware transformation can need
    more than just a `SchemaProvider` to stay KG-agnostic, not only a reason
    to need one at all (`C1`'s reason).

    A real grammar gap shaped `apply()`'s two `kind`s: this project's
    `Expression` grammar has no bare-IRI term (`grammar.lark`'s `primary_expr`
    only allows a `var`, a `literal`, a parenthesized expression, or a
    built-in call — see its own rule), so `FILTER(?place = <iri>)` literally
    can't be written in this AST. Extending the grammar for this alone would
    be exactly the kind of premature/parallel machinery this catalog avoids
    when an existing construct already says the same thing: `"at"` requires
    the property to equal the sampled place directly as a triple object (no
    variable, no `FILTER` needed at all); `"elsewhere"` binds the property to
    a fresh variable (so the entity must have *some* value for it) and
    appends a `MINUS { subject predicate place }` to exclude the one sampled
    value — `MINUS`-as-inequality, using machinery `S7` already established,
    rather than inventing `!=` against a resource.

    Precondition: same as `C1` (`a`-typed subject in its own `TriplesBlock`,
    the candidate property not already used by that subject), except the
    schema provider's `property_range` must report a `ClassRange` whose class
    is (`is_subclass_of`) `place_class`, and `sample_values` must return at
    least one `IRI` (a literal wouldn't make sense as a place to require
    equality/inequality against).

    Tag: `subset` — both kinds only ever exclude solutions (missing the
    property entirely, or having the property but not matching/matching the
    excluded place), the same reasoning `C1` already uses for why one
    uniform tag (not `M3`'s `unknown`) is correct here."""

    name = "C2"
    semantic_tag = "subset"

    def __init__(self, schema: SchemaProvider, place_class: ast.IRI, predicate_ok=None):
        self.schema = schema
        self.place_class = place_class
        self.predicate_ok = predicate_ok

    def applicable(self, query: ast.Query) -> list[Site]:
        sites: list[Site] = []
        for group, rebuild, index, tss_index, tss, type_iri in _typed_candidates(query):
            used = _used_predicate_texts(tss, query.prologue)
            for predicate in self.schema.properties_of_type(type_iri):
                if _best_effort_resolve(predicate, query.prologue) in used:
                    continue
                if not _predicate_allowed(self.predicate_ok, predicate, query.prologue):
                    continue
                prop_range = self.schema.property_range(predicate)
                if not isinstance(prop_range, ClassRange):
                    continue
                if not self.schema.is_subclass_of(prop_range.class_iri, self.place_class):
                    continue
                places = [
                    v for v in self.schema.sample_values(type_iri, predicate) if isinstance(v, ast.IRI)
                ]
                if not places:
                    continue
                for place in places[:VALUES_PER_SITE]:
                    for kind in ("at", "elsewhere"):
                        sites.append(
                            _SpatialConditionSite(
                                group=group,
                                rebuild=rebuild,
                                index=index,
                                tss_index=tss_index,
                                subject=tss.subject,
                                predicate=predicate,
                                kind=kind,
                                place=place,
                            )
                        )
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _SpatialConditionSite)
        return _apply_iri_valued_condition(
            query,
            group=site.group,
            rebuild=site.rebuild,
            index=site.index,
            tss_index=site.tss_index,
            subject=site.subject,
            predicate=site.predicate,
            kind=site.kind,
            value=site.place,
            var_prefix="place",
        )


@dataclasses.dataclass(frozen=True)
class _OccupationConditionSite(IndexedSite):
    """Identical shape to `_SpatialConditionSite` — both are `C2`/`C3`-style
    "require or exclude one `IRI`-valued fact" sites, sharing
    `_apply_iri_valued_condition`. `C3`'s extra precondition (the subject's
    type is confirmed a kind of `person_class`) is checked once in
    `applicable()` and doesn't need to be carried on the site itself — nothing
    in `apply()` needs it again."""

    tss_index: int
    subject: ast.Term
    predicate: ast.IRI
    kind: str  # "at" | "elsewhere"
    occupation: ast.IRI


class AddOccupationCondition(Transformation):
    """C3: add a profession/occupation condition (require, or exclude, a
    sampled occupation) via a variable typed as a kind of person. Schema-aware
    (common/docs/PLAN.md phase 0): which type counts as "person", which property
    counts as occupation-typed, and which occupation to compare against, all
    come from a `SchemaProvider` plus two caller-supplied anchors — never a
    hardcoded vocabulary.

    Two anchors, not one: unlike `C2` (one `place_class` anchor on the
    *property's range*), `C3` needs a second check `C1`/`C2` don't —
    confirming the *subject itself* is a kind of person before even looking
    for an occupation property, since "occupation" only makes sense for a
    person-like entity (`person_class`), and separately which property's
    range counts as occupation-typed (`occupation_class`, checked the same
    way `C2` checks `place_class`). Both are KG-specific
    (`dbo:Person`/`dbo:Profession` on DBpedia might be different IRIs
    elsewhere), so both are constructor arguments, the same reasoning `C2`
    already uses for needing `place_class` at all.

    `apply()` reuses `C2`'s exact `_apply_iri_valued_condition` — an
    occupation is an `IRI`-valued fact just like a place, forced into the
    same "at" (direct triple) / "elsewhere" (`MINUS` exclusion) shape by the
    same grammar gap (`AddSpatialCondition`'s docstring: no bare-IRI `FILTER`
    term).

    Precondition: the candidate subject is typed via `a <Type>` in its own
    `TriplesBlock`, and that type is (`is_subclass_of`) `person_class`; the
    schema provider reports a property of that type whose range is
    (`is_subclass_of`) `occupation_class`, not already used by that subject;
    and `sample_values` returns at least one `IRI` occupation.

    `"elsewhere"` also makes a non-aggregate `SELECT` `DISTINCT`, as in `C2`.

    Tag: `subset` — same reasoning as `C1`/`C2`: both kinds only ever exclude
    solutions, so one uniform tag is correct without `M3`'s `unknown` hedge."""

    name = "C3"
    semantic_tag = "subset"

    def __init__(self, schema: SchemaProvider, person_class: ast.IRI, occupation_class: ast.IRI,
                 predicate_ok=None, reuse_predicate: bool = False):
        self.schema = schema
        self.person_class = person_class
        self.occupation_class = occupation_class
        self.predicate_ok = predicate_ok
        # 2026-11-07: a second occupation condition may use the predicate
        # the query already has (`dbo:occupation dbr:Actor ; dbo:occupation
        # dbr:Film_director`), with an occupation the query does not name
        # yet; without it the second one fell back to a dbp: twin.
        self.reuse_predicate = reuse_predicate

    def applicable(self, query: ast.Query) -> list[Site]:
        sites: list[Site] = []
        for group, rebuild, index, tss_index, tss, type_iri in _typed_candidates(query):
            if not self.schema.is_subclass_of(type_iri, self.person_class):
                continue
            used = _used_predicate_texts(tss, query.prologue)
            named = _iris_in(query, query.prologue)
            for predicate in self.schema.properties_of_type(type_iri):
                if _best_effort_resolve(predicate, query.prologue) in used and not self.reuse_predicate:
                    continue
                if not _predicate_allowed(self.predicate_ok, predicate, query.prologue):
                    continue
                prop_range = self.schema.property_range(predicate)
                if not isinstance(prop_range, ClassRange):
                    continue
                if not self.schema.is_subclass_of(prop_range.class_iri, self.occupation_class):
                    continue
                occupations = [
                    v for v in self.schema.sample_values(type_iri, predicate)
                    if isinstance(v, ast.IRI) and _best_effort_resolve(v, query.prologue) not in named
                ]
                if not occupations:
                    continue
                for occupation in occupations[:VALUES_PER_SITE]:
                    for kind in ("at", "elsewhere"):
                        sites.append(
                            _OccupationConditionSite(
                                group=group,
                                rebuild=rebuild,
                                index=index,
                                tss_index=tss_index,
                                subject=tss.subject,
                                predicate=predicate,
                                kind=kind,
                                occupation=occupation,
                            )
                        )
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _OccupationConditionSite)
        return _apply_iri_valued_condition(
            query,
            group=site.group,
            rebuild=site.rebuild,
            index=site.index,
            tss_index=site.tss_index,
            subject=site.subject,
            predicate=site.predicate,
            kind=site.kind,
            value=site.occupation,
            var_prefix="occupation",
        )


@dataclasses.dataclass(frozen=True)
class _SuperlativeSite(IndexedSite):
    """Same locate-the-attachment-point shape as `_TemporalConditionSite`
    (`index`/`tss_index` pin down where the new triple attaches), but
    `direction` picks `ASC`/`DESC` for the new top-level `ORDER BY`, not a
    `FILTER` operator — and `apply()` also rewrites the whole query's
    `SolutionModifier`, not just the local `WHERE` group it attaches the new
    triple to."""

    tss_index: int
    subject: ast.Term
    predicate: ast.IRI
    direction: str  # "ASC" | "DESC"


class AddSuperlativeCondition(Transformation):
    """Superlative: add `ORDER BY` (`ASC`/`DESC`) on a fresh, schema-selected
    orderable property of a variable whose type the query already asserts
    with `a <Type>`, plus `LIMIT 1` — turning a query into its "most/least
    X" version (`DESC` on a population figure: "the most populous"; `ASC` on
    a date: "the earliest"). Schema-aware (common/docs/PLAN.md phase 0): which
    property counts as orderable, and which one to pick, come from a
    `SchemaProvider`, never a hardcoded vocabulary.

    "Orderable" is `C1`'s XSD-datatype check, broadened: not just the fixed
    temporal set but also the fixed XSD numeric set
    (`XSD_ORDERABLE_DATATYPE_LOCAL_NAMES` = `XSD_TEMPORAL_DATATYPE_LOCAL_NAMES`
    `| XSD_NUMERIC_DATATYPE_LOCAL_NAMES`, both closed, KG-agnostic W3C
    standards) — so this stays a caller-side classification of
    `property_range`'s answer, not a new `SchemaProvider` method, the same
    reasoning `C1` already uses for "temporal".

    Unlike `C1`-`C3`, the new fact this adds isn't itself the restriction —
    the restriction is the top-level `SolutionModifier` change
    (`ORDER BY ... LIMIT 1`) that ranks and truncates on it. That's why
    `applicable()` only offers candidates from the query's *root* `WHERE`
    group (`_typed_candidates(query, root_only=True)`): a variable bound
    only inside a nested `OPTIONAL`/`UNION` branch, or inside a `MINUS`
    (which never exports its bindings to the enclosing group at all), isn't
    something a top-level `ORDER BY` could meaningfully sort by.

    Further preconditions, all about the query's *existing* solution
    modifiers, unique to this transformation:

    - a query that already has an `ORDER BY` or `LIMIT` is skipped rather
      than overwritten — silently replacing an existing modifier would
      destroy information a chain's earlier step (or the seed query itself)
      put there on purpose, the same "don't offer a trivial restatement of
      something already there" reasoning `C1` already applies to an
      already-used predicate;
    - a query with an `OFFSET` is skipped too: adding `LIMIT 1` to it would
      pick the (N+1)-th row, not the most/least one the question text says;
    - an aggregate query (`GROUP BY`, or `COUNT` in the projection) is
      skipped: the new triple would sit inside the grouped pattern and
      change the counts themselves (not a `subset` of the original rows),
      and the fresh sort variable isn't in scope after grouping, so the
      `ORDER BY` would sort nothing.

    `SELECT DISTINCT` is fine: SPARQL 1.1 applies `ORDER BY` before
    projection and `DISTINCT` (which must keep the order), so sorting by
    the fresh, unprojected variable is valid there, and `LIMIT 1` still
    returns the top-ranked answer.

    `excluded_predicates` (full IRIs) are never sorted by: a KG-specific
    choice the caller makes, e.g. DBpedia's `dbo:birthYear`/`dbo:deathYear`,
    which duplicate `dbo:birthDate`/`dbo:deathDate` -- both gave "is the
    oldest" for two different queries (2026-10-03 decision).

    Tag: `subset` — the new triple can only exclude solutions lacking that
    property at all (`C1`/`C2`/`C3`'s own reasoning), and `LIMIT 1` then
    keeps exactly one real solution out of whatever remains — a specific row
    from the original result set, never a row that wasn't already there, so
    the composition is `subset` too, not `unknown`."""

    name = "Superlative"
    semantic_tag = "subset"

    def __init__(self, schema: SchemaProvider, excluded_predicates: "frozenset[str] | set[str]" = frozenset(),
                 predicate_ok=None):
        self.schema = schema
        self.excluded_predicates = frozenset(excluded_predicates)
        self.predicate_ok = predicate_ok

    def applicable(self, query: ast.Query) -> list[Site]:
        if not isinstance(query.form, ast.SelectQuery):
            return []
        select_query = query.form
        modifier = select_query.modifier
        if (
            modifier.order_by is not None
            or modifier.limit is not None
            or modifier.offset is not None
            or is_aggregate_query(select_query)
        ):
            return []

        sites: list[Site] = []
        for group, rebuild, index, tss_index, tss, type_iri in _typed_candidates(
            query, root_only=True
        ):
            used = _used_predicate_texts(tss, query.prologue)
            for predicate in self.schema.properties_of_type(type_iri):
                resolved = _best_effort_resolve(predicate, query.prologue)
                if resolved in used or resolved in self.excluded_predicates:
                    continue
                if not _predicate_allowed(self.predicate_ok, predicate, query.prologue):
                    continue
                prop_range = self.schema.property_range(predicate)
                if not isinstance(prop_range, LiteralRange):
                    continue
                if _xsd_local_name(prop_range.datatype) not in XSD_ORDERABLE_DATATYPE_LOCAL_NAMES:
                    continue
                for direction in ("ASC", "DESC"):
                    sites.append(
                        _SuperlativeSite(
                            group=group,
                            rebuild=rebuild,
                            index=index,
                            tss_index=tss_index,
                            subject=tss.subject,
                            predicate=predicate,
                            direction=direction,
                        )
                    )
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _SuperlativeSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)

        fresh = fresh_var_name(all_var_names(query), prefix="rank")
        new_vo = ast.VerbObjects(
            verb=ast.PathIRI(iri=site.predicate), objects=(ast.Var(name=fresh),)
        )
        new_triples = tuple(
            dataclasses.replace(tss, property_list=tss.property_list + (new_vo,))
            if i == site.tss_index
            else tss
            for i, tss in enumerate(block.triples)
        )
        new_block = dataclasses.replace(block, triples=new_triples)
        new_elements = tuple(
            new_block if i == site.index else e for i, e in enumerate(site.group.elements)
        )
        new_group = dataclasses.replace(site.group, elements=new_elements)
        new_query = site.rebuild(new_group)

        select_query = new_query.form
        assert isinstance(select_query, ast.SelectQuery)
        order_condition = ast.OrderCondition(
            direction=site.direction, expr=ast.VarExpr(var=ast.Var(name=fresh))
        )
        new_modifier = dataclasses.replace(
            select_query.modifier, order_by=(order_condition,), limit=1
        )
        new_form = dataclasses.replace(select_query, modifier=new_modifier)
        return dataclasses.replace(new_query, form=new_form)


#: Bounded combination-size search for `ResolveEntityViaNestedQuery` (below):
#: try every single distinguishing fact first, then every *pair*, stopping at
#: the first combination `resolves_uniquely` confirms. Kept deliberately
#: small and explicit (not "search until it works") — this project's own
#: "don't build machinery bigger than what's needed" discipline, and combos
#: grow combinatorially in the number of candidate facts (`C(n, 2)` pairs per
#: entity); 2 already covers the motivating case ("borders France" alone
#: isn't unique, "borders France" + "borders Poland" is). Not every entity
#: has *any* combination up to this size that resolves uniquely — `D1` simply
#: doesn't offer a site there, the same "skip, don't guess" precedent
#: `AddSuperlativeCondition` already set for aggregate queries.
_MAX_COMBINATION_SIZE = 2

#: How many candidate facts (after excluding `NAME_LABEL_PREDICATE_IRIS`) to
#: even consider combining, per entity and per direction (outgoing, then
#: incoming) — bounds `C(n, 2)` from a schema that happens to report many
#: facts about one entity. A real, stated limit, not a silent truncation: an
#: entity with more distinguishing facts than this simply searches only the
#: first `_MAX_CANDIDATE_FACTS` of each kind. Also caps `D2`'s incoming
#: candidates per constant.
_MAX_CANDIDATE_FACTS = 12

_RDF_TYPE_IRI = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"


def _incoming_candidates(
    schema: SchemaProvider,
    entity: ast.IRI,
    exclude_predicate: ast.IRI | None,
    prologue: ast.Prologue,
) -> list[IncomingFact]:
    """`schema.incoming_properties(entity)`, minus facts no description
    should use, capped at `_MAX_CANDIDATE_FACTS`: `rdf:type` (`Y a E` makes
    `E` a class, and "the type of Y" isn't a description of it) and
    self-references (`E p E`). Shared by `D1` and `D2`."""

    entity_text = _best_effort_resolve(entity, prologue)
    return [
        fact
        for fact in schema.incoming_properties(entity, exclude_predicate=exclude_predicate)
        if fact.predicate.text != _RDF_TYPE_IRI
        and _best_effort_resolve(fact.subject, prologue) != entity_text
    ][:_MAX_CANDIDATE_FACTS]


def _find_distinguishing_combination(
    schema: SchemaProvider,
    entity: ast.IRI,
    exclude_predicate: ast.IRI,
    prologue: ast.Prologue,
) -> tuple[Fact, ...] | None:
    """Search increasing-size combinations of `entity`'s distinguishing facts
    (outgoing ones, excluding tautological name/label restatements, then
    incoming ones via `_incoming_candidates`; both excluding the original
    triple's own predicate) for the smallest one `resolves_uniquely`
    confirms pins `entity` down uniquely. Returns `None` if none up to
    `_MAX_COMBINATION_SIZE` does — not every entity can be resolved this way,
    and that's a real, expected outcome, not an error."""

    candidates: list[Fact] = [
        (predicate, value)
        for predicate, value in schema.distinguishing_properties(
            entity, exclude_predicate=exclude_predicate
        )
        if predicate.text not in NAME_LABEL_PREDICATE_IRIS
    ][:_MAX_CANDIDATE_FACTS]
    candidates += _incoming_candidates(schema, entity, exclude_predicate, prologue)

    for size in range(1, _MAX_COMBINATION_SIZE + 1):
        for combo in itertools.combinations(candidates, size):
            if schema.resolves_uniquely(combo, expected=entity):
                return combo
    return None


@dataclasses.dataclass(frozen=True)
class _EntityResolutionSite(IndexedSite):
    """`index` locates the `TriplesBlock`; `tss_index`/`vo_index`/`obj_index`
    pin down exactly which object position holds the constant `entity` being
    replaced (a `TriplesSameSubject` can have several `VerbObjects` entries
    via `;`, and each of those can have several objects via `,` — all three
    indices are needed to name one exact position, not just `tss_index`).
    `facts` is the already `resolves_uniquely`-verified combination of
    facts `apply()` puts in the nested sub-query: outgoing `(predicate,
    value)` pairs with the fresh variable as subject, `IncomingFact`s with
    it as object."""

    tss_index: int
    vo_index: int
    obj_index: int
    entity: ast.IRI
    facts: tuple[Fact, ...]


class ResolveEntityViaNestedQuery(Transformation):
    """D1: replace a constant entity (an `IRI` in object position of some
    triple) with a fresh variable resolved by a nested `{ SELECT ... }`
    sub-query binding that variable via a *combination* of *different*
    properties — e.g. `res:Germany` (object of `dbo:borders`) becomes
    "?resolved" joined by `{ SELECT ?resolved WHERE { ?resolved
    dbo:neighboringCountry res:France ; dbo:neighboringCountry res:Poland } }`
    ("the country bordering France and Poland"), turning a query that names
    the entity directly into one that names it periphrastically instead
    (docs/TRANSFORMATIONS.md's `D1` entry; the working name in
    common/docs/PLAN.md's "Planned next" section, mechanically realized here via a
    real `SubSelect` rather than `D1`'s original text-only framing).

    **Why a combination, not a single fact.** An earlier version of this
    class used the *first* single fact `resolves_uniquely` confirmed —
    almost always `rdfs:label`, since an entity's own label is trivially
    "unique" to it. That's not a real periphrastic description at all: "the
    entity labeled 'Germany'" carries no more information than the constant
    IRI it replaces, just restated — real user feedback on that version
    (common/docs/JOURNAL.md) is why `NAME_LABEL_PREDICATE_IRIS` is now excluded from
    candidates outright, and why `_find_distinguishing_combination` searches
    real relational combinations instead: a single fact ("borders France")
    is often not unique by itself, but a small combination of them
    ("borders France" *and* "borders Poland") can be — the actual mechanism
    this transformation now implements, not just a single-fact lookup.

    Needed `grammar.lark`/`ast_nodes.py`/`parser.py`/`serializer.py` support
    for a nested `{ SELECT ... }` graph-pattern element
    (`ast.SubSelectPattern`) first — this project's grammar had no `SubSelect`
    production at all before this transformation (common/docs/PLAN.md, checked
    2026-09-20).

    Precondition, and why the tag is always `equiv` (never `unknown`): a
    candidate combination of facts about `entity` is only ever offered as a
    site if `schema.resolves_uniquely(combo, expected=entity)` already
    confirms the conjunction has exactly one solution and it's `entity`
    itself (`_find_distinguishing_combination`) — so every site this class
    ever offers is already a data-verified, unique description, and not
    every entity gets one (`_MAX_COMBINATION_SIZE` is a real, bounded search,
    not exhaustive). Unlike `C1`-`C3`, this doesn't need a broader
    precondition search: `applicable()` considers every plain-`IRI`-predicate
    triple's `IRI`-valued objects (skipping the `a`/`RdfTypeAbbrev` verb —
    resolving a *type* constant periphrastically isn't this transformation's
    job) and searches for a verified combination itself, rather than
    surfacing an unverified candidate with a weaker tag
    (docs/TRANSFORMATIONS.md's `D1` entry allows `unknown` for an unverified
    description; this class simply never offers one, keeping every site it
    does offer honestly `equiv`).

    **Incoming facts** (2026-09-25): candidates include facts pointing *to*
    the entity (`schema.incoming_properties`, e.g. `dbr:Germany
    dbo:capital ?resolved` for `dbr:Berlin`), not just facts it asserts
    itself -- the gap noted when `D1` was first built ("the country where
    Frankfurt am Main is located"). In the sub-query they become
    `<other> predicate ?resolved` triples. Outgoing candidates are tried
    first, so an entity a combination of outgoing facts already resolved
    keeps its old description unless a smaller incoming one exists.

    Scope: only object-position constants are handled (the common shape in
    the seed corpus, e.g. `?x dbo:award res:Nobel_Prize_in_Literature`); a
    constant subject is not yet supported — a documented boundary, not a
    silent gap, matching this project's own "boundary explicit, not guessed"
    discipline (`dedup.py`'s `TriplesBlock`-vs-`MINUS` ordering boundary is
    the same kind of choice). Also doesn't look for candidates inside an
    already-nested sub-query's own `WHERE` (`iter_group_patterns` doesn't
    walk into `SubSelectPattern` at all) — a sub-query is its own scope in
    real SPARQL, so reaching into one from outside would be a correctness
    risk, not just an omission."""

    name = "D1"
    semantic_tag = "equiv"

    def __init__(self, schema: SchemaProvider):
        self.schema = schema

    def applicable(self, query: ast.Query) -> list[Site]:
        sites: list[Site] = []
        for group, rebuild in iter_group_patterns(query):
            for index, elt in enumerate(group.elements):
                if not isinstance(elt, ast.TriplesBlock):
                    continue
                for tss_index, tss in enumerate(elt.triples):
                    for vo_index, vo in enumerate(tss.property_list):
                        if not isinstance(vo.verb, ast.PathIRI):
                            continue
                        predicate = vo.verb.iri
                        for obj_index, obj in enumerate(vo.objects):
                            if not isinstance(obj, ast.IRI):
                                continue
                            combo = _find_distinguishing_combination(
                                self.schema,
                                obj,
                                exclude_predicate=predicate,
                                prologue=query.prologue,
                            )
                            if combo is None:
                                continue
                            sites.append(
                                _EntityResolutionSite(
                                    group=group,
                                    rebuild=rebuild,
                                    index=index,
                                    tss_index=tss_index,
                                    vo_index=vo_index,
                                    obj_index=obj_index,
                                    entity=obj,
                                    facts=combo,
                                )
                            )
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _EntityResolutionSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)

        fresh = fresh_var_name(all_var_names(query), prefix="resolved")
        fresh_var = ast.Var(name=fresh)

        def replace_in_tss(tss: ast.TriplesSameSubject) -> ast.TriplesSameSubject:
            vo = tss.property_list[site.vo_index]
            new_objects = tuple(
                fresh_var if j == site.obj_index else o for j, o in enumerate(vo.objects)
            )
            new_vo = dataclasses.replace(vo, objects=new_objects)
            new_property_list = tuple(
                new_vo if j == site.vo_index else v for j, v in enumerate(tss.property_list)
            )
            return dataclasses.replace(tss, property_list=new_property_list)

        new_triples = tuple(
            replace_in_tss(tss) if i == site.tss_index else tss
            for i, tss in enumerate(block.triples)
        )
        new_block = dataclasses.replace(block, triples=new_triples)

        outgoing = tuple(
            ast.VerbObjects(verb=ast.PathIRI(iri=fact[0]), objects=(fact[1],))
            for fact in site.facts
            if not isinstance(fact, IncomingFact)
        )
        sub_triples = (
            (ast.TriplesSameSubject(subject=fresh_var, property_list=outgoing),)
            if outgoing
            else ()
        ) + tuple(
            ast.TriplesSameSubject(
                subject=fact.subject,
                property_list=(
                    ast.VerbObjects(verb=ast.PathIRI(iri=fact.predicate), objects=(fresh_var,)),
                ),
            )
            for fact in site.facts
            if isinstance(fact, IncomingFact)
        )
        sub_select = ast.SelectQuery(
            distinct=False,
            select_clause=ast.SelectClauseItems((ast.SelectVar(fresh_var),)),
            where=ast.GroupGraphPattern(elements=(ast.TriplesBlock(triples=sub_triples),)),
            modifier=ast.SolutionModifier(),
        )
        new_elements = tuple(
            new_block if i == site.index else e for i, e in enumerate(site.group.elements)
        ) + (ast.SubSelectPattern(query=sub_select),)
        new_group = dataclasses.replace(site.group, elements=new_elements)
        return site.rebuild(new_group)


@dataclasses.dataclass(frozen=True)
class _RelationDescriptionSite(IndexedSite):
    """`index`/`tss_index` locate the `TriplesSameSubject`; `vo_index`/
    `obj_index` the object position holding `entity`, or both `None` when
    `entity` is that `TriplesSameSubject`'s subject. `fact` is the
    already-verified `IncomingFact` (`subject predicate entity`, and
    `subject` has no other `predicate` value)."""

    tss_index: int
    vo_index: int | None
    obj_index: int | None
    entity: ast.IRI
    fact: IncomingFact


class DescribeEntityViaRelation(Transformation):
    """D2: "the X of Y" -- replace a constant entity `E` with a fresh
    variable `?e` and add one triple `Y p ?e`, where `Y p E` holds and `Y`
    has no other `p` value: `?org dbo:location dbr:Berlin` becomes
    `?org dbo:location ?e . dbr:Germany dbo:capital ?e` ("organizations
    located in the capital of Germany"). Second item of
    `common/docs/QALD9PLUS_TECHNIQUES.md`'s implementation queue: 27 real
    QALD-9-plus questions, written this way -- a flat join through one
    functional hop, never a nested `SELECT`. That is the difference from
    `D1`, which also takes incoming facts now but puts its description in a
    sub-query and may combine two facts.

    Both constant positions count: an object (`?x p E`, not the `a` verb --
    a class constant isn't an entity to describe) and a subject (`E p ?x`,
    QALD's "population of the capital of Australia"). Candidates are
    `_incoming_candidates` (no `rdf:type`, no self-reference, at most
    `_MAX_CANDIDATE_FACTS` per constant); for an object position the
    triple's own predicate is excluded too, as in `D1` -- "books whose
    author is the author of On the Road" restates the relation the query
    already asks about. One site per verified fact.

    Tag: `equiv`, verified per site like `D1`'s:
    `resolves_uniquely((IncomingFact(Y, p),), E)` confirms `Y p ?e` has
    exactly one solution, `E`, so the join binds `?e` to `E` and nothing
    else. Relative to the data the `SchemaProvider` reads: a property with
    one value in a local mirror can have more on the live KG.

    Only the chosen position is replaced; other occurrences of `E` stay
    constants. Applying `D2` again can describe `Y` in turn ("the capital
    of the country where X was born"), the two-hop chains QALD also has.
    Like `D1`, doesn't reach into a nested sub-query's own `WHERE`."""

    name = "D2"
    semantic_tag = "equiv"

    def __init__(self, schema: SchemaProvider):
        self.schema = schema

    def _sites_for(
        self, query, group, rebuild, index, tss_index, vo_index, obj_index, entity, exclude
    ):
        """One site per verified incoming fact about `entity` at this
        position; `exclude` is the triple's own predicate, or `None`."""
        for fact in _incoming_candidates(self.schema, entity, exclude, query.prologue):
            if self.schema.resolves_uniquely((fact,), expected=entity):
                yield _RelationDescriptionSite(
                    group=group,
                    rebuild=rebuild,
                    index=index,
                    tss_index=tss_index,
                    vo_index=vo_index,
                    obj_index=obj_index,
                    entity=entity,
                    fact=fact,
                )

    def applicable(self, query: ast.Query) -> list[Site]:
        sites: list[Site] = []
        for group, rebuild in iter_group_patterns(query):
            for index, elt in enumerate(group.elements):
                if not isinstance(elt, ast.TriplesBlock):
                    continue
                for tss_index, tss in enumerate(elt.triples):
                    if isinstance(tss.subject, ast.IRI):
                        sites.extend(
                            self._sites_for(
                                query, group, rebuild, index, tss_index, None, None, tss.subject, None
                            )
                        )
                    for vo_index, vo in enumerate(tss.property_list):
                        if not isinstance(vo.verb, ast.PathIRI):
                            continue
                        for obj_index, obj in enumerate(vo.objects):
                            if isinstance(obj, ast.IRI):
                                sites.extend(
                                    self._sites_for(
                                        query, group, rebuild, index, tss_index,
                                        vo_index, obj_index, obj, vo.verb.iri,
                                    )
                                )
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _RelationDescriptionSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)

        fresh_var = ast.Var(name=fresh_var_name(all_var_names(query), prefix="e"))
        tss = block.triples[site.tss_index]
        if site.vo_index is None:
            new_tss = dataclasses.replace(tss, subject=fresh_var)
        else:
            vo = tss.property_list[site.vo_index]
            new_vo = dataclasses.replace(
                vo,
                objects=tuple(
                    fresh_var if j == site.obj_index else o for j, o in enumerate(vo.objects)
                ),
            )
            new_tss = dataclasses.replace(
                tss,
                property_list=tuple(
                    new_vo if j == site.vo_index else v for j, v in enumerate(tss.property_list)
                ),
            )
        hop = ast.TriplesSameSubject(
            subject=site.fact.subject,
            property_list=(
                ast.VerbObjects(verb=ast.PathIRI(iri=site.fact.predicate), objects=(fresh_var,)),
            ),
        )
        new_block = dataclasses.replace(
            block,
            triples=tuple(
                new_tss if i == site.tss_index else t for i, t in enumerate(block.triples)
            )
            + (hop,),
        )
        new_elements = tuple(
            new_block if i == site.index else e for i, e in enumerate(site.group.elements)
        )
        return site.rebuild(dataclasses.replace(site.group, elements=new_elements))


#: How many of `types_at`'s most frequent classes `AnswerType` considers per
#: variable, before dropping the ones a more specific candidate implies --
#: bounds the pairwise `is_subclass_of` checks (one `ASK` each on a live
#: endpoint).
_MAX_TYPE_CANDIDATES = 8


def _type_asserting_subjects(query: ast.Query, type_texts: set[str]) -> set[ast.Term]:
    """Every subject that some triple anywhere in `query` (any group, any
    sub-query) gives a type: the `a` verb, or a plain-IRI verb resolving
    to one of `type_texts`."""

    subjects: set[ast.Term] = set()

    def visit(node: object) -> None:
        if isinstance(node, ast.TriplesSameSubject):
            for vo in node.property_list:
                if isinstance(vo.verb, ast.RdfTypeAbbrev) or (
                    isinstance(vo.verb, ast.PathIRI)
                    and _best_effort_resolve(vo.verb.iri, query.prologue) in type_texts
                ):
                    subjects.add(node.subject)
        elif dataclasses.is_dataclass(node):
            for field in dataclasses.fields(node):
                visit(getattr(node, field.name))
        elif isinstance(node, (tuple, list)):
            for item in node:
                visit(item)

    visit(query.form)
    return subjects


@dataclasses.dataclass(frozen=True)
class _AnswerTypeSite(IndexedSite):
    """`index` locates the root-group `TriplesBlock` holding the triple the
    candidate type came from; `apply()` appends `var <type> type_iri` to
    it."""

    var: ast.Var
    type_iri: ast.IRI


class RestrictAnswerType(Transformation):
    """AnswerType: give an untyped answer variable a type, `?v a <Class>` --
    "where did Obama study?" becomes "at which *university* did Obama
    study?" (`dbr:Barack_Obama dbo:education ?uri . ?uri a dbo:University`).
    Third item of `common/docs/QALD9PLUS_TECHNIQUES.md`'s implementation
    queue, ~20 QALD-9-plus questions ("in which city ...").

    The candidate classes come from the data, not from the predicate's
    declared range: `schema.types_at` on one triple of the root `WHERE`
    group that binds the variable, as subject (`?v p o`) or object
    (`s p ?v`). A triple whose other end is a constant is preferred --
    Obama's own places of study, not everything anyone studied at -- and
    the first triple with any typed terms is used. Of its
    `_MAX_TYPE_CANDIDATES` most frequent classes, one that another
    candidate is a subclass of is dropped (`dbo:Place` next to `dbo:City`
    says nothing new); one site per remaining class. On a graph with no
    `rdfs:subClassOf` facts (the local mirrors) nothing is dropped.

    Preconditions:

    - a `SELECT` query; the variable is a plain projected one (`SELECT *`
      and expression projections are skipped: which variable is "the
      answer" would be a guess);
    - the variable has no type anywhere in the query yet -- narrowing an
      existing type to a subclass is a different move;
    - no `LIMIT`/`OFFSET`: under `Superlative`'s `LIMIT 1` a type
      restriction changes which row wins ("the youngest city" is not one
      of "the youngest places" in general), so the result would not be a
      subset;
    - not an aggregate query: the type triple would change the counts;
    - the binding triple is in the root group: inside an `OPTIONAL` the
      new triple would only unbind the variable, not drop rows.

    `type_predicate` is the KG's typing predicate (e.g. `wdt:P31` on
    Wikidata); `None` means `rdf:type`, written `a` -- the form `C1`-`C3`
    and `Superlative` recognize, so after this step they can act on the
    variable too.

    Tag: `subset` -- one more required triple only drops rows."""

    name = "AnswerType"
    semantic_tag = "subset"

    def __init__(self, schema: SchemaProvider, type_predicate: ast.IRI | None = None):
        self.schema = schema
        self.type_predicate = type_predicate

    def _type_texts(self, prologue: ast.Prologue) -> set[str]:
        texts = {_RDF_TYPE_IRI}
        if self.type_predicate is not None:
            texts.add(_best_effort_resolve(self.type_predicate, prologue))
        return texts

    def _binding_triples(self, group, var, type_texts, prologue):
        """`(index, predicate, position, other_end)` for every plain-IRI,
        non-type triple of `group`'s own `TriplesBlock`s binding `var`,
        constant `other_end` first."""

        found = []
        for index, elt in enumerate(group.elements):
            if not isinstance(elt, ast.TriplesBlock):
                continue
            for tss in elt.triples:
                for vo in tss.property_list:
                    if not isinstance(vo.verb, ast.PathIRI):
                        continue
                    predicate = vo.verb.iri
                    if _best_effort_resolve(predicate, prologue) in type_texts:
                        continue
                    if tss.subject == var:
                        for obj in vo.objects:
                            end = obj if isinstance(obj, (ast.IRI, ast.Literal_)) else None
                            found.append((index, predicate, "subject", end))
                    elif var in vo.objects:
                        end = tss.subject if isinstance(tss.subject, ast.IRI) else None
                        found.append((index, predicate, "object", end))
        return sorted(found, key=lambda t: t[3] is None)

    def _most_specific(self, classes: list[ast.IRI]) -> list[ast.IRI]:
        return [
            c
            for c in classes
            if not any(d != c and self.schema.is_subclass_of(d, c) for d in classes)
        ]

    def applicable(self, query: ast.Query) -> list[Site]:
        if not isinstance(query.form, ast.SelectQuery):
            return []
        select_query = query.form
        modifier = select_query.modifier
        if (
            modifier.limit is not None
            or modifier.offset is not None
            or is_aggregate_query(select_query)
            or not isinstance(select_query.select_clause, ast.SelectClauseItems)
        ):
            return []

        type_texts = self._type_texts(query.prologue)
        typed = _type_asserting_subjects(query, type_texts)
        group, rebuild = next(iter_group_patterns(query))
        sites: list[Site] = []
        for item in select_query.select_clause.items:
            if not isinstance(item, ast.SelectVar) or item.var in typed:
                continue
            var = item.var
            for index, predicate, position, other_end in self._binding_triples(
                group, var, type_texts, query.prologue
            ):
                classes = self.schema.types_at(predicate, position, other_end)
                if not classes:
                    continue
                for type_iri in self._most_specific(classes[:_MAX_TYPE_CANDIDATES]):
                    sites.append(
                        _AnswerTypeSite(
                            group=group,
                            rebuild=rebuild,
                            index=index,
                            var=var,
                            type_iri=type_iri,
                        )
                    )
                break
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _AnswerTypeSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)

        verb = (
            ast.RdfTypeAbbrev()
            if self.type_predicate is None
            else ast.PathIRI(iri=self.type_predicate)
        )
        type_triple = ast.TriplesSameSubject(
            subject=site.var,
            property_list=(ast.VerbObjects(verb=verb, objects=(site.type_iri,)),),
        )
        new_block = dataclasses.replace(block, triples=block.triples + (type_triple,))
        new_elements = tuple(
            new_block if i == site.index else e for i, e in enumerate(site.group.elements)
        )
        return site.rebuild(dataclasses.replace(site.group, elements=new_elements))
