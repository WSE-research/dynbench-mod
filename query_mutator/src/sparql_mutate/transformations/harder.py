"""Harder mutations for the difficulty-ranking experiments (2026-11-12, experiments/EXPERIMENTS.md "Harder
mutation kinds"): the condition kinds of `conditions.py` all sit at a hazard <= 0.05 for gemma-4-26B, too
close to the ceiling to separate, so these add operations a model has to get right on top of the base fact.

- `SecondSuperlative`: the n-th instead of the first of an order ("... is the second oldest"):
  `AddSuperlativeCondition`'s `ORDER BY ... LIMIT 1` with `OFFSET 1` and `SELECT DISTINCT`.
- `RelativeDateCondition`: a date compared with another entity's date ("... were born before Kwame Nkrumah was
  born"): `?x D ?d . R D ?r . FILTER(?d < ?r)`, `R` one of the query's answers (`schema.holder_of`).
- `AddAgeCondition`: the age at death against a round number ("... died before the age of 50"): YEAR/MONTH/DAY
  arithmetic on birth and death dates (`ast.FuncCall`, `+`/`-` in the grammar, 2026-11-12).
- `AddMultiValueCondition`: at least two values of a property ("... have at least two occupations listed"):
  `?x P ?m1 . ?x P ?m2 . FILTER(?m1 != ?m2)` -- no aggregate needed, so the AST and its grammar stay as they are.

Both keep `C1`/`C3`-style preconditions (a subject typed with `a <Type>` in its own block) and leave which
mutants are empty or unchanged to the caller (the stream's `predict`)."""

from __future__ import annotations

import dataclasses

from sparql_common import ast_nodes as ast

from .base import IndexedSite, Site, Transformation, all_var_names, fresh_var_name, iter_group_patterns
from .conditions import (
    AddSuperlativeCondition, AddTemporalCondition, _SuperlativeSite, _TemporalConditionSite, _typed_candidates)


class SecondSuperlative(AddSuperlativeCondition):
    """`AddSuperlativeCondition` with `OFFSET 1`: the answer ranked second ("Which person ... is the second
    oldest?"). Same sites (orderable literal properties, both directions), same `subset` tag."""

    name = "Superlative2"

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _SuperlativeSite)
        first = super().apply(query, site)
        form = first.form
        assert isinstance(form, ast.SelectQuery)
        # DISTINCT: DBpedia Live repeats rows (triples in several graphs, two birth dates), and without it the
        # "second" row can be the first answer again (harder-3, 2026-11-12: 18 of 22 failures)
        return dataclasses.replace(first, form=dataclasses.replace(
            form, distinct=True, modifier=dataclasses.replace(form.modifier, offset=1)))


def _is_distinct_filter(c) -> bool:
    """`?a != ?b`, or a `&&` of such (MultiValue's filter)."""
    if isinstance(c, ast.BinaryExpr) and c.op == "&&":
        return _is_distinct_filter(c.left) and _is_distinct_filter(c.right)
    return (isinstance(c, ast.BinaryExpr) and c.op == "!=" and isinstance(c.left, ast.VarExpr)
            and isinstance(c.right, ast.VarExpr))


class ThirdSuperlative(AddSuperlativeCondition):
    """`SecondSuperlative` with `OFFSET 2` ("... is the third oldest"; QALD "8th president", 2026-11-12)."""

    name = "Superlative3"

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _SuperlativeSite)
        first = super().apply(query, site)
        form = first.form
        assert isinstance(form, ast.SelectQuery)
        return dataclasses.replace(first, form=dataclasses.replace(
            form, distinct=True, modifier=dataclasses.replace(form.modifier, offset=2)))


@dataclasses.dataclass(frozen=True)
class _MultiValueSite(IndexedSite):
    tss_index: int
    subject: ast.Term
    predicate: ast.IRI


class AddMultiValueCondition(Transformation):
    """At least two distinct values of `predicate` for a typed subject: `?x P ?m1 . ?x P ?m2 .
    FILTER(?m1 != ?m2)`. `predicates` (full IRIs) are the properties offered -- the caller's list of the
    ones its wording covers ("have at least two occupations listed"); the property may already be in the
    query ("received the Nobel Prize, and have received at least two awards"). Tag `subset`."""

    name = "MultiValue"
    semantic_tag = "subset"

    def __init__(self, predicates: "list[str] | tuple[str, ...]", k: int = 2):
        """`k` values at least (2026-11-12, harder-7: k = 3, "at least three", name `MultiValue3`; QALD's
        `HAVING(COUNT(?language) > 2)` without an aggregate: k variables, pairwise `!=`)."""
        self.predicates = tuple(predicates)
        self.k = k
        if k != 2:
            self.name = f"MultiValue{k}"

    def applicable(self, query: ast.Query) -> list[Site]:
        if not isinstance(query.form, ast.SelectQuery):
            return []
        modifier = query.form.modifier
        if modifier.order_by is not None or modifier.limit is not None or modifier.offset is not None:
            return []
        sites: list[Site] = []
        for group, rebuild, index, tss_index, tss, _type in _typed_candidates(query, root_only=True):
            if any(isinstance(e, ast.FilterPattern) and _is_distinct_filter(e.constraint)
                   for e in group.elements):  # one MultiValue per query
                continue
            for p in self.predicates:
                sites.append(_MultiValueSite(group=group, rebuild=rebuild, index=index, tss_index=tss_index,
                                             subject=tss.subject, predicate=ast.IRI(kind="full", text=p)))
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _MultiValueSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)
        names = all_var_names(query)
        vs: list[str] = []
        for _ in range(self.k):
            vs.append(fresh_var_name(names | set(vs), prefix="m"))
        new_vo = ast.VerbObjects(verb=ast.PathIRI(iri=site.predicate), objects=tuple(ast.Var(name=v) for v in vs))
        new_triples = tuple(
            dataclasses.replace(tss, property_list=tss.property_list + (new_vo,)) if i == site.tss_index else tss
            for i, tss in enumerate(block.triples)
        )
        constraint = None
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                ne = ast.BinaryExpr(op="!=", left=ast.VarExpr(var=ast.Var(name=vs[i])),
                                    right=ast.VarExpr(var=ast.Var(name=vs[j])))
                constraint = ne if constraint is None else ast.BinaryExpr(op="&&", left=constraint, right=ne)
        new_filter = ast.FilterPattern(constraint=constraint)
        new_elements = tuple(
            dataclasses.replace(block, triples=new_triples) if i == site.index else e
            for i, e in enumerate(site.group.elements)
        ) + (new_filter,)
        return site.rebuild(dataclasses.replace(site.group, elements=new_elements))


@dataclasses.dataclass(frozen=True)
class _RelativeDateSite(_TemporalConditionSite):
    reference: "ast.IRI | None" = None


class RelativeDateCondition(AddTemporalCondition):
    """`AddTemporalCondition` with another entity's date in place of the literal: `?x D ?d . R D ?r .
    FILTER(?d < ?r)` ("before"; ">" "after"). `R` is an entity holding the literal `C1` would compare with:
    `schema.holder_of(D, value)` (the stream's `FocusedProvider`: one of the answers being mutated), so the
    condition splits the answers as `C1`'s would. Sites without a holder are left out. Tag `subset`."""

    name = "RelativeDate"

    def applicable(self, query: ast.Query) -> list[Site]:
        sites: list[Site] = []
        for site in super().applicable(query):
            reference = self.schema.holder_of(site.predicate, site.threshold)
            if reference is not None:
                sites.append(_RelativeDateSite(**{f.name: getattr(site, f.name) for f in dataclasses.fields(site)},
                                               reference=reference))
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _RelativeDateSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)
        names = all_var_names(query)
        own = fresh_var_name(names, prefix="date")
        ref = fresh_var_name(names | {own}, prefix="ref")
        new_vo = ast.VerbObjects(verb=ast.PathIRI(iri=site.predicate), objects=(ast.Var(name=own),))
        hop = ast.TriplesSameSubject(subject=site.reference, property_list=(
            ast.VerbObjects(verb=ast.PathIRI(iri=site.predicate), objects=(ast.Var(name=ref),)),))
        new_triples = tuple(
            dataclasses.replace(tss, property_list=tss.property_list + (new_vo,)) if i == site.tss_index else tss
            for i, tss in enumerate(block.triples)
        ) + (hop,)
        new_filter = ast.FilterPattern(constraint=ast.BinaryExpr(
            op="<" if site.kind == "before" else ">",
            left=ast.VarExpr(var=ast.Var(name=own)), right=ast.VarExpr(var=ast.Var(name=ref))))
        new_elements = tuple(
            dataclasses.replace(block, triples=new_triples) if i == site.index else e
            for i, e in enumerate(site.group.elements)
        ) + (new_filter,)
        return site.rebuild(dataclasses.replace(site.group, elements=new_elements))


@dataclasses.dataclass(frozen=True)
class _AliveSite(IndexedSite):
    tss_index: int
    birth: ast.IRI
    death: ast.IRI
    reference: ast.IRI


class AliveWhenDied(AddTemporalCondition):
    """Lifetime overlap ("... were alive when X died"; QALD "presidents in office during the Vietnam War",
    RuBQ `duration`, 2026-11-12): born before X's death and not dead before it --
    `?x dbo:birthDate ?b . X dbo:deathDate ?r . OPTIONAL { ?x dbo:deathDate ?d }
    FILTER(?b < ?r && (!BOUND(?d) || ?d > ?r))`. A person without a death date counts as alive (the open
    reading); a model that requires a death date returns a subset of this gold, so the list rule passes it.
    X: one of the answers holding `C1`'s middle death date (`schema.holder_of`), so the condition splits the
    answers. Tag `subset`."""

    name = "Alive"

    def applicable(self, query: ast.Query) -> list[Site]:
        found: dict[int, dict[str, Site]] = {}
        for site in super().applicable(query):
            local = site.predicate.text.rsplit("/", 1)[-1].split(":")[-1]
            if local in ("birthDate", "deathDate") and site.kind == "before":
                found.setdefault(site.tss_index, {})[local] = site
        sites: list[Site] = []
        for tss_index, by in found.items():
            if len(by) < 2:
                continue
            birth, death = by["birthDate"], by["deathDate"]
            reference = self.schema.holder_of(death.predicate, death.threshold)
            if reference is not None:
                sites.append(_AliveSite(group=death.group, rebuild=death.rebuild, index=death.index,
                                        tss_index=tss_index, birth=birth.predicate, death=death.predicate,
                                        reference=reference))
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _AliveSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)
        tss_x = block.triples[site.tss_index]
        names = all_var_names(query)
        b = ast.Var(name=fresh_var_name(names, prefix="birth"))
        d = ast.Var(name=fresh_var_name(names | {b.name}, prefix="death"))
        r = ast.Var(name=fresh_var_name(names | {b.name, d.name}, prefix="ref"))
        new_vo = ast.VerbObjects(verb=ast.PathIRI(iri=site.birth), objects=(b,))
        hop = ast.TriplesSameSubject(subject=site.reference, property_list=(
            ast.VerbObjects(verb=ast.PathIRI(iri=site.death), objects=(r,)),))
        new_triples = tuple(
            dataclasses.replace(tss, property_list=tss.property_list + (new_vo,)) if i == site.tss_index else tss
            for i, tss in enumerate(block.triples)) + (hop,)
        optional = ast.OptionalPattern(pattern=ast.GroupGraphPattern(elements=(ast.TriplesBlock(triples=(
            ast.TriplesSameSubject(subject=tss_x.subject, property_list=(
                ast.VerbObjects(verb=ast.PathIRI(iri=site.death), objects=(d,)),)),)),)))
        v = lambda var: ast.VarExpr(var=var)  # noqa: E731
        new_filter = ast.FilterPattern(constraint=ast.BinaryExpr(
            op="&&", left=ast.BinaryExpr(op="<", left=v(b), right=v(r)),
            right=ast.ParenExpr(inner=ast.BinaryExpr(
                op="||", left=ast.NotExpr(operand=ast.BoundCall(var=d)),
                right=ast.BinaryExpr(op=">", left=v(d), right=v(r))))))
        new_elements = tuple(dataclasses.replace(block, triples=new_triples) if i == site.index else e
                             for i, e in enumerate(site.group.elements)) + (optional, new_filter)
        return site.rebuild(dataclasses.replace(site.group, elements=new_elements))


@dataclasses.dataclass(frozen=True)
class _ExactSite(Site):
    pass


class ExactAnswers(Transformation):
    """A control, not a mutation of the meaning: the same query as `SELECT DISTINCT`, asked for all its answers
    ("Which people won Padma Vibhushan?" instead of "Name a few ..."), so it is solved only by the exact answer
    set. Next to `Count` it splits a count's failures into an inexact base pattern (this fails too) and the
    count itself. Tag `equiv`; the caller must ask it without a LIMIT."""

    name = "Exact"
    semantic_tag = "equiv"

    def applicable(self, query: ast.Query) -> list[Site]:
        if not isinstance(query.form, ast.SelectQuery) or query.form.distinct:
            return []
        modifier = query.form.modifier
        if modifier.order_by is not None or modifier.limit is not None or modifier.offset is not None:
            return []
        group, rebuild = next(iter(iter_group_patterns(query)))
        return [_ExactSite(group=group, rebuild=rebuild)]

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        return dataclasses.replace(query, form=dataclasses.replace(query.form, distinct=True))


@dataclasses.dataclass(frozen=True)
class _SameValueSite(IndexedSite):
    tss_index: int
    subject: ast.Term
    first: ast.IRI
    second: ast.IRI


class AddSameValueCondition(Transformation):
    """Two properties with one shared value ("... died in the place where they were born"): `?x P1 ?v ; P2 ?v`.
    `pairs` are (P1, P2) full IRIs, the caller's list of the pairs its wording covers. Tag `subset`."""

    name = "SameValue"
    semantic_tag = "subset"

    def __init__(self, pairs: "tuple[tuple[str, str], ...]"):
        self.pairs = tuple(pairs)

    def applicable(self, query: ast.Query) -> list[Site]:
        if not isinstance(query.form, ast.SelectQuery):
            return []
        modifier = query.form.modifier
        if modifier.order_by is not None or modifier.limit is not None or modifier.offset is not None:
            return []
        return [_SameValueSite(group=group, rebuild=rebuild, index=index, tss_index=tss_index, subject=tss.subject,
                               first=ast.IRI(kind="full", text=a), second=ast.IRI(kind="full", text=b))
                for group, rebuild, index, tss_index, tss, _type in _typed_candidates(query, root_only=True)
                for a, b in self.pairs]

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _SameValueSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)
        shared = ast.Var(name=fresh_var_name(all_var_names(query), prefix="same"))
        added = tuple(ast.VerbObjects(verb=ast.PathIRI(iri=p), objects=(shared,)) for p in (site.first, site.second))
        new_triples = tuple(
            dataclasses.replace(tss, property_list=tss.property_list + added) if i == site.tss_index else tss
            for i, tss in enumerate(block.triples))
        new_elements = tuple(dataclasses.replace(block, triples=new_triples) if i == site.index else e
                             for i, e in enumerate(site.group.elements))
        return site.rebuild(dataclasses.replace(site.group, elements=new_elements))


@dataclasses.dataclass(frozen=True)
class _DecadeSite(IndexedSite):
    tss_index: int
    subject: ast.Term
    predicate: ast.IRI
    decade: int


class AddDecadeCondition(AddTemporalCondition):
    """A date in a decade ("... were born in the 1950s"): `?x D ?d . FILTER(?d >= "1950-01-01"^^xsd:date &&
    ?d < "1960-01-01"^^xsd:date)`. The decade is that of `C1`'s threshold (the middle date of the answers), so
    the condition splits them; xsd:date properties only. Tag `subset`."""

    name = "Decade"

    def applicable(self, query: ast.Query) -> list[Site]:
        sites, seen = [], set()
        for site in super().applicable(query):
            t = site.threshold
            if t.datatype is None or not t.datatype.text.endswith("#date") or not t.value[:4].isdigit():
                continue
            key = (site.tss_index, site.predicate.text)
            if key in seen:  # C1 offers "before" and "after" on one threshold: one decade
                continue
            seen.add(key)
            sites.append(_DecadeSite(group=site.group, rebuild=site.rebuild, index=site.index,
                                     tss_index=site.tss_index, subject=site.subject, predicate=site.predicate,
                                     decade=int(t.value[:4]) // 10 * 10))
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _DecadeSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)
        var = ast.Var(name=fresh_var_name(all_var_names(query), prefix="date"))
        new_vo = ast.VerbObjects(verb=ast.PathIRI(iri=site.predicate), objects=(var,))
        new_triples = tuple(
            dataclasses.replace(tss, property_list=tss.property_list + (new_vo,)) if i == site.tss_index else tss
            for i, tss in enumerate(block.triples))
        xsd_date = ast.IRI(kind="full", text="http://www.w3.org/2001/XMLSchema#date")
        bound = lambda year: ast.LiteralExpr(literal=ast.Literal_(value=f"{year:04d}-01-01", quote='"',  # noqa: E731
                                                                  datatype=xsd_date))
        new_filter = ast.FilterPattern(constraint=ast.BinaryExpr(
            op="&&",
            left=ast.BinaryExpr(op=">=", left=ast.VarExpr(var=var), right=bound(site.decade)),
            right=ast.BinaryExpr(op="<", left=ast.VarExpr(var=var), right=bound(site.decade + 10))))
        new_elements = tuple(dataclasses.replace(block, triples=new_triples) if i == site.index else e
                             for i, e in enumerate(site.group.elements)) + (new_filter,)
        return site.rebuild(dataclasses.replace(site.group, elements=new_elements))


@dataclasses.dataclass(frozen=True)
class _AgeSite(IndexedSite):
    tss_index: int
    birth: ast.IRI
    death: ast.IRI
    age: int
    kind: str  # "before": died before the age of N; "after": died at the age of N or older


DBO = "http://dbpedia.org/ontology/"
XSD = "http://www.w3.org/2001/XMLSchema#"


def _age_below(birth: ast.Var, death: ast.Var, n: int) -> ast.Expression:
    """Age at death < n, exactly, in SPARQL 1.1 without date arithmetic: the year difference is below n, or it is n
    and the birthday had not come yet in the year of death. (The plain YEAR difference < n is a subset of this:
    an answer that reads "the age" as the year difference still returns gold answers only.)"""
    def f(name: str, var: ast.Var) -> ast.Expression:
        return ast.FuncCall(name=name, arg=ast.VarExpr(var=var))

    def b(op: str, left, right) -> ast.Expression:
        return ast.BinaryExpr(op=op, left=left, right=right)
    years = b("-", f("YEAR", death), f("YEAR", birth))
    num = ast.LiteralExpr(literal=ast.Literal_(value=str(n), quote='"', datatype=ast.IRI(kind="full", text=XSD + "integer")))
    before_birthday = b("||", b("<", f("MONTH", death), f("MONTH", birth)),
                        ast.ParenExpr(inner=b("&&", b("=", f("MONTH", death), f("MONTH", birth)),
                                              b("<", f("DAY", death), f("DAY", birth)))))
    return b("||", b("<", years, num),
             ast.ParenExpr(inner=b("&&", b("=", years, num), ast.ParenExpr(inner=before_birthday))))


class AddAgeCondition(AddTemporalCondition):
    """The age at death against a round number ("... died before the age of 50" / "... died at the age of 50 or
    older"): `?x dbo:birthDate ?b ; dbo:deathDate ?d . FILTER(<age below N>)` (`_age_below`; "after" is its
    negation). Date arithmetic the question does not spell out: the model has to subtract two dates. Sites: a
    subject where `C1` offers both birthDate and deathDate (xsd:date thresholds, the middle dates of the answers);
    N = their year difference rounded to ten (20..90), so the condition splits the answers. Tag `subset`."""

    name = "Age"

    def applicable(self, query: ast.Query) -> list[Site]:
        by_subject: dict[int, dict[str, Site]] = {}
        for site in super().applicable(query):
            t = site.threshold
            if t.datatype is None or not t.datatype.text.endswith("#date") or not t.value[:4].isdigit():
                continue
            local = site.predicate.text.rsplit("/", 1)[-1].split(":")[-1]
            if local in ("birthDate", "deathDate"):
                by_subject.setdefault(site.tss_index, {})[local] = site
        sites: list[Site] = []
        for tss_index, found in by_subject.items():
            if len(found) < 2:
                continue
            birth, death = found["birthDate"], found["deathDate"]
            n = min(90, max(20, round((int(death.threshold.value[:4]) - int(birth.threshold.value[:4])) / 10) * 10))
            for kind in ("before", "after"):
                sites.append(_AgeSite(group=birth.group, rebuild=birth.rebuild, index=birth.index, tss_index=tss_index,
                                      birth=birth.predicate, death=death.predicate, age=n, kind=kind))
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _AgeSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)
        names = all_var_names(query)
        birth = ast.Var(name=fresh_var_name(names, prefix="birth"))
        death = ast.Var(name=fresh_var_name(names | {birth.name}, prefix="death"))
        new_vos = (ast.VerbObjects(verb=ast.PathIRI(iri=site.birth), objects=(birth,)),
                   ast.VerbObjects(verb=ast.PathIRI(iri=site.death), objects=(death,)))
        new_triples = tuple(
            dataclasses.replace(tss, property_list=tss.property_list + new_vos) if i == site.tss_index else tss
            for i, tss in enumerate(block.triples))
        below = _age_below(birth, death, site.age)
        new_filter = ast.FilterPattern(constraint=below if site.kind == "before" else ast.NotExpr(
            operand=ast.ParenExpr(inner=below)))
        new_elements = tuple(dataclasses.replace(block, triples=new_triples) if i == site.index else e
                             for i, e in enumerate(site.group.elements)) + (new_filter,)
        return site.rebuild(dataclasses.replace(site.group, elements=new_elements))


@dataclasses.dataclass(frozen=True)
class _ChainSite(Site):
    first: Site
    second: Site


class DescribeTwice(Transformation):
    """D2 twice: the value E described through Y ("the capital of Ghana"), then Y through Z ("the capital of
    the country where Kofi Annan died"): `?x p ?e . ?e2 q ?e . Z r ?e2`. A two-hop chain with the same answers.
    `relation_ok(full IRI)` keeps the relations the caller can phrase (both hops). Tag `equiv`."""

    name = "D2x2"
    semantic_tag = "equiv"

    def __init__(self, schema, relation_ok=lambda iri: True):
        from .conditions import DescribeEntityViaRelation
        self.d2 = DescribeEntityViaRelation(schema)
        self.relation_ok = relation_ok

    def _ok(self, query: ast.Query, site: Site) -> bool:
        from .base import resolve_iri
        return self.relation_ok(resolve_iri(site.fact.predicate, query.prologue))

    def applicable(self, query: ast.Query) -> list[Site]:
        sites: list[Site] = []
        for first in self.d2.applicable(query):
            if not self._ok(query, first):
                continue
            once = self.d2.apply(query, first)
            hop_subject = first.fact.subject
            for second in self.d2.applicable(once):
                # only the new hop's constant subject Y, described in turn
                if getattr(second, "entity", None) == hop_subject and second.vo_index is None and self._ok(once, second):
                    sites.append(_ChainSite(group=first.group, rebuild=first.rebuild, first=first, second=second))
                    break  # one second hop per first hop
            if sites:
                break  # one chain per query: the search is expensive
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _ChainSite)
        return self.d2.apply(self.d2.apply(query, site.first), site.second)


@dataclasses.dataclass(frozen=True)
class _ExactlySite(_MultiValueSite):
    kind: str  # N, the site kind ("2", "3"): one sibling per N


class ExactlyValues(AddMultiValueCondition):
    """Exactly N distinct values of `predicate` ("... have received exactly two awards", 2026-11-12, ExactlyN, a
    fifth-level candidate): `?x P ?m` + `GROUP BY ?x HAVING (COUNT(DISTINCT ?m) = N)`. A counting condition with a
    closed upper bound: "at least two" written for "exactly two" returns a superset (fails under strict scoring).
    One site per predicate and N in `ns` (site kind "2", "3", ...: a ladder over N inside the kind). Only on a
    query that selects just the subject and has no modifier. Not the MultiValue shape plus `OPTIONAL {...}
    FILTER(!BOUND(...))`: DBpedia's Virtuoso returns nothing for it with some type triples (instrument=Viola,
    `a dbo:Artist`: 0 instead of 51; NOT EXISTS, MINUS and HAVING give 51). Tag `subset`; name `Exactly`."""

    name = "Exactly"

    def __init__(self, predicates: "list[str] | tuple[str, ...]", ns: "tuple[int, ...]" = (2, 3)):
        super().__init__(predicates, 2)
        self.name = "Exactly"
        self.ns = tuple(ns)

    def applicable(self, query: ast.Query) -> list[Site]:
        form = query.form
        if not isinstance(form, ast.SelectQuery) or not isinstance(form.select_clause, ast.SelectClauseItems):
            return []
        items = form.select_clause.items
        if len(items) != 1 or not isinstance(items[0], ast.SelectVar) or form.modifier != ast.SolutionModifier():
            return []
        return [_ExactlySite(**{f.name: getattr(s, f.name) for f in dataclasses.fields(s)}, kind=str(n))
                for s in super().applicable(query) if s.subject == items[0].var for n in self.ns]

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _ExactlySite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)
        m = ast.Var(name=fresh_var_name(all_var_names(query), prefix="m"))
        new_vo = ast.VerbObjects(verb=ast.PathIRI(iri=site.predicate), objects=(m,))
        new_triples = tuple(
            dataclasses.replace(tss, property_list=tss.property_list + (new_vo,)) if i == site.tss_index else tss
            for i, tss in enumerate(block.triples))
        new_elements = tuple(dataclasses.replace(block, triples=new_triples) if i == site.index else e
                             for i, e in enumerate(site.group.elements))
        mutated = site.rebuild(dataclasses.replace(site.group, elements=new_elements))
        n = ast.LiteralExpr(literal=ast.Literal_(value=site.kind, quote='"',
                                                 datatype=ast.IRI(kind="full", text=XSD + "integer")))
        having = ast.BinaryExpr(op="=", left=ast.CountCall(distinct=True, arg=ast.VarExpr(var=m)), right=n)
        form = mutated.form
        return dataclasses.replace(mutated, form=dataclasses.replace(form, modifier=dataclasses.replace(
            form.modifier, group_by=(site.subject,), having=having)))


class MostValues(AddMultiValueCondition):
    """The answer with the most distinct values of `predicate` ("Which person ..., and has received the most
    awards?", 2026-11-12, a fifth-level candidate; QALD "the poet who wrote the most books"):
    `?x P ?m` + `GROUP BY ?x ORDER BY DESC(COUNT(DISTINCT ?m)) LIMIT 1`. Only on a query that selects just the
    subject (the aggregate needs it alone in the projection). A tie for the first place makes the gold arbitrary:
    the caller drops such mutants (stream.py checks the top two counts). Tag `subset`; name `Most`."""

    name = "Most"

    def __init__(self, predicates: "list[str] | tuple[str, ...]"):
        super().__init__(predicates, 2)
        self.name = "Most"

    def applicable(self, query: ast.Query) -> list[Site]:
        form = query.form
        if not isinstance(form, ast.SelectQuery) or not isinstance(form.select_clause, ast.SelectClauseItems):
            return []
        items = form.select_clause.items
        if len(items) != 1 or not isinstance(items[0], ast.SelectVar) or form.modifier.group_by is not None:
            return []
        return [s for s in super().applicable(query) if s.subject == items[0].var]

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _MultiValueSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)
        m = ast.Var(name=fresh_var_name(all_var_names(query), prefix="m"))
        new_vo = ast.VerbObjects(verb=ast.PathIRI(iri=site.predicate), objects=(m,))
        new_triples = tuple(
            dataclasses.replace(tss, property_list=tss.property_list + (new_vo,)) if i == site.tss_index else tss
            for i, tss in enumerate(block.triples))
        new_elements = tuple(dataclasses.replace(block, triples=new_triples) if i == site.index else e
                             for i, e in enumerate(site.group.elements))
        mutated = site.rebuild(dataclasses.replace(site.group, elements=new_elements))
        form = mutated.form
        modifier = dataclasses.replace(
            form.modifier, group_by=(site.subject,),
            order_by=(ast.OrderCondition(direction="DESC", expr=ast.CountCall(distinct=True, arg=ast.VarExpr(var=m))),),
            limit=1)
        return dataclasses.replace(mutated, form=dataclasses.replace(form, distinct=False, modifier=modifier))
