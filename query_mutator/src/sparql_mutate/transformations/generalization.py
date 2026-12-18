"""Broadening transformations (docs/TRANSFORMATIONS.md, "Generalizations"
table): the first ones tagged `superset` -- the mutant keeps every answer
of the original and may add more.

Fourth entry of `common/docs/QALD9PLUS_TECHNIQUES.md`'s implementation
queue: place generalization, ~10 QALD-9-plus questions ("actors born in
Germany", `train/82`).
"""

from __future__ import annotations

import dataclasses

from sparql_common import ast_nodes as ast
from kg_provider.schema_provider import SchemaProvider
from .base import (
    IndexedSite,
    Site,
    Transformation,
    all_var_names,
    fresh_var_name,
    is_aggregate_query,
    iter_group_patterns,
)
from .conditions import _RDF_TYPE_IRI, _best_effort_resolve


@dataclasses.dataclass(frozen=True)
class _PlaceGeneralizationSite(IndexedSite):
    """`index` locates the root-group `TriplesBlock`; `tss_index`/
    `vo_index`/`obj_index` the constant object `place` inside it, the
    triple `subject predicate place`; `link` the containment predicate of
    the added second hop."""

    tss_index: int
    vo_index: int
    obj_index: int
    subject: ast.Term
    predicate: ast.IRI
    place: ast.IRI
    link: ast.IRI


class GeneralizePlace(Transformation):
    """PlaceGeneralization: let a constant place also match the places
    inside it -- "actors born in Germany" written as `?uri dbo:birthPlace
    dbr:Germany` misses everyone whose birth place is a German city. The
    triple `S p C` becomes, as QALD-9-plus writes it (`train/82`,
    `train/17`, `test/214`):

        { S p C } UNION { S p ?place . ?place link C }

    `links` are the KG's containment predicates, a constructor argument
    like `AnswerType`'s `type_predicate` (`dbo:country` on DBpedia;
    `wdt:P17`, `wdt:P131` on Wikidata). One hop only, as QALD does: a
    district of a German city is reached only if the KG gives it
    `link C` directly.

    Schema-aware: a site is offered only if `schema.chain_exists(p, link,
    C)` -- something is `p`-related to a place other than `C` that is
    `link`-ed to `C`, so the second branch can add answers. That check is
    also what decides whether `C` is a place at all: nothing is
    `dbo:country`-linked to a person.

    Preconditions:

    - a `SELECT` query with a plain projection (`SELECT *` would project
      the fresh `?place` too) and no `LIMIT`/`OFFSET` (more candidates can
      change which row a `LIMIT` keeps) that is not an aggregate one (a
      count grows, it isn't a superset);
    - the triple is in the root `WHERE` group, with a plain-IRI predicate
      other than the typing one and a constant IRI object.

    Tag: `superset` -- the first `UNION` branch is the original triple."""

    name = "PlaceGeneralization"
    semantic_tag = "superset"

    def __init__(self, schema: SchemaProvider, links: tuple[ast.IRI, ...]):
        self.schema = schema
        self.links = tuple(links)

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

        group, rebuild = next(iter_group_patterns(query))
        sites: list[Site] = []
        for index, elt in enumerate(group.elements):
            if not isinstance(elt, ast.TriplesBlock):
                continue
            for tss_index, tss in enumerate(elt.triples):
                for vo_index, vo in enumerate(tss.property_list):
                    if not isinstance(vo.verb, ast.PathIRI):
                        continue
                    predicate = vo.verb.iri
                    if _best_effort_resolve(predicate, query.prologue) == _RDF_TYPE_IRI:
                        continue
                    for obj_index, obj in enumerate(vo.objects):
                        if not isinstance(obj, ast.IRI):
                            continue
                        for link in self.links:
                            if not self.schema.chain_exists(predicate, link, obj):
                                continue
                            sites.append(
                                _PlaceGeneralizationSite(
                                    group=group,
                                    rebuild=rebuild,
                                    index=index,
                                    tss_index=tss_index,
                                    vo_index=vo_index,
                                    obj_index=obj_index,
                                    subject=tss.subject,
                                    predicate=predicate,
                                    place=obj,
                                    link=link,
                                )
                            )
        return sites

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _PlaceGeneralizationSite)
        block = site.group.elements[site.index]
        assert isinstance(block, ast.TriplesBlock)

        # Take `S p C` out of its block, dropping whatever becomes empty.
        tss = block.triples[site.tss_index]
        vo = tss.property_list[site.vo_index]
        objects = tuple(o for j, o in enumerate(vo.objects) if j != site.obj_index)
        property_list = tuple(
            dataclasses.replace(vo, objects=objects) if j == site.vo_index else v
            for j, v in enumerate(tss.property_list)
            if j != site.vo_index or objects
        )
        triples = tuple(
            dataclasses.replace(tss, property_list=property_list) if i == site.tss_index else t
            for i, t in enumerate(block.triples)
            if i != site.tss_index or property_list
        )
        kept = (dataclasses.replace(block, triples=triples),) if triples else ()

        place_var = ast.Var(name=fresh_var_name(all_var_names(query), prefix="place"))

        def triple(subject: ast.Term, predicate: ast.IRI, obj: ast.Term) -> ast.TriplesSameSubject:
            return ast.TriplesSameSubject(
                subject=subject,
                property_list=(ast.VerbObjects(verb=ast.PathIRI(iri=predicate), objects=(obj,)),),
            )

        union = ast.GroupOrUnionPattern(
            branches=(
                ast.GroupGraphPattern(
                    elements=(ast.TriplesBlock(triples=(triple(site.subject, site.predicate, site.place),)),)
                ),
                ast.GroupGraphPattern(
                    elements=(
                        ast.TriplesBlock(
                            triples=(
                                triple(site.subject, site.predicate, place_var),
                                triple(place_var, site.link, site.place),
                            )
                        ),
                    )
                ),
            )
        )
        elements = site.group.elements
        new_elements = elements[: site.index] + kept + (union,) + elements[site.index + 1 :]
        return site.rebuild(dataclasses.replace(site.group, elements=new_elements))
