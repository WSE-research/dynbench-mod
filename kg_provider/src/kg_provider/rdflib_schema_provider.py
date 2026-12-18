"""A `SchemaProvider` backed by a real `rdflib.Graph` (common/docs/PLAN.md phase 4).

Optional dependency (`pip install -e ".[data]"`) — only needed to actually use
this class, not for the core parser/serializer/transformation work: `rdflib`
is imported lazily, inside `__init__`, not at module load time.

Works against *any* `rdflib.Graph` — nothing here is specific to which one it's
given, matching the KG-agnostic discipline (`common/docs/PLAN.md` phase 0) the
`SchemaProvider` interface itself already follows. In practice, `C1`/`C2`/`C3`
are developed and tested against the real KG mirrors, `data/dbpedia/dbpedia.ttl`
/ `data/wikidata/wikidata.ttl` (`common/docs/JOURNAL.md`) — real facts, real
variance, real drift, which a made-up dataset can't provide.
"""

from __future__ import annotations

from typing import Literal

from sparql_common import ast_nodes as ast

from .schema_provider import (
    ClassRange,
    Fact,
    IncomingFact,
    LiteralRange,
    PropertyRange,
    SchemaProvider,
)


class RdflibSchemaProvider(SchemaProvider):
    """Answers `SchemaProvider` questions with real SPARQL against a real
    `rdflib.Graph`. A prefix (e.g. `dbo:`) in an `ast.IRI` of `kind="prefixed"`
    is resolved using the graph's *own* bound namespaces (whatever `@prefix`
    declarations its source Turtle file had) — no separate prefix map is
    needed, since every `.ttl` file this project has declares the handful of
    prefixes (`dbo:`, `dbr:`, `wd:`, `wdt:`, `foaf:`, ...) its own triples use.
    """

    def __init__(self, graph):
        import rdflib  # local import: optional dependency, see module docstring

        self._rdflib = rdflib
        self.graph = graph

    # --- term conversion -----------------------------------------------------

    def _resolve(self, iri: ast.IRI):
        rdflib = self._rdflib
        if iri.kind == "full":
            return rdflib.URIRef(iri.text)
        prefix, local = iri.text.split(":", 1)
        namespace = dict(self.graph.namespaces()).get(prefix)
        if namespace is None:
            raise ValueError(f"prefix {prefix!r} is not bound in this graph")
        return rdflib.URIRef(str(namespace) + local)

    def _to_ast_term(self, term) -> ast.Term:
        rdflib = self._rdflib
        if isinstance(term, rdflib.Literal):
            datatype = ast.IRI(kind="full", text=str(term.datatype)) if term.datatype else None
            langtag = f"@{term.language}" if term.language else None
            return ast.Literal_(value=str(term), quote='"', datatype=datatype, langtag=langtag)
        return ast.IRI(kind="full", text=str(term))

    # --- original needs: P2, V3 -----------------------------------------------

    def alternate_predicates(self, predicate: ast.IRI) -> list[ast.IRI]:
        """Predicates used by at least one subject that also has `predicate`
        — a real, if simple, "similar" (co-occurrence, not a domain/range
        match): good enough for a first `P2` candidate list without needing
        an ontology-level domain/range query this project's `.ttl` files
        don't consistently populate anyway (`common/docs/PLAN.md` phase 4's own note
        on the toy dataset having no class hierarchy)."""

        p = self._resolve(predicate)
        rows = self.graph.query(
            "SELECT DISTINCT ?alt WHERE { ?s ?p ?o . ?s ?alt ?o2 . FILTER(?alt != ?p) }",
            initBindings={"p": p},
        )
        return sorted({ast.IRI(kind="full", text=str(row.alt)) for row in rows}, key=lambda i: i.text)

    def sample_values(self, subject_type: ast.IRI | None, predicate: ast.IRI) -> list[ast.Term]:
        p = self._resolve(predicate)
        if subject_type is not None:
            t = self._resolve(subject_type)
            rows = self.graph.query(
                "SELECT ?o WHERE { ?s a ?t ; ?p ?o . } LIMIT 20",
                initBindings={"t": t, "p": p},
            )
        else:
            rows = self.graph.query("SELECT ?o WHERE { ?s ?p ?o . } LIMIT 20", initBindings={"p": p})
        return [self._to_ast_term(row.o) for row in rows]

    # --- type/property introspection: C1, C2, C3 ------------------------------

    def properties_of_type(self, type_iri: ast.IRI) -> list[ast.IRI]:
        t = self._resolve(type_iri)
        rows = self.graph.query(
            "SELECT DISTINCT ?p WHERE { ?s a ?t ; ?p ?o ."
            " FILTER(?p != <http://www.w3.org/1999/02/22-rdf-syntax-ns#type>) }",
            initBindings={"t": t},
        )
        return sorted({ast.IRI(kind="full", text=str(row.p)) for row in rows}, key=lambda i: i.text)

    def property_range(self, predicate: ast.IRI) -> PropertyRange:
        p = self._resolve(predicate)
        rows = list(self.graph.query("SELECT ?o WHERE { ?s ?p ?o . } LIMIT 5", initBindings={"p": p}))
        for row in rows:
            o = row.o
            if isinstance(o, self._rdflib.Literal) and o.datatype is not None:
                return LiteralRange(datatype=ast.IRI(kind="full", text=str(o.datatype)))
        for row in rows:
            o = row.o
            if isinstance(o, self._rdflib.URIRef):
                type_rows = list(self.graph.query("SELECT ?t WHERE { ?o a ?t . } LIMIT 1", initBindings={"o": o}))
                if type_rows:
                    return ClassRange(class_iri=ast.IRI(kind="full", text=str(type_rows[0].t)))
        # No literal datatype and no typed URIRef object found in the sample —
        # honest fallback rather than guessing: report it as an untyped
        # literal range (xsd:string), the same default schema_provider.py's
        # own docstring names for e.g. dbo:title-like properties.
        return LiteralRange(datatype=ast.IRI(kind="full", text="http://www.w3.org/2001/XMLSchema#string"))

    def is_subclass_of(self, candidate_type: ast.IRI, base_type: ast.IRI) -> bool:
        """Real `rdfs:subClassOf*` reachability. Note: this project's `.ttl`
        files carry only a handful of `rdfs:subClassOf` facts (the DBpedia
        mirror's 2026-09-27 block: Writer/Politician -> Person, Country ->
        PopulatedPlace -> Place), so for most class pairs this still only
        returns `True` for `candidate_type == base_type` in practice — a
        limitation of the *data*, not of this method, which does ask the
        graph properly."""

        c = self._resolve(candidate_type)
        b = self._resolve(base_type)
        if c == b:
            return True
        return bool(
            self.graph.query(
                "ASK { ?c <http://www.w3.org/2000/01/rdf-schema#subClassOf>* ?b }",
                initBindings={"c": c, "b": b},
            )
        )

    def types_at(
        self,
        predicate: ast.IRI,
        position: Literal["subject", "object"],
        other_end: ast.Term | None = None,
    ) -> list[ast.IRI]:
        p = self._resolve(predicate)
        bindings = {"p": p}
        if other_end is not None:
            bindings["end"] = self._resolve_term(other_end)
        pattern = "?x ?p ?end ." if position == "subject" else "?end ?p ?x ."
        rows = self.graph.query(
            f"SELECT ?t (COUNT(DISTINCT ?x) AS ?n) WHERE {{ {pattern} ?x a ?t . }}"
            " GROUP BY ?t ORDER BY DESC(?n) ?t",
            initBindings=bindings,
        )
        return [ast.IRI(kind="full", text=str(row.t)) for row in rows]

    def chain_exists(self, predicate: ast.IRI, link: ast.IRI, end: ast.Term) -> bool:
        e = self._resolve_term(end)
        if e is None:
            return False
        return bool(
            self.graph.query(
                "ASK { ?s ?p ?x . ?x ?link ?end . FILTER(?x != ?end) }",
                initBindings={"p": self._resolve(predicate), "link": self._resolve(link), "end": e},
            )
        )

    # --- class-vs-instance: textualize.py ---------------------------------------

    def is_class(self, entity: ast.IRI) -> bool:
        e = self._resolve(entity)
        owl_class = self._rdflib.URIRef("http://www.w3.org/2002/07/owl#Class")
        rdfs_class = self._rdflib.URIRef("http://www.w3.org/2000/01/rdf-schema#Class")
        return bool(
            self.graph.query(
                "ASK {"
                "  { ?e a ?owlClass }"
                "  UNION { ?e a ?rdfsClass }"
                "  UNION { ?x a ?e }"
                "}",
                initBindings={"e": e, "owlClass": owl_class, "rdfsClass": rdfs_class},
            )
        )

    # --- reverse/distinguishing lookup: D1 -------------------------------------

    def distinguishing_properties(
        self, entity: ast.IRI, exclude_predicate: ast.IRI | None = None
    ) -> list[tuple[ast.IRI, ast.Term]]:
        e = self._resolve(entity)
        excl = self._resolve(exclude_predicate) if exclude_predicate is not None else None
        results: list[tuple[ast.IRI, ast.Term]] = []
        for p, o in self.graph.predicate_objects(subject=e):
            if excl is not None and p == excl:
                continue
            results.append((ast.IRI(kind="full", text=str(p)), self._to_ast_term(o)))
        return results

    def incoming_properties(
        self, entity: ast.IRI, exclude_predicate: ast.IRI | None = None
    ) -> list[IncomingFact]:
        e = self._resolve(entity)
        excl = self._resolve(exclude_predicate) if exclude_predicate is not None else None
        results: list[IncomingFact] = []
        for s, p in self.graph.subject_predicates(object=e):
            # A blank-node subject can't be written back into a query.
            if not isinstance(s, self._rdflib.URIRef):
                continue
            if excl is not None and p == excl:
                continue
            results.append(
                IncomingFact(
                    subject=ast.IRI(kind="full", text=str(s)),
                    predicate=ast.IRI(kind="full", text=str(p)),
                )
            )
        return results

    def _resolve_term(self, value: ast.Term):
        if isinstance(value, ast.IRI):
            return self._resolve(value)
        if isinstance(value, ast.Literal_):
            datatype = self._resolve(value.datatype) if value.datatype else None
            # `langtag` includes the leading '@' (ast_nodes.Literal_'s own
            # convention); rdflib.Literal's `lang` kwarg wants it stripped,
            # and is mutually exclusive with `datatype` -- same exclusivity
            # the AST itself already enforces. Missing this made every
            # language-tagged distinguishing fact (e.g. `rdfs:label
            # "X"@en`) silently never resolve uniquely (found via `D1`'s
            # real Nobel-Prize-in-Literature case, common/docs/JOURNAL.md).
            lang = value.langtag[1:] if value.langtag else None
            return self._rdflib.Literal(value.value, lang=lang, datatype=datatype)
        return None

    def resolves_uniquely(
        self, facts: tuple[Fact, ...], expected: ast.IRI
    ) -> bool:
        assert facts, "resolves_uniquely needs at least one (predicate, value) fact"
        # Intersect each fact's subject set in Python rather than building one
        # combined SPARQL query -- simpler than assembling N distinct BGP
        # variables/bindings for a handful of facts, and this method is only
        # ever called on small, already-schema-filtered candidate combinations
        # (`D1`'s own bounded combination-size search), not a hot path.
        candidates: set | None = None
        for fact in facts:
            if isinstance(fact, IncomingFact):
                matches = set(
                    self.graph.objects(
                        subject=self._resolve(fact.subject),
                        predicate=self._resolve(fact.predicate),
                    )
                )
            else:
                predicate, value = fact
                v = self._resolve_term(value)
                if v is None:
                    return False
                matches = set(self.graph.subjects(predicate=self._resolve(predicate), object=v))
            candidates = matches if candidates is None else candidates & matches
            if not candidates:
                return False
        return len(candidates) == 1 and next(iter(candidates)) == self._resolve(expected)
