#!/usr/bin/env python3
"""Cut `dbpedia-slice.ttl` out of live DBpedia: the entities, classes and
predicates the queries of `levels.jsonl` name (the kept chains m0..m4), not
their answers. Kept, for those IRIs only:
- their English `rdfs:label`;
- the triples between two of them (`?s ?p ?o` with `?s` and `?o` both
  named in a query: `rdf:type`, `rdfs:domain`, `rdfs:range`,
  `rdfs:subClassOf`, links between named entities, ...), except the noise:
  `dbo:wikiPageWikiLink` (links between Wikipedia articles, not facts) and
  a triple whose subject is its object (`dbr:Italy rdfs:seeAlso dbr:Italy`).

Usage (repo root):
    python experiments/complexity-4/make_slice.py [--delay 1.5]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from rdflib import Graph, Literal, URIRef
from rdflib.plugins.sparql import prepareQuery

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import compare_results as cr  # noqa: E402

from paths import DATA  # noqa: E402

LEVELS = DATA / "levels.jsonl"
TARGET = DATA / "dbpedia-slice.ttl"
CHUNK = 100  # IRIs per VALUES block
NOISE = URIRef("http://dbpedia.org/ontology/wikiPageWikiLink")


def jsonl_lines(path: Path) -> list[dict]:
    # Split at "\n" only: a DBpedia literal can hold "\x85" (2026-10-08).
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


def named_iris(query: str) -> set[URIRef]:
    """The IRIs in the triple patterns of a query, `MINUS` included."""

    found: set[URIRef] = set()

    def walk(node):
        if isinstance(node, dict):
            if getattr(node, "name", "") == "BGP":
                found.update(x for t in node["triples"] for x in t if isinstance(x, URIRef))
            for value in node.values():
                walk(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                walk(value)

    walk(prepareQuery(query).algebra)
    return found


def term(binding: dict):
    kind, value = binding["type"], binding["value"]
    if kind == "uri":
        return URIRef(value)
    if kind == "bnode":
        return None
    if "xml:lang" in binding:
        return Literal(value, lang=binding["xml:lang"])
    if "datatype" in binding:
        return Literal(value, datatype=URIRef(binding["datatype"]))
    return Literal(value)


def values(name: str, nodes) -> str:
    return "VALUES ?%s { %s }" % (name, " ".join(n.n3() for n in nodes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--delay", type=float, default=1.5, help="seconds between DBpedia calls")
    args = parser.parse_args()

    rows = jsonl_lines(LEVELS)
    iris = sorted(set().union(*(named_iris(r["query"]) for r in rows)))
    chunks = [iris[i:i + CHUNK] for i in range(0, len(iris), CHUNK)]
    endpoint = cr.Endpoint(cr.ENDPOINT, args.delay)
    graph = Graph()
    for prefix, ns in (("dbo", "http://dbpedia.org/ontology/"), ("dbr", "http://dbpedia.org/resource/"),
                       ("dbp", "http://dbpedia.org/property/")):
        graph.bind(prefix, ns)

    def add(query: str) -> None:
        _, bindings = endpoint.select(query)
        for b in bindings:
            triple = tuple(term(b[v]) for v in ("s", "p", "o"))
            if None not in triple and triple[1] != NOISE and triple[0] != triple[2]:
                graph.add(triple)

    for chunk in chunks:
        add("SELECT ?s ?p ?o WHERE { %s ?s rdfs:label ?o . BIND(rdfs:label AS ?p) "
            "FILTER(langMatches(lang(?o), \"en\")) }" % values("s", chunk))
    labels = len(graph)
    for subjects in chunks:
        for objects in chunks:
            add("SELECT ?s ?p ?o WHERE { %s %s ?s ?p ?o . }" % (values("s", subjects), values("o", objects)))
    header = (
        f"# DBpedia slice for experiments/complexity-4, fetched {date.today().isoformat()} from\n"
        f"# {cr.ENDPOINT} by make_slice.py: the {len(iris)} IRIs (entities, classes, predicates)\n"
        f"# named in the queries of levels.jsonl ({len(rows)} queries), with their English labels\n"
        f"# ({labels} triples) and the triples between two of them ({len(graph) - labels}).\n"
    )
    TARGET.write_text(header + graph.serialize(format="turtle"))
    unlabelled = [i for i in iris if not any(graph.objects(i, URIRef("http://www.w3.org/2000/01/rdf-schema#label")))]
    print(f"{len(iris)} IRIs, {len(graph)} triples -> {TARGET}")
    print(f"no English label: {[str(i) for i in unlabelled]}")


if __name__ == "__main__":
    main()
