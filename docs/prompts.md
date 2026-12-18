# Prompts (generated from experiments/scripts/kgqa_ollama.py by make_public.py)

One user message per question, temperature 0, no system message.

## Ladder protocol (LC, LR): KG slice + hints v4

```text
You are a question answering system over the DBpedia knowledge graph.
Below is a part of DBpedia in Turtle: the resources, classes and properties
the questions are about. Use its IRIs and its property directions.

<the KG slice of the base, Turtle>

Write one SPARQL SELECT query that answers the question below against DBpedia
(https://dbpedia.org/sparql). The query will run on the whole of DBpedia, not
only on the part above. If the answer is a set of entities, select one variable bound to
their DBpedia resource IRIs (http://dbpedia.org/resource/...), not their labels,
names or other properties. Return only the query, with no explanation.

Technical notes:
- A question that starts with "Name a few" asks for some of the answers, not
  all of them: the query must end with a LIMIT, for example LIMIT 10.
- Keep the class the question names: ?x a dbo:SomeClass.
- Use only the DBpedia IRIs (dbo:, dbp:, dbr:) of the part above; do not match
  rdfs:label strings and do not use Wikidata properties.
- Properties whose names end in "Date" hold xsd:date values, properties whose
  names end in "Year" hold xsd:gYear values. Compare them with a literal of the
  same datatype: FILTER(?d < "1950-06-30"^^xsd:date), FILTER(?y < "1950"^^xsd:gYear),
  never with a bare number.
- Occupations and professions are resources (dbr:Actor), linked to a person
  by a property such as dbo:occupation; they are not classes: never ?x a dbr:Actor.
- How negation evaluates in SPARQL, for "and are not X" / "and do not have ... X":
  MINUS { ?x P X . } removes the entities that have X among their values of P
  and keeps all other entities, also those that have no value of P at all.
  FILTER NOT EXISTS { ?x P X . } keeps and removes the same entities.
  ?x P ?v . FILTER(?v != X) keeps an entity when any one of its values of P
  differs from X: an entity with the values X and Y is kept (through Y);
  an entity with no value of P is not kept.
- ORDER BY sorts in ascending order unless DESC is given. The youngest person
  has the latest birth date; "most recently", "latest", "youngest", "largest"
  need ORDER BY DESC(...). A question about one entity ends with LIMIT 1.
- Declare every prefix the query uses (dbo:, dbr:, dbp:, rdf:, rdfs:, xsd:).
- A "How many" question counts distinct answers: SELECT (COUNT(DISTINCT ?x) AS ?count).
  The endpoint can return the same answer on more than one row.
- For the second, third, ... answer of an order (OFFSET), use SELECT DISTINCT: the same
  answer can come back on several rows.

Question: <question>
```

## Catalogue protocol (MC): question only

```text
You are a question answering system over the DBpedia knowledge graph.
Write one SPARQL SELECT query that answers the question below against DBpedia
(https://dbpedia.org/sparql). Use the DBpedia ontology (dbo:), property (dbp:)
and resource (dbr:) namespaces. If the answer is a set of entities, select one variable bound to
their DBpedia resource IRIs (http://dbpedia.org/resource/...), not their labels,
names or other properties. Return only the query, with no
explanation.

Question: <question>
```

## Syntax judge (ladder protocol, up to 3 rewrites)

Sent after an unparsable query, in the same conversation:

```text
The query you wrote is not valid SPARQL 1.1. A SPARQL parser reports:

{error}

Rewrite the query so that it is valid SPARQL 1.1 and still answers the question. Return only the query, with no explanation.
```
