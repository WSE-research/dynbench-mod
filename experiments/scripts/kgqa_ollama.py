#!/usr/bin/env python3
"""KGQA emulation: a local LLM (llama.cpp) writes a SPARQL query for each
question of `m0.jsonl` .. `m3.jsonl` (see `build.py`). By default it has no
access to the KG -- it has to know DBpedia's vocabulary and resource names
itself; `--kg FILE` puts a Turtle slice of DBpedia into the prompt
(`experiments/complexity-1/dbpedia-short.ttl`). The slice comes first and
the question last, so llama-server reuses the processed slice across questions.

Output, next to the inputs or in `--out DIR`: `m{k}.generated.jsonl`, one row per question
(`id`, `mutation_count`, `question`, `gold_query`, `model`, `raw` -- the
model's whole answer, `sparql` -- the query taken out of it, `seconds`,
`error`). Rows already in an output file are skipped, so an interrupted
run continues where it stopped; `--force` starts over.

`--judge N` (default 3; 2026-11-04): a query that is not valid SPARQL 1.1
(rdflib) goes back to the model with the parser's error, up to N rewrites
(`sparql_judge.py`), trace in `judge`. `--replay DIR`: the first answers
from an earlier run's `m{k}.generated.jsonl` in DIR (its model may be an
Ollama one, recorded as `replay_model`), so only the rewrites call the model.

Reasoning is off (`enable_thinking: false`, `text_generator/scripts/_llm.py`).
The context size is set in the server's model preset, not here.

Usage (repo root, llama-server running on the LXD host, see `_llm.py`):
    python experiments/complexity-0/kgqa_ollama.py [--model Qwen3.8-Flash-Next-UD-Q4_K_XL]
        [--levels 0 1 2 3] [--force]
        [--kg experiments/complexity-1/dbpedia-short.ttl --out experiments/complexity-1]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "text_generator" / "scripts"))
sys.path.insert(0, str(HERE))
from paths import DATA  # noqa: E402

from _llm import LLMError, chat  # noqa: E402
from sparql_judge import MAX_ROUNDS, judged  # noqa: E402

DEFAULT_MODEL = "Qwen3.8-Flash-Next-UD-Q4_K_XL"

# What the query must return. The first runs (archived in
# `archive/label-prompt/`) did not say it, and the model often selected
# `rdfs:label`s, which never match the reference's IRIs.
ANSWER_FORM = """If the answer is a set of entities, select one variable bound to
their DBpedia resource IRIs (http://dbpedia.org/resource/...), not their labels,
names or other properties."""

PROMPT = """You are a question answering system over the DBpedia knowledge graph.
Write one SPARQL SELECT query that answers the question below against DBpedia
(https://dbpedia.org/sparql). Use the DBpedia ontology (dbo:) and resource (dbr:)
namespaces. {answer_form} Return only the query, with no explanation.

Question: {question}"""

KG_PROMPT = """You are a question answering system over the DBpedia knowledge graph.
Below is a part of DBpedia in Turtle: the resources, classes and properties
the questions are about. Use its IRIs and its property directions.

{kg}

Write one SPARQL SELECT query that answers the question below against DBpedia
(https://dbpedia.org/sparql). The query will run on the whole of DBpedia, not
only on the part above. {answer_form} Return only the query, with no explanation.

Question: {question}"""

# Technical hints (2026-11-06, the uniform-question experiment): one per
# error class that failed the earlier runs for technical reasons, not for the
# question's difficulty (EXPERIMENTS.md "Errors parryable by prompt hints").
# Generic: they name no property or entity of a particular question.
HINTS = """Technical notes:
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
- "and are not X" / "and do not have ... X" means: the entity has the property
  with some value, but not X: ?x P ?v . MINUS { ?x P X . }
- ORDER BY sorts in ascending order unless DESC is given. The youngest person
  has the latest birth date; "most recently", "latest", "youngest", "largest"
  need ORDER BY DESC(...). A question about one entity ends with LIMIT 1.
- Declare every prefix the query uses (dbo:, dbr:, dbp:, rdf:, rdfs:, xsd:)."""

# v2 (2026-11-06): the "not X" note no longer prescribes a query; it says how
# the negation forms evaluate (uniform-1: 81 % of the elsewhere failures had
# no ?x P ?v, 14 Place failures used != on a multi-valued property).
NEGATION_V2 = """- How negation evaluates in SPARQL, for "and are not X" / "and do not have ... X":
  MINUS { ?x P X . } removes the entities that have X among their values of P
  and keeps all other entities, also those that have no value of P at all.
  FILTER NOT EXISTS { ?x P X . } keeps and removes the same entities.
  ?x P ?v . FILTER(?v != X) keeps an entity when any one of its values of P
  differs from X: an entity with the values X and Y is kept (through Y);
  an entity with no value of P is not kept."""

_NEGATION_V1 = """- "and are not X" / "and do not have ... X" means: the entity has the property
  with some value, but not X: ?x P ?v . MINUS { ?x P X . }"""
assert _NEGATION_V1 in HINTS
#: v3 (2026-11-12, the harder kinds): v2 and how to count. DBpedia Live returns some triples more than once
#: (from several graphs): `COUNT(?x)` counted 28 rows for 14 people (harder-1, "How many people practice Eastern
#: Christianity?") -- a technical trap like gYear, not the difficulty of counting.
COUNT_HINT = """
- A "How many" question counts distinct answers: SELECT (COUNT(DISTINCT ?x) AS ?count).
  The endpoint can return the same answer on more than one row."""
HINTS_VERSIONS = {"v1": HINTS, "v2": HINTS.replace(_NEGATION_V1, NEGATION_V2)}
HINTS_VERSIONS["v3"] = HINTS_VERSIONS["v2"] + COUNT_HINT
#: v4 (2026-11-12): v3 and DISTINCT for a place after the first. "Which person ... is the second oldest?" with
#: ORDER BY ... LIMIT 1 OFFSET 1 and no DISTINCT returned the first person again on DBpedia Live's repeated rows
#: (harder-3: 18 of 22 Superlative2 failures were correct queries otherwise).
OFFSET_HINT = """
- For the second, third, ... answer of an order (OFFSET), use SELECT DISTINCT: the same
  answer can come back on several rows."""
HINTS_VERSIONS["v4"] = HINTS_VERSIONS["v3"] + OFFSET_HINT

KG_PROMPT_HINTS_HEAD = """You are a question answering system over the DBpedia knowledge graph.
Below is a part of DBpedia in Turtle: the resources, classes and properties
the questions are about. Use its IRIs and its property directions.

{kg}

Write one SPARQL SELECT query that answers the question below against DBpedia
(https://dbpedia.org/sparql). The query will run on the whole of DBpedia, not
only on the part above. {answer_form} Return only the query, with no explanation.

"""


# Slice variants (2026-11-07): the own slice names exactly the IRIs of the
# question's query, a strong hint. "mixed": the own slice merged with other
# base queries' slices; "none": no slice, the hints without "of the part above".
KG_PROMPT_HINTS_HEADS = {
    "own": KG_PROMPT_HINTS_HEAD,
    "mixed": KG_PROMPT_HINTS_HEAD.replace(
        "Below is a part of DBpedia in Turtle: the resources, classes and properties\nthe questions are about.",
        "Below is a part of DBpedia in Turtle: among others, the resources, classes\nand properties the question is about."),
    "none": """You are a question answering system over the DBpedia knowledge graph.
Write one SPARQL SELECT query that answers the question below against DBpedia
(https://dbpedia.org/sparql). Use the DBpedia ontology (dbo:), property (dbp:)
and resource (dbr:) namespaces. {answer_form} Return only the query, with no
explanation.

""",
}
assert KG_PROMPT_HINTS_HEADS["mixed"] != KG_PROMPT_HINTS_HEAD
#: No aids (2026-11-21, controlled-1, `ask.py --no-slice` without `--hints`): no slice, no technical hints.
KG_PROMPT_NONE = KG_PROMPT_HINTS_HEADS["none"] + "Question: {question}"


def kg_prompt_hints(version: str = "v1", slice_mode: str = "own") -> str:
    """KG_PROMPT with the technical hints of `version` before the question;
    `slice_mode` own / mixed / none (KG_PROMPT_HINTS_HEADS)."""
    hints = HINTS_VERSIONS[version]
    if slice_mode == "none":
        old = "- Use only the DBpedia IRIs (dbo:, dbp:, dbr:) of the part above; do not match"
        assert old in hints
        hints = hints.replace(old, "- Use only DBpedia IRIs (dbo:, dbp:, dbr:); do not match")
    return KG_PROMPT_HINTS_HEADS[slice_mode] + hints.replace("{", "{{").replace("}", "}}") + """

Question: {question}"""


KG_PROMPT_HINTS = kg_prompt_hints("v1")

_FENCE_RE = re.compile(r"```(?:sparql)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_QUERY_START_RE = re.compile(r"^\s*(PREFIX|BASE|SELECT|ASK)\b", re.IGNORECASE | re.MULTILINE)


def extract_sparql(raw: str) -> str:
    """The query in a model's answer: the first fenced block if there is
    one, else everything from the first `PREFIX`/`BASE`/`SELECT`/`ASK`
    line on."""

    fence = _FENCE_RE.search(raw)
    if fence:
        return fence.group(1).strip()
    start = _QUERY_START_RE.search(raw)
    return raw[start.start():].strip() if start else raw.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--force", action="store_true", help="ignore existing output and start over")
    parser.add_argument("--kg", type=Path, help="a Turtle file to put into the prompt")
    parser.add_argument("--out", type=Path, default=DATA, help="where to write m{k}.generated.jsonl")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds per LLM call")
    parser.add_argument("--judge", type=int, default=MAX_ROUNDS, metavar="N",
                        help="rewrites asked for a query that is not valid SPARQL (0: none)")
    parser.add_argument("--replay", type=Path, metavar="DIR",
                        help="an earlier run's m{k}.generated.jsonl: its first answers instead of asking again")
    args = parser.parse_args(argv)
    kg = args.kg.read_text() if args.kg else None
    args.out.mkdir(parents=True, exist_ok=True)

    for k in args.levels:
        source = DATA / f"m{k}.jsonl"
        target = args.out / f"m{k}.generated.jsonl"
        rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        done: set[str] = set()
        if target.exists() and not args.force:
            done = {json.loads(line)["id"] for line in target.read_text().splitlines() if line.strip()}
        mode = "w" if args.force else "a"
        replay: dict[str, tuple[str, str]] = {}
        if args.replay and (args.replay / f"m{k}.generated.jsonl").exists():
            for line in (args.replay / f"m{k}.generated.jsonl").read_text().splitlines():
                old = json.loads(line)
                first = (old["judge"]["raws"] or [old["raw"]])[0] if old.get("judge") else old["raw"]
                if first:
                    replay[old["id"]] = (first, old["model"])
        with target.open(mode) as out:
            for i, row in enumerate(rows, start=1):
                if row["id"] in done:
                    continue
                started = time.monotonic()
                raw, error, trace = "", None, None
                try:
                    prompt = (KG_PROMPT.format(kg=kg, question=row["question"], answer_form=ANSWER_FORM)
                              if kg is not None
                              else PROMPT.format(question=row["question"], answer_form=ANSWER_FORM))
                    raw, trace = judged(
                        lambda history, message: chat(args.model, message, json_mode=False, timeout=args.timeout,
                                                      history=history),
                        prompt, extract_sparql, first=replay.get(row["id"], (None,))[0], max_rounds=args.judge)
                except LLMError as exc:
                    error = str(exc)
                result = {
                    "id": row["id"],
                    "mutation_count": row["mutation_count"],
                    "question": row["question"],
                    "gold_query": row["query"],
                    "model": args.model,
                    "kg": args.kg.name if args.kg else None,
                    "raw": raw,
                    "judge": trace,
                    "replay_model": replay[row["id"]][1] if row["id"] in replay else None,
                    "sparql": extract_sparql(raw) if raw else "",
                    "seconds": round(time.monotonic() - started, 1),
                    "error": error,
                }
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                print(f"m{k} {i}/{len(rows)} {row['id']} {result['seconds']}s" + (f" ERROR {error}" if error else ""),
                      flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
