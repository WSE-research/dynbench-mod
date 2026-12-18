#!/usr/bin/env python3
"""Rescore a run without two DBpedia conventions the question cannot convey (2026-11-12, harder-4):

1. dbo: vs dbp:. The gold uses ontology properties only; "people who play Singing" reads as well with the infobox
   twin, and the model often writes `(dbo:instrument|dbp:instrument)` (harder-4: 16 of 17 Count failures, 16 of 17
   Exact failures). A second gold is computed with every lower-case dbo: property `P` as `(dbo:P|dbp:P)`; an answer
   is solved if it matches either gold (the rule of the level: exact set / one count / the list rule).
2. Repeated rows. DBpedia Live returns some triples more than once (several graphs), so a query with OFFSET and
   no DISTINCT can return the first answer again (harder-4: 37 of 40 Superlative2 failures). Such a query is run
   again with SELECT DISTINCT (a repair, like the PREFIX ones of `compare_results.prepare`).

Writes the rows, `solved` by the rescoring, `solved_raw` the run's verdict, `rescored_by` what changed it, into
`<run>-conv/levels.jsonl` next to the run, so the analysis scripts read it as one more run of the set.

Usage (repo root): python experiments/scripts/rescore_conventions.py RUN_DIR [...]   (relative to DATA)
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import compare_results as cr  # noqa: E402
from ask import limit_scores  # noqa: E402
from paths import DATA  # noqa: E402

DBO = "http://dbpedia.org/ontology/"
PROP_FULL = re.compile(r"<http://dbpedia\.org/ontology/([a-z]\w*)>")
PROP_PREFIXED = re.compile(r"(?<![\w:/])dbo:([a-z]\w*)\b")


def with_dbp(query: str) -> str:
    """Every lower-case dbo: property as `(dbo:P|dbp:P)` (classes, upper-case, stay)."""
    q = PROP_FULL.sub(r"(<http://dbpedia.org/ontology/\1>|<http://dbpedia.org/property/\1>)", query)
    return PROP_PREFIXED.sub(r"(<http://dbpedia.org/ontology/\1>|<http://dbpedia.org/property/\1>)", q)


def distinct_repair(query: str) -> str | None:
    """The query with SELECT DISTINCT, when it has an OFFSET, no DISTINCT and no aggregate; else None."""
    up = query.upper()
    if "OFFSET" not in up or "SELECT DISTINCT" in up or "COUNT(" in up:
        return None
    return re.sub(r"\bSELECT\b", "SELECT DISTINCT", query, count=1, flags=re.I)


def main() -> None:
    endpoint, cache = cr.Endpoint(cr.ENDPOINT, 1.5), cr.open_cache()
    for run in sys.argv[1:]:
        questions = {r["id"]: r for r in map(json.loads, (DATA / Path(run).parent.name / "levels.jsonl").open())}
        out_dir = DATA / f"{run}-conv"
        out_dir.mkdir(exist_ok=True)
        changed: Counter = Counter()
        with (out_dir / "levels.jsonl").open("w") as out:
            for line in (DATA / run / "levels.jsonl").open():
                r = json.loads(line)
                if r["id"] not in questions:  # a base cut off by STOP: answered, never written
                    continue
                q = questions[r["id"]]
                r["solved_raw"], r["rescored_by"] = r["solved"], None
                if not r["solved"] and r.get("prepared_query"):
                    model_query = distinct_repair(r["prepared_query"]) or r["prepared_query"]
                    result = cr.run(endpoint, model_query, cache)
                    failed = result["error"] is not None
                    for name, gold_query in (("distinct", q["query"]), ("dbp", with_dbp(q["query"]))):
                        if name == "distinct" and model_query == r["prepared_query"]:
                            continue
                        if "limited_query" in q:
                            scores = limit_scores(gold_query, model_query, result["columns"], failed, endpoint, cache)
                        else:
                            gold = cr.run(endpoint, gold_query, cache)
                            if gold["error"] is not None:
                                continue
                            values = set(next(iter(gold["columns"].values()), []))
                            scores = cr.scores(values, result["columns"], failed)
                        if scores["f1"] == 1.0:
                            r["solved"], r["rescored_by"] = True, name
                            changed[(r["step"] or "base").split(":")[0], name] += 1
                            break
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{run}: solved after rescoring, by kind and reason: {dict(changed)}")


if __name__ == "__main__":
    main()
