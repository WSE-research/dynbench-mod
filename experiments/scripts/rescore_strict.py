#!/usr/bin/env python3
"""Strict scoring of "Name a few" questions (2026-11-12, chains-1).

The list rule (ask.limit_scores) checks only the rows the model's LIMIT returns. A wrong query can pass by luck:
chains-1, "none of which is Paris" written `FILTER(?place != dbr:Paris)` keeps people born in Paris who also have a
second birthplace (city + country), yet 20 of 47 such queries passed because their first 10 rows happened to be
right. Strict: the model's query is run without its final LIMIT (KG cache) and solved when it returns something and
every IRI it returns is a gold answer — of the full gold query, or of its dbo|dbp twin (`rescore_conventions`).
Questions without a LIMIT keep their verdict.

Reads `<run>/levels.jsonl` (usually a `-conv` run), writes `<run>-strict/levels.jsonl` (`solved_lenient` = the
input verdict).

Usage (repo root): python experiments/scripts/rescore_strict.py RUN_DIR [...] [--first KIND ...]   (relative to DATA)
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import compare_results as cr  # noqa: E402
from paths import DATA  # noqa: E402
from rescore_conventions import with_dbp  # noqa: E402

FINAL_LIMIT = re.compile(r"\s+LIMIT\s+\d+\s*$", re.I)
SELECT_PLAIN = re.compile(r"\bSELECT\s+(?!DISTINCT\b)", re.I)


def distinct(query: str) -> str:
    """Gold with DISTINCT (fixed 2026-11-13): a MultiValue gold (`?m, ?m1 FILTER(?m != ?m1)`) returns one row per
    value pair, hits the endpoint's row cap and loses answers (India + 2 occupations: 662 of 1,747 people), so right
    model queries looked wrong."""
    return SELECT_PLAIN.sub("SELECT DISTINCT ", query, count=1)


def iris(result: dict) -> set[str]:
    return {v for vs in (result["columns"] or {}).values() for v in vs if v.startswith("http")}


def main() -> None:
    endpoint, cache = cr.Endpoint(cr.ENDPOINT, 1.5), cr.open_cache()
    args = sys.argv[1:]
    first: set[str] = set()
    if "--first" in args:
        i = args.index("--first")
        runs, first = args[:i], set(args[i + 1:])
    else:
        runs = args
    for run in runs:
        base_dir = Path(run).parent.name
        questions = {r["id"]: r for r in map(json.loads, (DATA / base_dir / "levels.jsonl").open())}
        out_dir = DATA / f"{run}-strict"
        out_dir.mkdir(exist_ok=True)
        changed: Counter = Counter()
        rows = [r for r in map(json.loads, (DATA / run / "levels.jsonl").open()) if r["id"] in questions]
        # --first KIND ...: those kinds are checked first (their verdicts are printed as soon as they are done)
        order = sorted(range(len(rows)), key=lambda i: (rows[i].get("step") or "base").split(":")[0] not in first)
        for n, i in enumerate(order):
            r, q = rows[i], questions[rows[i]["id"]]
            r["solved_lenient"] = r["solved"]
            if r["solved"] and "limited_query" in q and r.get("prepared_query"):
                full = cr.run(endpoint, FINAL_LIMIT.sub("", r["prepared_query"].rstrip().rstrip(";")), cache)
                got = iris(full) if full["error"] is None else set()
                ok = False
                if got:
                    # the cached golds first; the DISTINCT ones (new queries) only when they reject the answer
                    golds = (q["query"], with_dbp(q["query"]))
                    for gold_query in golds + tuple(distinct(g) for g in golds):
                        gold = cr.run(endpoint, gold_query, cache)
                        if gold["error"] is None and got <= iris(gold):
                            ok = True
                            break
                if not ok:
                    r["solved"] = False
                    changed[(q["chain"][-1]["name"] if q["chain"] else "base")] += 1
            if first and (n + 1 == len(order) or (rows[order[n + 1]].get("step") or "base").split(":")[0] not in first) \
                    and (r.get("step") or "base").split(":")[0] in first:
                done = [x for x in rows if (x.get("step") or "base").split(":")[0] in first]
                by = Counter((x["step"], x["solved"]) for x in done)
                print(f"{run}: first kinds done:", {k: f"{by[(k, False)]}/{by[(k, False)] + by[(k, True)]} failed"
                                                 for k in sorted({x["step"] for x in done})}, flush=True)
        with (out_dir / "levels.jsonl").open("w") as out:
            for r in rows:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{run}: failed under the strict rule, by last step: {dict(changed)}")


if __name__ == "__main__":
    main()
