#!/usr/bin/env python3
"""VALUES scoring (2026-11-22 specification, controlled-1): a new scoring instance with no repairs.

1. The model's query (`generated_query`, as extracted from its answer) is sent unchanged except for ONE allowed
   repair: a `PREFIX` declaration for every standard DBpedia prefix it uses and doesn't declare (`STANDARD`, the
   namespaces predefined on dbpedia.org/sparql). No other change: no fence/JSON stripping, no prefixed-name
   rewriting, no DISTINCT, no dbo|dbp twin, no LIMIT removal. A query that fails is a failure.
2. Check (rules, 2026-11-22): completeness is not required (most questions don't ask for it), only that every
   IRI the model's result returns (all columns; literals ignored) is a gold answer.
   a. From the cache first: the IRIs found in the stored gold answers (`gold` of the stream row) pass at once.
   b. Only the rest go to DBpedia: into a `VALUES ?uri { ... }` block at the top of the gold query's WHERE (SELECT
      DISTINCT, batches of `BATCH`); the gold must return them all (DBpedia may have changed since the gold).
   Solved iff the result has at least one IRI, all pass, and for a "Name a few" question at least two IRIs when the
   gold has two or more answers.
   Count questions (no ?uri to bind): solved iff the model's result is one row with a numeric value equal to the gold
   count; when it differs from the cached gold count, the gold query is sent again past the cache (fresh count,
   stored in the cache) and compared with that.
   Ranked gold (ORDER BY + LIMIT/OFFSET: Superlative*, Most; values-v2, 2026-11-23): no VALUES (it would bind ?uri
   before the ranking); the IRIs not in the cached gold must be in the gold result fetched again.
Recorded besides: `iris` (returned IRIs), `from_cache` (passed by the stored gold), `confirmed` (passed in all;
VALUES batches stop at the first batch with a non-gold IRI, `stopped_early`), `coverage` =
confirmed / gold_count (information only, not in the verdict), `values_error`, `prefixes_added`.

DBpedia: every query through the shared KG cache (cr.run), one at a time, `--delay` s apart (default 1.5).
Output: <run>-values/levels.jsonl (input rows + `solved_raw`, verdict in `solved`), resumable (done ids skipped).
Usage (repo root): python experiments/scripts/score_values.py RUN   (relative to DATA, the raw ask run)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import compare_results as cr  # noqa: E402
from paths import DATA  # noqa: E402

#: The standard DBpedia prefixes: compare_results.PREFIXES (dbo, dbr, dbp, dbc, their usual aliases, rdf, rdfs, xsd,
#: owl, foaf, skos, dct, yago, schema, wd, wdt), the set every earlier run added, so the KG cache is shared.
STANDARD = cr.PREFIXES
BATCH = 200
_DECL = re.compile(r"PREFIX\s+([A-Za-z][\w.-]*)?\s*:\s*<", re.I)
_USE = re.compile(r"(?<![\w?$<\"'#:/.-])([A-Za-z][\w-]*):(?=[^\s/])")
_STRINGS = re.compile(r"\"(?:[^\"\\\n]|\\.)*\"|'(?:[^'\\\n]|\\.)*'|<[^<>\s]*>|#[^\n]*")
_IRIREF_BAD = re.compile(r"[<>\"{}|^`\\\s]")


def add_prefixes(query: str) -> tuple[str, list[str]]:
    """The only repair: PREFIX declarations for used, undeclared standard prefixes (leading/trailing whitespace
    trimmed). `compare_results.prepare(names=False)` when it makes no other repair (the same text as earlier runs,
    so the KG cache answers), else our own detection on the unrepaired query."""
    query = query.strip()
    q2, reps = cr.prepare(query, names=False)
    if all(x.startswith("PREFIX added: ") for x in reps):
        return q2, [p for x in reps for p in x.removeprefix("PREFIX added: ").split(", ")]
    declared = {(m.group(1) or "") for m in _DECL.finditer(query)}
    masked = _STRINGS.sub(lambda m: " " * len(m.group()), query)
    used = {m.group(1) for m in _USE.finditer(masked)}
    missing = sorted(p for p in used if p in STANDARD and p not in declared)
    if not missing:
        return query, []
    return "".join(f"PREFIX {p}: <{STANDARD[p]}>\n" for p in missing) + query, missing


def with_values(gold: str, iris: list[str]) -> str:
    q = re.sub(r"\bSELECT\s+(?!DISTINCT\b)", "SELECT DISTINCT ", gold, count=1, flags=re.I)
    block = "VALUES ?uri { " + " ".join(f"<{i}>" for i in iris) + " }\n  "
    i = q.index("WHERE {") + len("WHERE {")
    return q[:i] + "\n  " + block + q[i:].lstrip("\n ")


def numbers(result: dict) -> list[float]:
    out = []
    for vs in (result.get("columns") or {}).values():
        for v in vs:
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                pass
    return out


def fetch(endpoint, cache, query: str) -> dict:
    """`cr.run` past the cache: always DBpedia; a good result is stored (it becomes the cached one). With a mirror
    snapshot: `cr.run` (the snapshot does not change; a doubtful query is live through the cache)."""
    if hasattr(endpoint, "run_query"):
        return endpoint.run_query(query, cache)
    try:
        variables, bindings = endpoint.select(query)
    except RuntimeError as exc:
        return {"error": str(exc), "rows": 0, "columns": {}}
    result = {"error": None, "rows": len(bindings), "columns": cr._columns(variables, bindings)}
    cache.put(query, result)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--mirror", metavar="SNAPSHOT", help="mirror_endpoint.py snapshot; doubtful queries live")
    args = ap.parse_args()
    src = DATA / args.run
    stream = {r["id"]: r for r in map(json.loads, (src.parent / "levels.jsonl").open())}
    out_dir = src.parent / (src.name + "-values")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "levels.jsonl"
    done = {json.loads(x)["id"] for x in out_path.open()} if out_path.exists() else set()
    endpoint, cache = cr.Endpoint(cr.ENDPOINT, args.delay), cr.open_cache()
    if args.mirror:  # 2026-11-22: the frozen mirror snapshot, doubtful queries live (no gold refetch: frozen)
        import mirror_endpoint as me
        endpoint = me.MirrorEndpoint(args.mirror, args.delay)
    stats: Counter = Counter()
    with out_path.open("a") as out:
        for line in (src / "levels.jsonl").open():
            r = json.loads(line)
            if r["id"] in done:
                continue
            gold = stream[r["id"]]["query"]
            q, added = add_prefixes(r.get("generated_query") or "")
            row = {**r, "solved_raw": r.get("solved"), "scoring": "values-v2", "values_query": q,
                   "prefixes_added": added, "values_error": None, "iris": 0, "confirmed": 0, "coverage": None}
            solved = False
            if not q.strip():
                row["values_error"] = "no query"
            else:
                res = cr.run(endpoint, q, cache)
                if res.get("error"):
                    row["values_error"] = "model query: " + res["error"][:300]
                elif re.search(r"SELECT\s+\(\s*COUNT", gold, re.I):
                    m = numbers(res)
                    g = numbers(cr.run(endpoint, gold, cache))
                    if not (g and g[0] in m):  # maybe DBpedia changed: the gold again, past the cache
                        fresh = fetch(endpoint, cache, gold)
                        row["gold_refetched"] = True
                        g = numbers(fresh) or g
                    solved = res.get("rows") == 1 and bool(g) and g[0] in m
                    row["gold_value"], row["model_values"] = (g[0] if g else None), m[:5]
                else:
                    iris = sorted({v for vs in (res.get("columns") or {}).values() for v in vs
                                   if isinstance(v, str) and v.startswith("http")})
                    gold_set = set(stream[r["id"]].get("gold") or [])
                    rest = [i for i in iris if i not in gold_set]
                    row["iris"], row["from_cache"] = len(iris), len(iris) - len(rest)
                    confirmed = set(iris) - set(rest)
                    bad = [i for i in rest if _IRIREF_BAD.search(i)]
                    if not iris:
                        row["values_error"] = "no IRI in the result"
                    elif bad:  # not writable as <IRI> in VALUES: unverifiable, a failure
                        row["values_error"] = f"{len(bad)} IRIs not writable in VALUES, e.g. {bad[0][:100]}"
                    elif rest and re.search(r"\b(LIMIT|OFFSET)\b", gold, re.I):
                        # 2026-11-23: a ranked gold (Superlative*, Most: ORDER BY + LIMIT/OFFSET). A VALUES block
                        # inside its WHERE binds ?uri before the ranking, so ANY IRI matching the pattern passed
                        # ("youngest" answered with the oldest). The gold result again instead (past the cache;
                        # with a mirror: the frozen snapshot), membership only.
                        row["ranked_gold"] = True
                        g = fetch(endpoint, cache, gold)
                        if g.get("error"):
                            row["values_error"] = "ranked gold: " + g["error"][:300]
                        else:
                            confirmed |= {v for vs in (g.get("columns") or {}).values() for v in vs} & set(rest)
                    else:
                        for k in range(0, len(rest), BATCH):
                            g = cr.run(endpoint, with_values(gold, rest[k:k + BATCH]), cache)
                            if g.get("error"):
                                row["values_error"] = "gold with VALUES: " + g["error"][:300]
                                break
                            got = {v for vs in (g.get("columns") or {}).values() for v in vs} & set(rest[k:k + BATCH])
                            confirmed |= got
                            if len(got) < len(rest[k:k + BATCH]):  # one IRI is no gold answer: failed, stop asking
                                row["stopped_early"] = True
                                break
                    gc = stream[r["id"]].get("gold_count")
                    row["confirmed"] = len(confirmed)
                    row["coverage"] = round(len(confirmed) / gc, 4) if gc else None
                    few = r.get("limited") or stream[r["id"]].get("limited_query") is not None
                    enough = not few or len(iris) >= 2 or (gc or 0) < 2
                    if iris and not enough:
                        row["values_error"] = "Name a few: one IRI, the gold has more"
                    solved = bool(iris) and row["values_error"] is None and len(confirmed) == len(iris) and enough
            row["solved"] = solved
            stats[(r.get("step") or "base", solved)] += 1
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
    if hasattr(endpoint, "report"):
        print(endpoint.report())
    steps = sorted({s for s, _ in stats})
    print(f"{out_path}: this pass")
    for s in steps:
        n = stats[(s, True)] + stats[(s, False)]
        print(f"  {s:30} {n:5} solved {stats[(s, True)] / n:.3f}")


if __name__ == "__main__":
    main()
