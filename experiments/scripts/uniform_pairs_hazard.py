#!/usr/bin/env python3
"""Pair hazards of a uniform-question pairs run (2026-11-07).

For every base query whose base question is solved: single-step hazard
h(k) = 1 − P(sibling k solved), pair hazard h(a+b) = 1 − P(pair solved)
per unordered pair of step kinds, and the independence prediction
1 − (1 − h_a)(1 − h_b) from the singles measured on the same base queries.
Also P(pair solved | base, both singles solved) — the interaction left once
each step on its own is handled. SE by bootstrap over base queries (500).

`--clean` drops the questions whose wording does not fix the query
(surface-form ambiguity, EXPERIMENTS.md "uniform-1-v4-pairs"): a superlative
on activeYearsEndYear ("stopped being active earliest" also reads as
activeYearsEndDate), a year and a date predicate of the same event in one
question ("born after 1944, and born before 1985-01-13"), dbo: and dbp:
occupation in one question.
`--exclude-awkward-iri` (2026-11-10, classes-2): also drop mutants adding an awkward IRI;
`--exclude-country-location`: drop mutants with a Location step on a country.

Usage (repo root): python experiments/scripts/uniform_pairs_hazard.py uniform-1-v4-pairs/kg-...
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from paths import DATA


def kind(step: dict) -> str:
    return f"{step['name'].replace('Condition', '')}:{step['kind']}"


def ambiguous(row: dict) -> bool:
    text = row.get("limited_query") or row["query"]
    preds = [(s["predicate"] or "").rsplit("/", 1)[-1] for s in row["chain"]]  # Count, D2, Exact: no predicate
    if any(s["name"] == "Superlative" and s["predicate"].endswith("activeYearsEndYear") for s in row["chain"]):
        return True
    if any(f"{e}Year" in text and f"{e}Date" in text for e in ("birth", "death", "activeYearsEnd", "activeYearsStart")) \
            and any(p.endswith("Year") for p in preds):
        return True
    return "ontology/occupation>" in text.replace("dbo:occupation", "ontology/occupation>") \
        and "property/occupation>" in text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--clean", action="store_true", help="drop surface-ambiguous questions")
    parser.add_argument("--exclude-country-location", action="store_true",
                        help="drop a mutant with a Location step whose place is a country (a resource some Place "
                             "mutant of the set adds): 'born in Mexico' read as born in a place in Mexico (2026-11-10)")
    parser.add_argument("--exclude-awkward-iri", action="store_true",
                        help="drop a mutant that adds an awkward IRI (classes_compare.awkward; 2026-11-10)")
    args = parser.parse_args()
    run = DATA / args.run
    levels = {r["id"]: r for r in map(json.loads, (run.parent / "levels.jsonl").open())}
    solved = {r["id"]: float(r["solved"]) for r in map(json.loads, (run / "levels.jsonl").open())}
    by_base: dict[str, dict] = defaultdict(lambda: {"single": {}, "pair": {}})
    dropped = awk = ctry = 0
    base_q = {r["base_id"]: r["query"] for r in levels.values() if not r["chain"]}
    from classes_compare import awkward, resources
    added = lambda r: resources(r.get("limited_query") or r["query"]) - resources(base_q[r["base_id"]])  # noqa: E731
    countries = {x for r in levels.values() if r["chain"] and r["chain"][-1]["name"] == "PlaceCondition"
                 for x in added(r)}
    for i, r in levels.items():
        if args.clean and r["chain"] and ambiguous(r):
            dropped += 1
            continue
        if args.exclude_awkward_iri and r["chain"] and awkward(r, base_q[r["base_id"]]):
            awk += 1
            continue
        if args.exclude_country_location and any(s["name"] == "LocationCondition" for s in r["chain"]) \
                and added(r) & countries:
            ctry += 1
            continue
        b = by_base[r["base_id"]]
        if not r["chain"]:
            b["base"] = solved[i]
        elif len(r["chain"]) == 1:
            b["single"][kind(r["chain"][0])] = solved[i]
        else:
            ks = tuple(sorted(kind(s) for s in r["chain"]))
            b["pair"].setdefault(ks, []).append(solved[i])
    bases = sorted(b for b, v in by_base.items() if v.get("base") == 1.0)
    if args.clean:
        print(f"--clean: {dropped} questions dropped")
    if args.exclude_awkward_iri:
        print(f"--exclude-awkward-iri: {awk} questions dropped")
    if args.exclude_country_location:
        print(f"--exclude-country-location: {ctry} questions dropped ({len(countries)} countries)")
    print(f"{len(by_base)} base queries, {len(bases)} with base solved")

    def stats(sample: list[str]) -> dict:
        single, pair, pred, cond = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for b in sample:
            v = by_base[b]
            for k, s in v["single"].items():
                single[k].append(s)
            for ks, ss in v["pair"].items():
                s = float(np.mean(ss))
                pair[ks].append(s)
                if all(k in v["single"] for k in ks):
                    pred[ks].append(v["single"][ks[0]] * v["single"][ks[1]])
                    if v["single"][ks[0]] and v["single"][ks[1]]:
                        cond[ks].append(s)
        m = lambda xs: 1 - float(np.mean(xs)) if xs else float("nan")
        out = {("1", k): m(x) for k, x in single.items()}
        out |= {("2", ks): m(x) for ks, x in pair.items()}
        out |= {("pred", ks): m(x) for ks, x in pred.items()}
        out |= {("cond", ks): m(x) for ks, x in cond.items()}
        out |= {("n", ks): len(x) for ks, x in pair.items()} | {("n", k): len(x) for k, x in single.items()}
        out |= {("nc", ks): len(x) for ks, x in cond.items()}
        return out

    full = stats(bases)
    rng = np.random.default_rng(args.seed)
    boots = [stats(list(rng.choice(bases, len(bases)))) for _ in range(500)]
    se = lambda key: float(np.nanstd([bt.get(key, np.nan) for bt in boots]))
    print(f"\n{'single kind':24} {'n':>4} {'hazard':>14}")
    for (t, k) in sorted(k for k in full if k[0] == "1"):
        print(f"{k:24} {full[('n', k)]:4} {full[(t, k)]:7.3f} ±{se((t, k)):.3f}")
    print(f"\n{'pair':40} {'n':>4} {'h(pair)':>14} {'indep. pred':>14} {'h|both ok':>14} {'n':>4}")
    rows = sorted((k for k in full if k[0] == "2"), key=lambda k: -full[k])
    for (_, ks) in rows:
        name = " + ".join(ks)
        f = lambda t: f"{full.get((t, ks), float('nan')):7.3f} ±{se((t, ks)):.3f}"
        print(f"{name:40} {full[('n', ks)]:4} {f('2'):>14} {f('pred'):>14} {f('cond'):>14} {full.get(('nc', ks), 0):4}")


if __name__ == "__main__":
    main()
