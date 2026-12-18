#!/usr/bin/env python3
"""Difficulty classes of mutation kinds from a classes-* run (2026-11-07).

Each base query has at most one one-step mutant per kind, so kinds are
compared within bases. Per kind: P(solved) and hazard = 1 − P(mutant solved |
base solved), SE by bootstrap over bases. Per pair of kinds: the bases having
both mutants with the base question solved; difference d = P(A solved) −
P(B solved) on those bases, paired bootstrap 95% CI, exact McNemar p on the
discordant bases; Holm over all pairs. Classes: kinds not separated by a
Holm-significant pair end up together (compact letter display, greedy over
kinds sorted by hazard).

Exclusions (2026-11-08, confounds found by classes_features.py):
`--exclude-predicate P...` drops mutants on these mutation predicates;
`--exclude-base-predicate P...` drops whole base queries on these predicates
(almaMater: "attended X" read as dbo:education); `--exclude-awkward-iri` drops
a whole base query whose resource IRI has a character that cannot stand in a
plain prefixed name (`, ' ( ) & ! / + * ; = :` or a final `.`), and a mutant
whose added resource has one; `--exclude-inverse` drops the base queries with
a fixed subject (`fixed: subject`, `dbr:X dbo:commander ?uri`; 2026-11-09).

Usage (repo root): python experiments/scripts/classes_compare.py classes-1/kg-...-all [...] [--exclude-predicate stateOfOrigin country]
    [--exclude-base-predicate almaMater] [--exclude-awkward-iri] [--exclude-inverse] [--no-judge]
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import defaultdict
from math import comb

import numpy as np

from paths import DATA


AWKWARD = re.compile(r"[,'()&!/+*;=:]|\.$")
IRI = re.compile(r"<http://dbpedia\.org/resource/([^>]+)>|\bdbr:([^\s;.,]+(?:\.[^\s;.,]+)*)")


def resources(query: str) -> set[str]:
    from urllib.parse import unquote
    return {unquote(a or b) for a, b in IRI.findall(query)}


def awkward(row: dict, base_query: str) -> bool:
    """Base row: its resource is awkward; mutant: the resource it adds is."""
    own = resources(row.get("limited_query") or row["query"])
    new = own - resources(base_query) if row["chain"] else own
    return any(AWKWARD.search(x) for x in new)


def step_of(row: dict) -> str:
    return f"{row['chain'][-1]['name']}:{row['chain'][-1]['kind']}" if row["chain"] else "base"


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def analyse(run: str, rng: np.random.Generator, exclude: frozenset = frozenset(), no_judge: bool = False,
            exclude_base: frozenset = frozenset(), no_awkward: bool = False, no_inverse: bool = False) -> None:
    run_dir = DATA / run
    levels = DATA / run.split("/")[0] / "levels.jsonl"
    rows = [r for r in map(json.loads, levels.open())
            if not (r["chain"] and r["chain"][-1].get("predicate", "").rsplit("/", 1)[-1] in exclude)]
    base_q = {r["base_id"]: r["query"] for r in rows if not r["chain"]}
    dropped_bases = {b for b, q in base_q.items() if no_awkward and awkward({"chain": [], "query": q}, q)}
    rows = [r for r in rows if r.get("predicate", "").split(":")[-1] not in exclude_base
            and not (no_inverse and r.get("fixed") == "subject")
            and r["base_id"] not in dropped_bases
            and not (no_awkward and r["chain"] and awkward(r, base_q[r["base_id"]]))]
    kind = {r["id"]: (r["base_id"], step_of(r)) for r in rows}
    solved: dict[str, dict[str, bool]] = defaultdict(dict)
    for r in map(json.loads, (run_dir / "levels.jsonl").open()):
        if r["id"] not in kind:
            continue  # mutant on an excluded predicate
        b, k = kind[r["id"]]
        # --no-judge: a question whose first query needed a syntax rewrite counts as unsolved
        # (without the judge that first query, a syntax error, would have been the answer)
        rewritten = no_judge and bool((r.get("judge") or {}).get("rounds"))
        solved[b][k] = bool(r.get("solved")) and not rewritten
    kinds = sorted({k for d in solved.values() for k in d if k != "base"})
    bases = [b for b in solved if solved[b].get("base")]
    print(f"== {run}: {len(solved)} bases" + (f", excluded {sorted(exclude)}" if exclude else "")
          + (f", excluded bases on {sorted(exclude_base)}" if exclude_base else "")
          + (f", awkward IRIs excluded ({len(dropped_bases)} bases)" if no_awkward else "")
          + (", inverse bases excluded" if no_inverse else "") + (", no judge" if no_judge else "") + f", base solved {len(bases)/len(solved):.3f}")
    B = 2000
    haz = {}
    print(f"   {'kind':30} {'n':>4} {'P(solved)':>9} {'hazard':>7} {'SE':>6}")
    for k in kinds:
        allk = [solved[b][k] for b in solved if k in solved[b]]
        x = np.array([solved[b][k] for b in bases if k in solved[b]], float)
        boots = [1 - x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
        haz[k] = 1 - x.mean()
        print(f"   {k:30} {len(x):4} {np.mean(allk):9.3f} {haz[k]:7.3f} {np.std(boots):6.3f}")
    order = sorted(kinds, key=haz.get)
    pairs = []
    for a, c in itertools.combinations(order, 2):
        common = [b for b in bases if a in solved[b] and c in solved[b]]
        xa = np.array([solved[b][a] for b in common], float)
        xc = np.array([solved[b][c] for b in common], float)
        d = xa - xc
        idx = rng.integers(0, len(d), (B, len(d)))
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        nb, nc = int(((xa == 1) & (xc == 0)).sum()), int(((xa == 0) & (xc == 1)).sum())
        pairs.append([a, c, len(common), d.mean(), lo, hi, nb, nc, mcnemar(nb, nc)])
    m = len(pairs)  # Holm
    ranked = sorted(range(m), key=lambda i: pairs[i][-1])
    running = 0.0
    for r, i in enumerate(ranked):
        running = max(running, min(1.0, (m - r) * pairs[i][-1]))
        pairs[i].append(running)
    print(f"   {'A':24} {'B':24} {'n':>4} {'d=PA-PB':>8} {'95% CI':>15} {'A>B':>4} {'B>A':>4} {'p':>7} {'Holm':>6}")
    for a, c, n, d, lo, hi, nb, nc, p, ph in pairs:
        mark = " *" if ph < 0.05 else ""
        print(f"   {a:24} {c:24} {n:4} {d:+8.3f} [{lo:+.3f},{hi:+.3f}] {nb:4} {nc:4} {p:7.4f} {ph:6.4f}{mark}")
    sep = {frozenset((a, c)) for a, c, *_, ph in pairs if ph < 0.05}
    groups: list[list[str]] = []  # compact letter display over the hazard order
    for i in range(len(order)):
        g = [order[i]]
        for k in order[i + 1:]:
            if all(frozenset((k, x)) not in sep for x in g):
                g.append(k)
            else:
                break
        if not any(set(g) <= set(h) for h in groups):
            groups.append(g)
    print("   classes (not separated, Holm 0.05):")
    for j, g in enumerate(groups):
        print(f"     {chr(97 + j)}: " + ", ".join(f"{k} ({haz[k]:.3f})" for k in g))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-judge", action="store_true",
                        help="score as without the syntax judge: a rewritten question is unsolved")
    parser.add_argument("--exclude-base-predicate", nargs="*", default=[])
    parser.add_argument("--exclude-awkward-iri", action="store_true")
    parser.add_argument("--exclude-inverse", action="store_true")
    parser.add_argument("--exclude-predicate", nargs="*", default=[],
                        help="drop mutants whose mutation property has this local name (e.g. stateOfOrigin country)")
    args = parser.parse_args()
    for run in args.runs:
        analyse(run, np.random.default_rng(args.seed), frozenset(args.exclude_predicate), args.no_judge,
                frozenset(args.exclude_base_predicate), args.exclude_awkward_iri, args.exclude_inverse)


if __name__ == "__main__":
    main()
