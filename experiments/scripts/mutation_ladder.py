#!/usr/bin/env python3
"""Probing a ladder of mutations in the new sense (2026-11-22): a mutation CLASS is the old kind (the change
semantics over all fitting predicates, e.g. DateCondition:after); a MUTATION is a class with one predicate
(`Date:after@birthDate`, `MultiValue:all@party`). Count and Alive have no predicate: the class is the mutation.

Units as kind_tiers / composite_tiers: one-step mutants of solved, non-excluded bases (relative_hazard.anomaly),
    h(m) = P(mutant of mutation m fails | base solved).
Several runs of one condition may be pooled (`--pool`): a base seen in more than one run counts once (first run).
Output, for mutations with n >= MIN_N:
- h with Wilson 95% CI, per class;
- Bradley-Terry scale (95% bootstrap over bases): it places mutations of one class too, which never share a base
  (one mutant per class and base), through the other classes;
- within-class splits: bootstrap share of s_a > s_b for each pair of mutations of one class;
- paired McNemar for pairs sharing >= MIN_PAIR bases, Holm over them, the longest strict chain, greedy levels.
Usage (repo root): python experiments/scripts/mutation_ladder.py RUN [RUN ...] [--pool] [--min-n 30] [--boot 1000]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import kind_tiers as kt  # noqa: E402
import relative_hazard as rh  # noqa: E402

NO_PREDICATE = ("Count", "Alive", "Exact", "EntityByRelation", "EntitySubquery")


def wilson(f: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = f / n, 1 + z * z / n
    c, w = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - w), min(1.0, c + w)


def mutation(step: dict) -> str:
    k = rh.kind(step)
    if step["name"] in NO_PREDICATE or not step.get("predicate"):
        return k
    return f"{k}@{step['predicate'].rsplit('/', 1)[-1]}"


def units(run: str, why: Counter) -> dict[str, dict[str, float]]:
    stream = rh.DATA / Path(run).parent.name
    rows = {r["id"]: r for r in map(json.loads, (stream / "levels.jsonl").open())}
    res = {r["id"]: r for r in map(json.loads, (rh.DATA / run / "levels.jsonl").open())}
    countries = rh.countries_of([stream.name, "harder-11", "classes-1b"])
    types = rh.Types()
    bq = {r["base_id"]: r["query"] for r in rows.values() if not r["chain"]}
    base_row = {r["base_id"]: i for i, r in rows.items() if not r["chain"]}
    out: dict[str, dict[str, float]] = {}
    for i, r in rows.items():
        if len(r["chain"]) != 1 or i not in res or r["base_id"] not in bq:
            continue
        b = base_row[r["base_id"]]
        if not (b in res and res[b].get("solved")):
            continue
        if (w := rh.anomaly(r, bq[r["base_id"]], countries, types)) is not None:
            why[w] += 1
            continue
        out.setdefault(r["base_id"], {})[mutation(r["chain"][0])] = 0.0 if res[i].get("solved") else 1.0
    return out


def report(name: str, by_base: dict[str, dict[str, float]], min_n: int, min_pair: int, boot: int) -> None:
    n_of = Counter(m for d in by_base.values() for m in d)
    keep = sorted(m for m, n in n_of.items() if n >= min_n)
    bases = [{m: v for m, v in d.items() if m in keep} for d in by_base.values()]
    bases = [d for d in bases if d]
    small = sorted(m for m, n in n_of.items() if n < min_n)
    print(f"\n===== {name}: {len(bases)} solved bases, {len(keep)} mutations with n >= {min_n} "
          f"({len(small)} smaller left out)")
    h = {m: sum(d[m] for d in bases if m in d) / n_of[m] for m in keep}
    cls = lambda m: m.split("@")[0]  # noqa: E731
    print(f"\n{'mutation':40} {'n':>5} {'fail':>5} {'h':>6} {'95% CI':>15}")
    for c in sorted({cls(m) for m in keep}, key=lambda c: min(h[m] for m in keep if cls(m) == c)):
        for m in sorted((m for m in keep if cls(m) == c), key=h.get):
            f = int(sum(d[m] for d in bases if m in d))
            lo, hi = wilson(f, n_of[m])
            print(f"{m:40} {n_of[m]:5} {f:5} {h[m]:6.3f} [{lo:.3f}, {hi:.3f}]")

    s = kt.bradley_terry(kt.wins(bases, keep))
    rng = np.random.default_rng(1)
    bs = np.array([kt.bradley_terry(kt.wins([bases[i] for i in rng.integers(0, len(bases), len(bases))], keep))
                   for _ in range(boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    ix = {m: i for i, m in enumerate(keep)}
    print("\nBradley-Terry (higher = harder), 95% bootstrap over bases:")
    for i in np.argsort(s):
        print(f"  {keep[i]:40} {s[i]:+.2f}  [{lo[i]:+.2f}, {hi[i]:+.2f}]")

    print("\nwithin-class splits (bootstrap share of 'a harder than b'; >= 0.975 or <= 0.025: separated):")
    for c in sorted({cls(m) for m in keep}):
        ms = sorted((m for m in keep if cls(m) == c), key=h.get)
        for a, b in combinations(ms, 2):
            p = float((bs[:, ix[b]] > bs[:, ix[a]]).mean())
            mark = "  *" if p >= 0.975 or p <= 0.025 else ""
            print(f"  {b:40} > {a:40} {p:.3f}{mark}")

    pairs, ab, ps = [], [], []
    for x, y in combinations(keep, 2):
        shared = [d for d in bases if x in d and y in d]
        if len(shared) < min_pair:
            continue
        a = sum(1 for d in shared if d[x] > d[y])
        b = sum(1 for d in shared if d[y] > d[x])
        pairs.append((x, y))
        ab.append((a, b))
        ps.append(kt.mcnemar(a, b))
    adj = kt.holm(ps) if ps else []
    easier = {m: set() for m in keep}
    for (x, y), (a, b), q in zip(pairs, ab, adj):
        if q < 0.05:
            (easier[y] if b > a else easier[x]).add(x if b > a else y)
    memo: dict[str, list[str]] = {}

    def chain(m: str) -> list[str]:
        if m not in memo:
            memo[m] = max((chain(e) for e in easier[m]), key=lambda c: (len(c), -sum(h[x] for x in c)),
                          default=[]) + [m]
        return memo[m]
    best = max((chain(m) for m in keep), key=len)
    print(f"\npaired McNemar: {len(pairs)} pairs share >= {min_pair} bases, Holm over them; longest strict chain "
          f"({len(best)} levels):")
    for x, y in zip(best, best[1:]):
        j = pairs.index((x, y)) if (x, y) in pairs else pairs.index((y, x))
        a, b = ab[j] if (x, y) in pairs else ab[j][::-1]
        print(f"  {x:40} < {y:40} {a:3}/{b:3}  Holm p {adj[j]:.2g}")
    print("\nlevels by h (a new level when the mutation is significantly harder than every one of the current level; "
          "untested pairs count as not different):")
    level, levels = [], []
    for m in sorted(keep, key=h.get):
        if level and all(e in easier[m] for e in level):
            levels.append(level)
            level = []
        level.append(m)
    levels.append(level)
    for k, lv in enumerate(levels, 1):
        print(f"  L{k}: " + ", ".join(f"{m} ({h[m]:.2f})" for m in lv))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--pool", action="store_true", help="pool the runs (one condition), a base once")
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--min-pair", type=int, default=20)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    why: Counter = Counter()
    if args.pool:
        pooled: dict[str, dict[str, float]] = {}
        for run in args.runs:
            for b, d in units(run, why).items():
                pooled.setdefault(b, d)
        report(" + ".join(args.runs), pooled, args.min_n, args.min_pair, args.boot)
    else:
        for run in args.runs:
            report(run, units(run, why), args.min_n, args.min_pair, args.boot)
    print("\nexcluded rows: " + ", ".join(f"{k} {v}" for k, v in why.most_common()))


if __name__ == "__main__":
    main()
