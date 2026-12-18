#!/usr/bin/env python3
"""How many distinguishable difficulty levels does a mutation ladder hold at a given confidence? (2026-11-23)

Units as mutation_ladder.py (one-step mutants of solved, non-excluded bases; mutation = class@predicate), n >= MIN_N.
Each mutation's difficulty h = P(mutant fails | base solved) is taken as normally distributed around its estimate
(Agresti-Coull: p~ = (f+2)/(n+4), se = sqrt(p~(1-p~)/(n+4)), so h = 0 or 1 keeps a non-zero se). Two mutations are
distinguishable at confidence c when |h_a - h_b| / sqrt(se_a^2 + se_b^2) > z, z = Phi^-1((1+c)/2) (two-sided).
Levels at c: sorted by h, greedy: the easiest mutation opens level 1; the next level opens at the first mutation
distinguishable from the current level's opener (the greedy chain is the longest chain of pairwise consecutive
distinguishable mutations in h order). Independent-sample normal approximation (no pairing over shared bases).
--exclude-predicates drops every mutation on those predicates (local names), in all classes.
Usage (repo root): python experiments/scripts/ladder_confidence.py RUN [RUN ...] [--min-n 30] [--exclude-predicates ...]
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from statistics import NormalDist

import mutation_ladder as ml


def stats(by_base: dict, min_n: int, excl: set[str]):
    f, n = Counter(), Counter()
    for d in by_base.values():
        for m, v in d.items():
            if "@" in m and m.split("@", 1)[1] in excl:
                continue
            n[m] += 1
            f[m] += v
    out = {}
    for m in n:
        if n[m] >= min_n:
            p = (f[m] + 2) / (n[m] + 4)
            out[m] = (f[m] / n[m], math.sqrt(p * (1 - p) / (n[m] + 4)), n[m])
    return out


def levels(st: dict, conf: float) -> list[list[str]]:
    z = NormalDist().inv_cdf((1 + conf) / 2)
    order = sorted(st, key=lambda m: st[m][0])
    lv, opener = [], None
    for m in order:
        if opener is None or (st[m][0] - st[opener][0]) / math.hypot(st[m][1], st[opener][1]) > z:
            lv.append([m])
            opener = m
        else:
            lv[-1].append(m)
    return lv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--exclude-predicates", nargs="*", default=[])
    ap.add_argument("--show", type=float, nargs="*", default=[0.95, 0.5])
    args = ap.parse_args()
    excl = set(args.exclude_predicates)
    for run in args.runs:
        why: Counter = Counter()
        st = stats(ml.units(run, why), args.min_n, excl)
        print(f"\n===== {run}: {len(st)} mutations with n >= {args.min_n}"
              + (f", excluded predicates: {' '.join(sorted(excl))}" if excl else ""))
        print(f"{'confidence':>10} {'z':>6} {'levels':>6}   openers (h)")
        for k in range(19):
            c = round(0.95 - 0.05 * k, 2)
            lv = levels(st, c)
            print(f"{c:10.2f} {NormalDist().inv_cdf((1 + c) / 2):6.3f} {len(lv):6}   "
                  + " < ".join(f"{l[0]} ({st[l[0]][0]:.2f})" for l in lv))
        for c in args.show:
            print(f"\nlevels at confidence {c}:")
            for i, l in enumerate(levels(st, c), 1):
                print(f"  L{i}: " + ", ".join(f"{m} ({st[m][0]:.2f})" for m in l))


if __name__ == "__main__":
    main()
