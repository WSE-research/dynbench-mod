#!/usr/bin/env python3
"""How many difficulty levels the mutation kinds of a run separate (2026-11-12).

Data: the starting conditions of `relative_hazard.units` (a solved base, its one-step mutants; exclusions on),
one failure flag per kind and base. Only bases where both kinds were asked compare two kinds, and only the
discordant ones count (one failed, the other not): a base's own difficulty cancels out.

- Pairwise: for kinds A, B, `a` = bases where A failed and B did not, `b` = the reverse; exact two-sided
  binomial (McNemar) p, Holm over all pairs. "A < B" (A easier) when b > a and the Holm-adjusted p < 0.05.
- Levels: the longest chain A1 < A2 < ... of kinds with every consecutive step significant, i.e. how many kinds
  can be strictly ranked at once.
- Scale: a Bradley-Terry model on the discordant bases (A harder than B with probability
  e^sA / (e^sA + e^sB); the paired form of a conditional logit with a stratum per base), a weak N(0, 2²) prior so
  a kind with no failures stays finite, s centred on the mean over kinds (0 = the average kind; e^s is a factor
  against it). 95% intervals: bootstrap over bases (1000).

Usage (repo root): python experiments/scripts/kind_tiers.py [RUN ...] [--ladder A,B,C]   (default: classes-1b own T0)
--ladder: a ladder named in advance; only its consecutive steps are tested (Holm over those).
"""
from __future__ import annotations

import sys
from itertools import combinations
from math import comb, exp
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import relative_hazard as rh  # noqa: E402

DEFAULT = ["classes-1b/kg-gemma-4-26B-A4B-32K-MTP-2-t0-hints-v2"]
PRIOR_SD = 2.0


def mcnemar(a: int, b: int) -> float:
    m = a + b
    if m == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m)


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def wins(bases: list[dict], kinds: list[str]) -> np.ndarray:
    """W[i, j] = bases where kind i failed and kind j did not (i "harder" there)."""
    ix = {k: i for i, k in enumerate(kinds)}
    w = np.zeros((len(kinds), len(kinds)))
    for d in bases:
        for a, b in combinations(d, 2):
            if d[a] != d[b]:
                hard, easy = (a, b) if d[a] > d[b] else (b, a)
                w[ix[hard], ix[easy]] += 1
    return w


def bradley_terry(w: np.ndarray) -> np.ndarray:
    k = len(w)
    s = np.zeros(k)
    n = w + w.T
    for _ in range(200):  # Newton on the log posterior
        p = 1 / (1 + np.exp(s[None, :] - s[:, None]))  # p[i, j] = P(i harder than j)
        grad = (w - n * p).sum(1) - s / PRIOR_SD ** 2
        h = -(n * p * (1 - p))
        hess = h.copy()
        np.fill_diagonal(hess, 0)
        hess = -hess
        np.fill_diagonal(hess, h.sum(1) - 1 / PRIOR_SD ** 2)
        step = np.linalg.solve(hess, grad)
        s -= step
        if np.abs(step).max() < 1e-9:
            break
    return s - s.mean()


def ladder_test(bases: list[dict], ladder: list[str]) -> None:
    """A ladder named before the data (A1 < A2 < ...): only its consecutive steps are tested, Holm over them."""
    kinds = {k for d in bases for k in d}
    ladder = [k if k in kinds else k.replace("Condition:", ":") for k in ladder]  # units() shortens XCondition to X
    unknown = [k for k in ladder if k not in kinds]
    if unknown:
        sys.exit(f"ladder: unknown kinds {unknown}; kinds are {sorted(kinds)}")
    steps = list(zip(ladder, ladder[1:]))
    ab = [(sum(1 for d in bases if x in d and y in d and d[x] > d[y]),
           sum(1 for d in bases if x in d and y in d and d[y] > d[x])) for x, y in steps]
    adj = holm([mcnemar(a, b) for a, b in ab])
    print(f"\nladder {' < '.join(ladder)}")
    for (x, y), (a, b), q in zip(steps, ab, adj):
        ok = b > a and q < 0.05
        print(f"  {x:22} < {y:22} {x} fail only {a:3}, {y} fail only {b:3}, Holm p {q:.4f}{'  *' if ok else ''}")


def analyse(runs: list[str], ladder: list[str] | None = None) -> None:
    types = rh.Types()
    countries = rh.countries_of(sorted({Path(r).parent.name for r in runs} | {"classes-1b"}))
    by_base: dict[str, dict[str, float]] = {}
    for run in runs:
        for _, base, kind, failed in rh.units(run, 1, False, False, countries, types, {}):
            by_base.setdefault(f"{run}|{base}", {})[kind] = failed
    bases = list(by_base.values())
    kinds = sorted({k for d in bases for k in d})
    if ladder:
        ladder_test(bases, ladder)
    print(f"{len(bases)} starting conditions, {len(kinds)} kinds ({', '.join(runs)})\n")
    pairs, ps, ab = list(combinations(kinds, 2)), [], []
    for x, y in pairs:
        a = sum(1 for d in bases if x in d and y in d and d[x] > d[y])
        b = sum(1 for d in bases if x in d and y in d and d[y] > d[x])
        ab.append((a, b))
        ps.append(mcnemar(a, b))
    adj = holm(ps)
    easier = {k: set() for k in kinds}  # easier[y] = kinds significantly easier than y
    print(f"{'pair (A vs B)':48} {'A fail only':>11} {'B fail only':>11} {'p':>8} {'Holm p':>8}")
    for (x, y), (a, b), p, q in sorted(zip(pairs, ab, ps, adj), key=lambda t: t[3]):
        if q < 0.05:
            (easier[y] if b > a else easier[x]).add(x if b > a else y)
        if p < 0.2:
            print(f"{x + ' vs ' + y:48} {a:11} {b:11} {p:8.4f} {q:8.4f}{'  *' if q < 0.05 else ''}")
    # longest chain in the "significantly easier" order
    memo: dict[str, list[str]] = {}

    def chain(k: str) -> list[str]:
        if k not in memo:
            memo[k] = max((chain(e) for e in easier[k]), key=len, default=[]) + [k]
        return memo[k]
    best = max((chain(k) for k in kinds), key=len)
    print(f"\nlongest strict chain ({len(best)} levels): " + " < ".join(best))
    s = bradley_terry(wins(bases, kinds))
    rng = np.random.default_rng(1)
    boot = np.array([bradley_terry(wins([bases[i] for i in rng.integers(0, len(bases), len(bases))], kinds))
                     for _ in range(1000)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    print(f"\n{'kind':22} {'n':>5} {'failed':>6} {'h':>6}   scale e^s vs the average kind [95%]")
    for i in np.argsort(s):
        k = kinds[i]
        n = sum(1 for d in bases if k in d)
        f = sum(d[k] for d in bases if k in d)
        print(f"{k:22} {n:5} {f:6.0f} {f / n:6.3f}   {exp(s[i]):6.2f} [{exp(lo[i]):5.2f}, {exp(hi[i]):6.2f}]")


if __name__ == "__main__":
    args = sys.argv[1:]
    ladder = None
    if "--ladder" in args:
        i = args.index("--ladder")
        ladder, args = args[i + 1].split(","), args[:i] + args[i + 2:]
    analyse(args or DEFAULT, ladder)
