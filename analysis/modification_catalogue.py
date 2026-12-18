#!/usr/bin/env python3
"""Section 7 and Appendix A of the paper from the published files of the Modification Catalogue experiment (MC) (no LLM, no knowledge graph).

Reads experiments/data/modification-catalogue/cases.jsonl (the reference model, gemma-4-26B-A4B, on all its cases) and
check-<model>.jsonl (the other models' check cases on their own solved bases; each row also carries the reference
model's outcome on the same case). One-step cases only (one label = one modification, class@predicate).

Prints:
  Table 6  - Spearman rho of h with the reference model on the same cases, per modification (n >= 10) and per class
             (n >= 20); Kendall's W of all models;
  reliability - split-half reliability of h (Spearman-Brown, 200 random splits);
  Table 7  - of the reference model's pairs ordered at p < 0.01 (two-proportion z-test), the share the other model
             orders the same way, and among pairs significant for both (p < 0.05) the same / reversed counts;
  Appendix A (with --appendix) - h (n) per modification and model, as a Markdown table.

Usage: python analysis/modification_catalogue.py [--appendix]   (from the repository root; numpy, scipy)
"""
from __future__ import annotations

import collections
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

D = Path(__file__).resolve().parent.parent / "experiments" / "data" / "modification-catalogue"
MODELS = ["Qwen3.8", "Mistral-Small-4", "Qwen4-35B", "gemma-4-31B"]
REF = "gemma-4-26B"


def load():
    gem = []
    for x in (D / "cases.jsonl").open():
        c = json.loads(x)
        if len(c["labels"]) == 1:
            gem.append((c["labels"][0], c["base"], c[f"{REF}_failed"]))
    own = {}
    for m in MODELS:
        own[m] = []
        for x in (D / f"check-{m}.jsonl").open():
            c = json.loads(x)
            if len(c["labels"]) == 1:
                own[m].append((c["labels"][0], c[f"{REF}_failed"], c["failed"]))
    return gem, own


def kendall_w(H, mn):
    ks = [k for k in H[REF] if all(len(H[m].get(k, [])) >= mn for m in H)]
    R = np.array([stats.rankdata([np.mean(H[m][k]) for k in ks]) for m in H])
    mm, n = R.shape
    S = ((R.sum(0) - R.sum(0).mean()) ** 2).sum()
    W = 12 * S / (mm ** 2 * (n ** 3 - n))
    chi = mm * (n - 1) * W
    return n, W, chi, 1 - stats.chi2.cdf(chi, n - 1)


def table6(gem, own):
    cls = lambda l: l.split("@")[0]  # noqa: E731
    print("== Table 6: Spearman rho with the reference model, on the same cases")
    for m in MODELS:
        out = []
        for key, mn in ((lambda l: l, 10), (cls, 20)):
            d = collections.defaultdict(lambda: [[], []])
            for l, yg, ym in own[m]:
                d[key(l)][0].append(yg)
                d[key(l)][1].append(ym)
            ks = [k for k in d if len(d[k][0]) >= mn]
            r = stats.spearmanr([np.mean(d[k][0]) for k in ks], [np.mean(d[k][1]) for k in ks])
            out.append(f"{len(ks)} rho {r[0]:+.2f} p {r[1]:.1e}")
        print(f"  {m:16} modifications: {out[0]} | classes: {out[1]}")
    for name, key, mn in (("modifications", lambda l: l, 10), ("classes", cls, 20)):
        H = {REF: collections.defaultdict(list)}
        for l, _, y in gem:
            H[REF][key(l)].append(y)
        for m in MODELS:
            H[m] = collections.defaultdict(list)
            for l, _, y in own[m]:
                H[m][key(l)].append(y)
        n, W, chi, p = kendall_w(H, mn)
        print(f"  Kendall W over {n} {name}, {len(H)} models: {W:.2f}, chi2 {chi:.1f}, df {n - 1}, p {p:.1e}")


def transfer(gem, own):
    rng = np.random.default_rng(1)
    obs = {REF: gem, **{m: [(l, None, y) for l, _, y in own[m]] for m in MODELS}}

    def hs(o, key):
        d = collections.defaultdict(list)
        for l, _, y in o:
            d[key(l)].append(y)
        return d

    def reliab(o, key, mn, reps=200):
        d = hs(o, key)
        ks = [k for k in d if len(d[k]) >= mn]
        rs = []
        for _ in range(reps):
            a, b = [], []
            for k in ks:
                v = np.array(d[k])
                rng.shuffle(v)
                h = len(v) // 2
                a.append(v[:h].mean())
                b.append(v[h:].mean())
            r = stats.spearmanr(a, b)[0]
            rs.append(2 * r / (1 + r))
        return float(np.mean(rs))

    for lvl, key, mn in (("modification", lambda l: l, 10), ("class", lambda l: l.split("@")[0], 20)):
        rel = {m: reliab(o, key, mn) for m, o in obs.items()}
        print(f"\n== {lvl}: split-half reliability:", {m: round(v, 2) for m, v in rel.items()})
        G = hs(gem, key)
        ks = [k for k in G if len(G[k]) >= mn]
        pairs = []
        for a, b in itertools.combinations(ks, 2):
            na, nb = len(G[a]), len(G[b])
            pa, pb = np.mean(G[a]), np.mean(G[b])
            p = (sum(G[a]) + sum(G[b])) / (na + nb)
            se = math.sqrt(p * (1 - p) * (1 / na + 1 / nb)) if 0 < p < 1 else 0
            if se and abs(pa - pb) / se > 2.576:
                pairs.append((a, b) if pa < pb else (b, a))
        print(f"   Table 7: reference pairs ordered at p < 0.01: {len(pairs)} of {len(ks) * (len(ks) - 1) // 2}")
        for m in MODELS:
            Dm = hs(obs[m], key)
            ok = {k for k in ks if len(Dm.get(k, [])) >= mn}
            conc = disc = tie = sconc = sdisc = 0
            for a, b in pairs:
                if a in ok and b in ok:
                    da, db = np.mean(Dm[a]), np.mean(Dm[b])
                    conc += db > da
                    disc += db < da
                    tie += db == da
                    na, nb = len(Dm[a]), len(Dm[b])
                    p = (sum(Dm[a]) + sum(Dm[b])) / (na + nb)
                    se = math.sqrt(p * (1 - p) * (1 / na + 1 / nb)) if 0 < p < 1 else 0
                    sconc += bool(se) and (db - da) / se > 1.96
                    sdisc += bool(se) and (da - db) / se > 1.96
            n = conc + disc + tie
            print(f"   {m:16} pairs compared {n}, same order {conc / n:.0%}; both significant: same {sconc} / "
                  f"reversed {sdisc} ({sconc / (sconc + sdisc):.0%})")


def appendix(gem, own):
    cols = {REF: collections.defaultdict(list)}
    for l, _, y in gem:
        cols[REF][l].append(y)
    for m in MODELS:
        cols[m] = collections.defaultdict(list)
        for l, _, y in own[m]:
            cols[m][l].append(y)
    print("\n| # | class | predicate | " + " | ".join(cols) + " |\n|" + "---|" * (3 + len(cols)))
    for i, l in enumerate(sorted(cols[REF], key=lambda l: (l.split("@")[0], l.split("@")[1] if "@" in l else "")), 1):
        c, _, p = l.partition("@")
        cells = [f"{np.mean(v):.2f} ({len(v)})" if (v := cols[m].get(l)) else "—" for m in cols]
        print(f"| {i} | {c} | {p.rsplit('/', 1)[-1] or '—'} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    g, o = load()
    table6(g, o)
    transfer(g, o)
    if "--appendix" in sys.argv:
        appendix(g, o)
