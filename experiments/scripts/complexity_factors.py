#!/usr/bin/env python3
"""What makes a mutant hard? (2026-11-23): difficulty as a sum of parts - SPARQL structure, surface form, the
resources (IRIs), other features. Data: mutation-ladder-1 + ladder-al-1 (gemma, T 0, no aids, values-v2), one-step
mutants of solved bases, the exclusions of ladder_al.py (relative_hazard.anomaly, excluded predicates).

Hypotheses and features (per case):
  H1 IRI: the resources of the gold query (`dbr:`), the base's (B) and the ones the mutation adds (R):
     unguessable (local name, `_` as space, without a trailing "(...)", not in the question), parenthesis
     (disambiguator), non-ASCII, local-name length
  H2 AST: rdflib algebra of the gold query minus the base query's: triple patterns, FILTER, MINUS, OPTIONAL,
     GROUP/aggregate, ORDER BY, OFFSET, subqueries, variables, node count, depth
  H3 words: words in the question (and minus the base question)
  H4 age/date inversion: the question speaks of age (young/old/older/younger/age) while the gold compares a date
  H5 prominence: size of the resource's star in the mirror snapshot (outgoing triples, capped), B and R
  H6 answer set: log gold answers of the mutant and of the base, selectivity log(mutant/base)
Tests:
  A. within mutation: logit with a fixed effect per mutation (the mutation's own difficulty, its wording and AST are
     constant within it, so they drop out), per hypothesis block; 95% CI and p by a cluster bootstrap over bases.
     Only features that vary within a mutation can be tested so (H1, H3, H5, H6).
  B. between mutations: theta_m (logit difficulty net of the base, ladder_al.fit) regressed on the mutation's
     features (weighted by 1/sd^2, mutations with sd < 1): R^2 and leave-one-out R^2 per block (H2, H3, H4, H1, H5, H6),
     with and without the mutation class. Here surface form and structure are confounded (one wording per mutation).
  C. failure anatomy: in failed cases, is a gold resource IRI missing from the model's query (IRI miss), a gold
     dbo/dbp predicate missing (predicate miss), both, or neither (structure / logic / scoring)?
Usage (repo root): python experiments/scripts/complexity_factors.py [--boot 200] > experiments/data/complexity-factors.txt
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import ladder_al as la  # noqa: E402
import relative_hazard as rh  # noqa: E402
from classes_compare import resources  # noqa: E402

DATA = rh.DATA
AGE = re.compile(r"\b(young|younger|youngest|old|older|oldest|age|aged)\b", re.I)
PRED = re.compile(r"(?:dbo:|dbp:|<http://dbpedia\.org/(?:ontology|property)/)([A-Za-z0-9_]+)>?")


# ---------------------------------------------------------------- features
def ast_counts(query: str) -> dict:
    from rdflib.plugins.sparql import prepareQuery
    from rdflib.plugins.sparql.parserutils import CompValue
    from rdflib.term import Variable
    c: Counter = Counter()
    vars_: set = set()
    depth = [0]

    def walk(n, d):
        depth[0] = max(depth[0], d)
        if isinstance(n, CompValue):
            c["nodes"] += 1
            name = n.name
            if name == "BGP":
                c["triples"] += len(n.get("triples") or [])
            elif name == "Filter":
                c["filter"] += 1
            elif name == "Minus":
                c["minus"] += 1
            elif name == "LeftJoin":
                c["optional"] += 1
            elif name == "Union":
                c["union"] += 1
            elif name in ("Group", "AggregateJoin"):
                c["group"] += name == "Group"
            elif name == "OrderBy":
                c["order"] += 1
            elif name == "Slice":
                c["offset"] += (n.get("start") or 0) > 0
            elif name == "Project":
                c["project"] += 1
            for v in n.values():
                walk(v, d + 1)
        elif isinstance(n, (list, tuple)):
            for v in n:
                walk(v, d)
        elif isinstance(n, Variable):
            vars_.add(str(n))
    try:
        walk(prepareQuery(query).algebra, 0)
    except Exception:
        return {}
    c["vars"] = len({v for v in vars_ if not v.startswith("_")})
    c["depth"] = depth[0]
    c["subquery"] = max(0, c.pop("project", 1) - 1)
    return dict(c)


AST_KEYS = ["triples", "filter", "minus", "optional", "union", "group", "order", "offset", "subquery", "vars",
            "nodes", "depth"]


def local_label(r: str) -> str:
    return re.sub(r"\s*\(.*\)$", "", r.replace("_", " ")).strip().lower()


def iri_feats(rs: set[str], q: str, prefix: str) -> dict:
    ql = q.lower()
    if not rs:
        return {f"{prefix}_n": 0, f"{prefix}_unguess": 0, f"{prefix}_paren": 0, f"{prefix}_nonascii": 0,
                f"{prefix}_len": 0}
    return {f"{prefix}_n": len(rs),
            f"{prefix}_unguess": int(any(local_label(r) not in ql for r in rs)),
            f"{prefix}_paren": int(any("(" in r for r in rs)),
            f"{prefix}_nonascii": int(any(ord(ch) > 127 for r in rs for ch in r)),
            f"{prefix}_len": max(len(r) for r in rs)}


class Stars:
    def __init__(self, snap: str) -> None:
        import pyoxigraph as ox
        self.ox = ox
        self.store = ox.Store.read_only(str(DATA / "kg-mirror/snapshots" / snap / "store"))
        self.memo: dict[str, int] = {}

    def size(self, r: str) -> int:
        if r not in self.memo:
            from urllib.parse import quote
            iri = "http://dbpedia.org/resource/" + quote(r.replace(" ", "_"), safe="_()',-.!$&*+;=:@/~")
            n = sum(1 for _ in islice(self.store.quads_for_pattern(self.ox.NamedNode(iri), None, None), 5000))
            self.memo[r] = n
        return self.memo[r]


def load(stars: Stars) -> pd.DataFrame:
    dd = la.Data()
    base_ans = dd.base_answers
    out = []
    for stream, res, own in ((DATA / "mutation-ladder-1", DATA / f"mutation-ladder-1/{la.MODEL}-values", True),
                             (la.D / "asked", la.D / f"asked/{la.MODEL}-values", False)):
        rows = {r["id"]: r for r in map(json.loads, (stream / "levels.jsonl").open())}
        got = {r["id"]: r for r in map(json.loads, (res / "levels.jsonl").open())}
        bq = dd.base_queries(rows)
        btext = {r["base_id"]: r["question"] for r in rows.values() if not r["chain"]}
        if not own:
            for r in map(json.loads, (la.D / "pool/levels.jsonl").open()):
                if not r["chain"]:
                    btext.setdefault(r["base_id"], r["question"])
        base_row = {r["base_id"]: i for i, r in rows.items() if not r["chain"]}
        for i, r in rows.items():
            if i not in got or not r["chain"] or r["base_id"] not in bq:
                continue
            solved = (got.get(base_row.get(r["base_id"]), {}).get("solved") if own else dd.c1.get(r["base_id"]))
            if not solved or not dd.ok(r, bq[r["base_id"]]):
                continue
            c = dd.case(r, 0.0 if got[i].get("solved") else 1.0, "ml1" if own else "al")
            gq = r.get("limited_query") or r["query"]
            q, b = r["question"], bq[r["base_id"]]
            rb, rg = resources(b), resources(gq)
            ra = rg - rb
            c.update(iri_feats(rb, q, "B"))
            c.update(iri_feats(ra, q, "R"))
            c["B_star"] = math.log1p(max((stars.size(x) for x in rb), default=0))
            c["R_star"] = math.log1p(min((stars.size(x) for x in ra), default=0)) if ra else np.nan
            am, ab = ast_counts(gq), ast_counts(b)
            for k in AST_KEYS:
                c[f"ast_{k}"] = am.get(k, 0) - ab.get(k, 0)
            c["words"] = len(q.split())
            c["dwords"] = len(q.split()) - len(btext.get(r["base_id"], "").split())
            c["inv"] = int(bool(AGE.search(q)) and "birthDate" in gq)
            gc = r.get("gold_count") or r["chain"][0].get("answers") or 1
            c["log_gold"] = math.log10(max(gc, 1))
            c["log_base"] = math.log10(max(base_ans.get(r["base_id"], 1), 1))
            c["select"] = c["log_gold"] - c["log_base"]
            # failure anatomy
            mq = got[i].get("generated_query") or ""
            mres = resources(mq)
            c["iri_miss"] = int(any(x not in mres for x in rg))
            # predicates only: lower-case local names (dbo:Person etc. are classes), no PREFIX lines
            body = lambda t: "\n".join(x for x in t.splitlines() if not x.lstrip().upper().startswith("PREFIX"))  # noqa: E731
            gp = {p for p in PRED.findall(body(gq)) if p[:1].islower()} - {"type"}
            mp = {p for p in PRED.findall(body(mq)) if p[:1].islower()}
            c["pred_miss"] = int(bool(gp - mp))
            c["syntax_bad"] = int(str(got[i].get("values_error") or "").startswith("model query"))
            out.append(c)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- tests
def _logit_fe(y: np.ndarray, g: np.ndarray, X: np.ndarray, G: int, iters: int = 30) -> np.ndarray:
    """Logistic regression with a fixed effect per group (tiny ridge 0.01 on the effects against separation)
    and slopes for X; Newton on the joint parameters (groups one-hot, few slopes). Returns the slopes."""
    k = X.shape[1]
    theta = np.zeros(G)
    beta = np.zeros(k)
    for _ in range(iters):
        eta = theta[g] + X @ beta
        p = 1 / (1 + np.exp(-eta))
        w = p * (1 - p)
        r = p - y
        # block Newton: diagonal for the group effects, dense for the slopes, with the cross terms
        gt = np.bincount(g, r, G) + 0.01 * theta
        Htt = np.bincount(g, w, G) + 0.01
        gb = X.T @ r
        Hbb = X.T @ (w[:, None] * X) + 1e-6 * np.eye(k)
        Htb = np.zeros((G, k))
        np.add.at(Htb, g, w[:, None] * X)
        # Schur complement over the slopes
        S = Hbb - Htb.T @ (Htb / Htt[:, None])
        db = np.linalg.solve(S, gb - Htb.T @ (gt / Htt))
        dt = (gt - Htb @ db) / Htt
        beta -= db
        theta -= dt
        if max(np.abs(db).max(), np.abs(dt).max()) < 1e-7:
            break
    return beta


def within(df: pd.DataFrame, cols: list[str], boot: int, rng) -> list[tuple]:
    """Slopes within mutation: logit with a fixed effect per mutation (2026-11-23: replaces statsmodels'
    ConditionalLogit, whose exact likelihood was too slow for groups of hundreds of cases)."""
    d = df.dropna(subset=cols)
    d = d[d.groupby("mut")["y"].transform("std") > 0]  # groups without variation carry no information
    X = d[cols].astype(float)
    keep = [c for c in cols if X[c].std() > 0]
    if not keep:
        return []
    Xs = ((X[keep] - X[keep].mean()) / X[keep].std()).values
    muts = {m: i for i, m in enumerate(sorted(d["mut"].unique()))}
    g = d["mut"].map(muts).values
    y = d["y"].values.astype(float)
    est = _logit_fe(y, g, Xs, len(muts))
    bases = d["base"].values
    ub = np.unique(bases)
    idx = {b: np.where(bases == b)[0] for b in ub}
    bs = []
    for _ in range(boot):
        pick = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
        bs.append(_logit_fe(y[pick], g[pick], Xs[pick], len(muts)))
    bs = np.array(bs)
    out = []
    for j, c in enumerate(keep):
        lo, hi = np.percentile(bs[:, j], [2.5, 97.5])
        p = 2 * min((bs[:, j] <= 0).mean(), (bs[:, j] >= 0).mean())
        out.append((c, est[j], lo, hi, max(p, 1 / len(bs)), len(d), len(muts)))
    return out


def between(df: pd.DataFrame, blocks: dict[str, list[str]]) -> None:
    cases = df.to_dict("records")
    muts = sorted(df["mut"].unique())
    f = la.fit(cases, muts)
    m = df.groupby("mut").mean(numeric_only=True)
    m["theta"] = [f["theta"][x] for x in m.index]
    m["sd"] = [f["sd"][x] for x in m.index]
    m["cls"] = [x.split("@")[0] for x in m.index]
    m = m[m["sd"] < 1.0]
    w = 1 / m["sd"] ** 2
    y = m["theta"].values
    cls = pd.get_dummies(m["cls"], drop_first=True).astype(float)

    def r2(Xdf: pd.DataFrame | None) -> tuple[float, float]:
        X = np.ones((len(m), 1)) if Xdf is None else np.c_[np.ones(len(m)), Xdf.values]
        W = w.values
        ybar = (W * y).sum() / W.sum()
        tot = (W * (y - ybar) ** 2).sum()
        lam = 1e-3

        def solve(Xt, yt, Wt):
            A = Xt.T @ (Wt[:, None] * Xt) + lam * np.eye(Xt.shape[1])
            return np.linalg.solve(A, Xt.T @ (Wt * yt))
        beta = solve(X, y, W)
        res = (W * (y - X @ beta) ** 2).sum()
        loo = 0.0
        for i in range(len(y)):
            k = np.arange(len(y)) != i
            b = solve(X[k], y[k], W[k])
            loo += W[i] * (y[i] - X[i] @ b) ** 2
        return 1 - res / tot, 1 - loo / tot
    print(f"\nB. between mutations: {len(m)} mutations with sd < 1, theta_m net of the base; weighted R^2 / "
          "leave-one-out R^2")
    print(f"  {'block':34} {'alone':>15} {'with class':>15}")
    base_cls = r2(cls)
    print(f"  {'class only (' + str(cls.shape[1] + 1) + ' classes)':34} {'':>15} {base_cls[0]:6.2f} / {base_cls[1]:5.2f}")
    for name, cols in blocks.items():
        X = m[cols].astype(float)
        X = X.loc[:, X.std() > 0]
        if X.shape[1] == 0:
            continue
        X = (X - X.mean()) / X.std()
        a = r2(X)
        b = r2(pd.concat([X, cls], axis=1))
        print(f"  {name:34} {a[0]:6.2f} / {a[1]:5.2f}  {b[0]:6.2f} / {b[1]:5.2f}")
    allc = sorted({c for cols in blocks.values() for c in cols})
    X = m[allc].astype(float)
    X = X.loc[:, X.std() > 0]
    X = (X - X.mean()) / X.std()
    a = r2(X)
    b = r2(pd.concat([X, cls], axis=1))
    print(f"  {'all features':34} {a[0]:6.2f} / {a[1]:5.2f}  {b[0]:6.2f} / {b[1]:5.2f}")
    # H4 in the families where a date is compared with and without age words
    print("\n  H4 detail: theta (h at an average base) by family and age wording")
    for fam in ("Superlative", "Superlative2", "Superlative3", "Age", "Date", "RelativeDate", "Decade"):
        sub = m[m["cls"].str.split(":").str[0] == fam]
        if len(sub):
            for inv, g in sub.groupby(sub["inv"] > 0.5):
                hs = ", ".join(f"{i} {1 / (1 + math.exp(-t)):.2f}" for i, t in g["theta"].items())
                print(f"    {fam:13} age words {'yes' if inv else 'no ':3}: {hs}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--snapshot", default="2026-11-23c")
    args = ap.parse_args()
    rng = np.random.default_rng(1)
    df = load(Stars(args.snapshot))
    df.to_csv(DATA / "complexity-factors.csv", index=False)
    print(f"{len(df)} cases, {df['mut'].nunique()} mutations, {df['base'].nunique()} bases, failure rate "
          f"{df['y'].mean():.3f}")
    blocks_within = {
        "H1 IRI (base)": ["B_unguess", "B_paren", "B_nonascii", "B_len"],
        "H1 IRI (added)": ["R_unguess", "R_paren", "R_nonascii", "R_len"],
        "H3 words": ["words"],
        "H5 prominence (base)": ["B_star"],
        "H5 prominence (added)": ["R_star"],
        "H6 answer set": ["log_gold", "log_base"],
    }
    print("\nA. within mutation (logit, fixed effect per mutation; coefficient per SD of the feature, + = harder; "
          f"cluster bootstrap over bases, {args.boot} draws)")
    print(f"  {'block / feature':30} {'coef':>6} {'95% CI':>16} {'p':>6} {'cases':>6} {'muts':>5}  share=1")
    for name, cols in blocks_within.items():
        print(f"  {name}")
        for c, e, lo, hi, p, n, k in within(df, cols, args.boot, rng):
            share = df[c].mean() if df[c].dropna().isin([0, 1]).all() else float("nan")
            print(f"    {c:28} {e:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] {p:6.3f} {n:6} {k:5}  "
                  + (f"{share:.3f}" if share == share else ""))
    blocks_between = {
        "H2 AST (delta to base)": [f"ast_{k}" for k in AST_KEYS],
        "H3 words": ["words", "dwords"],
        "H4 age/date inversion": ["inv"],
        "H1 IRI": ["R_n", "R_unguess", "R_paren", "B_unguess", "B_paren"],
        "H5 prominence": ["B_star"],
        "H6 answer set": ["log_gold", "select"],
    }
    between(df, blocks_between)
    print("\nC. failure anatomy (failed cases; IRI miss = a gold resource absent from the model's query, predicate "
          "miss = a gold dbo/dbp predicate absent)")
    f = df[df["y"] == 1]
    s = df[df["y"] == 0]
    print(f"  failed {len(f)}: syntax error {f['syntax_bad'].mean():.2f}; among the rest: "
          f"IRI miss {f[f.syntax_bad == 0]['iri_miss'].mean():.2f}, predicate miss "
          f"{f[f.syntax_bad == 0]['pred_miss'].mean():.2f}, both "
          f"{((f.iri_miss == 1) & (f.pred_miss == 1))[f.syntax_bad == 0].mean():.2f}, neither "
          f"{((f.iri_miss == 0) & (f.pred_miss == 0))[f.syntax_bad == 0].mean():.2f}")
    print(f"  solved {len(s)}: IRI miss {s['iri_miss'].mean():.2f}, predicate miss {s['pred_miss'].mean():.2f} "
          "(a solved query may use an equivalent predicate)")
    print("  by class (failed, no syntax error): share with IRI miss / predicate miss / neither")
    ff = f[f.syntax_bad == 0]
    for c, g in ff.groupby("cls"):
        if len(g) >= 20:
            print(f"    {c:24} n {len(g):4}  {g.iri_miss.mean():.2f} / {g.pred_miss.mean():.2f} / "
                  f"{((g.iri_miss == 0) & (g.pred_miss == 0)).mean():.2f}")


if __name__ == "__main__":
    main()
