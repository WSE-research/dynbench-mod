#!/usr/bin/env python3
"""ladder-al (2026-11-23): interactive refinement of the difficulty-class boundaries of the mutation ladder.
Design: experiments/LADDER_AL_PLAN.md. Commands (one cycle = plan -> ask -> score -> ingest):

  init     start state from mutation-ladder-1 (values-v2): classes = the 50%-confidence levels (ladder_confidence.py)
  plan     fit, choose the next batch from the generated pool, append it to <D>/asked (levels.jsonl, bases.jsonl),
           store the predictions; exit 0 = batch planned, 2 = pool too small for now (wait), 3 = stop (section 6)
  ingest   read the scored answers of the batch: prequential Z, refit, deviation per class, trigger -> diagnostics
           (1 vs 2 normal components; LightGBM on residuals), automatic split / merge, report.md, events.log
  report   rewrite report.md from the state

Model: logit P(fail | base solved) = theta_m + u_b, u_b ~ N(0, s_u^2), theta_m ~ N(0, 3^2) (MAP + Laplace); then a
heteroscedastic ordered Gaussian mixture over (theta_m, sd_m): class k = N(mu_k, tau_k^2). Adjacent classes merge
when P(mu_k+1 > mu_k) < 0.75 (= not distinguishable at 50% two-sided confidence, the starting level).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent))
import ladder_confidence as lc  # noqa: E402
import mutation_ladder as ml  # noqa: E402
import relative_hazard as rh  # noqa: E402

DATA = rh.DATA
D = DATA / "ladder-al-1"
MODEL = "kg-gemma-4-26B-A4B-32K-MTP-2-t0-noaids"
EXCLUDED = {"birthYear", "deathYear", "child", "occupation", "activeYearsEndDate"}  # 2026-11-23: disputed
# predicates, all classes (activeYearsEndDate added 2026-11-23 evening: "stopped being active" written as deathDate)
BATCH, MIN_BATCH, PER_MUT, CONTROL = 100, 50, 10, 0.10
BETA, CONF_STOP, MERGE_P = 1.96, 0.95, 0.75
PRIOR_SD = 3.0


# ---------------------------------------------------------------- data
def label(row: dict) -> str | None:
    m = ml.mutation(row["chain"][0])
    return None if "@" in m and m.split("@", 1)[1] in EXCLUDED else m


class Data:
    def __init__(self) -> None:
        self.countries = rh.countries_of(["mutation-ladder-1", "harder-11", "classes-1b"])
        self.types = rh.Types()
        self.c1 = json.loads((D / "base-solved-c1.json").read_text())
        self.base_answers: dict[str, int] = {}
        for p in (DATA / "mutation-ladder-1/bases.jsonl", D / "pool/bases.jsonl"):
            if p.exists():
                for b in map(json.loads, p.open()):
                    self.base_answers[b["id"]] = b.get("answers") or 0

    def ok(self, r: dict, base_query: str) -> bool:
        return len(r["chain"]) == 1 and rh.anomaly(r, base_query, self.countries, self.types) is None \
            and label(r) is not None

    def cases(self) -> list[dict]:
        """All answered cases: mutation-ladder-1 (own base verdicts) + ladder-al asked (controlled-1 base verdicts)."""
        out = []
        for stream, res, own in ((DATA / "mutation-ladder-1", DATA / f"mutation-ladder-1/{MODEL}-values", True),
                                 (D / "asked", D / f"asked/{MODEL}-values", False)):
            if not (res / "levels.jsonl").exists():
                continue
            rows = {r["id"]: r for r in map(json.loads, (stream / "levels.jsonl").open())}
            got = {r["id"]: r for r in map(json.loads, (res / "levels.jsonl").open())}
            bq = self.base_queries(rows)
            base_row = {r["base_id"]: i for i, r in rows.items() if not r["chain"]}
            for i, r in rows.items():
                if i not in got or not r["chain"] or r["base_id"] not in bq:
                    continue
                solved = (got.get(base_row.get(r["base_id"]), {}).get("solved") if own
                          else self.c1.get(r["base_id"]))
                if not solved or not self.ok(r, bq[r["base_id"]]):
                    continue
                out.append(self.case(r, 0.0 if got[i].get("solved") else 1.0, "ml1" if own else "al"))
        return out

    def base_queries(self, rows: dict) -> dict[str, str]:
        bq = {r["base_id"]: r["query"] for r in rows.values() if not r["chain"]}
        if len(bq) < len({r["base_id"] for r in rows.values()}):  # asked/: base rows are not asked, take the pool's
            pool = D / "pool/levels.jsonl"
            if pool.exists():
                for r in map(json.loads, pool.open()):
                    if not r["chain"]:
                        bq.setdefault(r["base_id"], r["query"])
        return bq

    def case(self, r: dict, y: float | None, src: str) -> dict:
        s = r["chain"][0]
        return {"id": r["id"], "base": r["base_id"], "mut": label(r), "y": y, "src": src,
                "cls": rh.kind(s), "pred": (s.get("predicate") or "-").rsplit("/", 1)[-1],
                "bpred": r["predicate"].rsplit("/", 1)[-1].split(":")[-1],
                "base_n": self.base_answers.get(r["base_id"], 0), "mut_n": s.get("answers") or 0,
                "words": len(r["question"].split())}

    def pool(self, asked: set[str]) -> list[tuple[dict, dict]]:
        """(stream row, case) of generated, not yet asked, usable mutants of fresh solved bases, finished bases only."""
        p = D / "pool"
        if not (p / "levels.jsonl").exists():
            return []
        done = {b["id"] for b in map(json.loads, (p / "bases.jsonl").open()) if "depth" in b and "skipped" not in b}
        rows = [json.loads(x) for x in (p / "levels.jsonl").open()]
        bq = {r["base_id"]: r["query"] for r in rows if not r["chain"]}
        out = []
        for r in rows:
            if r["id"] in asked or r["base_id"] not in done or not self.c1.get(r["base_id"]) or r["base_id"] not in bq:
                continue
            if r["chain"] and self.ok(r, bq[r["base_id"]]):
                out.append((r, self.case(r, None, "al")))
        return out


# ---------------------------------------------------------------- model
def fit(cases: list[dict], muts: list[str]) -> dict:
    """MAP + Laplace of logit p = theta_m + u_b; s_u by a few EM-style updates."""
    mi = {m: i for i, m in enumerate(muts)}
    bases = sorted({c["base"] for c in cases})
    bi = {b: i for i, b in enumerate(bases)}
    M, B = len(muts), len(bases)
    a = np.array([mi[c["mut"]] for c in cases])
    b = np.array([bi[c["base"]] for c in cases]) + M
    y = np.array([c["y"] for c in cases])
    x = np.zeros(M + B)
    su2 = 1.0
    for _ in range(6):
        prior = np.r_[np.full(M, 1 / PRIOR_SD ** 2), np.full(B, 1 / su2)]
        for _ in range(30):
            p = 1 / (1 + np.exp(-(x[a] + x[b])))
            g = prior * x
            np.add.at(g, a, p - y)
            np.add.at(g, b, p - y)
            w = p * (1 - p)
            H = np.diag(prior)
            np.add.at(H, (a, a), w)
            np.add.at(H, (b, b), w)
            np.add.at(H, (a, b), w)
            np.add.at(H, (b, a), w)
            step = np.linalg.solve(H, g)
            x -= step
            if np.abs(step).max() < 1e-6:
                break
        cov = np.linalg.inv(H)
        var = np.diag(cov)
        su2 = max(0.05, float(np.mean(x[M:] ** 2 + var[M:]))) if B else 1.0
    return {"theta": {m: float(x[mi[m]]) for m in muts}, "sd": {m: float(math.sqrt(var[mi[m]])) for m in muts},
            "u": {bb: float(x[M + bi[bb]]) for bb in bases}, "su": math.sqrt(su2)}


def mixture(x: np.ndarray, s: np.ndarray, resp: np.ndarray, iters: int = 300) -> dict:
    """Heteroscedastic Gaussian mixture, EM from responsibilities `resp` (M x K); components sorted by mu."""
    K = resp.shape[1]
    tau = np.full(K, 0.2)
    for _ in range(iters):
        nk = resp.sum(0) + 1e-12
        mu = np.empty(K)
        for k in range(K):
            v = tau[k] ** 2 + s ** 2
            mu[k] = (resp[:, k] * x / v).sum() / (resp[:, k] / v).sum()

            def nll(t, k=k):
                v = t ** 2 + s ** 2
                return 0.5 * (resp[:, k] * (np.log(v) + (x - mu[k]) ** 2 / v)).sum()
            tau[k] = minimize_scalar(nll, bounds=(0.0, 5.0), method="bounded").x
        wk = nk / nk.sum()
        logp = np.log(wk) + norm.logpdf(x[:, None], mu[None, :], np.sqrt(tau[None, :] ** 2 + s[:, None] ** 2))
        ll = np.logaddexp.reduce(logp, axis=1)
        new = np.exp(logp - ll[:, None])
        if np.abs(new - resp).max() < 1e-6:
            resp = new
            break
        resp = new
    o = np.argsort(mu)
    mu, tau, wk, resp = mu[o], tau[o], wk[o], resp[:, o]
    se = np.array([1 / math.sqrt((resp[:, k] / (tau[k] ** 2 + s ** 2)).sum() + 1e-12) for k in range(K)])
    return {"mu": mu, "tau": tau, "w": wk, "resp": resp, "se": se, "ll": float(ll.sum()),
            "k_params": 3 * K - 1}


def classes(x: np.ndarray, s: np.ndarray, init: list[int], split: list[int] | None = None) -> dict:
    """Mixture from a hard initial assignment; empty classes dropped, adjacent ones merged at P(order) < MERGE_P."""
    lab = np.array(init)
    while True:
        ks = sorted(set(lab))
        resp = np.zeros((len(x), len(ks)))
        for j, k in enumerate(ks):
            resp[lab == k, j] = 1.0
        mx = mixture(x, s, resp * 0.98 + 0.02 / len(ks))
        lab = mx["resp"].argmax(1)
        keep = [k for k in range(len(ks)) if (lab == k).any()]
        if len(keep) < len(ks):
            lab = np.array([keep.index(k) for k in lab])
            continue
        p = [norm.cdf((mx["mu"][k + 1] - mx["mu"][k]) / math.hypot(mx["se"][k], mx["se"][k + 1]))
             for k in range(len(ks) - 1)]
        weak = [k for k in range(len(p)) if p[k] < MERGE_P]
        if not weak:
            mx["p_order"] = p
            mx["lab"] = lab
            return mx
        k = min(weak, key=lambda k: p[k])  # merge the least distinguishable pair, refit
        lab = np.where(lab > k, lab - 1, lab)


def boundaries(mx: dict) -> list[tuple[float, float]]:
    out = []
    for k in range(len(mx["mu"]) - 1):
        lo, hi = mx["mu"][k], mx["mu"][k + 1]
        sg = [max(mx["tau"][k], 0.1), max(mx["tau"][k + 1], 0.1)]

        def f(t):
            return (math.log(mx["w"][k]) + norm.logpdf(t, lo, sg[0])) - (math.log(mx["w"][k + 1]) + norm.logpdf(t, hi, sg[1]))
        if f(lo) * f(hi) < 0:
            a, b = lo, hi
            for _ in range(60):
                c = (a + b) / 2
                a, b = (c, b) if f(a) * f(c) > 0 else (a, c)
            t = (a + b) / 2
        else:
            t = (lo + hi) / 2
        out.append((float(t), 0.5 * math.hypot(mx["se"][k], mx["se"][k + 1])))
    return out


# ---------------------------------------------------------------- state
def load_state() -> dict:
    return json.loads((D / "state.json").read_text())


def save_state(st: dict) -> None:
    tmp = D / "state.json.tmp"
    tmp.write_text(json.dumps(st, indent=1, ensure_ascii=False))
    tmp.replace(D / "state.json")


def event(text: str) -> None:
    with (D / "events.log").open("a") as f:
        f.write(text.rstrip() + "\n")
    print(text, flush=True)


def model(st: dict, cases: list[dict], extra: list[str] = ()) -> dict:
    """Fit + classes; the previous assignment (state `assign`) as the start, new mutations by nearest centre."""
    muts = sorted({c["mut"] for c in cases} | set(extra))
    f = fit(cases, muts)
    x = np.array([f["theta"][m] for m in muts])
    s = np.array([f["sd"][m] for m in muts])
    prev = st.get("assign", {})
    mus = st.get("mu") or []
    init = []
    for m, xm in zip(muts, x):
        if m in prev:
            init.append(prev[m])
        else:
            init.append(int(np.argmin([abs(xm - u) for u in mus])) if mus else 0)
    # splits proposed by diagnostics: class k -> two (members given)
    for sp in st.pop("pending_splits", []):
        hi = set(sp["upper"])
        k = sp["k"]
        init = [i + 1 if i > k else (k + 1 if (i == k and m in hi) else i) for i, m in zip(init, muts)]
    mx = classes(x, s, init)
    # observed classes = present and active in this fit (a class with no member left disappears)
    resp = mx["resp"]
    return {"muts": muts, "fit": f, "x": x, "s": s, "mx": mx, "bounds": boundaries(mx),
            "assign": {m: int(k) for m, k in zip(muts, mx["lab"])},
            "conf": {m: float(resp[i].max()) for i, m in enumerate(muts)}}


def save_model(st: dict, md: dict) -> None:
    st["assign"] = md["assign"]
    st["mu"] = [float(v) for v in md["mx"]["mu"]]
    st["tau"] = [float(v) for v in md["mx"]["tau"]]
    st["se"] = [float(v) for v in md["mx"]["se"]]
    st["p_order"] = [float(v) for v in md["mx"]["p_order"]]
    st["bounds"] = md["bounds"]
    st["theta"] = md["fit"]["theta"]
    st["sd"] = md["fit"]["sd"]
    st["conf"] = md["conf"]
    st["su"] = md["fit"]["su"]


def predict(st: dict, mut: str, base: str) -> float:
    th = st["theta"].get(mut)
    if th is None:
        return 0.5
    u = st.get("u", {}).get(base)
    if u is None:  # a fresh base: marginal over u_b (probit approximation)
        return float(1 / (1 + math.exp(-th / math.sqrt(1 + math.pi * st["su"] ** 2 / 8))))
    return float(1 / (1 + math.exp(-(th + u))))


# ---------------------------------------------------------------- commands
def cmd_init(_args) -> None:
    dd = Data()
    cases = dd.cases()
    by_base: dict[str, dict[str, float]] = defaultdict(dict)
    for c in cases:
        by_base[c["base"]][c["mut"]] = c["y"]
    stt = lc.stats(by_base, 30, EXCLUDED)
    lv = lc.levels(stt, 0.5)
    st = {"batch": 0, "assign": {m: k for k, l in enumerate(lv) for m in l}, "history": [], "cooldown": {}}
    st["mu"] = []
    md = model(st, cases)
    st["u"] = md["fit"]["u"]
    save_model(st, md)
    save_state(st)
    event(f"== init: {len(cases)} cases, {len(md['muts'])} mutations, {len(lv)} levels at 50% -> "
          f"{len(st['mu'])} classes after the mixture (merge at P(order) < {MERGE_P})")
    write_report(st, md)


def cmd_plan(args) -> int:
    st = load_state()
    dd = Data()
    asked = set()
    if (D / "asked/levels.jsonl").exists():
        asked = {json.loads(x)["id"] for x in (D / "asked/levels.jsonl").open()}
    avail = dd.pool(asked)
    gen_done = (D / "pool/STOP").exists()
    by_mut: dict[str, list] = defaultdict(list)
    for r, c in avail:
        by_mut[c["mut"]].append((r, c))
    bounds = [t for t, _ in st["bounds"]]

    def straddle(m: str) -> float:
        if m not in st["theta"]:
            return BETA * PRIOR_SD
        d = min((abs(st["theta"][m] - t) for t in bounds), default=0.0)
        return BETA * st["sd"][m] - d

    open_muts = [m for m in by_mut if straddle(m) > 0 and st["conf"].get(m, 0.0) < CONF_STOP]
    # stop (section 6): every mutation confident or exhausted (no rows left once generation ended), or stagnation
    hist = st["history"]
    if gen_done and not open_muts:
        event(f"== stop: no open mutation left in the pool (batch {st['batch']})")
        return 3
    # 2026-11-23 (after batch 3): the sd of the boundary POINTS comes from the class centres (thousands of cases)
    # and barely moves; what the batches sharpen is on which side of a boundary each mutation lies. Stagnation is
    # measured on that: mean (1 - P(class)) over the mutations.
    # 2026-11-23 (after batch 10): only once the pool is complete. Before that the batches are limited by what the
    # generation has produced (71 mutations still uncertain, most with a handful of cases and no rows to ask), so
    # a flat uncertainty says nothing about the boundaries; the first run stopped there wrongly at batch 10.
    if gen_done and len(hist) >= 10 and all("uncert" in h for h in hist[-6:]):
        a, b = hist[-6]["uncert"], hist[-1]["uncert"]
        if b > 0.9 * a:
            event(f"== stop: mean class uncertainty {a:.3f} -> {b:.3f} over the last 5 batches (< 10% better)")
            return 3
    rng = random.Random(st["batch"])
    order = sorted(open_muts, key=straddle, reverse=True)
    side = lambda m: sum(st["theta"].get(m, 0.0) > t for t in bounds)  # noqa: E731
    picked: dict[str, dict] = {}
    count: Counter = Counter()
    bp_used: Counter = Counter()
    target = BATCH - int(BATCH * CONTROL)

    def take(r, c, why):
        picked[r["id"]] = {"row": r, "case": c, "why": why}
        count[c["mut"]] += 1
        bp_used[c["bpred"]] += 1

    for m in order:
        if len(picked) >= target:
            break
        # partner: the most uncertain mutation on the other side of m's nearest boundary
        if m in st["theta"] and bounds:
            tn = min(range(len(bounds)), key=lambda k: abs(st["theta"][m] - bounds[k]))
            other = [o for o in order if o != m and o in st["theta"] and
                     (st["theta"][o] > bounds[tn]) != (st["theta"][m] > bounds[tn])]
            partner = other[0] if other else None
        else:
            partner = None
        cand = [rc for rc in by_mut[m] if rc[0]["id"] not in picked]
        p_bases = {rc[0]["base_id"]: rc for rc in by_mut.get(partner, []) if rc[0]["id"] not in picked} if partner else {}
        rng.shuffle(cand)
        cand.sort(key=lambda rc: (rc[0]["base_id"] not in p_bases, bp_used[rc[1]["bpred"]]))
        for r, c in cand:
            if count[m] >= PER_MUT or len(picked) >= target:
                break
            take(r, c, "active")
            if r["base_id"] in p_bases and count[partner] < PER_MUT and len(picked) < target:
                pr, pc = p_bases.pop(r["base_id"])
                take(pr, pc, f"paired with {m}")
    rest = [rc for rc in avail if rc[0]["id"] not in picked]
    rng.shuffle(rest)
    for r, c in rest[:BATCH - len(picked)] if len(picked) >= MIN_BATCH - int(BATCH * CONTROL) else []:
        if len(picked) >= BATCH:
            break
        if sum(1 for v in picked.values() if v["why"] == "control") >= int(BATCH * CONTROL):
            break
        take(r, c, "control")
    if len(picked) < MIN_BATCH:
        if gen_done and picked:
            pass  # the last small batch
        else:
            print(f"pool too small: {len(picked)} cases (available {len(avail)}, open {len(open_muts)})")
            return 2
    st["batch"] += 1
    n = st["batch"]
    asked_dir = D / "asked"
    asked_dir.mkdir(exist_ok=True)
    known = set()
    if (asked_dir / "bases.jsonl").exists():
        known = {json.loads(x)["id"] for x in (asked_dir / "bases.jsonl").open()}
    pool_bases = {b["id"]: b for b in map(json.loads, (D / "pool/bases.jsonl").open())}
    with (asked_dir / "levels.jsonl").open("a") as lv, (asked_dir / "bases.jsonl").open("a") as bs, \
            (D / "plan.jsonl").open("a") as pl:
        for i, v in picked.items():
            r, c = v["row"], v["case"]
            lv.write(json.dumps(r, ensure_ascii=False) + "\n")
            if r["base_id"] not in known:
                bs.write(json.dumps(pool_bases[r["base_id"]], ensure_ascii=False) + "\n")
                known.add(r["base_id"])
            pl.write(json.dumps({"batch": n, "id": i, "mut": c["mut"], "base": c["base"], "why": v["why"],
                                 "cls": st["assign"].get(c["mut"]),
                                 "p": predict(st, c["mut"], c["base"]),
                                 "sd": st["sd"].get(c["mut"], PRIOR_SD)}, ensure_ascii=False) + "\n")
    save_state(st)
    why = Counter(v["why"].split()[0] for v in picked.values())
    print(f"batch {n}: {len(picked)} cases ({dict(why)}), {len(count)} mutations, pool {len(avail)} rows, "
          f"{len(open_muts)} open mutations")
    return 0


def mann_kendall_p(v: list[float]) -> float:
    n = len(v)
    s = sum(np.sign(v[j] - v[i]) for i in range(n) for j in range(i + 1, n))
    var = n * (n - 1) * (2 * n + 5) / 18
    if var == 0 or s <= 0:
        return 1.0
    return float(1 - norm.cdf((s - 1) / math.sqrt(var)))  # one-sided: rising


def tau_of(x: np.ndarray, s: np.ndarray) -> float:
    mu = lambda t: ((x / (t ** 2 + s ** 2)).sum() / (1 / (t ** 2 + s ** 2)).sum())  # noqa: E731

    def nll(t):
        v = t ** 2 + s ** 2
        return 0.5 * (np.log(v) + (x - mu(t)) ** 2 / v).sum()
    return float(minimize_scalar(nll, bounds=(0.0, 5.0), method="bounded").x)


def diagnostics(st: dict, md: dict, k: int, members: list[str], cases: list[dict], why: str) -> None:
    event(f"-- trigger, class {k + 1} ({len(members)} mutations: {', '.join(members[:8])}"
          f"{' ...' if len(members) > 8 else ''}): {why}")
    x = np.array([md["fit"]["theta"][m] for m in members])
    s = np.array([md["fit"]["sd"][m] for m in members])
    if len(members) >= 4:
        one = mixture(x, s, np.ones((len(x), 1)))
        o = np.argsort(x)
        r = np.zeros((len(x), 2))
        r[o[: len(x) // 2], 0] = 1
        r[o[len(x) // 2:], 1] = 1
        two = mixture(x, s, r * 0.9 + 0.05)
        bic1 = -2 * one["ll"] + one["k_params"] * math.log(len(x))
        bic2 = -2 * two["ll"] + two["k_params"] * math.log(len(x))
        event(f"   mixture 1 vs 2: delta BIC {bic1 - bic2:+.1f} (mu {two['mu'][0]:.2f} / {two['mu'][1]:.2f})")
        if bic1 - bic2 > 6:
            upper = [m for m, rr in zip(members, two["resp"]) if rr[1] > 0.5]
            st.setdefault("pending_splits", []).append({"k": k, "upper": upper})
            event(f"   SPLIT class {k + 1}: upper part {', '.join(upper)}")
    # LightGBM on residuals against the class centre (+ base effect): unaccounted features
    cc = [c for c in cases if c["mut"] in set(members)]
    if len(cc) < 60:
        event(f"   feature search skipped: {len(cc)} cases")
        return
    try:
        import lightgbm as lgb
        import pandas as pd
    except ImportError as exc:
        event(f"   feature search unavailable: {exc}")
        return
    mu = st["mu"][k]
    res = np.array([c["y"] - 1 / (1 + math.exp(-(mu + md["fit"]["u"].get(c["base"], 0.0)))) for c in cc])
    feats = ["cls", "pred", "bpred", "base_n", "mut_n", "words"]
    df = pd.DataFrame([{f: c[f] for f in feats} for c in cc])
    for f in ("cls", "pred", "bpred"):
        df[f] = df[f].astype("category")

    def cv_gain(target: np.ndarray, seed: int = 0) -> tuple[float, dict]:
        idx = np.random.default_rng(seed).permutation(len(target))
        folds = np.array_split(idx, 5)
        err, base, imp = 0.0, 0.0, Counter()
        for i in range(5):
            te = folds[i]
            tr = np.concatenate([folds[j] for j in range(5) if j != i])
            mdl = lgb.LGBMRegressor(n_estimators=100, num_leaves=7, min_child_samples=20, learning_rate=0.05,
                                    verbose=-1)
            mdl.fit(df.iloc[tr], target[tr])
            err += ((mdl.predict(df.iloc[te]) - target[te]) ** 2).sum()
            base += ((target[tr].mean() - target[te]) ** 2).sum()
            for f, g in zip(feats, mdl.booster_.feature_importance("gain")):
                imp[f] += g
        return 1 - err / base, imp
    gain, imp = cv_gain(res)
    null = [cv_gain(np.random.default_rng(100 + j).permutation(res), j)[0] for j in range(20)]
    p = (1 + sum(g >= gain for g in null)) / 21
    tot = sum(imp.values()) or 1
    top = ", ".join(f"{f} {g / tot:.0%}" for f, g in imp.most_common(3))
    event(f"   LightGBM on residuals: CV R2 {gain:+.3f}, permutation p {p:.2f}; top features: {top}")
    if p <= 0.05 and imp.most_common(1)[0][0] == "words":
        event("   NOTE: question length explains residuals: difficulty from surface form, reported, not modelled")


def cmd_ingest(_args) -> None:
    st = load_state()
    dd = Data()
    cases = dd.cases()
    n = st["batch"]
    plan = [json.loads(x) for x in (D / "plan.jsonl").open()] if (D / "plan.jsonl").exists() else []
    y_of = {c["id"]: c["y"] for c in cases if c["src"] == "al"}
    batch = [p for p in plan if p["batch"] == n and p["id"] in y_of]
    # prequential Z per class (the classes of the model that chose the batch)
    z = {}
    for k in sorted({p["cls"] for p in batch if p["cls"] is not None}):
        ps = [p for p in batch if p["cls"] == k]
        num = sum(y_of[p["id"]] - p["p"] for p in ps)
        # 2026-11-23 (batch 17): the cases of one mutation share its uncertain theta (the active choice takes the
        # most uncertain ones, up to 10 cases each), so the sum is overdispersed: add n(n-1) Var(p_m), with
        # Var(p_m) ~ (p(1-p) sd_m)^2 (delta method)
        var = sum(p["p"] * (1 - p["p"]) for p in ps)
        for m, n_m in Counter(p["mut"] for p in ps).items():
            q = next(p for p in ps if p["mut"] == m)
            var += n_m * (n_m - 1) * (q["p"] * (1 - q["p"]) * q.get("sd", 0.0)) ** 2
        den = math.sqrt(var) or 1.0
        z[k] = (num / den, len(ps))
    loss = float(np.mean([-math.log(max(1e-9, p["p"] if y_of[p["id"]] else 1 - p["p"])) for p in batch])) if batch else None
    md = model(st, cases)
    st["u"] = md["fit"]["u"]
    save_model(st, md)
    # deviation per class (members of the new fit), with the history of the same member set
    by_k = defaultdict(list)
    for m, k in md["assign"].items():
        by_k[k].append(m)
    hist_entry = {"batch": n, "cases": len(cases), "batch_cases": len(batch), "logloss": loss,
                  "classes": len(md["mx"]["mu"]),
                  "bound_sd": float(np.mean([s for _, s in md["bounds"]])) if md["bounds"] else None,
                  "uncert": float(np.mean([1 - v for v in md["conf"].values()])),
                  "z": {str(k): v for k, v in z.items()},
                  "fits": {m: [md["fit"]["theta"][m], md["fit"]["sd"][m]] for m in md["muts"]}}
    st["history"].append(hist_entry)
    n_of = Counter(c["mut"] for c in cases)
    with (D / "deviation.jsonl").open("a") as f:
        for k, ms in sorted(by_k.items()):
            f.write(json.dumps({"batch": n, "class": k + 1, "members": len(ms), "cases": sum(n_of[m] for m in ms),
                                "mu": st["mu"][k], "tau": st["tau"][k], "se": st["se"][k],
                                "z": z.get(k, [None])[0]}) + "\n")
    # triggers
    in_batch = Counter(p["mut"] for p in batch)
    for k, ms in sorted(by_k.items()):
        key = "|".join(sorted(ms))
        if st["cooldown"].get(key, -99) > n - 5 or len(ms) < 2 or not any(in_batch[m] for m in ms):
            continue
        taus = []
        for h in st["history"][-7:]:
            f = h["fits"]
            # 2026-11-23 (batch 8): only members measured well enough (sd < 1 now); mutations with a handful of
            # cases (sd ~ 1.6) pulled tau up as they joined, a false trigger (mixture and LightGBM found nothing)
            well = [m for m in ms if md["fit"]["sd"][m] < 1.0]
            if len(well) >= 2 and all(m in f for m in well):
                taus.append(tau_of(np.array([f[m][0] for m in well]), np.array([f[m][1] for m in well])))
        # 2026-11-23 (batch 25): tau at the floor wobbles by 1e-5 (0.00, 0.00, 0.00, 0.00, 0.03 counted as 3 rises);
        # a rise is now > 0.01, and Mann-Kendall sees tau rounded to 0.01
        taus = [round(t, 2) for t in taus]
        rises = sum(b > a + 0.01 for a, b in zip(taus[-5:], taus[-4:]))
        why = []
        if len(taus) >= 5 and rises >= 3:
            why.append(f"tau rose in {rises} of the last 4 batches ({', '.join(f'{t:.2f}' for t in taus[-5:])})")
        if len(taus) >= 6 and mann_kendall_p(taus[-6:]) < 0.1:
            why.append(f"Mann-Kendall rising p {mann_kendall_p(taus[-6:]):.2f}")
        zs = []
        for h in st["history"][-2:]:
            zz = [v for kk, v in h["z"].items() if int(kk) == k and v[1] >= 5]
            zs += [v[0] for v in zz]
        if len(st["history"]) >= 2 and len(zs) == 2 and all(abs(v) > 2 for v in zs):
            why.append(f"|Z| > 2 twice ({zs[0]:+.1f}, {zs[1]:+.1f})")
        if why:
            st["cooldown"][key] = n
            diagnostics(st, md, k, sorted(ms, key=lambda m: md["fit"]["theta"][m]), cases, "; ".join(why))
    save_state(st)
    conf = sum(1 for v in md["conf"].values() if v >= CONF_STOP)
    event(f"batch {n}: {len(batch)} answered, log-loss {loss if loss is None else round(loss, 3)}, "
          f"{len(md['mx']['mu'])} classes, {conf}/{len(md['muts'])} mutations at P >= {CONF_STOP}, "
          f"mean boundary sd {hist_entry['bound_sd']:.3f}, mean class uncertainty {hist_entry['uncert']:.3f}" + (f", Z {', '.join(f'{k + 1}:{v[0]:+.1f}' for k, v in sorted(z.items()))}" if z else ""))
    write_report(st, md)


def write_report(st: dict, md: dict) -> None:
    h = lambda t: 1 / (1 + math.exp(-t))  # noqa: E731
    lines = [f"# ladder-al-1 after batch {st['batch']}", "",
             f"{len(md['muts'])} mutations, {len(st['mu'])} classes, base sd {md['fit']['su']:.2f}; "
             "h = P(fail | base solved) at an average base", ""]
    by_k = defaultdict(list)
    for m, k in md["assign"].items():
        by_k[k].append(m)
    for k in range(len(st["mu"])):
        ms = sorted(by_k[k], key=lambda m: md["fit"]["theta"][m])
        lines.append(f"## class {k + 1}: h {h(st['mu'][k]):.2f} (theta {st['mu'][k]:+.2f} +- {st['se'][k]:.2f}, "
                     f"tau {st['tau'][k]:.2f})" + (f"; boundary to {k + 2}: h {h(st['bounds'][k][0]):.2f}, "
                                                   f"P(order) {st['p_order'][k]:.2f}" if k < len(st['bounds']) else ""))
        for m in ms:
            lines.append(f"- {m}: h {h(md['fit']['theta'][m]):.2f}, sd {md['fit']['sd'][m]:.2f}, "
                         f"P(class) {md['conf'][m]:.2f}")
        lines.append("")
    (D / "report.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init", "plan", "ingest", "report"])
    args = ap.parse_args()
    if args.cmd == "init":
        cmd_init(args)
    elif args.cmd == "plan":
        sys.exit(cmd_plan(args))
    elif args.cmd == "ingest":
        cmd_ingest(args)
    else:
        st = load_state()
        write_report(st, model(st, Data().cases()))


if __name__ == "__main__":
    main()
