#!/usr/bin/env python3
"""formula-1 (2026-11-23): find a formula for h - which features contribute and how they add up. Goal: h of
an unseen cell (a mutation or a chain of two) predicted with a relative deviation <= 0.25 first, <= 0.05 in the
end. The deviation (2026-11-23, replacing |d|/min(h, 1-h)): SMAPE on the smaller share (failures
when the mean h is below 0.5, else successes), on held-out cells (grouped 5-fold CV over cells), as the root mean
square corrected for the sampling noise of h_obs (simulated: h_obs ~ Binomial(n, h_pred)/n):
    D = sqrt(max(0, mean(s^2) - mean(E_noise s^2)))      (cells with >= MIN_CELL cases)
Same exploration technique as ladder-al (batches chosen by the current model, 10% random control, deviation after
every batch, a trigger on growing deviation -> LightGBM feature search on the residuals), now over the feature space:
one-step mutations and two-step chains (stream.py --pairs on the ladder-al-1 pool); new wordings and new DBpedia
bases are allowed (wordings need approval per set).

Formula (logit scale, additive over the steps of a chain):
    logit P(fail | base solved) = u_base + gamma * [2 steps] + sum_steps ( x_step . beta + delta_mutation )
  x_step: features of the step (AST operators the step adds, age/date inversion, value type of its predicate, the
  length of the IRI it adds) and of the case (base IRI length); delta: what the features miss for the mutation
  (random effect, sd tau); u_base ~ N(0, s_u^2). Two predictions per held-out cell: "components" (the deltas of its
  steps known from other cells: tests how steps add up) and "features" (deltas set to 0: the formula proper).
Commands: plan | ingest | report (as ladder_al.py); exit codes of plan: 0 batch, 2 wait for the pool, 3 stop.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import complexity_factors as cf  # noqa: E402
import ladder_al as la  # noqa: E402
import mutation_ladder as ml  # noqa: E402
import relative_hazard as rh  # noqa: E402
from classes_compare import resources  # noqa: E402

DATA = rh.DATA
D = DATA / "formula-1"
MODEL = la.MODEL
BATCH, MIN_BATCH, PER_CELL, CONTROL, MIN_CELL = 100, 50, 10, 0.10, 10
GOALS = (0.25, 0.05)
DATE_P = {"birthDate", "deathDate", "activeYearsStartDate", "activeYearsEndDate"}
NUM_P = {"height", "weight"}
STEP_KEYS = [f"ast_{k}" for k in cf.AST_KEYS] + ["inv", "R_len", "vt_date", "vt_num", "vt_entity"]
CASE_KEYS = ["B_len"]


# ---------------------------------------------------------------- data
def label(step: dict) -> str | None:
    m = ml.mutation(step)
    return None if "@" in m and m.split("@", 1)[1] in la.EXCLUDED else m


def step_features(q_before: str, q_after: str, question: str, step: dict) -> dict:
    a, b = cf.ast_counts(q_after), cf.ast_counts(q_before)
    f = {f"ast_{k}": a.get(k, 0) - b.get(k, 0) for k in cf.AST_KEYS}
    p = (step.get("predicate") or "").rsplit("/", 1)[-1]
    f["inv"] = int(bool(cf.AGE.search(question)) and p == "birthDate" and "birthDate" in q_after)
    added = resources(q_after) - resources(q_before)
    f["R_len"] = max((len(r) for r in added), default=0) / 20.0
    f["vt_date"], f["vt_num"] = int(p in DATE_P), int(p in NUM_P)
    f["vt_entity"] = int(bool(p) and p not in DATE_P | NUM_P)
    # wording features (formula-1 wording set 1, 2026-11-23): a negation word, an ordinal word in the step's clause
    clause = question.rsplit(", and ", 1)[-1].lower()
    f["neg_word"] = int(" not " in f" {clause} ")
    f["ord_word"] = int(any(w in clause.split() for w in ("second", "third", "but")))
    # 2026-11-23: class and predicate as additive factors (logit h = class + predicate + ...): a mutation
    # class@predicate never seen is predicted from its class (seen with other predicates) and its predicate
    # (seen in other classes)
    f["cls:" + rh.kind(step)] = 1
    if p and step["name"] not in ml.NO_PREDICATE:
        f["pred:" + p] = 1
    return f


class Sources:
    """Stream rows + scored answers of: mutation-ladder-1 (own base verdicts), ladder-al-1/asked and formula-1/asked
    (controlled-1 base verdicts)."""

    def __init__(self) -> None:
        self.dd = la.Data()
        self.pool_rows = self._rows(D / "pool/levels.jsonl")
        self.pool_rows.update(self._rows(D / "variants/levels.jsonl"))  # wording set 1 (one-step, ladder-al-1 bases)
        # one-axis probing: several objects per mutation and base; ids renamed <base>__x<k> (the stream numbers its
        # rows <base>__s<k> like the ladder-al-1 pool on the same bases)
        self.axis_rows = {}
        for r in self._rows(D / "axis/levels.jsonl").values():
            r = dict(r, id=r["id"].replace("__s", "__x"), axis=True)
            self.axis_rows[r["id"]] = r
        self.pool_rows.update(self.axis_rows)
        self.al_pool = self._rows(la.D / "pool/levels.jsonl")

    @staticmethod
    def _rows(p: Path) -> dict:
        return {r["id"]: r for r in map(json.loads, p.open())} if p.exists() else {}

    def base_query(self, base_id: str, rows: dict) -> str | None:
        for src in (rows, self.pool_rows, self.al_pool):
            for r in src.values():
                if r["base_id"] == base_id and not r["chain"]:
                    return r["query"]
        return None

    def cases(self) -> list[dict]:
        out, seen = [], set()
        srcs = [(DATA / "mutation-ladder-1", DATA / f"mutation-ladder-1/{MODEL}-values", True),
                (la.D / "asked", la.D / f"asked/{MODEL}-values", False),
                (D / "asked", D / f"asked/{MODEL}-values", False)]
        for stream, res, own in srcs:
            if not (res / "levels.jsonl").exists():
                continue
            rows = self._rows(stream / "levels.jsonl")
            got = {r["id"]: r for r in map(json.loads, (res / "levels.jsonl").open())}
            bq = {r["base_id"]: r["query"] for r in rows.values() if not r["chain"]}
            base_row = {r["base_id"]: i for i, r in rows.items() if not r["chain"]}
            for i, r in rows.items():
                if i not in got or not r["chain"] or i in seen:
                    continue
                b = bq.get(r["base_id"]) or self.base_query(r["base_id"], rows)
                if b is None:
                    continue
                solved = (got.get(base_row.get(r["base_id"]), {}).get("solved") if own
                          else self.dd.c1.get(r["base_id"]))
                c = self.case(r, b, rows) if solved else None
                if c is None:
                    continue
                c["y"] = 0.0 if got[i].get("solved") else 1.0
                seen.add(i)
                out.append(c)
        return out

    def case(self, r: dict, base_query: str, rows: dict) -> dict | None:
        if len(r["chain"]) > 2 or rh.anomaly(r, base_query, self.dd.countries, self.dd.types) is not None:
            return None
        labels = [label(s) for s in r["chain"]]
        if None in labels:
            return None
        steps = []
        if len(r["chain"]) == 1:
            steps.append(step_features(base_query, r.get("limited_query") or r["query"], r["question"], r["chain"][0]))
        else:
            parent = rows.get(r.get("parent")) or self.pool_rows.get(r.get("parent")) or self.al_pool.get(r.get("parent"))
            if parent is None:
                return None
            pq = parent.get("limited_query") or parent["query"]
            steps.append(step_features(base_query, pq, parent["question"], r["chain"][0]))
            steps.append(step_features(pq, r.get("limited_query") or r["query"], r["question"], r["chain"][1]))
        for st_, l in zip(steps, labels):
            interaction_terms(st_, l)
        rb = resources(base_query)
        cell = "+".join(sorted(labels)) + (f"#w{r['variant']}" if r.get("variant") else "")
        return {"id": r["id"], "base": r["base_id"], "labels": labels, "cell": cell, "variant_of": r.get("variant_of"),
                "steps": steps, "B_len": max((len(x) for x in rb), default=0) / 20.0,
                "bpred": r["predicate"].rsplit("/", 1)[-1].split(":")[-1],
                "words": len(r["question"].split()),
                "log_gold": math.log10(max(r.get("gold_count") or 1, 1))}


def interaction_terms(s: dict, label_: str) -> None:
    """Interaction terms of a step (formula_interact.py, 2026-11-24, set B2: D .698 -> .576): the order terms
    (rank x direction; direction x age-word inversion - "youngest" = DESC over a birth date; offset x inversion)
    and family group x value type of the predicate."""
    cls = label_.split("@")[0]
    fam, kind = (cls.split(":") + ["-"])[:2]
    pred = label_.split("@")[1] if "@" in label_ else "-"
    vt = "date" if pred in DATE_P else "num" if pred in NUM_P else "none" if pred == "-" else "entity"
    grp = next((g for g, fams in GROUPS.items() if fam in fams), "other")
    s[f"I_grp_vt:{grp}*{vt}"] = 1
    if grp == "order":
        rank = 1 if fam == "Superlative" else int(fam[-1])
        s[f"I_rank_dir:{rank}*{kind}"] = 1
        s[f"I_dir_inv:{kind}"] = s.get("inv", 0)
        s["I_offset_inv"] = int(rank > 1) * s.get("inv", 0)


GROUPS = {"order": ("Superlative", "Superlative2", "Superlative3"), "count": ("Exactly", "Most", "Count", "Exact"),
          "list": ("MultiValue", "MultiValue3", "SameValue", "EntityByRelation"),
          "date": ("Date", "RelativeDate", "Age", "Decade", "Alive"), "neg": ("Location", "Place", "Occupation")}
INTERACT = ("I_grp_vt:", "I_rank_dir:", "I_dir_inv:", "I_offset_inv")  # () = the additive formula of batches 1-67


# ---------------------------------------------------------------- model
FORMULA = "factors"  # "factors": class + predicate + inv + R_len (+ B_len); "ast": the AST/value-type features


def keys_for(cases: list[dict], kind: str | None = None) -> list[str]:
    kind = kind or FORMULA
    if kind == "ast":
        return list(STEP_KEYS)
    fac = sorted({k for c in cases for s in c["steps"] for k in s if k.startswith(("cls:", "pred:"))})
    out = fac + ["inv", "R_len", "neg_word", "ord_word"]
    if INTERACT:
        out += sorted({k for c in cases for s in c["steps"] for k in s if k.startswith(INTERACT)})
    return out


class Formula:
    def __init__(self, cases: list[dict], step_keys=None) -> None:
        self.keys = list(step_keys) if step_keys is not None else keys_for(cases)
        self.muts = sorted({l for c in cases for l in c["labels"]})
        self.bases = sorted({c["base"] for c in cases})

    def design(self, cases: list[dict]):
        K, M = len(self.keys) + 1 + len(CASE_KEYS), len(self.muts)
        mi = {m: i for i, m in enumerate(self.muts)}
        bi = {b: i for i, b in enumerate(self.bases)}
        X = np.zeros((len(cases), K))
        Z = np.zeros((len(cases), M))
        bidx = np.full(len(cases), -1)
        for n, c in enumerate(cases):
            for s in c["steps"]:
                X[n, :len(self.keys)] += [s.get(k, 0) for k in self.keys]
            X[n, len(self.keys)] = float(len(c["labels"]) == 2)
            X[n, len(self.keys) + 1:] = [c[k] for k in CASE_KEYS]
            for l in c["labels"]:
                if l in mi:
                    Z[n, mi[l]] += 1
            bidx[n] = bi.get(c["base"], -1)
        return X, Z, bidx

    def fit(self, cases: list[dict], iters: int = 5) -> "Formula":
        X, Z, bidx = self.design(cases)
        y = np.array([c["y"] for c in cases])
        K, M, B = X.shape[1], Z.shape[1], len(self.bases)
        n = len(cases)
        Bm = np.zeros((n, B))
        Bm[np.arange(n)[bidx >= 0], bidx[bidx >= 0]] = 1
        A = np.c_[np.ones(n), X, Z, Bm]  # intercept, features, mutation deltas, base effects
        tau2, su2 = 0.5, 0.64
        w = np.zeros(A.shape[1])
        for _ in range(iters):
            prior = np.r_[1e-4, np.full(K, 1 / 4.0), np.full(M, 1 / tau2), np.full(B, 1 / su2)]
            for _ in range(40):
                p = 1 / (1 + np.exp(-A @ w))
                g = A.T @ (p - y) + prior * w
                H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(prior)
                step = np.linalg.solve(H, g)
                w -= step
                if np.abs(step).max() < 1e-7:
                    break
            cov = np.linalg.inv(H)
            var = np.diag(cov)
            d = slice(1 + K, 1 + K + M)
            tau2 = max(0.01, float(np.mean(w[d] ** 2 + var[d])))
            bsl = slice(1 + K + M, None)
            su2 = max(0.05, float(np.mean(w[bsl] ** 2 + var[bsl]))) if B else su2
        self.w, self.cov, self.K, self.M, self.tau, self.su = w, cov, K, M, math.sqrt(tau2), math.sqrt(su2)
        return self

    def predict(self, cases: list[dict], components: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """P(fail) per case and the sd of its logit (parameter uncertainty; an unknown base: marginal over u_b)."""
        X, Z, bidx = self.design(cases)
        n = len(cases)
        A = np.zeros((n, len(self.w)))
        A[:, 0] = 1
        A[:, 1:1 + self.K] = X
        if components:
            A[:, 1 + self.K:1 + self.K + self.M] = Z
        known = bidx >= 0
        A[np.arange(n)[known], 1 + self.K + self.M + bidx[known]] = 1
        eta = A @ self.w
        var = np.einsum("ij,jk,ik->i", A, self.cov, A)
        unknown_m = np.array([sum(l not in self.muts for l in c["labels"]) for c in cases]) if components else \
            np.array([len(c["labels"]) for c in cases])
        var = var + unknown_m * self.tau ** 2 + (~known) * self.su ** 2
        return 1 / (1 + np.exp(-eta)), np.sqrt(var)

    def coefs(self) -> list[tuple[str, float, float]]:
        names = ["intercept"] + self.keys + ["two steps"] + CASE_KEYS
        sd = np.sqrt(np.diag(self.cov))
        return [(nm, float(self.w[i]), float(sd[i])) for i, nm in enumerate(names)]


def deviation(cases: list[dict], seed: int = 0, components: bool = False) -> dict:
    """Grouped 5-fold CV over cells; symmetric relative deviation corrected for the sampling noise."""
    # 2026-11-23 (after batch 1): folds by a hash of the cell name, fixed across batches (a reshuffle per batch
    # moved D by more than a batch does: .651 -> .716 with 51 new cases)
    import hashlib
    cells = sorted({c["cell"] for c in cases})
    fold = {cl: int(hashlib.md5(cl.encode()).hexdigest(), 16) % 5 for cl in cells}
    pred = {}
    for k in range(5):
        train = [c for c in cases if fold[c["cell"]] != k]
        test = [c for c in cases if fold[c["cell"]] == k]
        if not test:
            continue
        f = Formula(train).fit(train)
        p, _ = f.predict(test, components=components)
        for c, pp in zip(test, p):
            pred[c["id"]] = pp
    by = defaultdict(list)
    for c in cases:
        by[c["cell"]].append((pred[c["id"]], c["y"]))
    rng = np.random.default_rng(seed)
    rows = []
    for cl, v in by.items():
        if len(v) < MIN_CELL:
            continue
        p = np.array([a for a, _ in v])
        y = np.array([b for _, b in v])
        hp, ho = float(p.mean()), float(y.mean())
        sim = rng.binomial(len(v), hp, 2000) / len(v)  # h_obs under pure sampling noise around the prediction
        noise2 = float(np.mean(smape(hp, sim) ** 2))
        rows.append((cl, len(v), hp, ho, float(smape(hp, ho, signed=True)), noise2))
    s2 = np.array([r[4] ** 2 for r in rows])
    n2 = np.array([r[5] for r in rows])
    D_ = math.sqrt(max(0.0, float(s2.mean() - n2.mean()))) if rows else float("nan")
    return {"D": D_, "raw": float(np.sqrt(s2.mean())) if rows else float("nan"),
            "noise": float(np.sqrt(n2.mean())) if rows else float("nan"), "cells": rows,
            "share25": float(np.mean(np.abs([r[4] for r in rows]) <= 0.25)) if rows else float("nan")}


def smape(hp, ho, signed: bool = False):
    """SMAPE on the smaller share (2026-11-23): failures if the mean of the two h is below 0.5, else
    successes; |a - b| / ((a + b) / 2), in [0, 2]. Signed: + = the prediction is harder than observed."""
    hp = np.asarray(hp, dtype=float)
    ho = np.asarray(ho, dtype=float)
    low = (hp + ho) / 2 <= 0.5
    a = np.where(low, hp, 1 - hp)
    b = np.where(low, ho, 1 - ho)
    den = np.maximum((a + b) / 2, 1e-9)
    out = (hp - ho) / den
    return out if signed else np.abs(out)


# ---------------------------------------------------------------- state / commands
def load_state() -> dict:
    p = D / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"batch": 0, "history": [], "cooldown": -99, "goal": 0}


def save_state(st: dict) -> None:
    tmp = D / "state.json.tmp"
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(D / "state.json")


def event(t: str) -> None:
    with (D / "events.log").open("a") as f:
        f.write(t.rstrip() + "\n")
    print(t, flush=True)


def answered_ids() -> set[str]:
    out = set()
    for p in (la.D / "asked/levels.jsonl", D / "asked/levels.jsonl", DATA / "mutation-ladder-1/levels.jsonl"):
        if p.exists():
            out |= {json.loads(x)["id"] for x in p.open()}
    return out


AXIS_MIN = 3  # a group: >= 3 objects of one mutation on one base


AXIS_OBJECT_BATCHES = 10  # 2026-11-23: 10 batches on the object axis, then the predicate axis
AXIS_PRED_BATCHES = 10  # 2026-11-24: 10 on the predicate axis, then a new axis: the CLASS (base and predicate
                        # fixed, the change semantics varies: Date / Superlative / Decade / Age on birthDate, ...)


def group_key(r: dict, axis: str) -> tuple:
    """Predicate axis: same base and class, predicates vary; class axis: same base and predicate, classes vary."""
    s = r["chain"][0]
    if axis == "pred":
        return (r["base_id"], rh.kind(s))
    return (r["base_id"], (s.get("predicate") or "-").rsplit("/", 1)[-1])


def axis_batches(axis: str) -> int:
    if not (D / "plan.jsonl").exists():
        return 0
    return len({q["batch"] for q in map(json.loads, (D / "plan.jsonl").open()) if q.get("why") == axis})


def plan_axis_pred(st: dict, S: Sources, f: Formula, done: set, axis: str = "pred") -> int:
    """Predicate axis (2026-11-23): groups of one-step mutants on the same base with the same class (kind) and
    DIFFERENT predicates (one object each: the ladder-al-1 pool, one mutant per class + predicate and base); groups
    with >= AXIS_MIN unanswered predicates, ranked as plan_axis; <= 2 bases per class per batch; 10% control."""
    bases = {}
    if (la.D / "pool/bases.jsonl").exists():
        bases = {b["id"]: b for b in map(json.loads, (la.D / "pool/bases.jsonl").open()) if "depth" in b and "skipped" not in b}
    groups = defaultdict(list)
    n_preds = defaultdict(set)  # all predicates of base x class in the pool, answered or not
    for i, r in S.al_pool.items():
        if r["chain"] and len(r["chain"]) == 1 and r["chain"][0]["name"] not in ml.NO_PREDICATE:
            m = label(r["chain"][0])
            if m:
                n_preds[group_key(r, axis)].add(m)
    for i, r in S.al_pool.items():
        if i in done or not r["chain"] or len(r["chain"]) != 1 or r["base_id"] not in bases or not S.dd.c1.get(r["base_id"]):
            continue
        if r["chain"][0]["name"] in ml.NO_PREDICATE:
            continue
        b = S.base_query(r["base_id"], S.al_pool)
        c = S.case(r, b, S.al_pool) if b else None
        if c is not None:
            groups[group_key(r, axis)].append((r, c))
    # 2026-11-24 (batch 20, 34 cases): a group needs >= AXIS_MIN predicates on the base in all (the answered ones
    # count: they are measured on the same base already) and >= 1 unanswered
    groups = {k: v for k, v in groups.items() if len(n_preds[k]) >= AXIS_MIN}
    if not groups:
        event(f"== predicate axis: no group left (batch {st['batch']})")
        return 3
    reps = [max(v, key=lambda rc: 0)[1] for v in groups.values()]
    p, sd = f.predict(reps)
    resid = {r[0]: abs(r[4]) for r in st.get("last_cells", [])}
    score = {k: s_ * max(pp, 1 - pp) * (1 + max(resid.get(c["cell"], 0.0) for _, c in groups[k]))
             for k, pp, s_ in zip(groups, p, sd)}
    rng = random.Random(st["batch"])
    picked, kinds = {}, Counter()
    target = BATCH - int(BATCH * CONTROL)
    for k in sorted(groups, key=score.get, reverse=True):
        if len(picked) + len(groups[k]) > target and picked:
            continue
        if kinds[k[1]] >= 6:  # 2026-11-24: 2 left batches of ~35 cases (only 4 classes have several predicates)
            continue
        for r, c in groups[k]:
            picked[r["id"]] = (r, c, f"axis-{axis}")
        kinds[k[1]] += 1
        if len(picked) >= target:
            break
    rest = [rc for v in groups.values() for rc in v if rc[0]["id"] not in picked]
    rng.shuffle(rest)
    for r, c in rest[:int(BATCH * CONTROL)]:
        picked[r["id"]] = (r, c, "control")
    write_batch(st, picked, bases, f)
    what = "base x class" if axis == "pred" else "base x predicate"
    print(f"batch {st['batch']}: {len(picked)} cases ({axis} axis: {sum(kinds.values())} groups of {what}, "
          f"{len(kinds)} {'classes' if axis == 'pred' else 'predicates'}), {len(groups)} groups available")
    return 0


def plan_axis(st: dict, S: Sources, f: Formula, done: set) -> int:
    """One-axis probing (2026-11-23, temporary): whole groups of mutants that differ ONLY in the object of the
    mutation (same base, same class and predicate), from formula-1/axis; groups ranked by the formula's relative
    uncertainty of the cell x (1 + |held-out residual|); 10% control from the same pool."""
    bases = {}
    if (D / "axis/bases.jsonl").exists():
        bases = {b["id"]: b for b in map(json.loads, (D / "axis/bases.jsonl").open()) if "depth" in b and "skipped" not in b}
    groups = defaultdict(list)
    for i, r in S.axis_rows.items():
        if i in done or not r["chain"] or r["base_id"] not in bases or not S.dd.c1.get(r["base_id"]):
            continue
        b = S.base_query(r["base_id"], S.pool_rows)
        c = S.case(r, b, S.pool_rows) if b else None
        if c is not None:
            groups[(r["base_id"], c["cell"])].append((r, c))
    groups = {k: v for k, v in groups.items() if len(v) >= AXIS_MIN}
    if not groups:
        if (D / "axis/STOP").exists():
            event(f"== axis pool used up (batch {st['batch']})")
            return 3
        print("axis pool: no group yet")
        return 2
    reps = [v[0][1] for v in groups.values()]
    p, sd = f.predict(reps)
    resid = {r[0]: abs(r[4]) for r in st.get("last_cells", [])}
    score = {k: s_ * max(pp, 1 - pp) * (1 + resid.get(k[1], 0.0)) for k, pp, s_ in zip(groups, p, sd)}
    rng = random.Random(st["batch"])
    picked, cells = {}, Counter()
    target = BATCH - int(BATCH * CONTROL)
    for k in sorted(groups, key=score.get, reverse=True):
        if len(picked) + len(groups[k]) > target and picked:
            continue
        if cells[k[1]] >= 2:  # at most 2 bases per mutation per batch: spread over mutations
            continue
        for r, c in groups[k]:
            picked[r["id"]] = (r, c, "axis")
        cells[k[1]] += 1
        if len(picked) >= target:
            break
    rest = [rc for v in groups.values() for rc in v if rc[0]["id"] not in picked]
    rng.shuffle(rest)
    for r, c in rest[:int(BATCH * CONTROL)]:
        picked[r["id"]] = (r, c, "control")
    if len(picked) < MIN_BATCH and not (D / "axis/STOP").exists():
        print(f"axis pool too small: {len(picked)} cases in {len(groups)} groups")
        return 2
    write_batch(st, picked, bases, f)
    print(f"batch {st['batch']}: {len(picked)} cases (axis: {sum(cells.values())} groups of base x mutation, "
          f"{len(cells)} mutations), axis pool {sum(len(v) for v in groups.values())} rows in {len(groups)} groups")
    return 0


def write_batch(st: dict, picked: dict, pool_bases: dict, f: Formula) -> None:
    st["batch"] += 1
    n = st["batch"]
    (D / "asked").mkdir(exist_ok=True)
    known = set()
    if (D / "asked/bases.jsonl").exists():
        known = {json.loads(x)["id"] for x in (D / "asked/bases.jsonl").open()}
    items = list(picked.items())
    p, sd = f.predict([c for _, (r, c, w) in items])
    with (D / "asked/levels.jsonl").open("a") as lv, (D / "asked/bases.jsonl").open("a") as bs, \
            (D / "plan.jsonl").open("a") as pl:
        for (i, (r, c, why)), pp, s_ in zip(items, p, sd):
            lv.write(json.dumps(r, ensure_ascii=False) + "\n")
            if r["base_id"] not in known:
                bs.write(json.dumps(pool_bases[r["base_id"]], ensure_ascii=False) + "\n")
                known.add(r["base_id"])
            pl.write(json.dumps({"batch": n, "id": i, "cell": c["cell"], "why": why, "p": float(pp), "sd": float(s_)})
                     + "\n")
    save_state(st)


def cmd_plan() -> int:
    st = load_state()
    S = Sources()
    cases = S.cases()
    f = Formula(cases).fit(cases)
    done = answered_ids()
    if st.get("mode") == "axis" and axis_batches("axis") >= AXIS_OBJECT_BATCHES:
        st["mode"] = "axis-pred"
        save_state(st)
        event(f"== object axis done ({AXIS_OBJECT_BATCHES} batches); switching to the predicate axis (batch {st['batch'] + 1})")
    if st.get("mode") == "axis":
        return plan_axis(st, S, f, done)
    if st.get("mode") == "axis-pred" and axis_batches("axis-pred") >= AXIS_PRED_BATCHES:
        st["mode"] = "axis-cls"
        save_state(st)
        event(f"== predicate axis done ({AXIS_PRED_BATCHES} batches); switching to the class axis (batch {st['batch'] + 1})")
    if st.get("mode") == "axis-pred":
        return plan_axis_pred(st, S, f, done)
    if st.get("mode") == "axis-cls":
        return plan_axis_pred(st, S, f, done, axis="cls")
    gen_done = (D / "pool/STOP").exists()
    pool_bases = {}
    for pb in (la.D / "pool/bases.jsonl", D / "pool/bases.jsonl"):  # variants live on the ladder-al-1 pool bases
        if pb.exists():
            pool_bases.update({b["id"]: b for b in map(json.loads, pb.open()) if "depth" in b and "skipped" not in b})
    cand = []
    for i, r in S.pool_rows.items():
        if i in done or not r["chain"] or r["base_id"] not in pool_bases or not S.dd.c1.get(r["base_id"]):
            continue
        b = S.base_query(r["base_id"], S.pool_rows)
        c = S.case(r, b, S.pool_rows) if b else None
        if c is not None:
            cand.append((r, c))
    # mode "pairs" (2026-11-24: after the class axis, back to two-step chains): only two-step cases are chosen
    # (active and control); their one-step parts on the same base come along as "parts"
    pairs_only = st.get("mode") == "pairs"
    if pairs_only and not any(len(c["labels"]) == 2 for _, c in cand):
        cand = []
    if not cand:
        if gen_done:
            event(f"== stop: pool used up (batch {st['batch']})")
            return 3
        print("pool empty for now")
        return 2
    p, sd = f.predict([c for _, c in cand])
    # relative predictive uncertainty of h (symmetric): sd(logit) * max(h, 1 - h); cells with a large observed
    # residual get a bonus (misfit: more data there finds the missing feature or confirms it)
    resid = {r[0]: abs(r[4]) for r in st.get("last_cells", [])}
    score = defaultdict(float)
    for (r, c), pp, s in zip(cand, p, sd):
        score[c["cell"]] = max(score[c["cell"]], s * max(pp, 1 - pp) * (1 + resid.get(c["cell"], 0.0)))
    by_cell = defaultdict(list)
    for rc in cand:
        by_cell[rc[1]["cell"]].append(rc)
    rng = random.Random(st["batch"])
    picked, count = {}, Counter()
    target = BATCH - int(BATCH * CONTROL)
    for cl in sorted(by_cell, key=score.get, reverse=True):
        if len(picked) >= target:
            break
        if pairs_only and "+" not in cl:
            continue
        rows = by_cell[cl]
        rng.shuffle(rows)
        for r, c in rows:
            if count[cl] >= PER_CELL or len(picked) >= target:
                break
            picked[r["id"]] = (r, c, "active")
            count[cl] += 1
            # a wording variant: the original wording on the same base too (paired), if not answered yet
            if c.get("variant_of") and c["variant_of"] not in done and c["variant_of"] not in picked:
                orig = S.pool_rows.get(c["variant_of"]) or S.al_pool.get(c["variant_of"])
                oc = S.case(orig, S.base_query(orig["base_id"], S.pool_rows), S.pool_rows) if orig else None
                if oc is not None and len(picked) < target:
                    picked[orig["id"]] = (orig, oc, "parts")
            # a pair: its one-step parts on the same base too (direct test of how the steps add up)
            if len(c["labels"]) == 2:
                for rr, cc in by_cell.get(c["labels"][0], []) + by_cell.get(c["labels"][1], []):
                    if rr["base_id"] == r["base_id"] and rr["id"] not in picked and len(picked) < target:
                        picked[rr["id"]] = (rr, cc, "parts")
    rest = [rc for rc in cand if rc[0]["id"] not in picked and (not pairs_only or len(rc[1]["labels"]) == 2)]
    rng.shuffle(rest)
    for r, c in rest[:int(BATCH * CONTROL)]:
        picked[r["id"]] = (r, c, "control")
    if len(picked) < MIN_BATCH and not gen_done:
        print(f"pool too small: {len(picked)} cases ({len(cand)} available)")
        return 2
    st["batch"] += 1
    n = st["batch"]
    (D / "asked").mkdir(exist_ok=True)
    known = set()
    if (D / "asked/bases.jsonl").exists():
        known = {json.loads(x)["id"] for x in (D / "asked/bases.jsonl").open()}
    pmap = dict(zip([r["id"] for r, _ in cand], zip(p, sd)))
    extra = [(i, c) for i, (r, c, _) in picked.items() if i not in pmap]  # originals of variants (not in cand)
    if extra:
        pe, se = f.predict([c for _, c in extra])
        pmap.update({i: (a, b) for (i, _), a, b in zip(extra, pe, se)})
    with (D / "asked/levels.jsonl").open("a") as lv, (D / "asked/bases.jsonl").open("a") as bs, \
            (D / "plan.jsonl").open("a") as pl:
        for i, (r, c, why) in picked.items():
            lv.write(json.dumps(r, ensure_ascii=False) + "\n")
            if r["base_id"] not in known:
                bs.write(json.dumps(pool_bases[r["base_id"]], ensure_ascii=False) + "\n")
                known.add(r["base_id"])
            pl.write(json.dumps({"batch": n, "id": i, "cell": c["cell"], "why": why,
                                 "p": float(pmap[i][0]), "sd": float(pmap[i][1])}) + "\n")
    save_state(st)
    why = Counter(v[2] for v in picked.values())
    pairs = sum(1 for v in picked.values() if len(v[1]["labels"]) == 2)
    print(f"batch {n}: {len(picked)} cases ({dict(why)}; {pairs} two-step), {len(count)} cells, pool {len(cand)}")
    return 0


def cmd_ingest() -> None:
    st = load_state()
    S = Sources()
    cases = S.cases()
    n = st["batch"]
    plan = [json.loads(x) for x in (D / "plan.jsonl").open()] if (D / "plan.jsonl").exists() else []
    y = {c["id"]: c["y"] for c in cases}
    batch = [q for q in plan if q["batch"] == n and q["id"] in y]
    # prequential: the batch against the predictions made before it
    if batch:
        pp = np.array([q["p"] for q in batch])
        yy = np.array([y[q["id"]] for q in batch])
        hp, ho = pp.mean(), yy.mean()
        pre = float(smape(hp, ho, signed=True))
        loss = float(np.mean(-(yy * np.log(np.clip(pp, 1e-9, 1)) + (1 - yy) * np.log(np.clip(1 - pp, 1e-9, 1)))))
    else:
        pre = loss = None
    dv = deviation(cases, seed=n, components=False)
    dc = deviation(cases, seed=n, components=True)
    f = Formula(cases).fit(cases)
    two = sum(1 for c in cases if len(c["labels"]) == 2)
    h = {"batch": n, "cases": len(cases), "two_step": two, "D": dv["D"], "D_raw": dv["raw"], "noise": dv["noise"],
         "D_comp": dc["D"], "share25": dv["share25"], "cells": len(dv["cells"]), "pre": pre, "logloss": loss,
         "tau": f.tau}
    st["history"].append(h)
    st["last_cells"] = [list(r) for r in dv["cells"]]
    with (D / "deviation.jsonl").open("a") as fo:
        fo.write(json.dumps(h) + "\n")
    event(f"batch {n}: {len(batch)} answered; {len(cases)} cases ({two} two-step), {h['cells']} cells >= {MIN_CELL}; "
          f"deviation D {dv['D']:.3f} (raw {dv['raw']:.3f}, noise {dv['noise']:.3f}), with components "
          f"{dc['D']:.3f}; share SMAPE <= 0.25 {dv['share25']:.2f}; tau {f.tau:.2f}"
          + (f"; prequential d {pre:+.2f}, log-loss {loss:.3f}" if batch else ""))
    for g, goal in enumerate(GOALS):
        if st["goal"] <= g and dv["D"] <= goal:
            st["goal"] = g + 1
            event(f"== GOAL {goal} reached at batch {n} (D {dv['D']:.3f})")
    # trigger: D rising in 3 of the last 4 batches, or Mann-Kendall p < 0.1 over 6 -> feature search
    ds = [round(x["D"], 3) for x in st["history"] if x["D"] == x["D"]]
    rises = sum(b > a + 0.005 for a, b in zip(ds[-5:], ds[-4:]))
    why = []
    if len(ds) >= 5 and rises >= 3:
        why.append(f"D rose in {rises} of the last 4 batches ({', '.join(f'{d:.3f}' for d in ds[-5:])})")
    if len(ds) >= 6 and la.mann_kendall_p(ds[-6:]) < 0.1:
        why.append(f"Mann-Kendall rising p {la.mann_kendall_p(ds[-6:]):.2f}")
    if why and st["cooldown"] <= n - 5:
        st["cooldown"] = n
        feature_search(cases, f, "; ".join(why))
    if st["goal"] >= len(GOALS):
        event("== stop: global goal reached")
        (D / "STOP").touch()
    save_state(st)
    write_report(st, f, dv, dc)


def feature_search(cases: list[dict], f: Formula, why: str) -> None:
    """LightGBM on the residuals of the formula (with components) over features the formula does not use."""
    import lightgbm as lgb
    import pandas as pd
    event(f"-- trigger: {why}")
    p, _ = f.predict(cases, components=True)
    res = np.array([c["y"] for c in cases]) - p
    rows = []
    for c in cases:
        r = {"bpred": c["bpred"], "words": c["words"], "log_gold": c["log_gold"], "n_steps": len(c["labels"]),
             "cls1": c["labels"][0].split("@")[0], "cls2": c["labels"][-1].split("@")[0] if len(c["labels"]) == 2 else "-"}
        rows.append(r)
    df = pd.DataFrame(rows)
    for k in ("bpred", "cls1", "cls2"):
        df[k] = df[k].astype("category")
    feats = list(df.columns)

    def gain(t, seed):
        idx = np.random.default_rng(seed).permutation(len(t))
        folds = np.array_split(idx, 5)
        err = base = 0.0
        imp = Counter()
        for i in range(5):
            te = folds[i]
            tr = np.concatenate([folds[j] for j in range(5) if j != i])
            mdl = lgb.LGBMRegressor(n_estimators=150, num_leaves=7, min_child_samples=30, learning_rate=0.05, verbose=-1)
            mdl.fit(df.iloc[tr], t[tr])
            err += ((mdl.predict(df.iloc[te]) - t[te]) ** 2).sum()
            base += ((t[tr].mean() - t[te]) ** 2).sum()
            for k, g in zip(feats, mdl.booster_.feature_importance("gain")):
                imp[k] += g
        return 1 - err / base, imp
    g, imp = gain(res, 0)
    null = [gain(np.random.default_rng(100 + j).permutation(res), j)[0] for j in range(20)]
    pv = (1 + sum(x >= g for x in null)) / 21
    tot = sum(imp.values()) or 1
    event(f"   LightGBM on residuals: CV R2 {g:+.3f}, permutation p {pv:.2f}; top: "
          + ", ".join(f"{k} {v / tot:.0%}" for k, v in imp.most_common(4)))
    if pv <= 0.05 and g > 0.01:
        event("   candidate feature(s) for the formula: " + ", ".join(k for k, _ in imp.most_common(2))
              + " (reported; a wording feature needs a decision)")


def write_report(st: dict, f: Formula, dv: dict, dc: dict) -> None:
    L = [f"# formula-1 after batch {st['batch']}", "",
         f"Deviation (SMAPE on the smaller share, held-out cells, RMS noise-corrected): features only {dv['D']:.3f}, with components "
         f"{dc['D']:.3f}; goals {GOALS}; tau (what features miss per mutation) {f.tau:.2f}, base sd {f.su:.2f}", "",
         "## Formula (logit of P(fail | base solved), per unit of the feature; sums over the steps)", ""]
    for nm, b, s in f.coefs():
        L.append(f"- {nm}: {b:+.2f} +- {s:.2f}")
    L += ["", "## Worst held-out cells (features only)", ""]
    for cl, n, hp, ho, d, v in sorted(dv["cells"], key=lambda r: -abs(r[4]))[:25]:
        L.append(f"- {cl}: n {n}, predicted {hp:.3f}, observed {ho:.3f}, SMAPE {d:+.2f} (noise RMS {math.sqrt(v):.2f})")
    (D / "report.md").write_text("\n".join(L) + "\n")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    D.mkdir(exist_ok=True)
    if cmd == "plan":
        sys.exit(cmd_plan())
    if cmd == "ingest":
        cmd_ingest()
    else:
        st = load_state()
        cases = Sources().cases()
        f = Formula(cases).fit(cases)
        write_report(st, f, deviation(cases), deviation(cases, components=True))
        print((D / "report.md").read_text())


if __name__ == "__main__":
    main()
