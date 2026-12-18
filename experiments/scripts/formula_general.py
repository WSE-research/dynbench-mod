#!/usr/bin/env python3
"""The gemma formula B2 in a general form (2026-11-24): the gemma-specific correction moved out of the
formula, so that for gemma one coefficient is trivial:
    theta   = all B2 terms except the intercept (features, interactions, mutation deltas[, base effects])
    model m : logit h_m = k_m * theta + c_m;  gemma: k = 1, c = intercept of B2
Fitted for the other models on their check cases (own solved bases), with the shift-only form (k = 1) beside the
free form, and gemma refitted on the same cases as a control (k should be ~1 when theta includes what gemma was
fitted on). Theta variants: "as is" (with gemma's base effects) and "no base" (gemma's base effects left out:
model-specific). Uncertainty: cluster bootstrap over bases. Batch level: leave one check batch out, signed SMAPE.
Usage (repo root): .venv/bin/python experiments/scripts/formula_general.py > experiments/data/formula-q1/general.txt
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
import formula_al as fa  # noqa: E402

MODELS = {"Qwen": ("formula-q1", "Qwen3.8-Flash-Next-32K-MTP-8b-2"), "gpt-oss": ("formula-g1", "gpt-oss-120b-32K"),
          "Mistral": ("formula-m1", "Mistral-Small-4-32K"),  # Mistral: 2026-11-29
          "Qwen4": ("formula-qw4", "Qwen4-35B-A3B-UD-Q4_K_XL"),  # Qwen4: 2026-12-04 (llama.cpp b13001)
          "Gemma31": ("formula-g31", "gemma-4-31B-32K-MTP-3")}  # dense gemma-4-31B: 2026-12-13


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit(t, y, shift_only=False, k_fixed=1.0):
    def nll(w):
        k, c = (k_fixed, w[0]) if shift_only else (w[0], w[1])
        z = k * t + c
        return float(np.sum(np.logaddexp(0, z) - y * z))
    w = minimize(nll, np.array([0.0]) if shift_only else np.array([1.0, 0.0]), method="L-BFGS-B").x
    return (k_fixed, float(w[0])) if shift_only else (float(w[0]), float(w[1]))


def load(name):
    os.environ["FQ_DIR"], os.environ["FQ_MODEL"] = MODELS[name]
    import importlib
    import formula_q as q
    q = importlib.reload(q)
    C = q.cache()
    res = q.results()
    _, bsolved = q.qwen_cases(C, res)
    by = {c["id"]: c for c in C["cases"]}
    rows = []
    for x in (q.DQ / "plan.jsonl").open():
        p = json.loads(x)
        if p["why"] == "check" and p["id"] in res and p["id"] in by and bsolved.get(by[p["id"]]["base"]):
            rows.append((p["batch"], by[p["id"]], 0.0 if res[p["id"]].get("solved") else 1.0))
    return rows, C


def main() -> None:
    g = pickle.load(open(fa.DATA / "formula-q1/gemma-formula.pkl", "rb"))
    co = dict((nm, w) for nm, w, _ in g.coefs())
    # 2026-11-24: keep the intercept; the multiplier of R_len made trivial (= 1), compensated by k_gemma
    ref = co["R_len"]
    a = 0.0
    print(f"gemma formula B2 normalised: theta = B2 (intercept kept) / {ref:.3f} (R_len coefficient -> 1); "
          f"gemma: k = {ref:.3f}, c = 0")
    for variant in ("as is", "no base"):
        print(f"\n== theta {variant}" + (" (gemma base effects included)" if variant == "as is" else
                                         " (gemma base effects left out: a new base for every model)"))
        print(f"  {'model':8} {'n':>4} {'h':>6}   {'k':>5} {'95% CI':>13} {'c':>6} {'95% CI':>15}   "
              f"{'shift only c':>12}   leave-one-batch-out SMAPE: free / shift / gemma as is (RMS)")
        for name in MODELS:
            rows, C = load(name)
            cs = [c if variant == "as is" else dict(c, base="__no_base__") for _, c, _ in rows]
            pg, _ = g.predict(cs)
            t = lg(pg) / ref
            y = np.array([r[2] for r in rows])
            yg = np.array([r[1]["y"] for r in rows])  # gemma's own answers on the same cases
            b = np.array([r[0] for r in rows])
            bases = np.array([r[1]["base"] for r in rows])
            idx = defaultdict(list)
            for i, x in enumerate(bases):
                idx[x].append(i)
            ub = sorted(idx)
            rng = np.random.default_rng(0)
            for who, yy in ((name, y), ("gemma*", yg)):
                k, c = fit(t, yy)
                _, cs_ = fit(t, yy, True, ref)
                bs = []
                for _ in range(300):
                    s = np.concatenate([idx[ub[j]] for j in rng.integers(0, len(ub), len(ub))])
                    bs.append(fit(t[s], yy[s]))
                bs = np.array(bs)
                lobo = []
                for bb in sorted(set(b)):
                    tr, te = b != bb, b == bb
                    k1, c1 = fit(t[tr], yy[tr])
                    _, c2 = fit(t[tr], yy[tr], True, ref)
                    hf = np.mean(1 / (1 + np.exp(-(k1 * t[te] + c1))))
                    hs = np.mean(1 / (1 + np.exp(-(ref * t[te] + c2))))
                    hg = np.mean(1 / (1 + np.exp(-(ref * t[te]))))
                    lobo.append([float(fa.smape(v, yy[te].mean(), signed=True)) for v in (hf, hs, hg)])
                lobo = np.array(lobo)
                rms = np.sqrt((lobo ** 2).mean(axis=0))
                print(f"  {who:8} {len(yy):4} {yy.mean():6.3f}   {k:5.2f} [{np.percentile(bs[:,0],2.5):.2f}, "
                      f"{np.percentile(bs[:,0],97.5):.2f}] {c:+6.2f} [{np.percentile(bs[:,1],2.5):+.2f}, "
                      f"{np.percentile(bs[:,1],97.5):+.2f}]   {cs_:+12.2f}   "
                      + " | ".join(", ".join(f"{v:+.2f}" for v in lobo[:, j]) for j in range(3))
                      + f"  ({rms[0]:.3f} / {rms[1]:.3f} / {rms[2]:.3f})")
        print("  (gemma* = gemma's own answers on the same cases and gemma-solved bases: the control, k ~ "
              f"{ref:.2f}, c ~ 0 expected for 'as is'; shift only = k fixed at gemma's k)")


if __name__ == "__main__":
    main()
