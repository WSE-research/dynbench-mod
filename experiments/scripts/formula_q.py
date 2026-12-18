#!/usr/bin/env python3
"""formula-q1 (2026-11-24): the coefficients of the formula-1 formula (B2: class + predicate + inv + R_len +
neg_word + ord_word + interaction terms + two steps + B_len + mutation deltas + base effects) for Qwen
(Qwen3.8-Flash-Next-32K-MTP-8b-2, T 0, no aids, mirror 2026-11-23c, values-v2), on the SAME cases gemma answered
(rows, features and gold unchanged), so the coefficients of the two models compare one to one.

h = P(mutant fails | base solved BY QWEN): Qwen's own base verdicts, asked first.
Phases (state.json "phase"):
  bases  : batches of base questions (the BASES bases with the most gemma cells), until all asked
  check  : (2026-11-24: first test the formula as it is) CHECK_BATCHES random batches of 100 cases on
           Qwen-solved bases, predicted by the GEMMA formula unchanged (gemma coefficients, gemma base effects);
           batch h vs prediction, SMAPE on the smaller share, noise-corrected over the check batches
  seed   : stratified, SEED_PER_CELL cases per cell (one-step mutation, or a pair + its parts on the same base),
           Qwen-solved bases only, spread over bases
  goal   : a Qwen-only formula that agrees with the observed h on batches: prequential D over the last 5
           batches and CV D over random batches of 100 both <= 0.25 -> stop
  active : coefficient information: score = p(1-p) * x' Cov x over the feature part of the design (D-optimal
           greedy), <= PER_CELL per cell, + 10% random control; stop when no coefficient sd of the shared terms
           shrank by >= 2% over the last 5 batches (STABLE_BATCHES), or the pool is used up, or STOP
Commands: cache (build the gemma case cache once), plan, ingest, report.
Usage (repo root): .venv/bin/python experiments/scripts/formula_q.py plan|ingest|report
"""
from __future__ import annotations

import json
import math
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import formula_al as fa  # noqa: E402
import ladder_al as la  # noqa: E402

import os  # noqa: E402

# the model and the data dir (formula-q1 = Qwen; formula-g1 = gpt-oss, user 2026-11-24: the gemma formula on gpt-oss
# if all 5 Qwen check batches are within 0.25)
QMODEL = os.environ.get("FQ_MODEL", "Qwen3.8-Flash-Next-32K-MTP-8b-2")
RUN = f"kg-{QMODEL}-t0-noaids"
DQ = fa.DATA / os.environ.get("FQ_DIR", "formula-q1")
CHECK_ONLY = os.environ.get("FQ_CHECK_ONLY") == "1"  # stop after the check phase whatever its result
CHECK_LIMIT = 0.25  # 2026-11-24: every check batch within |SMAPE| <= 0.25 -> check passed
BATCH, CONTROL, PER_CELL, SEED_PER_CELL, BASES, CHECK_BATCHES = 100, 0.10, 10, 10, 300, 5
# 2026-11-25: 5 more check batches on Qwen and gpt-oss -> FQ_CHECK_BATCHES=10 (verdict over all 10 under its own key)
CHECK_BATCHES = int(os.environ.get("FQ_CHECK_BATCHES", CHECK_BATCHES))
VERDICT_KEY = "check_verdict" if CHECK_BATCHES == 5 else f"check_verdict_{CHECK_BATCHES}"
STABLE_BATCHES, STABLE_GAIN = 5, 0.02
# 2026-11-24: the current goal is a Qwen-only formula whose estimate agrees with the observed h on different
# batches (a model coefficient gemma -> Qwen comes later). Goal: noise-corrected SMAPE over batches <= BATCH_GOAL,
# both prequential (the last PRE_K batches, predicted before they were asked) and in cross-validation (random
# batches of 100 cases, the case's cell held out)
BATCH_GOAL, PRE_K = 0.25, 5
SHARED = ["two steps", "B_len", "inv", "R_len", "neg_word", "ord_word", "I_dir_inv:DESC", "I_dir_inv:ASC",
          "I_offset_inv"]
STREAMS = [fa.DATA / "mutation-ladder-1", la.D / "asked", fa.D / "asked"]  # same precedence as fa.Sources.cases


# ---------------------------------------------------------------- data
def build_cache() -> dict:
    """gemma's cases (features, labels, cells) + the stream rows they come from + base rows and base records."""
    cases = fa.Sources().cases()
    ids = {c["id"] for c in cases}
    rows, base_rows, bases = {}, {}, {}
    for s in STREAMS:
        lv = s / "levels.jsonl"
        if not lv.exists():
            continue
        for r in map(json.loads, lv.open()):
            if not r["chain"]:
                base_rows.setdefault(r["base_id"], r)
            elif r["id"] in ids and r["id"] not in rows:
                rows[r["id"]] = r
        bj = s / "bases.jsonl"
        if bj.exists():
            for b in map(json.loads, bj.open()):
                if "depth" in b and "skipped" not in b:
                    bases.setdefault(b["id"], b)
    # base rows and base records of the ladder-al-1 / formula-1 bases live in the generation pools (their asked
    # dirs hold mutants only: gemma's base verdicts came from controlled-1)
    for s in (la.D / "pool", fa.D / "pool", fa.D / "axis", fa.D / "variants", fa.DATA / "controlled-1"):
        lv = s / "levels.jsonl"
        if lv.exists():
            for r in map(json.loads, lv.open()):
                if not r["chain"]:
                    base_rows.setdefault(r["base_id"], r)
        bj = s / "bases.jsonl"
        if bj.exists():
            for b in map(json.loads, bj.open()):
                if "depth" in b and "skipped" not in b:
                    bases.setdefault(b["id"], b)
    cases = [c for c in cases if c["id"] in rows and c["base"] in base_rows and c["base"] in bases]
    return {"cases": cases, "rows": rows, "base_rows": base_rows, "bases": bases}


def cache() -> dict:
    p = DQ / "cases.pkl"
    if not p.exists():
        DQ.mkdir(parents=True, exist_ok=True)
        pickle.dump(build_cache(), p.open("wb"))
    return pickle.load(p.open("rb"))


def results() -> dict:
    p = DQ / f"asked/{RUN}-values/levels.jsonl"
    return {r["id"]: r for r in map(json.loads, p.open())} if p.exists() else {}


def qwen_cases(C: dict, res: dict) -> tuple[list[dict], dict]:
    """Cases answered by Qwen on Qwen-solved bases (y = Qwen's outcome); base verdicts by base id."""
    bsolved = {b: bool(res[r["id"]].get("solved")) for b, r in C["base_rows"].items() if r["id"] in res}
    out = []
    for c in C["cases"]:
        if c["id"] in res and bsolved.get(c["base"]):
            out.append(dict(c, y=0.0 if res[c["id"]].get("solved") else 1.0))
    return out, bsolved


# ---------------------------------------------------------------- state
def load_state() -> dict:
    p = DQ / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"batch": 0, "phase": "bases", "history": []}


def save_state(st: dict) -> None:
    (DQ / "state.json").write_text(json.dumps(st, indent=1))


def event(t: str) -> None:
    print(t, flush=True)
    with (DQ / "events.log").open("a") as fo:
        fo.write(t + "\n")


def asked_ids() -> set:
    p = DQ / "asked/levels.jsonl"
    return {json.loads(x)["id"] for x in p.open()} if p.exists() else set()


def write_batch(st: dict, C: dict, picked: list[tuple[dict, str, float, float]]) -> None:
    by_case = {c["id"]: c for c in C["cases"]}
    mc = [by_case[r["id"]] for r, *_ in picked if r["id"] in by_case]
    pg = dict(zip([c["id"] for c in mc], gemma_formula(C).predict(mc)[0])) if mc else {}
    st["batch"] += 1
    n = st["batch"]
    (DQ / "asked").mkdir(parents=True, exist_ok=True)
    known = {json.loads(x)["id"] for x in (DQ / "asked/bases.jsonl").open()} if (DQ / "asked/bases.jsonl").exists() else set()
    with (DQ / "asked/levels.jsonl").open("a") as lv, (DQ / "asked/bases.jsonl").open("a") as bs, \
            (DQ / "plan.jsonl").open("a") as pl:
        for r, why, p, sd in picked:
            lv.write(json.dumps(r, ensure_ascii=False) + "\n")
            if r["base_id"] not in known:
                bs.write(json.dumps(C["bases"][r["base_id"]], ensure_ascii=False) + "\n")
                known.add(r["base_id"])
            pl.write(json.dumps({"batch": n, "id": r["id"], "why": why, "p": p, "sd": sd,
                                 "pg": float(pg[r["id"]]) if r["id"] in pg else None}) + "\n")
    save_state(st)
    print(f"batch {n} ({st['phase']}): {len(picked)} questions ({dict(Counter(w for _, w, _, _ in picked))})")


# ---------------------------------------------------------------- plan
def cmd_plan() -> int:
    st = load_state()
    C = cache()
    res = results()
    done = asked_ids()
    rng = random.Random(st["batch"])
    if st["phase"] == "bases":
        ncell = defaultdict(set)
        for c in C["cases"]:
            ncell[c["base"]].add(c["cell"])
        chosen = sorted(ncell, key=lambda b: (-len(ncell[b]), b))[:BASES]
        todo = [C["base_rows"][b] for b in chosen if C["base_rows"][b]["id"] not in done]
        if todo:
            write_batch(st, C, [(r, "base", float("nan"), float("nan")) for r in todo[:BATCH]])
            return 0
        if any(C["base_rows"][b]["id"] not in res for b in chosen):
            print("bases asked, answers pending")
            return 2
        st["phase"] = "check"
        save_state(st)
        event(f"== bases done; check of the gemma formula on {QMODEL} (batch {st['batch'] + 1})")
    cases, bsolved = qwen_cases(C, res)
    if st["phase"] == "check":
        nchk = len({json.loads(x)["batch"] for x in (DQ / "plan.jsonl").open() if json.loads(x)["why"] == "check"})
        if nchk < CHECK_BATCHES:
            pool = [c for c in C["cases"] if bsolved.get(c["base"]) and c["id"] not in done]
            pick = rng.sample(pool, min(BATCH, len(pool)))
            write_batch(st, C, [(C["rows"][c["id"]], "check", float("nan"), float("nan")) for c in pick])
            return 0
        st["phase"] = "seed"
        save_state(st)
        event(f"== check done; seed phase (batch {st['batch'] + 1})")
    by_case = {c["id"]: c for c in C["cases"]}
    cand = [c for c in C["cases"] if bsolved.get(c["base"]) and c["id"] not in done]
    if not cand:
        event(f"== stop: pool used up (batch {st['batch']})")
        return 3
    f = fa.Formula(cases).fit(cases) if len(cases) >= 200 else None
    pred = dict(zip([c["id"] for c in cand], zip(*f.predict(cand)))) if f else {}
    parts = defaultdict(dict)  # base -> label -> one-step case (to pair a two-step case with its parts)
    for c in C["cases"]:
        if len(c["labels"]) == 1:
            parts[c["base"]].setdefault(c["labels"][0], c)
    picked, seen = [], set()

    def take(c, why):
        if c["id"] in seen or c["id"] in done:
            return
        p, sd = pred.get(c["id"], (float("nan"), float("nan")))
        picked.append((C["rows"][c["id"]], why, float(p), float(sd)))
        seen.add(c["id"])
        if len(c["labels"]) == 2:  # its one-step parts on the same base (paired composition test)
            for l in c["labels"]:
                pc = parts[c["base"]].get(l)
                if pc is not None and pc["id"] not in seen and pc["id"] not in done and bsolved.get(pc["base"]):
                    pp, ss = pred.get(pc["id"], (float("nan"), float("nan")))
                    picked.append((C["rows"][pc["id"]], "parts", float(pp), float(ss)))
                    seen.add(pc["id"])

    if st["phase"] == "seed":
        have = Counter(c["cell"] for c in cases)
        asked_cell = Counter(by_case[i]["cell"] for i in done if i in by_case)
        by_cell = defaultdict(list)
        for c in cand:
            by_cell[c["cell"]].append(c)
        need = {cl: SEED_PER_CELL - max(have[cl], asked_cell[cl]) for cl in by_cell}
        need = {cl: k for cl, k in need.items() if k > 0}
        if need:
            used_base = Counter()
            for cl in sorted(need, key=lambda k: (-need[k], k)):
                rows = sorted(by_cell[cl], key=lambda c: (used_base[c["base"]], rng.random()))
                for c in rows[:need[cl]]:
                    if len(picked) >= BATCH:
                        break
                    take(c, "seed")
                    used_base[c["base"]] += 1
                if len(picked) >= BATCH:
                    break
            write_batch(st, C, picked)
            return 0
        st["phase"] = "active"
        save_state(st)
        event(f"== seed done; active phase (batch {st['batch'] + 1})")
    if f is None:
        print("too few Qwen cases to fit")
        return 2
    # active: information of each candidate about the feature coefficients
    X, Z, bidx = f.design(cand)
    K = f.K
    A = np.c_[np.ones(len(cand)), X]
    cov = f.cov[:1 + K, :1 + K]
    info = np.einsum("ij,jk,ik->i", A, cov, A)
    p = np.array([pred[c["id"]][0] for c in cand])
    score = p * (1 - p) * info
    count = Counter()
    target = BATCH - int(BATCH * CONTROL)
    for i in np.argsort(-score):
        c = cand[i]
        if len(picked) >= target:
            break
        if count[c["cell"]] >= PER_CELL:
            continue
        take(c, "active")
        count[c["cell"]] += 1
    rest = [c for c in cand if c["id"] not in seen]
    rng.shuffle(rest)
    for c in rest[:BATCH - len(picked)]:
        take(c, "control")
    write_batch(st, C, picked)
    return 0


# ---------------------------------------------------------------- ingest / report
def gemma_formula(C: dict) -> fa.Formula:
    p = DQ / "gemma-formula.pkl"
    if not p.exists():
        g = [c for c in C["cases"]]
        pickle.dump(fa.Formula(g).fit(g), p.open("wb"))
    return pickle.load(p.open("rb"))


def cmd_ingest() -> None:
    st = load_state()
    C = cache()
    res = results()
    cases, bsolved = qwen_cases(C, res)
    n = st["batch"]
    plan = [json.loads(x) for x in (DQ / "plan.jsonl").open()] if (DQ / "plan.jsonl").exists() else []
    batch = [q for q in plan if q["batch"] == n]
    nb = sum(1 for q in batch if q["id"] in res)
    h = {"batch": n, "phase": st["phase"], "answered": nb, "bases_asked": len(bsolved),
         "base_solved": float(np.mean(list(bsolved.values()))) if bsolved else None, "cases": len(cases)}
    msg = (f"batch {n} ({st['phase']}): {nb} of {len(batch)} answered; {QMODEL} bases {len(bsolved)} asked, solved "
           f"{h['base_solved']:.3f}; cases on solved bases {len(cases)}")
    y = {c["id"]: c["y"] for c in cases}
    qb = [q for q in batch if q["id"] in y and q["p"] == q["p"]]
    if qb:
        pp = np.array([q["p"] for q in qb])
        yy = np.array([y[q["id"]] for q in qb])
        h["pre"] = float(fa.smape(pp.mean(), yy.mean(), signed=True))
        h["batch_h"], h["batch_p"] = float(yy.mean()), float(pp.mean())
        sim = np.random.default_rng(n + 1).binomial(len(qb), pp.mean(), 4000) / len(qb)
        h["pre_noise2"] = float(np.mean(fa.smape(pp.mean(), sim) ** 2))
        msg += (f"; QWEN formula: batch h {yy.mean():.3f} (n {len(qb)}) vs predicted {pp.mean():.3f}, signed SMAPE "
                f"{h['pre']:+.2f} (noise sd {math.sqrt(h['pre_noise2']):.2f})")
        pre = [x for x in st["history"] + [h] if "pre_noise2" in x][-PRE_K:]
        s2, n2 = np.mean([x["pre"] ** 2 for x in pre]), np.mean([x["pre_noise2"] for x in pre])
        h["D_pre"] = math.sqrt(max(0.0, s2 - n2))
        msg += f"; prequential over last {len(pre)} batches D {h['D_pre']:.3f} (raw {math.sqrt(s2):.3f}, noise {math.sqrt(n2):.3f})"
    if len(cases) >= 200:
        f = fa.Formula(cases).fit(cases)
        sd = {nm: s for nm, _, s in f.coefs()}
        h["sd"] = {k: sd[k] for k in SHARED if k in sd}
        h["coef"] = {nm: w for nm, w, _ in f.coefs()}
        h["tau"], h["su"] = f.tau, f.su
        h["h"] = float(np.mean([c["y"] for c in cases]))
        msg += f"; h {h['h']:.3f}, tau {f.tau:.2f}, base sd {f.su:.2f}"
        if len({c['cell'] for c in cases}) >= 20:
            dv = fa.deviation(cases, seed=n)
            h["D"], h["cells"] = dv["D"], len(dv["cells"])
            msg += f"; D {dv['D']:.3f} ({len(dv['cells'])} cells >= {fa.MIN_CELL})"
        h["D_cv100"] = batch_cv(cases, n)
        msg += f"; CV random batches of 100: D {h['D_cv100']:.3f}"
        g = gemma_formula(C)
        gc = {nm: (w, s) for nm, w, s in g.coefs()}
        common = [k for k in SHARED if k in sd and k in gc]
        msg += f"; {QMODEL} vs gemma: " + ", ".join(f"{k} {h['coef'][k]:+.2f}±{sd[k]:.2f} / {gc[k][0]:+.2f}" for k in common[:5])
    qg = [q for q in batch if q["id"] in y and q.get("pg") is not None]
    if qg:
        pg = np.array([q["pg"] for q in qg])
        yy = np.array([y[q["id"]] for q in qg])
        h["g_batch_h"], h["g_batch_p"], h["g_n"] = float(yy.mean()), float(pg.mean()), len(qg)
        h["g_smape"] = float(fa.smape(pg.mean(), yy.mean(), signed=True))
        sim = np.random.default_rng(n).binomial(len(qg), pg.mean(), 4000) / len(qg)
        h["g_noise2"] = float(np.mean(fa.smape(pg.mean(), sim) ** 2))
        msg += (f"; GEMMA formula as is: batch h {yy.mean():.3f} (n {len(qg)}) vs predicted {pg.mean():.3f}, "
                f"signed SMAPE {h['g_smape']:+.2f} (noise sd {math.sqrt(h['g_noise2']):.2f})")
        chk = [x for x in st["history"] + [h] if x.get("phase") == "check" and "g_smape" in x]
        if chk:
            s2 = np.mean([x["g_smape"] ** 2 for x in chk])
            n2 = np.mean([x["g_noise2"] for x in chk])
            allh = sum(x["g_batch_h"] * x["g_n"] for x in chk) / sum(x["g_n"] for x in chk)
            allp = sum(x["g_batch_p"] * x["g_n"] for x in chk) / sum(x["g_n"] for x in chk)
            msg += (f"; over {len(chk)} check batches: D {math.sqrt(max(0.0, s2 - n2)):.3f} (raw {math.sqrt(s2):.3f}, "
                    f"noise {math.sqrt(n2):.3f}), pooled h {allh:.3f} vs {allp:.3f}")
    st["history"].append(h)
    chk_all = [x for x in st["history"] if x.get("phase") == "check" and "g_smape" in x]
    if st["phase"] == "check" and len(chk_all) >= CHECK_BATCHES and not st.get(VERDICT_KEY):
        worst = max(abs(x["g_smape"]) for x in chk_all)
        ok = worst <= CHECK_LIMIT
        st[VERDICT_KEY] = "passed" if ok else "failed"
        vals = ", ".join("%+.2f" % x["g_smape"] for x in chk_all)
        event(f"== check {'PASSED' if ok else 'FAILED'}: the gemma formula as is on {QMODEL}, {len(chk_all)} batches, "
              f"signed SMAPE {vals}; worst {worst:.2f} (limit {CHECK_LIMIT})")
        if ok and VERDICT_KEY == "check_verdict":
            (DQ / "CHECK_PASSED").touch()
        if ok or CHECK_ONLY:
            event("== stop after the check" + (" (check passed: next model)" if ok else " (check only)"))
            (DQ / "STOP").touch()
    # stop: no shared coefficient sd shrank by >= STABLE_GAIN over the last STABLE_BATCHES active batches
    act = [x for x in st["history"] if x.get("phase") == "active" and "sd" in x]
    if len(act) > STABLE_BATCHES:
        a, b = act[-STABLE_BATCHES - 1]["sd"], act[-1]["sd"]
        gain = max((a[k] - b[k]) / a[k] for k in b if k in a and a[k] > 0)
        msg += f"; best sd gain over {STABLE_BATCHES} batches {gain:.3f}"  # information only (no stop)
    npre = sum(1 for x in st["history"] if "pre_noise2" in x and x.get("phase") in ("seed", "active"))
    if npre >= PRE_K and h.get("D_pre", 9) <= BATCH_GOAL and h.get("D_cv100", 9) <= BATCH_GOAL:
        event(f"== GOAL: batch-level agreement for Qwen (prequential D {h['D_pre']:.3f}, CV D {h['D_cv100']:.3f} "
              f"<= {BATCH_GOAL}) at batch {n}; stop")
        (DQ / "STOP").touch()
    event(msg)
    save_state(st)
    if len(cases) >= 200:
        write_report(C, cases, f)


def batch_cv(cases: list[dict], seed: int, size: int = 100, draws: int = 300) -> float:
    """Held-out predictions (5 folds over cells, as fa.deviation); noise-corrected RMS SMAPE over random batches."""
    import hashlib
    fold = {cl: int(hashlib.md5(cl.encode()).hexdigest(), 16) % 5 for cl in {c["cell"] for c in cases}}
    p = np.zeros(len(cases))
    for k in range(5):
        tr = [c for c in cases if fold[c["cell"]] != k]
        idx = [i for i, c in enumerate(cases) if fold[c["cell"]] == k]
        if idx and tr:
            p[idx] = fa.Formula(tr).fit(tr).predict([cases[i] for i in idx], components=False)[0]
    y = np.array([c["y"] for c in cases])
    rng = np.random.default_rng(seed)
    size = min(size, len(cases))
    s2, n2 = [], []
    for _ in range(draws):
        g = rng.choice(len(cases), size, replace=False)
        hp = p[g].mean()
        s2.append(float(fa.smape(hp, y[g].mean())) ** 2)
        n2.append(float(np.mean(fa.smape(hp, rng.binomial(size, hp, 500) / size) ** 2)))
    return math.sqrt(max(0.0, np.mean(s2) - np.mean(n2)))


def write_report(C: dict, cases: list[dict], f: fa.Formula) -> None:
    g = gemma_formula(C)
    gc = {nm: (w, s) for nm, w, s in g.coefs()}
    lines = [f"# formula-q1: Qwen vs gemma coefficients ({len(cases)} Qwen cases, h {np.mean([c['y'] for c in cases]):.3f})",
             "", f"Qwen tau {f.tau:.2f}, base sd {f.su:.2f}; gemma tau {g.tau:.2f}, base sd {g.su:.2f}", "",
             "| term | Qwen | sd | gemma | sd |", "|---|---|---|---|---|"]
    qs = []
    for nm, w, s in f.coefs():
        if nm in gc:
            lines.append(f"| {nm} | {w:+.2f} | {s:.2f} | {gc[nm][0]:+.2f} | {gc[nm][1]:.2f} |")
            if nm.startswith(("cls:", "pred:")) and s < 1.0:
                qs.append((w, gc[nm][0]))
    if len(qs) >= 5:
        a = np.array(qs)
        lines += ["", f"class/predicate terms with Qwen sd < 1: {len(qs)}, Pearson r Qwen-gemma "
                      f"{np.corrcoef(a[:, 0], a[:, 1])[0, 1]:.2f}"]
    (DQ / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    DQ.mkdir(parents=True, exist_ok=True)
    if cmd == "cache":
        C = cache()
        print(f"{len(C['cases'])} cases, {len(C['base_rows'])} base rows, {len(C['bases'])} bases")
        gemma_formula(C)
    elif cmd == "plan":
        sys.exit(cmd_plan())
    elif cmd == "ingest":
        cmd_ingest()
    else:
        C = cache()
        cases, _ = qwen_cases(C, results())
        write_report(C, cases, fa.Formula(cases).fit(cases))


if __name__ == "__main__":
    main()
