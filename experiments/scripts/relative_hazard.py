#!/usr/bin/env python3
"""Relative hazard of the last mutation under the same starting condition (2026-11-10).

Starting condition (a "unit"): a solved base question (one-step mutants:
the last mutation is the only one) or a solved one-step mutant A (two-step
mutants A+B of a pairs run: the last mutation is B, `parent` = A). Within a
unit every kind of last mutation appears at most once (pairs: averaged if
more), so kinds are compared on the same units:

    RR(k) = h(k) / h(ref),  h = failed / asked on the units having both k and ref.

The reference `ref` (RR = 1) is the kind that makes the computation most
precise: the smallest mean SE of log RR(k) over the other kinds k (delta
method on the common units, counts + 0.5: a reference with few failures or
few common units is penalised), among the kinds with at least `--min-n`
units that share units with the most other kinds. RR and its CI use
h = (failed + 0.5) / (asked + 1) (Haldane), so a kind with no failures stays
finite: RR = (f_k + 0.5) / (f_ref + 0.5); "—" when neither failed. 95% CI:
bootstrap percentiles (2000 resamples) resampling base queries (a pairs
unit is clustered in its base query).

Kinds are named by the last step; a two-step kind is "B | A" in the table
of a pairs run only when `--by-first` is given, else B is pooled over all
first steps A (the unit still fixes A: RR compares B's on the same A).

Exclusions (`anomaly`; default on, `--raw` off), the features and anomalies
found in classes-1/1b/2: inverse (`fixed: subject`) bases, almaMater bases,
awkward IRIs (base or added), base or added values outside the predicate's
DBpedia range (resource_types.py: "born in Guatemala national football team",
"citizens of Americans", awards that are conferences), untyped values of person-valued predicates and
list pages ("married to Divorce", 2026-11-11), Place on stateOfOrigin
/ country, Superlative / Date on activeYearsStartYear / EndYear ("most
recent year" read as the other one), the uniform-1-v4-pairs ambiguities,
country-valued Location steps (a resource some Place mutant adds or typed
dbo:Country), the Occupation:at + Occupation:elsewhere pair ("are X" read as
a class next to "occupation listed"). A base-level reason drops the whole
starting condition. Not excluded: untyped noise values ("are paintings"),
model errors (missing `a dbo:Person`, `!=` for negation, unbound sort key).
The stopped 368-slice run classes-1/...-all and the classes-1 T = 0.5 runs (2026-11-11) are skipped by default. Kinds with fewer than `--min-n` units
against the reference are left out of the reference choice and marked in the table.

Usage: relative_hazard.py [<run dir rel. to DATA> ...] [--batch B] [--raw] [--by-first] [--min-n 30] [--json OUT]
       (no runs: every classes-* and uniform-1-v4* run of the gemma batch, DATA/<set>/kg-*;
        --batch strata-1: the runs of DATA/strata-1/<set>/kg-* instead, never both: batches are counted apart.
        A run's questions are those of DATA/<set>, <set> = the run's parent directory name.)
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from classes_compare import awkward, resources
from paths import DATA
from uniform_pairs_hazard import ambiguous

EXCLUDED_PLACE = ("stateOfOrigin", "country")


def kind(step: dict) -> str:
    return f"{step['name'].replace('Condition', '')}:{step['kind']}"


def countries_of(datasets) -> set[str]:
    out = set()
    for ds in datasets:
        rows = [json.loads(x) for x in (DATA / ds / "levels.jsonl").open()]
        bq = {r["base_id"]: r["query"] for r in rows if not r["chain"]}
        for r in rows:
            if r["chain"] and r["chain"][-1]["name"] == "PlaceCondition" and r["base_id"] in bq:
                out |= resources(r.get("limited_query") or r["query"]) - resources(bq[r["base_id"]])
    return out


class Types:
    """resource-types.json (resource_types.py): dbo classes of the named resources, predicate ranges."""

    def __init__(self) -> None:
        path = DATA / "resource-types.json"
        d = json.loads(path.read_text()) if path.exists() else {"types": {}, "range": {}, "superclasses": {}}
        self.types, self.range, self.sup = d["types"], d["range"], d.get("superclasses", {})
        # every dbo: property's range, from the ontology axioms (data/dbpedia-2022.12/ontology.nt, fetched from
        # live DBpedia 2026-11-11): resource-types.json has the 46 base predicates' ranges only
        self.onto_range: dict[str, str] = {}
        onto = DATA / "dbpedia-2022.12" / "ontology.nt"
        for line in onto.open() if onto.exists() else []:
            s, p, o = line.split(None, 2)
            if p == "<http://www.w3.org/2000/01/rdf-schema#range>" and s.startswith("<http://dbpedia.org/ontology/"):
                self.onto_range[s[1:-1].rsplit("/", 1)[-1]] = o.strip(" .\n")[1:-1].rsplit("/", 1)[-1]

    def classes(self, x: str) -> set[str]:
        ts = self.types.get(x, [])
        return set(ts) | {s for t in ts for s in self.sup.get(t, [])}

    def is_country(self, x: str) -> bool:
        return "Country" in self.classes(x)

    def noise(self, value: str, pred: str) -> bool:
        """A value that is no entity of the predicate's kind (2026-11-11): an untyped value of a person-valued
        predicate ("married to Divorce", "spouse: Birth_name", "parent: Shri"; people are typed dbo:Person in
        DBpedia), or a list page ("List_of_minor_Hebrew_Bible_figures")."""
        if value.rsplit("/", 1)[-1].startswith("List_of_"):
            return True
        rng = self.onto_range.get(pred)
        return (value in self.types and not self.classes(value) and rng is not None  # known and untyped, not unknown
                and (rng == "Person" or "Person" in self.sup.get(rng, [])))

    def fits(self, value: str, pred: str) -> bool:
        """False only for a typed value outside the predicate's range (DBpedia data noise). Lenient: a
        Place for any place-like range (hometown: Settlement, Norway), a SportsClub for SportsTeam."""
        rng, cs = self.range.get(pred), self.classes(value)
        if not rng or not cs or rng in cs:
            return True
        if "Place" in cs and (rng == "Place" or "Place" in self.sup.get(rng, [])):
            return True
        return rng == "SportsTeam" and "SportsClub" in cs


VALUE_STEPS = ("PlaceCondition", "LocationCondition", "OccupationCondition")
YEAR_PREDICATES = ("activeYearsStartYear", "activeYearsEndYear")


def anomaly(r: dict, base_query: str, countries: set[str], types: Types) -> str | None:
    """Why this row is left out (None: kept). Base-level reasons drop the whole starting condition."""
    pred = r["predicate"].split(":")[-1].rsplit("/", 1)[-1]
    if r.get("fixed") == "subject":
        return "inverse base"
    if pred == "almaMater":
        return "almaMater base"
    if awkward({"chain": [], "query": base_query}, base_query):
        return "awkward base IRI"
    if not all(types.fits(v, pred) for v in resources(base_query)):
        return "base value outside range"
    if any(types.noise(v, pred) for v in resources(base_query)):
        return "base value not an entity"
    if not r["chain"]:
        return None
    steps = [(s["name"], (s.get("predicate") or "").rsplit("/", 1)[-1]) for s in r["chain"]]  # Count, D2, Exact: none
    if any(n == "PlaceCondition" and p in EXCLUDED_PLACE for n, p in steps):
        return "Place on stateOfOrigin/country"
    if any(n in ("Superlative", "DateCondition") and p in YEAR_PREDICATES for n, p in steps):
        return "activeYears*Year wording"
    if awkward(r, base_query):
        return "awkward added IRI"
    if ambiguous(r):
        return "pairs ambiguity"
    added = resources(r.get("limited_query") or r["query"]) - resources(base_query)
    if any(n == "LocationCondition" for n, _ in steps) and any(x in countries or types.is_country(x) for x in added):
        return "country Location"
    value_preds = [p for n, p in steps if n in VALUE_STEPS]
    if value_preds and any(not any(types.fits(x, p) for p in value_preds) for x in added):
        return "added value outside range"
    if value_preds and any(all(types.noise(x, p) for p in value_preds) for x in added):
        return "added value not an entity"
    if sorted(kind(s) for s in r["chain"]) == ["Occupation:at", "Occupation:elsewhere"]:
        return "Occupation at + elsewhere wording"
    return None


def units(run: str, depth: int, raw: bool, by_first: bool, countries: set[str], types: Types, why: dict):
    """Rows (unit, cluster, kind, failed) for last mutations at this depth; `why` counts the exclusions."""
    rows = {r["id"]: r for r in map(json.loads, (DATA / Path(run).parent.name / "levels.jsonl").open())}
    res = {r["id"]: r for r in map(json.loads, (DATA / run / "levels.jsonl").open())}
    bq = {r["base_id"]: r["query"] for r in rows.values() if not r["chain"]}
    base_row = {r["base_id"]: i for i, r in rows.items() if not r["chain"]}
    reason = lambda i: None if raw else anomaly(rows[i], bq[rows[i]["base_id"]], countries, types)  # noqa: E731
    ok = lambda i: i in res and bool(res[i].get("solved")) and reason(i) is None  # noqa: E731
    out = []
    for i, r in rows.items():
        if len(r["chain"]) != depth or i not in res or r["base_id"] not in bq:
            continue
        if (w := reason(i)) is not None:
            why[w] = why.get(w, 0) + 1
            continue
        start = base_row.get(r["base_id"]) if depth == 1 else r.get("parent")
        if start is None or not ok(start):
            continue
        k = kind(r["chain"][-1])
        if by_first and depth == 2:
            k = f"{k} | {kind(r['chain'][0])}"
        out.append((start, r["base_id"], k, 0.0 if res[i].get("solved") else 1.0))
    return out


def analyse(name: str, data, min_n: int, rng) -> dict | None:
    if not data:
        return None
    unit_ix = {u: j for j, u in enumerate(sorted({d[0] for d in data}))}
    clus = sorted({d[1] for d in data})
    clus_ix = {c: j for j, c in enumerate(clus)}
    kinds = sorted({d[2] for d in data})
    k_ix = {k: j for j, k in enumerate(kinds)}
    X = np.full((len(unit_ix), len(kinds)), np.nan)
    acc = defaultdict(list)
    for u, c, k, f in data:
        acc[(unit_ix[u], k_ix[k])].append(f)
    for (u, k), fs in acc.items():
        X[u, k] = np.mean(fs)
    uc = np.zeros(len(unit_ix), int)
    for u, c, *_ in data:
        uc[unit_ix[u]] = clus_ix[c]
    B = 2000
    W = rng.multinomial(len(clus), np.full(len(clus), 1 / len(clus)), size=B)[:, uc].astype(float)  # B × units
    present = ~np.isnan(X)
    Xf = np.nan_to_num(X)

    def pair_stats(k: int, ref: int):
        m = present[:, k] & present[:, ref]
        n = int(m.sum())
        fk, fr = Xf[m, k].sum(), Xf[m, ref].sum()
        w = W[:, m]
        bn, bk, br = w.sum(1), w @ Xf[m, k], w @ Xf[m, ref]
        logs = np.log((bk + 0.5) / (bn + 1)) - np.log((br + 0.5) / (bn + 1))
        return n, fk, fr, logs

    crit = {}  # mean SE of log RR(k) against ref over all other kinds (delta method, Haldane-corrected counts)
    for r in range(len(kinds)):
        ses = []
        for k in range(len(kinds)):
            if k == r:
                continue
            m = present[:, k] & present[:, r]
            n = m.sum()
            if n == 0:
                continue
            fk, fr = Xf[m, k].sum(), Xf[m, r].sum()
            ses.append(np.sqrt(1 / (fk + .5) + 1 / (fr + .5) - 2 / (n + 1)))
        if present[:, r].sum() >= min_n and ses:
            crit[r] = (float(np.mean(ses)), len(ses))
    if not crit:  # no kind with min_n units yet (e.g. a run just started)
        print(f"\n{name}: no kind with {min_n}+ units, skipped")
        return {}
    most = max(c for _, c in crit.values())
    ref = min((r for r in crit if crit[r][1] == most), key=lambda r: crit[r][0])
    nxt = [f"{kinds[r]} {v:.2f}" for r, (v, c) in sorted(crit.items(), key=lambda x: x[1][0]) if r != ref and c == most]
    print(f"\n== {name}: {len(unit_ix)} starting conditions in {len(clus)} base queries; reference {kinds[ref]} "
          f"(mean SE of log RR {crit[ref][0]:.2f}; next: {', '.join(nxt[:3])})")
    print(f"   {'last mutation':40} {'n':>5} {'h':>6} {'h(ref)':>7} {'RR':>6} {'95% CI':>15}")
    rows = []
    out = {"units": len(unit_ix), "bases": len(clus), "reference": kinds[ref], "criterion": crit[ref][0], "kinds": []}
    for k in range(len(kinds)):  # every kind on all its units: hazard and its bootstrap SD (the JSON's "h_all", "sd_h")
        m = present[:, k]
        bh = (W[:, m] @ Xf[m, k]) / W[:, m].sum(1)
        out["kinds"].append({"kind": kinds[k], "n_all": int(m.sum()), "h_all": float(Xf[m, k].sum() / m.sum()),
                             "sd_h": float(np.std(bh))})
    by_kind = {d["kind"]: d for d in out["kinds"]}
    for k in range(len(kinds)):
        if k == ref:
            m = present[:, ref]
            rows.append((1.0, f"   {kinds[k]:40} {int(m.sum()):5} {Xf[m, k].sum() / m.sum():6.3f} {'':>7} {'1':>6} {'(reference)':>15}"))
            continue
        n, fk, fr, logs = pair_stats(k, ref)
        if n == 0:
            continue
        by_kind[kinds[k]].update(n=n, failed=int(round(fk)), failed_ref=int(round(fr)), h=fk / n, h_ref=fr / n,
                                 small=n < min_n)
        if fk + fr:
            by_kind[kinds[k]].update(rr=(fk + .5) / (fr + .5), sd_log=float(np.std(logs)),
                                     lo=float(np.exp(np.percentile(logs, 2.5))),
                                     hi=float(np.exp(np.percentile(logs, 97.5))))
        note = "" if n >= min_n else "  (n < min)"
        if fk + fr == 0:
            rows.append((1.0, f"   {kinds[k]:40} {n:5} {0:6.3f} {0:7.3f} {'—':>6} {'no failures':>15}{note}"))
            continue
        rr = (fk + .5) / (fr + .5)
        lo, hi = np.exp(np.percentile(logs, [2.5, 97.5]))
        rows.append((rr, f"   {kinds[k]:40} {n:5} {fk / n:6.3f} {fr / n:7.3f} {rr:6.2f} [{lo:5.2f},{hi:6.2f}]{note}"))
    for _, line in sorted(rows):
        print(line)
    by_kind[kinds[ref]].update(rr=1.0, is_ref=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--by-first", action="store_true")
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", help="a separate batch directory under DATA (e.g. strata-1)")
    ap.add_argument("--json", type=Path, help="also write every table here (relative_chart.py reads it)")
    args = ap.parse_args()
    runs = args.runs or sorted(str(p.relative_to(DATA)) for pat in ("classes-*/kg-*", "uniform-1-v4*/kg-*")
                               for p in (DATA / args.batch if args.batch else DATA).glob(pat) if (p / "levels.jsonl").exists()
                               and not str(p).endswith("classes-1/kg-gemma-4-26B-A4B-32K-MTP-2-t0-hints-v2-all")  # stopped 368-slice run
                               and "classes-1/kg-gemma-4-26B-A4B-32K-MTP-2-t05-" not in str(p))  # T = 0.5 runs: left out (2026-11-11)
    countries = set() if args.raw else countries_of(sorted({Path(r).parent.name for r in runs} | {"classes-1b"}))
    types = Types()
    results: list[dict] = []
    for run in runs:
        for depth in (1, 2):
            why: dict = {}
            data = units(run, depth, args.raw, args.by_first, countries, types, why)
            label = f"{run} — {'one step (start: base)' if depth == 1 else 'second step (start: base + first mutation)'}"
            res = analyse(label, data, args.min_n, np.random.default_rng(args.seed))
            if res:
                res.update(run=run, depth=depth, excluded=why)
                results.append(res)
            if data and why:
                print("   excluded mutants: " + ", ".join(f"{k} {v}" for k, v in sorted(why.items(), key=lambda x: -x[1])))
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
