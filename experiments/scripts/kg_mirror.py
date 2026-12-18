#!/usr/bin/env python3
"""Local DBpedia mirror, grown from what the experiments already fetched (MIRROR_PLAN.md, 2026-11-11).

`build` (layer 0, no new requests): an on-disk pyoxigraph store `DATA/kg-mirror/store` from
- the slices `DATA/*/slices/*.ttl` (graph `urn:mirror:slice`);
- the cached raw SPARQL results (`kgcache.sqlite`, kind `raw`: whole rows with term types; graph `urn:mirror:raw`);
- the cached answer sets (kind `answers`: per-variable value sets, rows not aligned; graph `urn:mirror:answers`).
A result is an answer set of its query, so every binding satisfies each triple pattern of the query's top-level
BGP: a pattern whose variables are all bound in a row gives true triples (as of the fetch date). Only top-level
BGPs count (under Project / Distinct / Slice / OrderBy / Filter / Join / Extend, the left side of OPTIONAL and
MINUS); aggregates, UNION and property paths give nothing. An `answers` set has no rows, so only patterns with
one variable count, and only IRI values (a literal's datatype is not kept). Nothing here marks a star complete:
layer 0 is partial coverage (the `star` table of `DATA/kg-mirror/mirror.sqlite` stays empty).

`check` (validation): every cached answer set (latest result, no error) is computed again on the store and
compared with the live one (4 worker processes, 20 s per query; a LIMIT without ORDER BY is run without it,
and the live answers must be among the local ones), per variable: equal, local ⊂ live (missing in the mirror), or local has extra
values (drift, or a query the mirror answers differently). Counts by query role (gold of a level, a model's
query of a run, other: the stream's own queries) and by the predicates the query names. Writes
`DATA/kg-mirror/check.json` and `check-mismatches.jsonl`.

Usage (repo root): python experiments/scripts/kg_mirror.py build | check [--limit N] | repair-escapes
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sqlite3
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import pyoxigraph as ox
from rdflib import BNode, Literal, URIRef, Variable
from rdflib.plugins.sparql import prepareQuery
from rdflib.plugins.sparql.parserutils import CompValue

sys.path.insert(0, str(Path(__file__).parent))
from paths import DATA  # noqa: E402

OUT = DATA / "kg-mirror"
KGCACHE = DATA / "kgcache.sqlite"
GRAPH = {k: ox.NamedNode(f"urn:mirror:{k}") for k in ("slice", "raw", "answers")}
IRI_RE = re.compile(r"^https?://\S+$")
DESCEND = {"Project", "Distinct", "Reduced", "Slice", "OrderBy", "Filter", "Extend", "ToMultiSet"}


def top_patterns(query: str) -> list[tuple] | None:
    """The triple patterns of the query's top-level BGPs, or None when its results are no bindings of them."""
    try:
        algebra = prepareQuery(query).algebra
    except Exception:  # noqa: BLE001  unparsable for rdflib
        return None
    if algebra.name not in ("SelectQuery", "AskQuery"):
        return None
    out: list[tuple] = []

    def walk(node) -> bool:
        if not isinstance(node, CompValue):
            return True
        name = node.name
        if name == "BGP":
            out.extend(t for t in node.triples if all(isinstance(x, (URIRef, Literal, Variable, BNode)) for x in t))
            return True
        if name in ("Join",):
            return walk(node.p1) and walk(node.p2)
        if name in ("LeftJoin", "Minus"):
            return walk(node.p1)
        if name in DESCEND:
            return walk(node.p) if "p" in node else True
        if name == "values":
            return True
        return False  # Union, Group / AggregateJoin, Graph, Service, ...: not plain bindings
    return out if walk(algebra.p) else None


PN_LOCAL_ESC = re.compile(r"\\([_~.\-!$&'()*+,;=/?#@%])")


def unescape_local(iri: str) -> str:
    """An IRI from a prefixed name without its PN_LOCAL_ESC backslashes (SPARQL 1.1, 19.8)."""
    return PN_LOCAL_ESC.sub(r"\1", iri)


def to_ox(term, row: dict | None = None):
    """The pyoxigraph term, or None (unbound, a blank node, or an IRI pyoxigraph rejects, e.g. one with a '\\')."""
    try:
        return _to_ox(term, row)
    except ValueError:
        return None


def _to_ox(term, row: dict | None = None):
    if isinstance(term, Variable):
        b = row.get(str(term)) if row else None
        if b is None:
            return None
        if b["type"] == "uri":
            return ox.NamedNode(b["value"])
        if b["type"] in ("literal", "typed-literal"):
            if "xml:lang" in b:
                return ox.Literal(b["value"], language=b["xml:lang"])
            return ox.Literal(b["value"], datatype=ox.NamedNode(b["datatype"])) if "datatype" in b else ox.Literal(b["value"])
        return None  # a blank node
    if isinstance(term, URIRef):
        # rdflib keeps a prefixed name's escapes (`dbr:Realism_\(arts\)` -> `.../Realism_\(arts\)`); SPARQL drops
        # them. Fixed 2026-11-13: before, pyoxigraph rejected such an IRI and the pattern was silently lost.
        return ox.NamedNode(unescape_local(str(term)))
    if isinstance(term, Literal):
        if term.language:
            return ox.Literal(str(term), language=term.language)
        return ox.Literal(str(term), datatype=ox.NamedNode(str(term.datatype))) if term.datatype else ox.Literal(str(term))
    return None


def quads_from_rows(patterns: list[tuple], rows: list[dict], graph) -> list:
    out = []
    for row in rows:
        for s, p, o in patterns:
            t = (to_ox(s, row), to_ox(p, row), to_ox(o, row))
            if None not in t and isinstance(t[0], ox.NamedNode) and isinstance(t[1], ox.NamedNode):
                out.append(ox.Quad(*t, graph))
    return out


def quads_from_columns(patterns: list[tuple], columns: dict, graph) -> list:
    out = []
    for s, p, o in patterns:
        vs = [x for x in (s, p, o) if isinstance(x, Variable)]
        if len(vs) != 1 or isinstance(p, Variable):
            continue
        v = str(vs[0])
        for value in columns.get(v, []):
            if not IRI_RE.match(value):
                continue  # a literal: its datatype is not kept
            row = {v: {"type": "uri", "value": value}}
            t = (to_ox(s, row), to_ox(p, row), to_ox(o, row))
            if None not in t:
                out.append(ox.Quad(*t, graph))
    return out


def latest_results(kind: str):
    """(query text, decoded result) of the cache's latest non-stale result without error, per query."""
    con = sqlite3.connect(f"file:{KGCACHE}?mode=ro", uri=True)
    sql = """SELECT q.text, r.z FROM query q JOIN result r ON r.query = q.id
             WHERE q.kind = ? AND r.error IS NULL AND r.stale = 0
             AND r.id = (SELECT MAX(id) FROM result r2 WHERE r2.query = q.id AND r2.stale = 0)"""
    for text, z in con.execute(sql, (kind,)):
        yield text, json.loads(zlib.decompress(z))


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    store = ox.Store(str(OUT / "store"))
    db = sqlite3.connect(OUT / "mirror.sqlite")
    db.executescript("""CREATE TABLE IF NOT EXISTS ingest (source TEXT PRIMARY KEY, quads INTEGER, at TEXT);
                        CREATE TABLE IF NOT EXISTS star (entity TEXT, predicates TEXT, fetched TEXT, source TEXT,
                                                         PRIMARY KEY (entity, predicates));""")
    done = {s for (s,) in db.execute("SELECT source FROM ingest")}
    now = time.strftime("%Y-%m-%dT%H:%M:%S")

    def record(source: str, n: int) -> None:
        db.execute("INSERT OR REPLACE INTO ingest VALUES (?, ?, ?)", (source, n, now))
        db.commit()

    n_slice = 0
    for f in sorted(glob.glob(str(DATA / "*" / "slices" / "*.ttl"))):
        if f in done:
            continue
        quads = [ox.Quad(t.subject, t.predicate, t.object, GRAPH["slice"])
                 for t in ox.parse(path=f, format=ox.RdfFormat.TURTLE)]
        store.bulk_extend(quads)
        record(f, len(quads))
        n_slice += len(quads)
    print(f"slices: {n_slice:,} quads", flush=True)
    for kind in ("raw", "answers"):
        if f"kgcache:{kind}" in done:
            continue
        total = queries = usable = 0
        batch: list = []
        for text, result in latest_results(kind):
            queries += 1
            patterns = top_patterns(text)
            if not patterns:
                continue
            if kind == "raw":
                rows = (result.get("results") or {}).get("bindings") or []
                quads = quads_from_rows(patterns, rows, GRAPH["raw"])
            else:
                quads = quads_from_columns(patterns, result.get("columns") or {}, GRAPH["answers"])
            usable += bool(quads)
            batch += quads
            if len(batch) > 200_000:
                store.bulk_extend(batch)
                total += len(batch)
                batch = []
            if queries % 10000 == 0:
                print(f"  {kind}: {queries:,} queries, {usable:,} usable, {total + len(batch):,} quads", flush=True)
        store.bulk_extend(batch)
        total += len(batch)
        record(f"kgcache:{kind}", total)
        print(f"kgcache {kind}: {queries:,} queries, {usable:,} gave triples, {total:,} quads", flush=True)
    store.flush()
    distinct = next(iter(store.query("SELECT (COUNT(*) AS ?n) { SELECT DISTINCT ?s ?p ?o { GRAPH ?g { ?s ?p ?o } } }")))["n"]
    print(f"store: {len(store):,} quads, {int(distinct.value):,} distinct triples")


def repair_escapes() -> None:
    """Layer 0 again for the cached queries with a PN_LOCAL_ESC (`dbr:Realism_\\(arts\\)`), whose patterns `build`
    lost before the 2026-11-13 fix (33 `answers` queries, 9 entities). Adds quads only (the store is a set)."""
    store = ox.Store(str(OUT / "store"))
    for kind in ("raw", "answers"):
        queries = quads = 0
        for text, result in latest_results(kind):
            if "\\" not in text or not PN_LOCAL_ESC.search(text):
                continue
            patterns = top_patterns(text)
            if not patterns:
                continue
            if kind == "raw":
                rows = (result.get("results") or {}).get("bindings") or []
                batch = quads_from_rows(patterns, rows, GRAPH["raw"])
            else:
                batch = quads_from_columns(patterns, result.get("columns") or {}, GRAPH["answers"])
            store.bulk_extend(batch)
            queries += bool(batch)
            quads += len(batch)
        print(f"repair-escapes {kind}: {queries} queries gave {quads:,} quads", flush=True)
    store.flush()


# --- check ---------------------------------------------------------------------------------------

def roles() -> dict[str, str]:
    """Canonical query text -> its role: the gold query of a level, or a model's query of a run (each distinct
    text canonicalized once, on all cores: `canonical` takes ~20 ms)."""
    from concurrent.futures import ProcessPoolExecutor
    from sparql_common.sparql_canon import canonical
    texts: dict[str, str] = {}
    for f in glob.glob(str(DATA / "*" / "levels.jsonl")):
        for line in open(f):
            r = json.loads(line)
            for k in ("query", "limited_query"):
                if r.get(k):
                    texts.setdefault(r[k], "gold")
    for f in glob.glob(str(DATA / "*" / "kg-*" / "levels.jsonl")) + glob.glob(str(DATA / "*" / "*" / "kg-*" / "levels.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r.get("prepared_query"):
                texts.setdefault(r["prepared_query"], "model")
    with ProcessPoolExecutor() as pool:
        canon = list(pool.map(canonical, texts, chunksize=200))
    out: dict[str, str] = {}
    for c, role in zip(canon, texts.values()):
        if c:
            out.setdefault(c, role)
    return out


def local_columns(store, text: str) -> dict[str, list[str]]:
    res = store.query(text, use_default_graph_as_union=True)
    if isinstance(res, bool):
        return {"__ask__": [str(res).lower()]}
    names = [v.value for v in res.variables]
    cols: dict[str, set] = {v: set() for v in names}
    for sol in res:
        for v in names:
            t = sol[v]
            if t is not None:
                cols[v].add(t.value)
    return {v: sorted(s) for v, s in cols.items()}


LIMIT_RE = re.compile(r"\s+LIMIT\s+\d+(\s+OFFSET\s+\d+)?\s*$", re.IGNORECASE)
TIMEOUT = 20.0  # seconds per local query; pyoxigraph has no timeout of its own


def _worker(conn) -> None:
    store = ox.Store.read_only(str(OUT / "store"))
    while True:
        text = conn.recv()
        try:
            conn.send(("ok", local_columns(store, text)))
        except Exception as exc:  # noqa: BLE001  a query the local engine rejects (Virtuoso extensions, ...)
            conn.send(("error", str(exc)[:200]))


class Workers:
    """Local queries in `n` worker processes, each killed and restarted when a query exceeds `TIMEOUT`."""

    def __init__(self, n: int):
        import multiprocessing as mp
        self.mp = mp
        self.slots = [self._spawn() for _ in range(n)]

    def _spawn(self):
        parent, child = self.mp.Pipe()
        proc = self.mp.Process(target=_worker, args=(child,), daemon=True)
        proc.start()
        return {"proc": proc, "conn": parent, "job": None, "t": 0.0}

    def run(self, jobs):
        """Yield (job, status, value) for every job (any order); status ok / error / timeout."""
        from multiprocessing.connection import wait
        jobs = iter(jobs)
        pending = True
        while True:
            for i, slot in enumerate(self.slots):
                if slot["job"] is None and pending:
                    job = next(jobs, None)
                    if job is None:
                        pending = False
                        continue
                    slot.update(job=job, t=time.monotonic())
                    slot["conn"].send(job[0])
            busy = [s for s in self.slots if s["job"] is not None]
            if not busy:
                return
            ready = wait([s["conn"] for s in busy], timeout=1.0)
            for slot in busy:
                if slot["conn"] in ready:
                    status, value = slot["conn"].recv()
                    yield slot["job"], status, value
                    slot["job"] = None
                elif time.monotonic() - slot["t"] > TIMEOUT:
                    yield slot["job"], "timeout", None
                    slot["proc"].kill()
                    self.slots[self.slots.index(slot)] = self._spawn()


def check(limit: int | None) -> None:
    cached = OUT / "roles.json"  # the role map, kept: computing it takes minutes
    if cached.exists():
        role = json.loads(cached.read_text())
    else:
        role = roles()
        cached.write_text(json.dumps(role))
    print(f"roles known for {len(role):,} canonical queries", flush=True)
    stats: dict[str, Counter] = defaultdict(Counter)
    by_pred: dict[str, Counter] = defaultdict(Counter)
    mism = open(OUT / "check-mismatches.jsonl", "w")
    t0 = time.monotonic()
    # A LIMIT without ORDER BY may return any subset: run it locally without the LIMIT and ask whether the live
    # answers are among the local ones ("equal" then means: consistent). With ORDER BY the top k is compared as is
    # (ties may differ: verdicts of such queries are counted under their own role suffix " (top-k)").
    def local_text(text: str) -> tuple[str, str]:
        if re.search(r"ORDER\s+BY", text, re.I):
            return text, "top-k" if LIMIT_RE.search(text) else "plain"
        stripped = LIMIT_RE.sub("", text)
        return stripped, "subset" if stripped != text else "plain"

    jobs = ((local_text(text)[0], text, result) for i, (text, result) in enumerate(latest_results("answers"))
            if not limit or i < limit)
    for i, ((_, text, result), status, value) in enumerate(Workers(4).run(jobs)):
        mode = local_text(text)[1]
        r = role.get(text, "other") + (" (top-k)" if mode == "top-k" else "")
        if status != "ok":
            verdict = "local " + status
        else:
            live = {v: set(vals) for v, vals in (result.get("columns") or {}).items()}
            local = {v: set(vals) for v, vals in value.items()}
            common = set(live) & set(local)
            if not common:
                verdict = "no common column"
            elif mode == "subset":
                verdict = "equal" if all(live[v] <= local[v] for v in common) else "missing locally"
            elif all(local[v] == live[v] for v in common):
                verdict = "equal"
            elif all(local[v] <= live[v] for v in common):
                verdict = "missing locally"
            else:
                verdict = "extra locally"
        stats[r][verdict] += 1
        for p in set(re.findall(r"<(http://dbpedia\.org/(?:ontology|property)/[^>]+)>", text)):
            by_pred[p.rsplit("/", 1)[-1]][verdict] += 1
        if verdict != "equal":
            rec = {"role": r, "query": text, "verdict": verdict}
            if status == "ok":
                rec.update(live={v: len(live[v]) for v in common}, local={v: len(local[v]) for v in common})
            elif status == "error":
                rec["error"] = value
            mism.write(json.dumps(rec) + "\n")
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1:,} queries, {time.monotonic() - t0:.0f} s: "
                  + "; ".join(f"{k} {dict(c)}" for k, c in stats.items()), flush=True)
    mism.close()
    out = {"roles": {k: dict(c) for k, c in stats.items()},
           "predicates": {p: dict(c) for p, c in sorted(by_pred.items(), key=lambda x: -sum(x[1].values()))}}
    (OUT / "check.json").write_text(json.dumps(out, indent=1))
    for k, c in stats.items():
        n = sum(c.values())
        print(f"{k:6} {n:7,} queries: " + ", ".join(f"{v} {m:,} ({m / n:.1%})" for v, m in c.most_common()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["build", "check", "repair-escapes"])
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.command == "repair-escapes":
        repair_escapes()
    else:
        build() if args.command == "build" else check(args.limit)


if __name__ == "__main__":
    main()
