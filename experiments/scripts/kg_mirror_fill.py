#!/usr/bin/env python3
"""Fill the local DBpedia mirror star by star from live DBpedia (MIRROR_PLAN.md step 3, 2026-11-12).

A star is an entity's outgoing triples, all of them except the bulky ones that no question reads
(`SKIP`: wiki links, abstracts, comments, sameAs, page ids, images, provenance), literals only without a
language or in English. Names and nicknames are kept: rdfs:label, foaf:name, foaf:nick, dbo:alias,
dbo:birthName, dbp:nickname, ... The incoming redirects come with the star (`REDIRECTS`, 2026-11-12):
`?r dbo:wikiPageRedirects <e>` and the English label of each redirect page, the main source of other names
("Einstein"). A fetched star is complete: the `star` table of `DATA/kg-mirror/mirror.sqlite` records it
(`predicates` = `out+redirects`), so a later local query can tell "absent" from "not fetched". Triples go to
the store's graph `urn:mirror:star`.

`seed` fills the queue (`queue` table: entity, priority, reason) from what the experiments use:
1. the answers (gold) and the named IRIs of classes-1b, the set of the current analysis;
2. the same for every other set in DATA;
3. what the mirror check (`kg_mirror.py check`) found missing: the live answers and the named IRIs of the
   queries with the verdict "missing locally".
An entity keeps its best priority; entities with a star already are not queued again.

`run` fetches the queue in priority order, 50 entities per request (`VALUES`), 3 s apart, with retries; a
truncated answer (10 000 rows) is split in halves down to one entity, whose star is then paged. Stop it at any
time (Ctrl-C, kill): the batch in flight is fetched again on the next start. Log: one line per batch.

Usage (repo root): python experiments/scripts/kg_mirror_fill.py seed
                   python experiments/scripts/kg_mirror_fill.py run [--limit N] [--delay 3]
"""
from __future__ import annotations

import http.client
import argparse
import glob
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

import pyoxigraph as ox

sys.path.insert(0, str(Path(__file__).parent))
from compare_results import ENDPOINT  # noqa: E402
from paths import DATA  # noqa: E402

OUT = DATA / "kg-mirror"
GRAPH = ox.NamedNode("urn:mirror:star")
BATCH = 50
ROW_LIMIT = 10000  # DBpedia's maximum rows per answer
DBO, DBP = "http://dbpedia.org/ontology/", "http://dbpedia.org/property/"
SKIP = [DBO + "wikiPageWikiLink", DBO + "wikiPageExternalLink", DBO + "abstract", DBO + "wikiPageID",
        DBO + "wikiPageRevisionID", DBO + "wikiPageLength", DBO + "wikiPageRedirects", DBO + "wikiPageDisambiguates",
        DBO + "thumbnail", DBP + "wikiPageUsesTemplate", DBP + "caption", DBP + "image",
        "http://www.w3.org/2000/01/rdf-schema#comment", "http://www.w3.org/2002/07/owl#sameAs",
        "http://www.w3.org/ns/prov#wasDerivedFrom", "http://xmlns.com/foaf/0.1/isPrimaryTopicOf",
        "http://xmlns.com/foaf/0.1/depiction", "http://purl.org/dc/terms/subject"]
STAR = """SELECT ?s ?p ?o WHERE {{
  VALUES ?s {{ {values} }}
  ?s ?p ?o .
  FILTER(?p NOT IN ({skip}))
  FILTER(!isLiteral(?o) || lang(?o) = "" || langMatches(lang(?o), "en"))
}}{page}"""
# Incoming redirects: the main source of other names ("Einstein" -> Albert_Einstein), with the redirect pages' labels.
REDIRECTS = """SELECT ?s ?p ?o WHERE {{
  VALUES ?e {{ {values} }}
  {{ ?s <http://dbpedia.org/ontology/wikiPageRedirects> ?e . BIND(<http://dbpedia.org/ontology/wikiPageRedirects> AS ?p) BIND(?e AS ?o) }}
  UNION
  {{ ?s <http://dbpedia.org/ontology/wikiPageRedirects> ?e . ?s <http://www.w3.org/2000/01/rdf-schema#label> ?o .
     BIND(<http://www.w3.org/2000/01/rdf-schema#label> AS ?p) FILTER(langMatches(lang(?o), "en")) }}
}}{page}"""
IRI_RE = re.compile(r"<(http://dbpedia\.org/resource/[^>\s]+)>")
DBR = "http://dbpedia.org/resource/"
RETRY_PRIORITY = 1_000_000  # entities whose star came back empty or partial: retried after everything else
GIVEN_UP_PRIORITY = 2_000_000  # partial twice: left in the queue, not fetched again by `run`
POOL_PRIORITY = 10  # seed-pool: base k of the pool sample gets priority 10 + k (after 1-3)
# a prefixed `dbr:` name (PN_LOCAL, SPARQL 1.1 19.8: escapes `\(`, %XX, inner dots); added 2026-11-13 -- before,
# only <...> IRIs were taken from queries, so a constant written `dbr:Realism_\(arts\)` (or any dbr: name) was missed
_ESC = r"\\[_~.\-!$&'()*+,;=/?#@%]"
_PN = rf"(?:[\w:\-]|%[0-9A-Fa-f]{{2}}|{_ESC})"
DBR_PREFIXED_RE = re.compile(rf"(?<![\w:/])dbr:((?:{_PN}|\.(?={_PN}))+)")


def query_entities(text: str) -> set[str]:
    """The dbr: entities a query names, as full IRIs (<...> or prefixed, escapes removed)."""
    return set(IRI_RE.findall(text)) | {DBR + re.sub(_ESC, lambda m: m.group(0)[1], local)
                                        for local in DBR_PREFIXED_RE.findall(text)}


def connect() -> sqlite3.Connection:
    OUT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(OUT / "mirror.sqlite", timeout=120)  # seed-pool writes beside a running `run`
    db.executescript("""
        CREATE TABLE IF NOT EXISTS star (entity TEXT, predicates TEXT, fetched TEXT, source TEXT,
                                         PRIMARY KEY (entity, predicates));
        CREATE TABLE IF NOT EXISTS queue (entity TEXT PRIMARY KEY, priority INTEGER, reason TEXT, added TEXT);
        CREATE INDEX IF NOT EXISTS queue_priority ON queue (priority);""")
    return db


# --- seed ----------------------------------------------------------------------------------------

def set_entities(levels: Path) -> set[str]:
    out: set[str] = set()
    for line in levels.open():
        r = json.loads(line)
        out.update(x for x in r.get("gold") or [] if x.startswith(DBR))
        for k in ("query", "limited_query"):
            out.update(query_entities(r.get(k) or ""))
    return out


def missing_entities() -> set[str]:
    path = OUT / "check-mismatches.jsonl"
    if not path.exists():
        return set()
    queries = [json.loads(line)["query"] for line in path.open()
               if '"verdict": "missing locally"' in line]
    out: set[str] = set()
    con = sqlite3.connect(f"file:{DATA / 'kgcache.sqlite'}?mode=ro", uri=True)
    # the UNIQUE (endpoint, kind, hash) index needs the endpoint first
    endpoint = con.execute("SELECT id FROM endpoint WHERE url = ?", (ENDPOINT,)).fetchone()[0]
    for q in queries:
        out.update(query_entities(q))
        # by the indexed (endpoint, kind, hash): the sha256 of the text, as sparql_common.kgcache keys it
        row = con.execute("""SELECT r.z FROM query q JOIN result r ON r.query = q.id
                             WHERE q.endpoint = ? AND q.kind = 'answers' AND q.hash = ?
                             ORDER BY r.id DESC LIMIT 1""", (endpoint, hashlib.sha256(q.encode()).hexdigest())).fetchone()
        if row:
            for values in (json.loads(zlib.decompress(row[0])).get("columns") or {}).values():
                out.update(v for v in values if v.startswith(DBR))
    return out


#: seed-gaps (2026-11-22: bring every check category to its target): queue priority per check role, the
#: categories furthest from their target first (stream 99.5%, models 98%; top-k last: mostly ties, not gaps).
GAP_PRIORITY = {"other": 4, "model": 5, "gold": 6, "other (top-k)": 7, "model (top-k)": 8, "gold (top-k)": 9}


def seed_gaps(db: sqlite3.Connection) -> None:
    """Queue the entities of the check's "missing locally" queries (named IRIs and live answers) by role."""
    have = {e for (e,) in db.execute("SELECT entity FROM star")}
    queued = {e for (e,) in db.execute("SELECT entity FROM queue")}
    con = sqlite3.connect(f"file:{DATA / 'kgcache.sqlite'}?mode=ro", uri=True)
    endpoint = con.execute("SELECT id FROM endpoint WHERE url = ?", (ENDPOINT,)).fetchone()[0]
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    per_role: dict[str, list] = {}
    for line in (OUT / "check-mismatches.jsonl").open():
        rec = json.loads(line)
        if rec["verdict"] != "missing locally":
            continue
        ents = set(query_entities(rec["query"]))
        row = con.execute("""SELECT r.z FROM query q JOIN result r ON r.query = q.id
                             WHERE q.endpoint = ? AND q.kind = 'answers' AND q.hash = ?
                             ORDER BY r.id DESC LIMIT 1""",
                          (endpoint, hashlib.sha256(rec["query"].encode()).hexdigest())).fetchone()
        if row:
            for values in (json.loads(zlib.decompress(row[0])).get("columns") or {}).values():
                ents.update(v for v in values if v.startswith(DBR))
        per_role.setdefault(rec["role"], []).append({e for e in ents if e not in have and " " not in e})
    for role, sets in sorted(per_role.items(), key=lambda t: GAP_PRIORITY.get(t[0], 10)):
        prio = GAP_PRIORITY.get(role, 10)
        ents = set().union(*sets)
        db.executemany("""INSERT INTO queue VALUES (?, ?, ?, ?) ON CONFLICT(entity)
                          DO UPDATE SET priority = MIN(priority, excluded.priority)""",
                       [(e, prio, f"gap: {role}", now) for e in ents])
        db.commit()
        print(f"priority {prio} ({role}): {len(sets):,} missing queries, {sum(1 for x in sets if x):,} with an "
              f"entity not fetched yet ({len(ents):,} entities, {len(ents & queued):,} already queued); "
              f"{sum(1 for x in sets if not x):,} with every star present (not a gap of stars)")
    print("queue:", dict(db.execute("SELECT priority, COUNT(*) FROM queue GROUP BY priority").fetchall()))


def seed(db: sqlite3.Connection) -> None:
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    have = {e for (e,) in db.execute("SELECT entity FROM star")}
    tiers = [(1, "classes-1b", set_entities(DATA / "classes-1b" / "levels.jsonl"))]
    others: set[str] = set()
    for f in glob.glob(str(DATA / "*" / "levels.jsonl")):
        if Path(f).parent.name != "classes-1b":
            others |= set_entities(Path(f))
    tiers += [(2, "other sets", others), (3, "check: missing locally", missing_entities())]
    for prio, reason, ents in tiers:
        ents = {e for e in ents if e not in have and " " not in e}
        db.executemany("""INSERT INTO queue VALUES (?, ?, ?, ?) ON CONFLICT(entity)
                          DO UPDATE SET priority = MIN(priority, excluded.priority)""",
                       [(e, prio, reason, now) for e in ents])
        db.commit()
        print(f"priority {prio} ({reason}): {len(ents):,} entities")
    print("queue:", dict(db.execute("SELECT priority, COUNT(*) FROM queue GROUP BY priority").fetchall()))


def seed_pool(db: sqlite3.Connection, bases: Path, delay: float) -> None:
    """After the queue (2026-11-14): the persons of pool bases (`kg_pool_sample.py` order, `P=O` lines), one
    priority per base (POOL_PRIORITY + rank), so bases are completed one after another, behind priorities 1-3.
    Persons: `?s dbo:P dbr:O . ?s a dbo:Person` (the stream's base gold, --answer-class Person), live; the stars
    already fetched are not queued. Resumable: `pool_base` records each base (rank, persons, queued)."""
    db.execute("""CREATE TABLE IF NOT EXISTS pool_base (rank INTEGER PRIMARY KEY, base TEXT UNIQUE, persons INTEGER,
                                                        queued INTEGER, fetched TEXT)""")
    have = {e for (e,) in db.execute("SELECT entity FROM star")}
    done = {b for (b,) in db.execute("SELECT base FROM pool_base")}
    lines = [x.strip() for x in bases.open() if "=" in x]
    for rank, base in enumerate(lines):
        if base in done:
            continue
        pred, obj = base.split("=", 1)
        p = "http://dbpedia.org/ontology/" + pred.removeprefix("dbo:")
        o = DBR + obj.removeprefix("dbr:")
        try:
            rows = select(f"SELECT DISTINCT ?s WHERE {{ ?s <{p}> <{o}> . ?s a <http://dbpedia.org/ontology/Person> }}",
                          delay)
        except PartialResult:
            print(f"  {base}: partial person list, skipped", flush=True)
            continue
        persons = {r["s"]["value"] for r in rows if r["s"]["type"] == "uri"}
        ents = [e for e in persons if e not in have and " " not in e]
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        db.executemany("""INSERT INTO queue VALUES (?, ?, ?, ?) ON CONFLICT(entity)
                          DO UPDATE SET priority = MIN(priority, excluded.priority)""",
                       [(e, POOL_PRIORITY + rank, f"pool {base}", now) for e in ents])
        db.execute("INSERT INTO pool_base VALUES (?, ?, ?, ?, ?)", (rank, base, len(persons), len(ents), now))
        db.commit()
        if rank % 50 == 0:
            print(f"{now} pool base {rank + 1:,} / {len(lines):,}: {base}, {len(persons)} persons, {len(ents)} queued",
                  flush=True)
    print("pool:", db.execute("SELECT COUNT(*), SUM(persons), SUM(queued) FROM pool_base").fetchone(), flush=True)


# --- run -----------------------------------------------------------------------------------------

class PartialResult(Exception):
    """Virtuoso's anytime query: HTTP 200 with the rows found before its time limit, flagged only by the
    X-SQL-State header (found 2026-11-14: ~1,900 stars stored as complete with 2 of 108 triples)."""


PAUSE_FILE = OUT / "PAUSE"  # dbpedia_watch.sh creates it while DBpedia errors pile up (2026-11-16)


def log_request(outcome: str) -> None:
    """The shared DBpedia attempt log of compare_results.log_request (read by dbpedia_watch.sh)."""
    try:
        with (OUT.parent / "dbpedia-requests.log").open("a") as f:
            f.write(f"{time.time():.0f} {os.getpid()} {ENDPOINT} {outcome}\n")
    except OSError:
        pass


def select(query: str, delay: float, partial_tries: int = 3) -> list[dict]:
    partial = 0
    for attempt in range(10):
        if PAUSE_FILE.exists():
            print(f"  paused by {PAUSE_FILE} ({time.strftime('%Y-%m-%d %H:%M:%S')})", file=sys.stderr, flush=True)
            while PAUSE_FILE.exists():
                time.sleep(30)
            print(f"  resumed ({time.strftime('%Y-%m-%d %H:%M:%S')})", file=sys.stderr, flush=True)
        time.sleep(delay)
        req = urllib.request.Request(ENDPOINT + "?" + urllib.parse.urlencode({"query": query}),
                                     headers={"Accept": "application/sparql-results+json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                state = r.headers.get("X-SQL-State")
                rows = json.load(r)["results"]["bindings"]
            log_request("ok")
            if state:
                partial += 1
                print(f"  partial result {partial} (X-SQL-State {state}: {r.headers.get('X-SQL-Message', '')[:80]})",
                      file=sys.stderr, flush=True)
                if partial >= partial_tries:
                    raise PartialResult(state)
                time.sleep(30 * partial)
                continue
            return rows
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
            log_request("err " + str(exc).replace("\n", " ")[:80])
            print(f"  retry {attempt + 1}: {exc}", file=sys.stderr, flush=True)
            time.sleep(min(30 * (attempt + 1), 300))
    raise RuntimeError("DBpedia unreachable")


def term(b: dict):
    if b["type"] == "uri":
        return ox.NamedNode(b["value"])
    if b["type"] in ("literal", "typed-literal"):
        if "xml:lang" in b:
            return ox.Literal(b["value"], language=b["xml:lang"])
        return ox.Literal(b["value"], datatype=ox.NamedNode(b["datatype"])) if "datatype" in b else ox.Literal(b["value"])
    return None  # a blank node


def star_query(entities: list[str], page: str = "", template: str = STAR) -> str:
    return template.format(values=" ".join(f"<{e}>" for e in entities), skip=", ".join(f"<{p}>" for p in SKIP), page=page)


def fetch(entities: list[str], delay: float, template: str = STAR) -> tuple[list[dict], list[str]]:
    """(all rows of `template` for `entities`, the entities given up): a truncated answer (row limit) or a partial
    one (time limit) is split; a single entity's rows are paged; a single entity still partial is given up."""
    try:
        rows = select(star_query(entities, template=template), delay)
        if len(rows) < ROW_LIMIT:
            return rows, []
    except PartialResult:
        if len(entities) == 1:
            return [], entities
    if len(entities) > 1:
        half = len(entities) // 2
        (r1, g1), (r2, g2) = fetch(entities[:half], delay, template), fetch(entities[half:], delay, template)
        return r1 + r2, g1 + g2
    out, offset = [], 0
    try:
        while True:
            page = select(star_query(entities, f" ORDER BY ?s ?p ?o LIMIT {ROW_LIMIT} OFFSET {offset}", template), delay)
            out += page
            if len(page) < ROW_LIMIT:
                return out, []
            offset += ROW_LIMIT
    except PartialResult:
        return [], entities


def run(db: sqlite3.Connection, limit: int | None, delay: float) -> None:
    store = ox.Store(str(OUT / "store"))
    total_e = total_t = 0
    t0 = time.monotonic()
    left = db.execute("SELECT COUNT(*) FROM queue").fetchone()[0]
    print(f"queue: {left:,} entities ({time.strftime('%Y-%m-%d %H:%M:%S')})", flush=True)
    while not limit or total_e < limit:
        batch = [(e, p) for e, p in db.execute(
            "SELECT entity, priority FROM queue WHERE priority < ? ORDER BY priority, entity LIMIT ?",
            (GIVEN_UP_PRIORITY, BATCH))]
        if not batch:
            break
        entities = [e for e, _ in batch]
        t = time.monotonic()
        (rows, gave_up), (redirects, gave_up2) = fetch(entities, delay), fetch(entities, delay, REDIRECTS)
        # every entity has some out-triple (rdf:type, rdfs:label): none at all means a cut answer too
        found = {r["s"]["value"] for r in rows}
        prio = dict(batch)
        partial = set(gave_up) | set(gave_up2)
        # an empty star on the retry is accepted (an IRI DBpedia does not have, e.g. a model's misspelling)
        failed = partial | {e for e in entities if e not in found and prio[e] < RETRY_PRIORITY}
        if partial & {e for e in entities if prio[e] >= RETRY_PRIORITY}:
            db.executemany("UPDATE queue SET priority = ?, reason = 'partial twice' WHERE entity = ?",
                           [(GIVEN_UP_PRIORITY, e) for e in partial if prio[e] >= RETRY_PRIORITY])
            partial_twice = {e for e in partial if prio[e] >= RETRY_PRIORITY}
        else:
            partial_twice = set()
        rows = [r for r in rows + redirects if r["s"]["value"] not in failed
                and not (r["p"]["value"].endswith("wikiPageRedirects") and r["o"]["value"] in failed)]
        if failed - partial_twice:  # not starred: back to the end of the queue
            db.executemany("UPDATE queue SET priority = ?, reason = 'no or partial star' WHERE entity = ?",
                           [(RETRY_PRIORITY, e) for e in failed - partial_twice])
            print(f"  {len(failed)} entities without a full star, requeued at priority {RETRY_PRIORITY}",
                  file=sys.stderr, flush=True)
        entities = [e for e in entities if e not in failed]
        quads = []
        for r in rows:
            s, p, o = (term(r[k]) for k in ("s", "p", "o"))
            if s is not None and p is not None and o is not None:
                quads.append(ox.Quad(s, p, o, GRAPH))
        store.bulk_extend(quads)
        store.flush()
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        db.executemany("INSERT OR REPLACE INTO star VALUES (?, 'out+redirects', ?, 'live')", [(e, now) for e in entities])
        db.executemany("DELETE FROM queue WHERE entity = ?", [(e,) for e in entities])
        db.commit()
        total_e += len(entities)
        total_t += len(quads)
        left -= len(entities)
        rate = total_e / (time.monotonic() - t0)
        print(f"{now} p{batch[0][1]} +{len(entities)} entities, {len(quads):,} triples, {time.monotonic() - t:.1f} s; "
              f"total {total_e:,} / {total_t:,}; left {left:,}, ~{left / rate / 3600:.1f} h", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["seed", "run", "seed-pool", "seed-gaps"])
    ap.add_argument("--bases", type=Path, help="seed-pool: P=O lines in order (kg_pool_sample.py)")
    ap.add_argument("--limit", type=int, help="run: stop after this many entities")
    ap.add_argument("--delay", type=float, default=3.0, help="run: seconds between DBpedia requests")
    args = ap.parse_args()
    db = connect()
    if args.command == "seed-pool":
        seed_pool(db, args.bases, args.delay)
    elif args.command == "seed-gaps":
        seed_gaps(db)
    else:
        seed(db) if args.command == "seed" else run(db, args.limit, args.delay)


if __name__ == "__main__":
    main()
