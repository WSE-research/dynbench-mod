"""A cache of SPARQL endpoint answers for the experiments (CRUD, locked).

One SQLite file (standard library only), safe for several processes (WAL,
a busy timeout, short transactions) and several threads (one connection
shared under a lock). It replaces the experiments' append-only JSONL caches,
one per writer process, which had to be kept apart because two processes
must not append to one file.

Key: (endpoint URL, kind, query text). The text is the query's canonical form
(`sparql_canon.canonical`, 2026-11-11): two queries that differ only in
PREFIXes, abbreviations, whitespace, BGP triple order or the names of
non-projected variables share one entry, and that form is what is stored.
Exceptions, keyed by the raw text: a query rdflib cannot parse, and every
result with an `error` (an endpoint's syntax error can depend on the surface
form). `get` looks up the raw text first (an exact match: an error, or an entry
written before 2026-11-11 that `normalize()` has not moved yet), then the
canonical form.
`normalize=False` keys the raw text only (the old behaviour).
`kind` keeps apart result shapes of the same query:
- `answers`: `compare_results.run`'s `{"error", "rows", "columns"}`;
- `raw`: an endpoint's SPARQL JSON result (`stream.CachingTransport`'s schema
  queries).

A query can have several results over time (DBpedia changes): each `put` of a
result that differs from the latest one adds a row with its `fetched` time;
the same result again only sets the latest row's `checked` time. `get`
returns the latest result that is not stale, or the latest as of a date.

Tables:
- `endpoint` (id, url) and `query` (id, endpoint, kind, hash, text): a query's
  text once;
- `result` (id, query, fetched, checked, error, rows, z = zlib JSON of the
  result, stale).

CRUD:
- create: `put(query, result)`;
- read: `get(query)`, `get(query, as_of=...)`, `history(query)`, `queries()`,
  `stats()`;
- update: `mark_stale(query)` (the next `get` misses, so the caller fetches
  again), `refresh(query, fetch)`;
- delete: `delete(query)`, `delete_older(before)`, `delete_endpoint(url)`,
  then `gc()` (queries without results, VACUUM);
- `normalize()`: move the results stored under a raw text to its canonical form.

`get`/`put` with the default endpoint and kind make it a drop-in for
`compare_results.Cache` (`cr.run(endpoint, query, cache)`).

    from sparql_common.kgcache import KGCache
    cache = KGCache("experiments/data/kgcache.sqlite")      # endpoint https://dbpedia.org/sparql, kind "answers"
    hit = cache.get(query)                                   # None: not cached (or stale)
    cache.put(query, {"error": None, "rows": 3, "columns": {...}})

CLI: `python -m sparql_common.kgcache DB [stats | history QUERY_FILE | gc | normalize]`.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import threading
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

from sparql_common.sparql_canon import canonical

DBPEDIA = "https://dbpedia.org/sparql"

SCHEMA = """
CREATE TABLE IF NOT EXISTS endpoint (id INTEGER PRIMARY KEY, url TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS query (
    id INTEGER PRIMARY KEY,
    endpoint INTEGER NOT NULL REFERENCES endpoint(id),
    kind TEXT NOT NULL,
    hash TEXT NOT NULL,
    text TEXT NOT NULL,
    UNIQUE (endpoint, kind, hash)
);
CREATE TABLE IF NOT EXISTS result (
    id INTEGER PRIMARY KEY,
    query INTEGER NOT NULL REFERENCES query(id),
    fetched TEXT NOT NULL,      -- ISO time the result was first seen
    checked TEXT NOT NULL,      -- ISO time it was last seen
    error TEXT,
    rows INTEGER,
    z BLOB NOT NULL,            -- zlib(JSON of the whole result)
    digest TEXT NOT NULL,       -- SHA-256 of that JSON: equal results are one row
    stale INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS result_query ON result(query, fetched);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dump(result: object) -> str:
    return json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class KGCache:
    def __init__(self, path: str | Path, *, endpoint: str = DBPEDIA, kind: str = "answers", timeout: float = 120,
                 normalize: bool = True):
        """`endpoint`, `kind`: the defaults of every call. The connection may be
        used from any thread; calls are serialized by a lock. `normalize`: key
        the canonical form of a query (see the module doc)."""
        self.path, self.endpoint, self.kind, self.normalize_keys = Path(path), endpoint, kind, normalize
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=timeout, check_same_thread=False, isolation_level=None)
        self.lock = threading.RLock()
        with self.lock:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
            self.db.executescript(SCHEMA)

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def __enter__(self) -> "KGCache":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- helpers ----------------------------------------------------------
    def _endpoint_id(self, url: str, create: bool) -> int | None:
        row = self.db.execute("SELECT id FROM endpoint WHERE url = ?", (url,)).fetchone()
        if row or not create:
            return row[0] if row else None
        return self.db.execute("INSERT INTO endpoint (url) VALUES (?)", (url,)).lastrowid

    def _texts(self, query: str) -> list[str]:
        """The texts a query may be stored under: [canonical form (where `put` stores a result
        without an error), raw text] or [raw text]."""
        c = canonical(query) if self.normalize_keys else None
        return [c, query] if c is not None and c != query else [query]

    def _ids(self, query: str, endpoint: str | None, kind: str | None) -> list[int]:
        """Stored ids in lookup order: the raw text first (an exact match, e.g. an endpoint error
        caused by this very text), then the canonical form."""
        return [i for t in reversed(self._texts(query)) if (i := self._query_id(t, endpoint, kind, create=False)) is not None]

    def _query_id(self, query: str, endpoint: str | None, kind: str | None, create: bool) -> int | None:
        eid = self._endpoint_id(endpoint or self.endpoint, create)
        if eid is None:
            return None
        k, h = kind or self.kind, _sha(query)
        row = self.db.execute("SELECT id FROM query WHERE endpoint = ? AND kind = ? AND hash = ?", (eid, k, h)).fetchone()
        if row or not create:
            return row[0] if row else None
        return self.db.execute("INSERT INTO query (endpoint, kind, hash, text) VALUES (?, ?, ?, ?)",
                               (eid, k, h, query)).lastrowid

    def _write(self, fn: Callable[[], object]) -> object:
        """`fn` in one write transaction (BEGIN IMMEDIATE: other processes wait, up to the busy timeout)."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                out = fn()
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            self.db.execute("COMMIT")
            return out

    # -- create -----------------------------------------------------------
    def put(self, query: str, result: object, *, endpoint: str | None = None, kind: str | None = None,
            fetched: str | None = None) -> None:
        """Store a result. The same result as the latest one only updates its
        `checked` time (and clears `stale`); a different one adds a row."""
        self.put_many([(query, result, fetched)], endpoint=endpoint, kind=kind)

    def put_many(self, items: list[tuple[str, object, str | None]], *, endpoint: str | None = None,
                 kind: str | None = None) -> int:
        """`put` for (query, result, fetched or None) items in one transaction; returns the rows added."""

        def write() -> int:
            added = 0
            for query, result, fetched in items:
                when = fetched or _now()
                err = result.get("error") if isinstance(result, dict) else None
                key = query if err else self._texts(query)[0]  # an error stays with the text that caused it
                qid = self._query_id(key, endpoint, kind, create=True)
                text = _dump(result)
                digest = _sha(text)
                last = self.db.execute("SELECT id, digest, checked FROM result WHERE query = ? "
                                       "ORDER BY fetched DESC, id DESC LIMIT 1", (qid,)).fetchone()
                if last and last[1] == digest:
                    self.db.execute("UPDATE result SET checked = max(checked, ?), stale = 0 WHERE id = ?", (when, last[0]))
                    continue
                rows = result.get("rows") if isinstance(result, dict) else None
                self.db.execute("INSERT INTO result (query, fetched, checked, error, rows, z, digest) "
                                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                                (qid, when, when, err, rows, zlib.compress(text.encode("utf-8"), 6), digest))
                added += 1
            return added

        return self._write(write)  # type: ignore[return-value]

    # -- read -------------------------------------------------------------
    def get(self, query: str, *, endpoint: str | None = None, kind: str | None = None,
            as_of: str | None = None) -> object | None:
        """The latest result that is not stale (`as_of`: the latest fetched at or
        before that ISO time, stale or not); None if there is none."""
        with self.lock:
            row = None
            for qid in self._ids(query, endpoint, kind):
                if as_of is None:
                    row = self.db.execute("SELECT z FROM result WHERE query = ? AND stale = 0 "
                                          "ORDER BY fetched DESC, id DESC LIMIT 1", (qid,)).fetchone()
                else:
                    row = self.db.execute("SELECT z FROM result WHERE query = ? AND fetched <= ? "
                                          "ORDER BY fetched DESC, id DESC LIMIT 1", (qid, as_of)).fetchone()
                if row:
                    break
        return json.loads(zlib.decompress(row[0])) if row else None

    def history(self, query: str, *, endpoint: str | None = None, kind: str | None = None) -> list[dict]:
        """Every stored result of a query, oldest first, with its times and flags."""
        with self.lock:
            rows = sorted((r for qid in self._ids(query, endpoint, kind) for r in self.db.execute(
                "SELECT fetched, checked, stale, z, id FROM result WHERE query = ?", (qid,))),
                key=lambda r: (r[0], r[4]))
        return [{"fetched": f, "checked": c, "stale": bool(s), "result": json.loads(zlib.decompress(z))}
                for f, c, s, z, _ in rows]

    def queries(self, *, endpoint: str | None = None, kind: str | None = None) -> Iterator[str]:
        with self.lock:
            rows = self.db.execute("SELECT q.text FROM query q JOIN endpoint e ON e.id = q.endpoint "
                                   "WHERE e.url = ? AND q.kind = ? ORDER BY q.id",
                                   (endpoint or self.endpoint, kind or self.kind)).fetchall()
        yield from (r[0] for r in rows)

    def __contains__(self, query: str) -> bool:
        return self.get(query) is not None

    def stats(self) -> dict:
        with self.lock:
            one = lambda q: self.db.execute(q).fetchone()[0]  # noqa: E731
            per_kind = self.db.execute(
                "SELECT e.url, q.kind, count(DISTINCT q.id), count(r.id) FROM query q JOIN endpoint e ON e.id = q.endpoint "
                "LEFT JOIN result r ON r.query = q.id GROUP BY 1, 2").fetchall()
            return {"queries": one("SELECT count(*) FROM query"), "results": one("SELECT count(*) FROM result"),
                    "stale": one("SELECT count(*) FROM result WHERE stale = 1"),
                    "queries with > 1 result": one(
                        "SELECT count(*) FROM (SELECT query FROM result GROUP BY query HAVING count(*) > 1)"),
                    "result bytes (zlib)": one("SELECT coalesce(sum(length(z)), 0) FROM result"),
                    "oldest": one("SELECT min(fetched) FROM result"), "newest": one("SELECT max(fetched) FROM result"),
                    "by endpoint and kind": {f"{u} {k}": {"queries": n, "results": r} for u, k, n, r in per_kind}}

    # -- update -----------------------------------------------------------
    def mark_stale(self, query: str, *, endpoint: str | None = None, kind: str | None = None) -> int:
        """Mark a query's results stale: `get` misses until a new `put`. Returns the rows marked."""

        def write() -> int:
            return sum(self.db.execute("UPDATE result SET stale = 1 WHERE query = ?", (qid,)).rowcount
                       for qid in self._ids(query, endpoint, kind))

        return self._write(write)  # type: ignore[return-value]

    def refresh(self, query: str, fetch: Callable[[str], object], *, endpoint: str | None = None,
                kind: str | None = None) -> object:
        """Fetch a query again (`fetch(query)`), store and return the result."""
        result = fetch(query)
        self.put(query, result, endpoint=endpoint, kind=kind)
        return result

    # -- delete -----------------------------------------------------------
    def delete(self, query: str, *, endpoint: str | None = None, kind: str | None = None) -> int:
        """Delete a query and all its results; returns the results deleted."""

        def write() -> int:
            n = 0
            for qid in self._ids(query, endpoint, kind):
                n += self.db.execute("DELETE FROM result WHERE query = ?", (qid,)).rowcount
                self.db.execute("DELETE FROM query WHERE id = ?", (qid,))
            return n

        return self._write(write)  # type: ignore[return-value]

    def delete_older(self, before: str, *, keep_latest: bool = True) -> int:
        """Delete results fetched before an ISO time; by default a query's latest result stays."""

        def write() -> int:
            sql = "DELETE FROM result WHERE fetched < ?"
            if keep_latest:
                sql += (" AND id NOT IN (SELECT id FROM (SELECT id, row_number() OVER "
                        "(PARTITION BY query ORDER BY fetched DESC, id DESC) AS k FROM result) WHERE k = 1)")
            return self.db.execute(sql, (before,)).rowcount

        n = self._write(write)
        self.gc(vacuum=False)
        return n  # type: ignore[return-value]

    def delete_endpoint(self, url: str) -> int:
        """Delete an endpoint with its queries and results; returns the results deleted."""

        def write() -> int:
            eid = self._endpoint_id(url, create=False)
            if eid is None:
                return 0
            n = self.db.execute("DELETE FROM result WHERE query IN (SELECT id FROM query WHERE endpoint = ?)",
                                (eid,)).rowcount
            self.db.execute("DELETE FROM query WHERE endpoint = ?", (eid,))
            self.db.execute("DELETE FROM endpoint WHERE id = ?", (eid,))
            return n

        return self._write(write)  # type: ignore[return-value]

    def normalize(self, *, batch: int = 500, progress: Callable[[str], None] | None = None) -> dict:
        """Move the results of every query stored under a raw text that has a
        canonical form to that form (merged with what is there: the same
        result only updates `checked`); error results stay. Then `gc`."""
        with self.lock:
            todo = self.db.execute("SELECT q.id, e.url, q.kind, q.text FROM query q "
                                   "JOIN endpoint e ON e.id = q.endpoint ORDER BY q.id").fetchall()
        moved = merged = unparsed = 0
        for i in range(0, len(todo), batch):
            plan = []
            for qid, url, kind, text in todo[i:i + batch]:
                c = canonical(text)
                if c is None:
                    unparsed += 1
                elif c != text:
                    plan.append((qid, url, kind, c))

            def write() -> tuple[int, int]:
                mv = mg = 0
                for qid, url, kind, c in plan:
                    target = self._query_id(c, url, kind, create=True)
                    for rid, fetched, checked, digest, stale in self.db.execute(
                            "SELECT id, fetched, checked, digest, stale FROM result WHERE query = ? AND error IS NULL "
                            "ORDER BY fetched, id", (qid,)).fetchall():
                        same = self.db.execute("SELECT id FROM result WHERE query = ? AND digest = ?",
                                               (target, digest)).fetchone()
                        if same:
                            self.db.execute("UPDATE result SET checked = max(checked, ?), fetched = min(fetched, ?), "
                                            "stale = min(stale, ?) WHERE id = ?", (checked, fetched, stale, same[0]))
                            self.db.execute("DELETE FROM result WHERE id = ?", (rid,))
                            mg += 1
                        else:
                            self.db.execute("UPDATE result SET query = ? WHERE id = ?", (target, rid))
                            mv += 1
                return mv, mg

            mv, mg = self._write(write)  # type: ignore[misc]
            moved, merged = moved + mv, merged + mg
            if progress:
                progress(f"{min(i + batch, len(todo))}/{len(todo)} queries: {moved} results moved, "
                         f"{merged} merged, {unparsed} without a canonical form")
        return {"queries": len(todo), "moved": moved, "merged": merged, "unparsed": unparsed,
                **{f"gc {k}": v for k, v in self.gc(vacuum=False).items()}}

    def gc(self, *, vacuum: bool = True) -> dict:
        """Drop queries without results (and VACUUM the file)."""
        n = self._write(lambda: self.db.execute(
            "DELETE FROM query WHERE id NOT IN (SELECT DISTINCT query FROM result)").rowcount)
        if vacuum:
            with self.lock:
                self.db.execute("VACUUM")
        return {"queries": n}


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1
    with KGCache(argv[0]) as cache:
        cmd = argv[1] if len(argv) > 1 else "stats"
        if cmd == "stats":
            print(json.dumps(cache.stats(), indent=1))
        elif cmd == "history":
            for h in cache.history(Path(argv[2]).read_text()):
                print(h["fetched"], h["checked"], "stale" if h["stale"] else "", _dump(h["result"])[:300])
        elif cmd == "gc":
            print(cache.gc())
        elif cmd == "normalize":
            print(cache.normalize(progress=lambda m: print(m, flush=True)))
        else:
            print(f"unknown command {cmd}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
