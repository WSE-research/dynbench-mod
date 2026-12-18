"""A cache of LLM requests for the experiments: prompt -> generations (CRUD).

One prompt (a chat conversation: a list of `{"role", "content"}` messages,
the last one the request) has many generations: several models, runs,
samples at T > 0. The store is one SQLite file (the standard `sqlite3`
module: random access by key, indexes, transactions; WAL mode, so a writer
and readers in other processes can share it).

Tables:

- `text`: every prompt segment once, keyed by its SHA-256, zlib-compressed;
- `node`: the prompts' prefix tree. A node = (parent node, role, text,
  `new`: the segment starts a new message); its key hashes (parent key,
  role, new, text hash), so equal prefixes are one path. A long shared
  prefix (a template with a KG slice, common to every question of a base
  query, every model and run; a judge conversation's earlier turns) is
  stored once;
- `prompt`: a conversation's key (`prompt_key`: SHA-256 of
  `[[role, content], ...]`, independent of the segmentation) -> its leaf;
- `run`: one model in one setting: a unique `name`, `model`, `params`
  (JSON: temperature, backend, ...) and `meta` (JSON: experiment, ...);
- `generation`: one answer to one prompt in one run: the raw `answer`, the
  `query` extracted from it (NULL when it equals the answer) and `meta`
  (JSON: row id, judge round, scores, ...).

A message's `content` may be a string or a list of strings (its segments):
split it where prompts diverge, e.g. `[template_and_slice, question]`; the
concatenation is the content. The segmentation only affects storage.

CRUD:

- create: `run()` (get or create), `add()`;
- read: `get()` (by prompt, model, params), `generation()`, `where()`,
  `messages()`, `runs()`, `run_info()`, iteration;
- update: `update_generation()`, `update_run()` (meta merged or replaced);
- delete: `delete_generation()`, `delete_prompt()`, `delete_run()`; then
  `gc()` drops the prompts without generations and the tree nodes and
  texts no prompt uses (run by the deletes unless `gc=False`).

Caching a request: `cached(run, messages, generate, n=1)` returns the run's
first `n` generations of the prompt and calls `generate(messages)` (it
returns the answer, or `(answer, query, meta)`) only for the missing ones.

    from sparql_common.gencache import GenCache, user
    with GenCache("gencache.sqlite") as cache:
        run = cache.run("c6/gemma-t0", "gemma-4-26B-A4B-32K-MTP-2", params={"temperature": 0.0})
        msgs = [{"role": "user", "content": [prefix_with_slice, "Question: ..."]}]
        answer = cache.cached(run, msgs, lambda m: chat(...))[0].answer

CLI: `python -m sparql_common.gencache DB [stats | runs | show PROMPT_KEY | gc]`.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS text (hash TEXT PRIMARY KEY, z BLOB NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS node (
    hash TEXT PRIMARY KEY, parent TEXT REFERENCES node(hash), role TEXT NOT NULL,
    new INTEGER NOT NULL, text TEXT NOT NULL REFERENCES text(hash)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS prompt (
    id INTEGER PRIMARY KEY, hash TEXT NOT NULL UNIQUE, leaf TEXT NOT NULL REFERENCES node(hash));
CREATE TABLE IF NOT EXISTS run (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, model TEXT NOT NULL,
    params TEXT NOT NULL DEFAULT '{}', meta TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS generation (
    id INTEGER PRIMARY KEY,
    prompt INTEGER NOT NULL REFERENCES prompt(id),
    run INTEGER NOT NULL REFERENCES run(id),
    answer TEXT NOT NULL,
    query TEXT,  -- NULL: the same as `answer`
    meta TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS generation_prompt ON generation(prompt);
CREATE INDEX IF NOT EXISTS generation_run ON generation(run);
CREATE INDEX IF NOT EXISTS run_model ON run(model);
CREATE INDEX IF NOT EXISTS node_parent ON node(parent);
"""

_SELECT = """SELECT g.id, p.hash, r.name, r.model, r.params, r.meta, g.answer, coalesce(g.query, g.answer), g.meta
FROM generation g JOIN prompt p ON p.id = g.prompt JOIN run r ON r.id = g.run"""


def user(content: str | list[str]) -> list[dict]:
    """A one-message prompt."""
    return [{"role": "user", "content": content}]


def _sha(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _content(m: dict) -> str:
    c = m["content"]
    return c if isinstance(c, str) else "".join(c)


def _json(d: dict | None) -> str:
    return json.dumps(d or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prompt_key(messages: list[dict]) -> str:
    """The key of a conversation: SHA-256 of `[[role, content], ...]` as compact JSON."""
    return _sha(json.dumps([[m["role"], _content(m)] for m in messages], ensure_ascii=False,
                           separators=(",", ":")))


@dataclass
class Generation:
    id: int
    prompt: str  # prompt key
    run: str  # run name
    model: str
    params: dict
    run_meta: dict
    answer: str
    query: str
    meta: dict


@dataclass
class Run:
    id: int
    name: str
    model: str
    params: dict
    meta: dict
    generations: int


class GenCache:
    def __init__(self, path: str | Path, *, check_same_thread: bool = True):
        """`check_same_thread=False`: the connection may be used from several
        threads, one at a time (the caller serializes the calls, e.g. with a lock)."""
        self.db = sqlite3.connect(str(path), timeout=60, check_same_thread=check_same_thread)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def __enter__(self) -> "GenCache":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.db.commit()
        self.db.close()

    def commit(self) -> None:
        self.db.commit()

    # -- create ---------------------------------------------------------
    def run(self, name: str, model: str, *, params: dict | None = None, meta: dict | None = None) -> int:
        """The id of run `name`, created with `model`, `params`, `meta` if new.
        An existing run must have the same model and params (ValueError otherwise)."""
        row = self.db.execute("SELECT id, model, params FROM run WHERE name = ?", (name,)).fetchone()
        if row:
            if row[1] != model or json.loads(row[2]) != (params or {}):
                raise ValueError(f"run {name!r} exists with model {row[1]!r}, params {row[2]}")
            return row[0]
        return self.db.execute("INSERT INTO run (name, model, params, meta) VALUES (?, ?, ?, ?)",
                               (name, model, _json(params), _json(meta))).lastrowid

    def put_prompt(self, messages: list[dict]) -> int:
        """Store a conversation in the tree (if new); returns its prompt id."""
        key = prompt_key(messages)
        row = self.db.execute("SELECT id FROM prompt WHERE hash = ?", (key,)).fetchone()
        if row:
            return row[0]
        parent = None
        for m in messages:
            segments = [m["content"]] if isinstance(m["content"], str) else [s for s in m["content"] if s] or [""]
            for i, seg in enumerate(segments):
                th = _sha(seg)
                node = _sha(json.dumps([parent, m["role"], i == 0, th]))
                if self.db.execute("SELECT 1 FROM node WHERE hash = ?", (node,)).fetchone() is None:
                    self.db.execute("INSERT OR IGNORE INTO text VALUES (?, ?)",
                                    (th, zlib.compress(seg.encode("utf-8"), 9)))
                    self.db.execute("INSERT INTO node VALUES (?, ?, ?, ?, ?)", (node, parent, m["role"], int(i == 0), th))
                parent = node
        return self.db.execute("INSERT INTO prompt (hash, leaf) VALUES (?, ?)", (key, parent)).lastrowid

    def add(self, messages: list[dict], run: int, answer: str, *, query: str | None = None,
            meta: dict | None = None) -> int:
        """Store one generation of run `run` (an id from `run()`); returns its id.
        Not committed until `commit()`/`close()`."""
        pid = self.put_prompt(messages)
        q = None if query is None or query == answer else query
        return self.db.execute("INSERT INTO generation (prompt, run, answer, query, meta) VALUES (?, ?, ?, ?, ?)",
                               (pid, run, answer, q, _json(meta))).lastrowid

    def cached(self, run: int, messages: list[dict], generate: Callable[[list[dict]], object], n: int = 1,
               *, commit: bool = True) -> list[Generation]:
        """The first `n` generations of `messages` in run `run`; the missing ones
        are made by `generate(messages)` (the answer, or `(answer, query, meta)`)
        and stored. The plain messages (contents joined) are passed to `generate`."""
        key = prompt_key(messages)
        have = list(self.where("p.hash = ? AND g.run = ?", key, run))[:n]
        plain = [{"role": m["role"], "content": _content(m)} for m in messages]
        while len(have) < n:
            out = generate(plain)
            answer, query, meta = (out, None, None) if isinstance(out, str) else out
            gid = self.add(messages, run, answer, query=query, meta=meta)
            if commit:
                self.commit()
            have.append(self.generation(gid))
        return have

    # -- read -----------------------------------------------------------
    def text(self, h: str) -> str:
        row = self.db.execute("SELECT z FROM text WHERE hash = ?", (h,)).fetchone()
        if row is None:
            raise KeyError(h)
        return zlib.decompress(row[0]).decode("utf-8")

    def messages(self, key: str) -> list[dict]:
        """The conversation of a prompt key."""
        row = self.db.execute("SELECT leaf FROM prompt WHERE hash = ?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        path, node = [], row[0]
        while node is not None:
            parent, role, new, th = self.db.execute(
                "SELECT parent, role, new, text FROM node WHERE hash = ?", (node,)).fetchone()
            path.append((role, new, th))
            node = parent
        out: list[dict] = []
        for role, new, th in reversed(path):
            if new or not out:
                out.append({"role": role, "content": ""})
            out[-1]["content"] += self.text(th)
        return out

    @staticmethod
    def _gen(r: tuple) -> Generation:
        return Generation(r[0], r[1], r[2], r[3], json.loads(r[4]), json.loads(r[5]), r[6], r[7], json.loads(r[8]))

    def generation(self, gid: int) -> Generation:
        row = self.db.execute(_SELECT + " WHERE g.id = ?", (gid,)).fetchone()
        if row is None:
            raise KeyError(gid)
        return self._gen(row)

    def get(self, messages: list[dict] | str, model: str | None = None, *, run: str | int | None = None,
            **params) -> list[Generation]:
        """The generations of a prompt (messages, or a prompt key), optionally of one
        model, one run (name or id) and with given params (e.g. `temperature=0.0`)."""
        key = messages if isinstance(messages, str) else prompt_key(messages)
        sql, args = "p.hash = ?", [key]
        if model is not None:
            sql, args = sql + " AND r.model = ?", args + [model]
        if run is not None:
            sql, args = sql + (" AND r.id = ?" if isinstance(run, int) else " AND r.name = ?"), args + [run]
        for name, value in params.items():
            sql, args = sql + f" AND json_extract(r.params, '$.{name}') IS ?", args + [value]
        return list(self.where(sql, *args))

    def where(self, sql: str, *args) -> Iterator[Generation]:
        """Generations matching an SQL condition over `g` (generation), `r` (run), `p` (prompt),
        e.g. `where("json_extract(r.meta, '$.experiment') = ?", "complexity-5")`."""
        for row in self.db.execute(f"{_SELECT} WHERE {sql} ORDER BY g.id", args):
            yield self._gen(row)

    def __iter__(self) -> Iterator[Generation]:
        yield from self.where("1")

    def runs(self, model: str | None = None) -> list[Run]:
        sql = ("SELECT r.id, r.name, r.model, r.params, r.meta, count(g.id) FROM run r "
               "LEFT JOIN generation g ON g.run = r.id" + (" WHERE r.model = ?" if model else "") +
               " GROUP BY r.id ORDER BY r.name")
        return [Run(i, n, m, json.loads(p), json.loads(mt), c)
                for i, n, m, p, mt, c in self.db.execute(sql, (model,) if model else ())]

    def run_info(self, run: str | int) -> Run:
        rid = self._run_id(run)
        return next(r for r in self.runs() if r.id == rid)

    # -- update ---------------------------------------------------------
    def update_generation(self, gid: int, *, answer: str | None = None, query: str | None = None,
                          meta: dict | None = None, replace_meta: bool = False) -> None:
        """Change a generation's answer, query or meta (merged into the old
        meta unless `replace_meta`; a key set to None is removed)."""
        old = self.generation(gid)
        new_answer = old.answer if answer is None else answer
        new_query = query if query is not None else (old.query if answer is None else None)
        merged = dict(meta or {}) if replace_meta else {**old.meta, **(meta or {})}
        merged = {k: v for k, v in merged.items() if v is not None}
        self.db.execute("UPDATE generation SET answer = ?, query = ?, meta = ? WHERE id = ?",
                        (new_answer, None if new_query == new_answer else new_query, _json(merged), gid))

    def update_run(self, run: str | int, *, name: str | None = None, model: str | None = None,
                   params: dict | None = None, meta: dict | None = None, replace_meta: bool = False) -> None:
        """Rename a run or change its model, params (replaced) or meta (merged unless `replace_meta`)."""
        info = self.run_info(run)
        merged = dict(meta or {}) if replace_meta else {**info.meta, **(meta or {})}
        merged = {k: v for k, v in merged.items() if v is not None}
        self.db.execute("UPDATE run SET name = ?, model = ?, params = ?, meta = ? WHERE id = ?",
                        (name or info.name, model or info.model, _json(info.params if params is None else params),
                         _json(merged), info.id))

    # -- delete ---------------------------------------------------------
    def _run_id(self, run: str | int) -> int:
        row = self.db.execute("SELECT id FROM run WHERE " + ("id" if isinstance(run, int) else "name") + " = ?",
                              (run,)).fetchone()
        if row is None:
            raise KeyError(run)
        return row[0]

    def delete_generation(self, gid: int, *, gc: bool = True) -> None:
        self.db.execute("DELETE FROM generation WHERE id = ?", (gid,))
        if gc:
            self.gc()

    def delete_prompt(self, messages: list[dict] | str, *, gc: bool = True) -> int:
        """Delete a prompt's generations (all runs); returns how many."""
        key = messages if isinstance(messages, str) else prompt_key(messages)
        n = self.db.execute("DELETE FROM generation WHERE prompt IN (SELECT id FROM prompt WHERE hash = ?)",
                            (key,)).rowcount
        if gc:
            self.gc()
        return n

    def delete_run(self, run: str | int, *, gc: bool = True) -> int:
        """Delete a run and its generations; returns how many generations."""
        rid = self._run_id(run)
        n = self.db.execute("DELETE FROM generation WHERE run = ?", (rid,)).rowcount
        self.db.execute("DELETE FROM run WHERE id = ?", (rid,))
        if gc:
            self.gc()
        return n

    def gc(self) -> dict:
        """Drop the prompts without generations, then the tree nodes on no
        remaining prompt's path and the texts no node uses. Returns the counts."""
        prompts = self.db.execute("DELETE FROM prompt WHERE id NOT IN (SELECT DISTINCT prompt FROM generation)").rowcount
        self.db.execute("""
            WITH RECURSIVE live(hash) AS (
                SELECT leaf FROM prompt
                UNION SELECT n.parent FROM node n JOIN live ON n.hash = live.hash WHERE n.parent IS NOT NULL)
            DELETE FROM node WHERE hash NOT IN (SELECT hash FROM live)""")
        nodes = self.db.execute("SELECT changes()").fetchone()[0]  # rowcount is -1 for a WITH statement
        texts = self.db.execute("DELETE FROM text WHERE hash NOT IN (SELECT text FROM node)").rowcount
        self.commit()
        return {"prompts": prompts, "nodes": nodes, "texts": texts}

    def stats(self) -> dict:
        one = lambda q: self.db.execute(q).fetchone()[0]  # noqa: E731
        return {"generations": one("SELECT count(*) FROM generation"),
                "runs": one("SELECT count(*) FROM run"),
                "models": one("SELECT count(DISTINCT model) FROM run"),
                "prompts": one("SELECT count(*) FROM prompt"),
                "tree nodes": one("SELECT count(*) FROM node"),
                "texts": one("SELECT count(*) FROM text"),
                "text bytes (zlib)": one("SELECT coalesce(sum(length(z)), 0) FROM text"),
                "prompts with > 1 generation": one(
                    "SELECT count(*) FROM (SELECT prompt FROM generation GROUP BY prompt HAVING count(*) > 1)")}


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1
    with GenCache(argv[0]) as cache:
        cmd = argv[1] if len(argv) > 1 else "stats"
        if cmd == "stats":
            for k, v in cache.stats().items():
                print(f"{k:30} {v}")
        elif cmd == "runs":
            for r in cache.runs():
                print(f"{r.generations:6}  {r.name}  {r.model}  {_json(r.params)}")
        elif cmd == "show":
            for m in cache.messages(argv[2]):
                print(f"--- {m['role']}\n{m['content']}")
            for g in cache.get(argv[2]):
                print(f"=== #{g.id} {g.run} {g.model} {g.params}\n{g.answer}\n{_json(g.meta)}")
        elif cmd == "gc":
            print(cache.gc())
        else:
            print(f"unknown command {cmd}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
