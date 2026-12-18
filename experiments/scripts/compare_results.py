#!/usr/bin/env python3
"""Compare the reference and the generated SPARQL of the complexity
experiment by their *answers*, not their text: both queries of every row of
`m{k}.generated.jsonl` (`kgqa_ollama.py`) are run on live DBpedia
(https://dbpedia.org/sparql), `--delay` seconds apart.

Before a generated query is sent (`prepare`):
- a leftover markdown fence is removed, and a query the model wrapped in
  JSON (`{"query": "SELECT ..."}`) is taken out of it;
- a Turtle-style `.` after a `PREFIX` declaration is dropped (2026-11-11);
- a `PREFIX` is added for every prefix it uses but doesn't declare, from
  `PREFIXES` (with the model's usual aliases: `dbpedia2:`, `dbpedia-owl:`,
  `dcterms:`, ...); an unknown prefix is left alone and the query fails;
- a prefixed name Virtuoso can't parse -- a `,` or `(...)` in its local
  part, as in `dbr:Academy_of_Dramatic_Art,_University_of_Zagreb` -- is
  written as a full IRI. The repairs are listed in the row's `repairs`.

Answers: the set of values of the reference's projected variable; for the
generated query, of the projected column that matches it best (the model
often adds a name or a date column). Literals compare by lexical value.
Per row: precision, recall and F1 of the generated answers against the
reference (both empty: 1.0; the generated query fails: 0.0). A row whose
reference query fails live is left out of the scores.

Output, next to the inputs: `m{k}.results.jsonl` -- both executed queries,
their answers (reference) or answer columns (generated), and errors; an
existing row is reused, so a re-run doesn't query DBpedia again (`--force`
to re-run) -- and `results_comparison.jsonl` with the scores; a per-level
summary on stdout.

Every answer DBpedia gives is also kept in a cache shared by the experiments
(`--cache`, default `experiments/dbpedia-cache.jsonl`), keyed by the exact
query text: a query sent before -- the same reference query in another
experiment, the same generated query -- is answered from it. Answers and
syntax errors (HTTP 400) are cached; timeouts and server errors are not.
`--seed FILE ...` loads the answers of existing `m{k}.results.jsonl` files
into the cache; `--force` bypasses it.

Usage (repo root):
    python experiments/complexity-0/compare_results.py [--levels 0 1 2 3]
        [--dir experiments/complexity-1]
        [--delay 3] [--force] [--cache FILE] [--seed FILE ...]
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from paths import DATA  # noqa: E402

DEFAULT_CACHE = DATA / "dbpedia-cache.jsonl"  # the old JSONL cache (imported into KG_CACHE, 2026-11-05)
KG_CACHE = DATA / "kgcache.sqlite"  # the common answer store: sparql_common.kgcache


def open_cache(path: Path = KG_CACHE):
    """The common DBpedia answer cache (`sparql_common.kgcache.KGCache`: `get`/`put`
    like `Cache`, safe for several processes and threads)."""
    from sparql_common.kgcache import KGCache
    return KGCache(path, endpoint=ENDPOINT)
ENDPOINT = "https://dbpedia.org/sparql"

PREFIXES = {
    "dbo": "http://dbpedia.org/ontology/",
    "dbpedia-owl": "http://dbpedia.org/ontology/",
    "dbr": "http://dbpedia.org/resource/",
    "dbpedia": "http://dbpedia.org/resource/",
    "res": "http://dbpedia.org/resource/",
    "dbp": "http://dbpedia.org/property/",
    "dbpedia2": "http://dbpedia.org/property/",
    "dbpprop": "http://dbpedia.org/property/",
    "dbc": "http://dbpedia.org/resource/Category:",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "foaf": "http://xmlns.com/foaf/0.1/",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "dct": "http://purl.org/dc/terms/",
    "dcterms": "http://purl.org/dc/terms/",
    "yago": "http://dbpedia.org/class/yago/",
    "wd": "http://www.wikidata.org/entity/",
    "wdt": "http://www.wikidata.org/prop/direct/",
    "schema": "http://schema.org/",
}

_PREFIX_DOT_RE = re.compile(r"(PREFIX\s+[\w-]*:\s*<[^>\s]*>)\s*\.", re.IGNORECASE)
_PREFIX_DECL_RE = re.compile(r"PREFIX\s+([A-Za-z][\w.-]*)?:\s*<([^>]*)>", re.IGNORECASE)
#: A prefixed name with a generous local part; `prepare` trims what isn't
#: part of it (`.`, `,`, an unbalanced `)`) and skips function calls.
_PNAME_RE = re.compile(r"(?<![\w?$<\"'#:/.-])([A-Za-z][\w-]*):([^\s{}<>\";]*)")


def _mask(query: str) -> str:
    """`query` with IRIs, strings and comments blanked (same length), so
    prefix-looking text inside them isn't touched."""

    return re.sub(
        # a `'` only opens a string after a non-word character: in
        # `dbr:St._Augustine's_University` it's part of the name
        r"<[^<>\s]*>|\"(?:[^\"\\]|\\.)*\"|(?<!\w)'(?:[^'\\\n]|\\.)*'|#[^\n]*",
        lambda m: " " * len(m.group(0)),
        query,
    )


def prepare(query: str, names: bool = True) -> tuple[str, list[str]]:
    """The query to send, and the repairs made (see the module docstring).
    `names=False` (with the syntax judge, `sparql_judge.py`, 2026-11-04):
    no prefixed name is rewritten as a full IRI -- the judge has the model
    fix an invalid one itself, and the rewrite broke valid property paths
    (`(dbo:a|dbp:b)` -> `<...a|dbp:b>`)."""

    repairs: list[str] = []
    # a closing ``` the extraction kept (the answer had no opening fence)
    stripped = re.sub(r"(?m)^\s*```\w*\s*$", "", query).strip()
    if stripped != query.strip():
        repairs.append("markdown fence removed")
    query = stripped
    # the model sometimes wraps the query in JSON: {"query": "SELECT ..."}
    if query.startswith("{"):
        try:
            wrapped = json.loads(query)
        except json.JSONDecodeError:
            wrapped = None
        if isinstance(wrapped, dict):
            texts = [v for v in wrapped.values() if isinstance(v, str) and re.search(r"\bSELECT\b", v, re.I)]
            if not texts:  # e.g. {"results": [{"query": ...}]}
                texts = re.findall(r'"(?:query|sparql)"\s*:\s*("(?:[^"\\]|\\.)*")', query)
                texts = [json.loads(t) for t in texts]
            if texts:
                query = texts[0].strip()
                repairs.append("query taken out of a JSON answer")
    # a Turtle-style '.' after a PREFIX declaration (`PREFIX xsd: <...> .`; gemma-4-12B, 2026-11-11): SPARQL has none
    undotted = _PREFIX_DOT_RE.sub(r"\1", query)
    if undotted != query:
        repairs.append("dot after PREFIX removed")
    query = undotted
    declared = {(m.group(1) or ""): m.group(2) for m in _PREFIX_DECL_RE.finditer(query)}
    namespaces = {**PREFIXES, **declared}
    masked = _mask(query)
    used: set[str] = set()
    edits: list[tuple[int, int, str]] = []

    for m in _PNAME_RE.finditer(masked):
        prefix, local = m.group(1), m.group(2)
        if prefix.upper() == "PREFIX" or masked[m.start(): m.start() + 7].upper().startswith("PREFIX"):
            continue
        # trim what follows the name: `dbr:X.` / `dbr:X,` / `FILTER(?x = dbr:X)`
        while local and (local[-1] in ".," or (local[-1] == ")" and local.count(")") > local.count("("))):
            local = local[:-1]
        if not local or local.endswith("(") or "?" in local or "$" in local:
            if local.endswith("(") or "?" in local:
                used.add(prefix)  # a function such as xsd:date(...)
            continue
        used.add(prefix)
        # anything outside SPARQL's PN_LOCAL for these names: `,` `(` `)`
        # `'`, an en dash (`dbr:Rose–Hulman_...`), ...
        if names and re.search(r"[^\w.\-%\\]", local) and prefix in namespaces:
            unescaped = re.sub(r"\\(.)", r"\1", local)
            if "\\" in local and not re.search(r"(?<!\\)[,()]", local):
                continue  # already escaped properly
            start = m.start(2) - len(prefix) - 1
            edits.append((start, m.start(2) + len(local), f"<{namespaces[prefix]}{unescaped}>"))
            repairs.append(f"{prefix}:{local} -> full IRI")

    for start, end, text in reversed(edits):
        query = query[:start] + text + query[end:]
    missing = sorted(p for p in used if p not in declared and p in PREFIXES)
    if missing:
        query = "".join(f"PREFIX {p}: <{PREFIXES[p]}>\n" for p in missing) + query
        repairs.append("PREFIX added: " + ", ".join(missing))
    return query, repairs


class QueryError(RuntimeError):
    """The endpoint rejected the query itself (HTTP 400): the same text
    would fail again, so the error is worth caching."""


REQUEST_LOG = Path(__file__).resolve().parents[1] / "data" / "dbpedia-requests.log"


def log_request(url: str, outcome: str) -> None:
    """One line per endpoint attempt (epoch, pid, url, ok | err MESSAGE), shared by all processes, for
    dbpedia_watch.sh (2026-11-15). Appends of one short line are atomic; a failure to log is ignored."""
    try:
        with REQUEST_LOG.open("a") as f:
            f.write(f"{time.time():.0f} {os.getpid()} {url} {outcome}\n")
    except OSError:
        pass


class Endpoint:
    def __init__(self, url: str, delay: float):
        self.url, self.delay, self._last = url, delay, 0.0

    def select(self, query: str) -> tuple[list[str], list[dict]]:
        """`(variables, bindings)`; raises `RuntimeError` with the
        endpoint's message on a query error."""

        for attempt in range(4):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            data = urllib.parse.urlencode({"query": query}).encode()
            request = urllib.request.Request(
                self.url, data=data, headers={"Accept": "application/sparql-results+json"}
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    body = json.loads(response.read())
                log_request(self.url, "ok")
                return body["head"].get("vars", []), body.get("results", {}).get("bindings", [])
            except urllib.error.HTTPError as exc:
                message = exc.read().decode("utf-8", "replace")
                if exc.code == 400:
                    log_request(self.url, "ok")  # the endpoint answered: the query is wrong, not the endpoint
                    raise QueryError(message.strip()[:500]) from exc
                error = f"HTTP {exc.code}"
            except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError,
                    json.JSONDecodeError) as exc:  # e.g. RemoteDisconnected
                error = str(exc)
            log_request(self.url, "err " + error.replace("\n", " ")[:80])
            print(f"  retry {attempt + 1}: {error}", file=sys.stderr, flush=True)
            time.sleep(self.delay * (attempt + 2))
        raise RuntimeError(error)


def _columns(variables: list[str], bindings: list[dict]) -> dict[str, list[str]]:
    return {v: sorted({b[v]["value"] for b in bindings if v in b}) for v in variables}


class Cache:
    """DBpedia answers by query text, in a JSONL file (one `{"query",
    "result", "fetched"}` per line; a later line for the same query wins)."""

    def __init__(self, path: Path):
        self.path = path
        self.answers: dict[str, dict] = {}
        if path.exists():
            # Split at "\n" only: `splitlines` also splits at "\x85", which a
            # DBpedia literal can hold (2026-10-08).
            for line in path.read_text().split("\n"):
                if line.strip():
                    entry = json.loads(line)
                    self.answers[entry["query"]] = entry["result"]

    def get(self, query: str) -> dict | None:
        return self.answers.get(query)

    def put(self, query: str, result: dict) -> None:
        if self.answers.get(query) == result:
            return
        self.answers[query] = result
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            entry = {"query": query, "result": result, "fetched": time.strftime("%Y-%m-%d")}
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def seed(self, results_file: Path) -> int:
        """Load the answers of an `m{k}.results.jsonl`; errors are skipped
        (an old file doesn't say whether one was a syntax error)."""

        added = 0
        for line in results_file.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for query, result in ((row["gold_query"], row["gold"]), (row["generated_query"], row["generated"])):
                if query and result["error"] is None and self.get(query) is None:
                    self.put(query, result)
                    added += 1
        return added


def run(endpoint: Endpoint, query: str, cache: Cache | None = None) -> dict:
    """The query's result through the cache; a mirror endpoint (`mirror_endpoint.MirrorEndpoint`, 2026-11-22)
    decides itself between its frozen snapshot and live DBpedia (`run_query`)."""
    if hasattr(endpoint, "run_query"):
        return endpoint.run_query(query, cache)
    return run_live(endpoint, query, cache)


def run_live(endpoint: Endpoint, query: str, cache: Cache | None = None) -> dict:
    if cache is not None and (cached := cache.get(query)) is not None:
        return cached
    try:
        variables, bindings = endpoint.select(query)
    except QueryError as exc:
        result = {"error": str(exc), "rows": 0, "columns": {}}
    except RuntimeError as exc:  # a timeout or a server error: not cached
        return {"error": str(exc), "rows": 0, "columns": {}}
    else:
        result = {"error": None, "rows": len(bindings), "columns": _columns(variables, bindings)}
    if cache is not None:
        cache.put(query, result)
    return result


def scores(gold: set[str], columns: dict[str, list[str]], failed: bool) -> dict:
    """P/R/F1 of the best-matching generated column against `gold`."""

    if failed:
        return {"column": None, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    candidates = columns or {"": []}
    best = None
    for name, values in candidates.items():
        answers = set(values)
        if not gold and not answers:
            p = r = f1 = 1.0
        else:
            hit = len(gold & answers)
            p = hit / len(answers) if answers else 0.0
            r = hit / len(gold) if gold else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
        if best is None or f1 > best["f1"]:
            best = {"column": name or None, "precision": p, "recall": r, "f1": f1}
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--delay", type=float, default=3.0, help="seconds between requests to DBpedia")
    parser.add_argument("--force", action="store_true", help="query DBpedia again for every row")
    parser.add_argument("--dir", type=Path, default=DATA, help="where m{k}.generated.jsonl are; outputs go there too")
    parser.add_argument("--cache", type=Path, default=KG_CACHE, help="the common DBpedia answer store (kgcache.sqlite)")
    parser.add_argument("--seed", type=Path, nargs="+", default=[], help="m{k}.results.jsonl files to load into the cache")
    args = parser.parse_args(argv)
    endpoint = Endpoint(ENDPOINT, args.delay)
    cache = open_cache(args.cache)
    for path in args.seed:
        print(f"{path}: {Cache.seed(cache, path)} answers added to {args.cache.name}")
    if args.force:
        cache = None  # query DBpedia again (the new answers aren't stored either)

    compared: list[dict] = []
    for k in args.levels:
        source = args.dir / f"m{k}.generated.jsonl"
        target = args.dir / f"m{k}.results.jsonl"
        generated = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        cached: dict[str, dict] = {}
        if target.exists() and not args.force:
            cached = {r["id"]: r for r in map(json.loads, target.read_text().splitlines()) if r}
        with target.open("w" if args.force else "a") as out:
            for i, g in enumerate(generated, start=1):
                if g["id"] in cached:
                    continue
                sent, repairs = prepare(g["sparql"], names=not (g.get("judge") or {}).get("max_rounds")) if g["sparql"] else ("", [])
                row = {
                    "id": g["id"],
                    "mutation_count": g["mutation_count"],
                    "question": g["question"],
                    "gold_query": g["gold_query"],
                    "gold": run(endpoint, g["gold_query"], cache),
                    "generated_query": sent,
                    "repairs": repairs,
                    "generated": run(endpoint, sent, cache) if sent else {"error": "no query", "rows": 0, "columns": {}},
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                cached[g["id"]] = row
                status = row["generated"]["error"] and "generated query failed"
                print(f"m{k} {i}/{len(generated)} {g['id']}" + (f" ({status})" if status else ""), flush=True)

        for g in generated:
            row = cached[g["id"]]
            gold = row["gold"]
            if gold["error"]:
                compared.append({"id": row["id"], "mutation_count": k, "gold_error": gold["error"]})
                continue
            gold_answers = set(next(iter(gold["columns"].values()), []))
            failed = row["generated"]["error"] is not None
            compared.append(
                {
                    "id": row["id"],
                    "mutation_count": k,
                    "question": row["question"],
                    "gold_answers": len(gold_answers),
                    "generated_rows": row["generated"]["rows"],
                    "generated_error": row["generated"]["error"],
                    "repairs": row["repairs"],
                    **scores(gold_answers, row["generated"]["columns"], failed),
                }
            )

    with (args.dir / "results_comparison.jsonl").open("w") as f:
        for row in compared:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # F1 over rows with a non-empty reference: an empty reference answered
    # by an empty result scores 1.0, which says little about the model.
    header = (
        f"{'level':<6}{'n':>4}{'runs':>7}{'P':>7}{'R':>7}{'F1':>7}{'F1=1':>7}{'F1>0':>7}"
        f"{'gold∅':>7}{'F1 gold≠∅':>11}{'gold err':>9}"
    )
    print(header)
    for k in args.levels:
        level = [r for r in compared if r["mutation_count"] == k]
        scored = [r for r in level if "f1" in r]
        if not scored:
            continue
        n = len(scored)
        mean = lambda key: sum(r[key] for r in scored) / n  # noqa: E731
        non_empty = [r for r in scored if r["gold_answers"] > 0]
        non_empty_f1 = f"{sum(r['f1'] for r in non_empty) / len(non_empty):.2f}" if non_empty else "-"
        share = lambda cond: f"{100 * sum(1 for r in scored if cond(r)) / n:.0f}%"  # noqa: E731
        print(
            f"m{k:<5}{n:>4}{share(lambda r: r['generated_error'] is None):>7}"
            f"{mean('precision'):>7.2f}{mean('recall'):>7.2f}{mean('f1'):>7.2f}"
            f"{share(lambda r: r['f1'] == 1.0):>7}{share(lambda r: r['f1'] > 0):>7}"
            f"{share(lambda r: r['gold_answers'] == 0):>7}{non_empty_f1:>11}{len(level) - n:>9}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
