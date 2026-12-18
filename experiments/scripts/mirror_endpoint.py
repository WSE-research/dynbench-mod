#!/usr/bin/env python3
"""Local mode: answer SPARQL queries from a frozen snapshot of the DBpedia mirror, live DBpedia only for doubtful
ones (MIRROR_PLAN.md step 4, 2026-11-22: "the mirror must not change during one series of experiments").

Snapshot (`snapshot NAME`): `DATA/kg-mirror/snapshots/NAME/` with
- `store`: every triple of the mirror store once, in one default graph (the mirror keeps a triple in several graphs;
  a union repeats rows); never written again;
- `meta.sqlite`: `star` (entities whose outgoing star was fetched completely, as of the snapshot) and `coverage`
  (p, o, cls, n): every live subject of `?v p <o>` (with `?v a <cls>`, or cls '*') has a star in the snapshot,
  from the cached live answers of queries of exactly that shape (the base golds);
- `meta.json`: id, date, counts, a digest of the star set.
The filler keeps growing `kg-mirror/store`; a series names its snapshot (`--mirror NAME`) and only reads it.

Trust (`Analysis`), per query, decided on the snapshot alone (so the same query always goes the same way):
a query is answered locally only if the local result is exact for the snapshot's data, i.e. every triple the
evaluation could need is there:
- no SERVICE / GRAPH / FROM, no property path, no variable predicate, no subquery, no star-skipped predicate
  (`kg_mirror_fill.SKIP`, except incoming wikiPageRedirects), no language other than English;
- every constant subject has a star; every subject variable is anchored: reached as the object of an anchored
  subject or a constant with a star (an outgoing edge of a complete star), bound by VALUES to entities with stars,
  or the subject of `?v p <o>` with coverage (p, o, a class of ?v in the same BGP, or '*'), or of
  `?v dbo:wikiPageRedirects <o>` with o's star (incoming redirects come with the star);
- witness: the query's body with MINUS / FILTER [NOT] EXISTS read as OPTIONAL, run locally: every value of every
  subject variable has a star (a value from a star-less entity, e.g. a place in a person's star, would hide its
  own triples).
Otherwise the query is doubtful and goes to live DBpedia (through the common KG cache, as before). A local error
or timeout is doubtful too. Local results are cached under the endpoint `mirror:NAME` (kgcache.sqlite), live ones
under the live endpoint as always.

Use: `MirrorEndpoint(NAME, delay)` in place of `compare_results.Endpoint` (`compare_results.run` delegates to its
`run_query`); `MirrorTransport` for stream.py's provider; `stats` counts local / live and the reasons.
`validate NAME`: every cached live answer set (as `kg_mirror.py check`): trusted share per role, and agreement of the
local result with the live one among the trusted (the measure of the trust rule; target 99.5%).
Further doubtful (engine differences found by validate): casts, invalid literals, arithmetic on values, durations,
comparisons across datatypes, ORDER BY an expression or mixed types, MINUS without a shared variable, a filter on an
OPTIONAL variable, text values without an English filter, OFFSET without DISTINCT and COUNT without DISTINCT (row
multiplicity: Virtuoso repeats a row per graph holding the triple).
Usage (repo root): python experiments/scripts/mirror_endpoint.py snapshot NAME [--from SNAP]
                   python experiments/scripts/mirror_endpoint.py validate NAME [--sample N | --limit N] [--workers 4]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import pyoxigraph as ox

sys.path.insert(0, str(Path(__file__).parent))
import compare_results as cr  # noqa: E402
from paths import DATA  # noqa: E402

MIRROR = DATA / "kg-mirror"
SNAPSHOTS = MIRROR / "snapshots"
KGCACHE = DATA / "kgcache.sqlite"
DBO, DBR = "http://dbpedia.org/ontology/", "http://dbpedia.org/resource/"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
REDIRECT = DBO + "wikiPageRedirects"
TEXT = {"http://www.w3.org/2000/01/rdf-schema#label", "http://xmlns.com/foaf/0.1/name", "http://xmlns.com/foaf/0.1/nick",
        "http://www.w3.org/2004/02/skos/core#altLabel", DBO + "alias", DBO + "birthName", DBO + "title"}
TIMEOUT = 20.0      # seconds per local query (witness + the query)
WITNESS_CAP = 50000  # witness rows; more: doubtful


def _skip() -> set[str]:
    import kg_mirror_fill as mf
    return set(mf.SKIP)


# --- query text helpers ----------------------------------------------------------------------------------------

_DECL = re.compile(r"PREFIX\s+([A-Za-z][\w.-]*)?\s*:\s*<", re.I)
_USE = re.compile(r"(?<![\w?$<\"'#:/.-])([A-Za-z][\w-]*):(?=[^\s/])")
_MASK = re.compile(r"\"(?:[^\"\\\n]|\\.)*\"|'(?:[^'\\\n]|\\.)*'|<[^<>\s]*>|#[^\n]*")


def with_prefixes(query: str) -> str:
    """Declare the standard prefixes the query uses and doesn't declare (Virtuoso predefines them)."""
    declared = {(m.group(1) or "") for m in _DECL.finditer(query)}
    masked = _MASK.sub(lambda m: " " * len(m.group()), query)
    used = {m.group(1) for m in _USE.finditer(masked)}
    missing = sorted(p for p in used if p in cr.PREFIXES and p not in declared)
    return "".join(f"PREFIX {p}: <{cr.PREFIXES[p]}>\n" for p in missing) + query


def outer_body(query: str) -> tuple[int, int] | None:
    """(start, end) of the outermost group graph pattern of the query form (the first top-level { ... })."""
    masked = _MASK.sub(lambda m: " " * len(m.group()), query)
    start = masked.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(masked)):
        depth += masked[i] == "{"
        depth -= masked[i] == "}"
        if depth == 0:
            return start, i + 1
    return None


_EXISTS = re.compile(r"FILTER\s+(NOT\s+)?EXISTS\s*\{", re.I)


def witness_query(query: str, variables: list[str]) -> str | None:
    """SELECT DISTINCT the subject variables over the query's body with MINUS / FILTER [NOT] EXISTS as OPTIONAL."""
    q = with_prefixes(query)
    span = outer_body(q)
    if span is None:
        return None
    body = q[span[0]:span[1]]
    masked = _MASK.sub(lambda m: " " * len(m.group()), body)
    if re.search(r"\bEXISTS\b", masked, re.I) and not _EXISTS.search(masked):
        return None  # e.g. FILTER (NOT EXISTS {...} || ...): not rewritten
    edits = [(m.start(), m.end(), "OPTIONAL {") for m in _EXISTS.finditer(masked)]
    # plain FILTERs are dropped: the witness sees every binding the patterns allow (a superset), so a filter that
    # fails on a type error locally (gYear > 1940) can't hide the values the datatype check must see
    for m in re.finditer(r"\bFILTER\s*(?:[A-Za-z_]+\s*)?\(", masked, re.I):
        if re.match(r"FILTER\s+(NOT\s+)?EXISTS", masked[m.start():], re.I):
            continue
        depth, i = 0, m.end() - 1
        while i < len(masked):
            depth += masked[i] == "("
            depth -= masked[i] == ")"
            if depth == 0:
                break
            i += 1
        edits.append((m.start(), i + 1, ""))
    edits += [(m.start(), m.end(), "OPTIONAL {") for m in re.finditer(r"\bMINUS\s*\{", masked, re.I)]
    for a, b, t in sorted(edits, reverse=True):
        body = body[:a] + t + body[b:]
    prologue = "".join(m.group(0) + "\n" for m in re.finditer(r"PREFIX\s+[\w.-]*\s*:\s*<[^>]*>", q, re.I))
    return f"{prologue}SELECT DISTINCT {' '.join('?' + v for v in variables)} WHERE {body} LIMIT {WITNESS_CAP + 1}"


# --- trust analysis --------------------------------------------------------------------------------------------

class Doubt(Exception):
    pass


XSD = "http://www.w3.org/2001/XMLSchema#"
_NUMERIC = {XSD + t for t in ("integer", "decimal", "double", "float", "int", "long", "short", "byte",
                              "nonNegativeInteger", "positiveInteger", "nonPositiveInteger", "negativeInteger",
                              "unsignedInt", "unsignedLong", "unsignedShort", "unsignedByte")}


def family(datatype: str | None) -> str:
    """Comparison family of a literal datatype (Oxigraph compares within one; Virtuoso is lenient across)."""
    if datatype is None or datatype in (XSD + "string", "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString"):
        return "string"
    return "numeric" if datatype in _NUMERIC else datatype


def _vars_in(node) -> set[str]:
    from rdflib import Variable
    from rdflib.plugins.sparql.parserutils import CompValue
    if isinstance(node, Variable):
        return {str(node)}
    out: set[str] = set()
    if isinstance(node, CompValue):
        for k, v in node.items():
            if k != "_vars":
                out |= _vars_in(v)
    elif isinstance(node, (list, tuple, set)):
        for v in node:
            out |= _vars_in(v)
    return out


def _walk(node, out: dict, pos: bool = True) -> None:
    """Collect from rdflib's algebra: BGPs (lists of triples), VALUES bindings, compared variables, and features;
    raise Doubt for what the local engine may evaluate differently from Virtuoso."""
    from rdflib import Literal, Variable
    from rdflib.plugins.sparql.parserutils import CompValue
    from rdflib.paths import Path as RPath
    if isinstance(node, Literal) and str(node.datatype or "").endswith("uration"):
        raise Doubt("duration")
    if isinstance(node, Literal) and node.datatype is not None and getattr(node, "ill_typed", False):
        raise Doubt("invalid literal")  # "1712"^^xsd:date: Virtuoso reads it somehow, Oxigraph not
    if isinstance(node, CompValue):
        name = node.name
        if name in ("ServiceGraphPattern", "Graph"):
            raise Doubt("SERVICE/GRAPH")
        if name == "Function" and str(node.iri).startswith(XSD):
            raise Doubt("cast")  # xsd:date(?gYear) etc.: lenient in Virtuoso
        if name in ("AdditiveExpression", "MultiplicativeExpression"):
            operands = [node.expr] + list(node.other or [])
            if any(isinstance(x, Variable) for x in operands):  # ?death - ?birth: days, years or an error per
                raise Doubt("arithmetic on values")             # engine (YEAR(?d) - YEAR(?b) is fine)
        if name == "RelationalExpression":
            sides = [node.expr, node.other]
            if any(isinstance(x, (list, tuple)) for x in sides):  # IN / NOT IN
                sides = [node.expr] + list(node.other or [])
            for a in sides:
                for b in sides:
                    if isinstance(a, Variable) and isinstance(b, Literal):
                        out["cmp"].append((str(a), family(str(b.datatype) if b.datatype else None)))
            vs = [str(x) for x in sides if isinstance(x, Variable)]
            if len(vs) == 2:  # ?a != ?b: an IRI against a literal, or two literal kinds, differ per engine
                out["cmp2"].append((vs[0], vs[1]))
        if name == "OrderBy":
            for c in node.expr:
                e = c.expr if isinstance(c, CompValue) and c.name == "OrderCondition" else c
                if not isinstance(e, Variable):
                    raise Doubt("ORDER BY an expression")  # COALESCE over mixed types etc.
                out["order"].append(str(e))
        if name == "Minus" and not (_vars_in(node.p1) & _vars_in(node.p2)):
            raise Doubt("MINUS without a shared variable")
        if name == "LeftJoin":
            out["optional_only"] |= _vars_in(node.p2) - _vars_in(node.p1)
        if name in ("Filter", "LeftJoin") and node.get("expr") is not None:
            out["filtered"] |= _vars_in(node.expr)
        if name == "BGP":
            for s, p, o in node.triples:
                if isinstance(p, RPath):
                    raise Doubt("property path")
            out["bgps"].append(list(node.triples))
            out["pos"].append(pos)
        if name == "values":
            out["values"].extend(node.res)
        if name == "Project":
            out["projects"] += 1
        # positive positions: incoming coverage may anchor a variable there only (not in MINUS, [NOT] EXISTS,
        # OPTIONAL's right side, UNION branches: they don't restrict the answers to covered subjects)
        neg = {"Minus": ("p2",), "LeftJoin": ("p2",), "Union": ("p1", "p2"),
               "Builtin_NOTEXISTS": ("graph",), "Builtin_EXISTS": ("graph",)}.get(name, ())
        for k, v in node.items():
            if k != "_vars":
                _walk(v, out, pos and k not in neg)
    elif isinstance(node, (list, tuple)):
        for v in node:
            _walk(v, out, pos)
    elif isinstance(node, dict):
        for v in node.values():
            _walk(v, out, pos)


class Analysis:
    """The snapshot's star set and coverage; `subject_vars(query)` raises Doubt or returns the subject variables
    whose witness values must all have stars."""

    def __init__(self, snap: Path):
        db = sqlite3.connect(f"file:{snap / 'meta.sqlite'}?mode=ro", uri=True)
        self.stars = {e for (e,) in db.execute("SELECT entity FROM star")}
        self.cov: set[tuple[str, str, str]] = {(p, o, c) for p, o, c in db.execute("SELECT p, o, cls FROM coverage")}
        self.skip = _skip()

    def covered(self, p: str, o: str, classes: set[str]) -> bool:
        return (p, o, "*") in self.cov or any((p, o, c) in self.cov for c in classes)

    def subject_vars(self, query: str) -> list[str]:
        from rdflib import BNode, Literal, URIRef, Variable
        from rdflib.plugins.sparql import prepareQuery
        masked = _MASK.sub(lambda m: " " * len(m.group()), query)
        if re.search(r"\bFROM\b|\bSERVICE\b", masked, re.I):
            raise Doubt("FROM/SERVICE")
        for lang in re.findall(r"@([A-Za-z-]+)", re.sub(r"<[^<>\s]*>", "", query)):
            if not lang.lower().startswith("en") and lang.lower() not in ("prefix", "base"):
                raise Doubt("language")
        if re.search(r"lang(?:Matches)?\s*\([^)]*\)\s*(?:=|,)\s*['\"](?!en)", query, re.I):
            raise Doubt("language")
        # row multiplicity: Virtuoso repeats a row per graph holding the triple; the snapshot has each triple once,
        # so a result that depends on repeats (OFFSET or COUNT without DISTINCT) is engine-specific
        distinct = re.match(r"(?:\s*(?:PREFIX|BASE)[^\n]*\n)*\s*SELECT\s+(DISTINCT|REDUCED)\b", masked, re.I)
        if (not distinct and re.search(r"\bOFFSET\s+[1-9]", masked, re.I)) or \
                re.search(r"\bCOUNT\s*\(\s*(?!DISTINCT\b)", masked, re.I):
            raise Doubt("row multiplicity")
        try:
            algebra = prepareQuery(with_prefixes(query)).algebra
        except Exception as exc:  # noqa: BLE001  rdflib can't parse it: Virtuoso may
            raise Doubt("parse") from exc
        out = {"bgps": [], "values": [], "projects": 0, "cmp": [], "optional_only": set(), "filtered": set(),
               "order": [], "cmp2": [], "pos": []}
        _walk(algebra, out)
        if out["projects"] > 1:
            raise Doubt("subquery")
        if out["optional_only"] & out["filtered"]:
            raise Doubt("filter on an OPTIONAL variable")  # unbound in a filter: engines differ
        self.cmp, self.order, self.cmp2 = out["cmp"], out["order"], out["cmp2"]
        # literals: a star keeps only untagged and English ones, so a text value (label, name, any dbp:) read
        # into a variable may miss its other languages unless the query keeps English only
        for bgp in out["bgps"]:
            for s_, p_, o_ in bgp:
                if isinstance(o_, Variable) and (str(p_) in TEXT or str(p_).startswith("http://dbpedia.org/property/")):
                    if not re.search(r"lang(?:Matches)?\s*\(\s*(?:lang\s*\(\s*)?\?" + re.escape(str(o_)) + r"\b", query, re.I):
                        raise Doubt("text value without an English filter")
        anchored: set[str] = set()
        for row in out["values"]:  # VALUES ?v { <e> ... }: anchored when every value has a star
            for var, val in row.items():
                if isinstance(val, URIRef) and str(val) in self.stars:
                    anchored.add(str(var))
        for row in out["values"]:
            for var, val in row.items():
                if str(var) in anchored and not (isinstance(val, URIRef) and str(val) in self.stars):
                    anchored.discard(str(var))
        subj_vars: set[str] = set()
        for bgp in out["bgps"]:
            for s, p, o in bgp:
                if isinstance(p, Variable):
                    raise Doubt("variable predicate")
                if str(p) in self.skip and not (str(p) == REDIRECT and isinstance(s, Variable)):
                    raise Doubt("skipped predicate")
                if isinstance(s, Variable):
                    subj_vars.add(str(s))
                elif isinstance(s, BNode):
                    raise Doubt("blank node subject")
                elif isinstance(s, Literal) or str(s) not in self.stars:
                    raise Doubt("constant subject without star")
        changed = True
        while changed:
            changed = False
            for bgp, positive in zip(out["bgps"], out["pos"]):
                classes = defaultdict(set)
                for s, p, o in bgp:
                    if str(p) == RDF_TYPE and isinstance(s, Variable) and isinstance(o, URIRef):
                        classes[str(s)].add(str(o))
                for s, p, o in bgp:
                    sv = str(s) if isinstance(s, Variable) else None
                    s_ok = (sv in anchored) if sv else str(s) in self.stars
                    if s_ok and isinstance(o, Variable) and str(o) not in anchored:
                        anchored.add(str(o))
                        changed = True
                    if positive and sv and sv not in anchored and isinstance(o, URIRef):
                        if (str(p) == REDIRECT and str(o) in self.stars) or self.covered(str(p), str(o), classes[sv]):
                            anchored.add(sv)
                            changed = True
        loose = sorted(subj_vars - anchored)
        if loose:
            raise Doubt("unanchored subject variable")
        return sorted(subj_vars)


# --- local evaluation in a worker process (pyoxigraph has no timeout) -------------------------------------------

def _term(t) -> dict:
    if isinstance(t, ox.NamedNode):
        return {"type": "uri", "value": t.value}
    if isinstance(t, ox.BlankNode):
        return {"type": "bnode", "value": t.value}
    d = {"type": "literal", "value": t.value}
    if t.language:
        d["xml:lang"] = t.language
    elif t.datatype and t.datatype.value != "http://www.w3.org/2001/XMLSchema#string":
        d["datatype"] = t.datatype.value
    return d


def _kind(t) -> str:
    if isinstance(t, ox.Literal):
        return family(None if t.language else t.datatype.value)
    return "iri" if isinstance(t, ox.NamedNode) else "bnode"


def evaluate(store, analysis: Analysis, query: str) -> tuple[str, object]:
    """("local", (vars, bindings)) or ("live", reason)."""
    try:
        svars = analysis.subject_vars(query)
    except Doubt as d:
        return "live", str(d)
    q = with_prefixes(query)
    cmp = analysis.cmp
    wvars = sorted(set(svars) | {v for v, _ in cmp} | set(analysis.order) | {v for p in analysis.cmp2 for v in p})
    if wvars:
        w = witness_query(query, wvars)
        if w is None:
            return "live", "witness not built"
        try:
            rows = list(store.query(w, use_default_graph_as_union=False))
        except Exception:  # noqa: BLE001
            return "live", "local error"
        if len(rows) > WITNESS_CAP:
            return "live", "witness too large"
        for sol in rows:
            for v in svars:
                t = sol[v]
                if isinstance(t, ox.NamedNode) and t.value not in analysis.stars:
                    return "live", "witness value without star"
        for v in analysis.order:  # ORDER BY over values of mixed kinds: engines order them differently
            kinds = {_kind(t) for sol in rows if (t := sol[v]) is not None}
            if len(kinds) > 1:
                return "live", "ORDER BY over mixed datatypes"
        for a, b in analysis.cmp2:
            kinds = {_kind(t) for sol in rows for t in (sol[a], sol[b]) if t is not None}
            if len(kinds) > 1:
                return "live", "comparison across datatypes"
        for sol in rows:
            for v, fam in cmp:  # a comparison across datatypes (gYear vs integer, date vs dateTime): engines differ
                t = sol[v]
                if t is None:
                    continue
                if _kind(t) != fam:
                    return "live", "comparison across datatypes"
    try:
        res = store.query(q, use_default_graph_as_union=False)
        if isinstance(res, bool):
            return "local", ([], [{"__ask__": {"type": "literal", "value": str(res).lower()}}])
        names = [v.value for v in res.variables]
        bindings = []
        for sol in res:
            b = {}
            for v in names:
                t = sol[v]
                if t is not None:
                    b[v] = _term(t)
            bindings.append(b)
    except Exception:  # noqa: BLE001  a query the local engine rejects (Virtuoso extensions, ...)
        return "live", "local error"
    return "local", (names, bindings)


MEM_LIMIT = 8 << 30  # 2026-12-05: a local query once took 16 GB; cap the worker's heap at 8 GB


def _worker(conn, snap: str) -> None:
    import resource
    resource.setrlimit(resource.RLIMIT_DATA, (MEM_LIMIT, MEM_LIMIT))  # over it: allocation fails, worker dies
    store = ox.Store.read_only(str(Path(snap) / "store"))
    analysis = Analysis(Path(snap))
    conn.send(("ready", None))
    while True:
        query = conn.recv()
        try:
            conn.send(evaluate(store, analysis, query))
        except Exception as exc:  # noqa: BLE001
            conn.send(("live", f"local error: {str(exc)[:80]}"))


class Local:
    """One worker process, killed and restarted on a timeout."""

    def __init__(self, snap: Path):
        import multiprocessing as mp
        self.mp, self.snap = mp.get_context("spawn"), snap
        self._spawn()

    def _spawn(self) -> None:
        self.conn, child = self.mp.Pipe()
        self.proc = self.mp.Process(target=_worker, args=(child, str(self.snap)), daemon=True)
        self.proc.start()
        self.conn.recv()  # loaded

    def __call__(self, query: str) -> tuple[str, object]:
        try:
            self.conn.send(query)
            if self.conn.poll(TIMEOUT):
                return self.conn.recv()
        except (EOFError, BrokenPipeError):  # the worker died (memory limit): like a timeout, the query goes live
            self.proc.join(1)
            self._spawn()
            return "live", "local died"
        self.proc.kill()
        self._spawn()
        return "live", "local timeout"


# --- endpoints -------------------------------------------------------------------------------------------------

def snapshot_dir(name: str) -> Path:
    snap = SNAPSHOTS / name
    if not (snap / "meta.json").exists():
        raise SystemExit(f"no mirror snapshot {name} ({snap}); make one: mirror_endpoint.py snapshot {name}")
    return snap


class MirrorEndpoint(cr.Endpoint):
    """`compare_results.Endpoint` answering trusted queries from snapshot NAME, doubtful ones from live DBpedia."""

    def __init__(self, name: str, delay: float, url: str = cr.ENDPOINT):
        super().__init__(url, delay)
        self.name, self.local = name, Local(snapshot_dir(name))
        self.live = cr.Endpoint(url, delay)  # the doubtful queries
        self.mirror_url = f"mirror:{name}"
        self.stats: Counter = Counter()

    def decide(self, query: str) -> tuple[str, object]:
        how, value = self.local(query)
        self.stats["local" if how == "local" else "live: " + value] += 1
        return how, value

    def select(self, query: str):
        how, value = self.decide(query)
        return value if how == "local" else self.live.select(query)

    def run_query(self, query: str, cache=None) -> dict:
        """`compare_results.run` for this endpoint: a local result under `mirror:NAME` in the cache (the snapshot
        never changes, so a cached local result stays valid), a doubtful query through the live path."""
        if cache is not None:
            hit = cache.get(query, endpoint=self.mirror_url)
            if hit is not None:
                self.stats["local (cached)"] += 1
                return hit
        how, value = self.decide(query)
        if how != "local":
            return cr.run_live(self.live, query, cache)
        names, bindings = value
        result = {"error": None, "rows": len(bindings), "columns": cr._columns(names, bindings)}
        if cache is not None:
            cache.put(query, result, endpoint=self.mirror_url)
        return result

    def report(self) -> str:
        n = sum(self.stats.values())
        return f"mirror {self.name}: {n} queries; " + ", ".join(f"{k} {v}" for k, v in self.stats.most_common())


class MirrorTransport:
    """stream.py's provider transport (`__call__(endpoint_url, query) -> SPARQL JSON`): trusted queries from the
    snapshot (cached as kind raw under `mirror:NAME`), doubtful ones through `live` (a CachingTransport)."""

    def __init__(self, endpoint: MirrorEndpoint, cache, live):
        self.endpoint, self.cache, self.live = endpoint, cache, live

    def __call__(self, endpoint_url: str, query: str) -> dict:
        url = self.endpoint.mirror_url
        hit = self.cache.get(query, endpoint=url, kind="raw")
        if hit is not None:
            self.endpoint.stats["local (cached)"] += 1
            return hit
        how, value = self.endpoint.decide(query)
        if how != "local":
            return self.live(endpoint_url, query)
        names, bindings = value
        result = {"head": {"vars": names}, "results": {"bindings": bindings}}
        self.cache.put(query, result, endpoint=url, kind="raw")
        return result


# --- snapshot ---------------------------------------------------------------------------------------------------

def merged_store(source: Path, target: Path) -> int:
    """Every triple of every graph of `source` once, in the default graph of a new store `target`: the mirror
    keeps a triple in several graphs (star, raw, answers, slice), and a union of them repeats rows, which breaks
    OFFSET and COUNT without DISTINCT (Virtuoso has each triple once)."""
    src = ox.Store.read_only(str(source))
    dst = ox.Store(str(target))
    n = 0

    def triples():
        nonlocal n
        for q in src.quads_for_pattern(None, None, None, None):
            n += 1
            if n % 5_000_000 == 0:
                print(f"  {n:,} quads read", flush=True)
            yield ox.Quad(q.subject, q.predicate, q.object, ox.DefaultGraph())
    dst.bulk_extend(triples())
    dst.flush()
    dst.optimize()
    return n


def make_snapshot(name: str, source: str | None = None) -> None:
    """`source`: an earlier snapshot whose state (store + star set) is re-packed (one default graph); else the
    live mirror (only while no writer holds it)."""
    snap = SNAPSHOTS / name
    if (snap / "meta.json").exists():
        raise SystemExit(f"{snap} exists: a snapshot is never changed")
    snap.mkdir(parents=True, exist_ok=True)
    tmp = snap / "checkpoint"
    if source is None and not tmp.exists():
        ox.Store.read_only(str(MIRROR / "store")).backup(str(tmp))
    n = merged_store(SNAPSHOTS / source / "store" if source else tmp, snap / "store")
    print(f"store: {n:,} quads merged into one default graph", flush=True)
    if source is None:
        import shutil
        shutil.rmtree(tmp)
    src = sqlite3.connect(f"file:{(SNAPSHOTS / source / 'meta.sqlite') if source else (MIRROR / 'mirror.sqlite')}"
                          "?mode=ro", uri=True)
    stars = sorted({e for (e,) in src.execute("SELECT entity FROM star")})
    db = sqlite3.connect(snap / "meta.sqlite")
    db.executescript("""CREATE TABLE star (entity TEXT PRIMARY KEY);
                        CREATE TABLE coverage (p TEXT, o TEXT, cls TEXT, n INTEGER, PRIMARY KEY (p, o, cls));""")
    db.executemany("INSERT INTO star VALUES (?)", [(e,) for e in stars])
    star_set = set(stars)
    cov = coverage(star_set)
    db.executemany("INSERT OR REPLACE INTO coverage VALUES (?, ?, ?, ?)", cov)
    db.commit()
    meta = {"id": name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "stars": len(stars),
            "coverage": len(cov), "star_digest": hashlib.sha256("\n".join(stars).encode()).hexdigest()[:16],
            "last_star_fetch": (json.loads((SNAPSHOTS / source / "meta.json").read_text())["last_star_fetch"] if source
                                else src.execute("SELECT MAX(fetched) FROM star").fetchone()[0]),
            "source": source or "kg-mirror/store", "quads_merged": n}
    (snap / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


_SHAPE_BAD = re.compile(r"\b(FILTER|MINUS|LIMIT|OFFSET|UNION|OPTIONAL|GROUP|ORDER|VALUES|BIND|COUNT|SERVICE|EXISTS)\b",
                        re.I)


def coverage(stars: set[str]) -> list[tuple[str, str, str, int]]:
    """(p, o, cls, n) from cached live answers of `SELECT [DISTINCT] ?v WHERE { ?v p <o> [. ?v a <cls>] }` whose
    every ?v value has a star."""
    from rdflib import URIRef, Variable
    from rdflib.plugins.sparql import prepareQuery
    import kg_mirror as km
    out = []
    for text, result in km.latest_results("answers"):
        masked = _MASK.sub(lambda m: " " * len(m.group()), text)
        if _SHAPE_BAD.search(masked) or masked.count("{") != 1:
            continue
        try:
            alg = prepareQuery(with_prefixes(text)).algebra
        except Exception:  # noqa: BLE001
            continue
        found = {"bgps": [], "values": [], "projects": 0, "cmp": [], "optional_only": set(), "filtered": set(),
                 "order": [], "cmp2": [], "pos": []}
        try:
            _walk(alg, found)
        except Doubt:
            continue
        if len(found["bgps"]) != 1:
            continue
        triples = found["bgps"][0]
        inc = [(s, p, o) for s, p, o in triples if isinstance(s, Variable) and isinstance(o, URIRef)
               and str(p) != RDF_TYPE]
        typ = [str(o) for s, p, o in triples if str(p) == RDF_TYPE and isinstance(o, URIRef)]
        if len(inc) != 1 or len(triples) != 1 + len(typ) or len(typ) > 1:
            continue
        s, p, o = inc[0]
        vals = (result.get("columns") or {}).get(str(s))
        if vals is None or not all(v in stars for v in vals):
            continue
        out.append((str(p), str(o), typ[0] if typ else "*", len(vals)))
    return out


# --- validation -------------------------------------------------------------------------------------------------

def _vworker(conn, snap: str) -> None:
    import kg_mirror as km
    store = ox.Store.read_only(str(Path(snap) / "store"))
    analysis = Analysis(Path(snap))
    while True:
        query = conn.recv()
        try:
            # a LIMIT without ORDER BY may return any subset (as kg_mirror check): run it without the LIMIT here,
            # the live answers must be among the local ones
            if not re.search(r"ORDER\s+BY", query, re.I):
                query = km.LIMIT_RE.sub("", query)
            how, value = evaluate(store, analysis, query)
            ties = None
            if how == "local":
                names, bindings = value
                value = cr._columns(names, bindings)
                ties = tie_answers(store, query, analysis.order)
            conn.send((how, value, ties))
        except Exception as exc:  # noqa: BLE001
            conn.send(("live", f"local error: {str(exc)[:80]}", None))


_CUT = re.compile(r"(\s+(OFFSET|LIMIT)\s+\d+)+\s*$", re.I)


def tie_answers(store, query: str, order: list[str]) -> dict | None:
    """For ORDER BY + LIMIT: every answer whose sort key equals the key of a row inside the cut (offset..limit) --
    the answers an engine may return with another tie-break. None if not applicable."""
    m = _CUT.search(query)
    if not m or not re.search(r"ORDER\s+BY", query, re.I):
        return None
    lim = re.search(r"LIMIT\s+(\d+)", m.group(0), re.I)
    off = re.search(r"OFFSET\s+(\d+)", m.group(0), re.I)
    k0 = int(off.group(1)) if off else 0
    k1 = k0 + int(lim.group(1)) if lim else None
    head = re.search(r"SELECT\s+(DISTINCT\s+)?(.*?)(?=WHERE|\{)", query, re.I | re.S)
    if not head:
        return None
    proj = re.findall(r"\?(\w+)", head.group(2))
    agg = re.search(r"ORDER\s+BY\s+(?:DESC|ASC)?\s*\(\s*(COUNT\s*\((?:[^()]|\([^()]*\))*\))\s*\)", query, re.I)
    if agg and re.search(r"GROUP\s+BY", query, re.I):  # MostValues: the tie is on the count
        text = with_prefixes(query[:m.start()])
        h = re.search(r"SELECT\s+(DISTINCT\s+)?(.*?)(?=WHERE|\{)", text, re.I | re.S)
        text = text[:h.start()] + f"SELECT {h.group(2)} ({agg.group(1)} AS ?__k) " + text[h.end():]
        order = ["__k"]
    else:
        text = with_prefixes(query[:m.start()])
        text = text[:text.index(head.group(0))] + "SELECT DISTINCT * " + \
            text[text.index(head.group(0)) + len(head.group(0)):] if head.group(0) in text else None
    if text is None or not order:
        return None
    try:
        rows = list(store.query(text, use_default_graph_as_union=False))
    except Exception:  # noqa: BLE001
        return None
    key = lambda sol: tuple(sol[v].value if sol[v] is not None else None for v in order)  # noqa: E731
    keys = {key(sol) for sol in rows[k0:k1]}
    return {v: sorted({sol[v].value for sol in rows if key(sol) in keys and sol[v] is not None}) for v in proj}


def sample_jobs(role: dict, n: int, seed: int = 1):
    """`n` random cached queries per role (reservoir sampling, fixed seed), roles as in `validate`."""
    import random
    import kg_mirror as km
    rng = random.Random(seed)
    res: dict[str, list] = defaultdict(list)
    seen: Counter = Counter()
    for text, result in km.latest_results("answers"):
        limited = bool(km.LIMIT_RE.search(text))
        ordered = bool(re.search(r"ORDER\s+BY", text, re.I))
        r = role.get(text, "other") + (" (top-k)" if limited and ordered else "")
        seen[r] += 1
        if len(res[r]) < n:
            res[r].append((text, result))
        elif (j := rng.randrange(seen[r])) < n:
            res[r][j] = (text, result)
    print("population per role: " + ", ".join(f"{k} {v:,}" for k, v in sorted(seen.items())), flush=True)
    return [job for r in sorted(res) for job in res[r]]


def validate(name: str, limit: int | None, workers: int, sample: int | None = None) -> None:
    import multiprocessing as mp
    from multiprocessing.connection import wait
    import kg_mirror as km
    snap = snapshot_dir(name)
    role = json.loads((MIRROR / "roles.json").read_text())
    ctx = mp.get_context("spawn")

    def spawn():
        a, b = ctx.Pipe()
        p = ctx.Process(target=_vworker, args=(b, str(snap)), daemon=True)
        p.start()
        return {"p": p, "c": a, "job": None, "t": 0.0}
    slots = [spawn() for _ in range(workers)]
    stats: dict[str, Counter] = defaultdict(Counter)
    reasons: dict[str, Counter] = defaultdict(Counter)
    bad = open(snap / "validate-mismatches.jsonl", "w")
    if sample:
        jobs = iter(sample_jobs(role, sample))
    else:
        jobs = ((t, r) for i, (t, r) in enumerate(km.latest_results("answers")) if not limit or i < limit)
    pending, done, t0 = True, 0, time.monotonic()

    def record(job, how, value, ties=None):
        text, live_res = job
        limited = bool(km.LIMIT_RE.search(text))
        ordered = bool(re.search(r"ORDER\s+BY", text, re.I))
        r = role.get(text, "other") + (" (top-k)" if limited and ordered else "")
        if how != "local":
            stats[r]["live"] += 1
            reasons[r][value] += 1
            return
        live = {v: set(x) for v, x in (live_res.get("columns") or {}).items()}
        local = {v: set(x) for v, x in value.items()}
        if (live_res.get("rows") or 0) >= 10000:  # Virtuoso's row cap: the live answer is incomplete
            stats[r]["local, live capped"] += 1
            return
        common = set(live) & set(local)
        if not common:
            verdict = "no common column"
        elif ties and all(live[v] <= set(ties.get(v, [])) for v in common) and not all(
                local[v] == live[v] for v in common):
            verdict = "tie"  # another engine's pick among equal sort keys
        elif limited and not ordered:  # run locally without the LIMIT: the live answers must be among the local
            verdict = "equal" if all(live[v] <= local[v] for v in common) else "missing locally"
        elif all(local[v] == live[v] for v in common):
            verdict = "equal"
        elif all(local[v] <= live[v] for v in common):
            verdict = "missing locally"
        else:
            verdict = "extra locally"
        stats[r]["local " + verdict] += 1
        if verdict != "equal":
            bad.write(json.dumps({"role": r, "verdict": verdict, "query": text,
                                  "live": {v: len(live[v]) for v in common},
                                  "local": {v: len(local[v]) for v in common}}) + "\n")

    while True:
        for s in slots:
            if s["job"] is None and pending:
                job = next(jobs, None)
                if job is None:
                    pending = False
                    continue
                s.update(job=job, t=time.monotonic())
                s["c"].send(job[0])
        busy = [s for s in slots if s["job"] is not None]
        if not busy:
            break
        ready = wait([s["c"] for s in busy], timeout=1.0)
        for s in busy:
            if s["c"] in ready:
                how, value, ties = s["c"].recv()
                record(s["job"], how, value, ties)
                s["job"] = None
                done += 1
                if done % 5000 == 0:
                    print(f"  {done:,} queries, {time.monotonic() - t0:.0f} s", flush=True)
            elif time.monotonic() - s["t"] > TIMEOUT + 30:  # +30: the worker's first load
                record(s["job"], "live", "local timeout")
                s["p"].kill()
                slots[slots.index(s)] = spawn()
                done += 1
    bad.close()
    out = {"roles": {k: dict(c) for k, c in stats.items()}, "live_reasons": {k: dict(c) for k, c in reasons.items()}}
    (snap / "validate.json").write_text(json.dumps(out, indent=1))
    print(f"\nsnapshot {name}: per role, trusted (answered locally) and agreement among the trusted")
    for k in sorted(stats):
        c = stats[k]
        n = sum(c.values())
        loc = n - c["live"] - c["local, live capped"]
        eq = c["local equal"]
        tie = c["local tie"]
        print(f"  {k!r:18} {n:7,} queries: local {loc:7,} ({loc / n:.1%}), agree {eq:,} ({eq / loc:.2%} of local), "
              f"with ties {eq + tie:,} ({(eq + tie) / loc:.2%})" if loc else f"  {k:16} {n:7,} queries: none local")
        print("      " + ", ".join(f"{v} {m:,}" for v, m in c.most_common() if v not in ("live", "local equal")))
        print("      live because: " + ", ".join(f"{v} {m:,}" for v, m in reasons[k].most_common(8)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["snapshot", "validate"])
    ap.add_argument("name")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--from", dest="source", help="snapshot: re-pack this earlier snapshot's state")
    ap.add_argument("--sample", type=int, help="validate: N random cached queries per role instead of all")
    args = ap.parse_args()
    if args.command == "snapshot":
        make_snapshot(args.name, args.source)
    else:
        validate(args.name, args.limit, args.workers, args.sample)


if __name__ == "__main__":
    main()
