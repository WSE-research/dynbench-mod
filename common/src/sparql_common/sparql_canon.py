"""A canonical text of a SPARQL query, the key of the KG cache (2026-11-11).

Two queries with the same canonical text have the same answer on any endpoint
that follows the SPARQL semantics, so the cache stores and looks up this form
instead of the text a model happened to write:
- parsed and translated to the SPARQL algebra by rdflib, written back with
  `translateAlgebra`: PREFIX declarations, prefixed names vs full IRIs,
  `;` / `,` abbreviations, `a`, whitespace, comments and the order of the
  clauses no longer matter;
- the triples of every basic graph pattern sorted (a BGP is a set);
- in a SELECT query, the variables that are not projected renamed ?v0, ?v1, ...
  in order of appearance (their names do not reach the result); projected ones
  keep their names (the result's columns are named by them); ASK, CONSTRUCT and
  DESCRIBE are not renamed;
- prefixed-name escapes unescaped (`dbr:Oakland_\\(Pittsburgh\\)` is
  `<http://dbpedia.org/resource/Oakland_(Pittsburgh)>`), whitespace collapsed.
Not merged: anything with a different algebra, e.g. MINUS vs FILTER NOT EXISTS,
another variable order in SELECT, another LIMIT.

`canonical(query)` returns None when rdflib cannot parse the query (e.g.
Virtuoso-only syntax, an undeclared prefix) or the form is not a fixed point
(canonical(canonical(q)) != canonical(q)); the cache then keys the raw text.
"""
from __future__ import annotations

import logging
import re

from rdflib.plugins.sparql.algebra import translateAlgebra, translateQuery
from rdflib.plugins.sparql.parser import parseQuery
from rdflib.plugins.sparql.parserutils import CompValue
from rdflib.term import URIRef, Variable

logging.getLogger("rdflib.term").setLevel(logging.ERROR)  # "does not look like a valid URI" for escaped names
_VAR = re.compile(r"[?$]([A-Za-z_0-9·À-￿]+)")
_ESC = re.compile(r"\\(.)")


def _walk(x, f):
    """x with f applied to every leaf (CompValues changed in place)."""
    if isinstance(x, CompValue):
        for k in list(x.keys()):
            x[k] = _walk(x[k], f)
        return x
    if isinstance(x, dict):
        return {k: _walk(v, f) for k, v in x.items()}
    if isinstance(x, list):
        return [_walk(v, f) for v in x]
    if isinstance(x, tuple):
        return tuple(_walk(v, f) for v in x)
    if isinstance(x, (set, frozenset)):
        return type(x)(_walk(v, f) for v in x)
    return f(x)


def _bgps(x, out: list) -> list:
    if isinstance(x, CompValue):
        if x.name == "BGP":
            out.append(x)
        for v in x.values():
            _bgps(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _bgps(v, out)
    return out


def _projected(alg) -> set[str]:
    found: list = []

    def find(x) -> None:
        if found or not isinstance(x, CompValue):
            return
        if x.name == "Project":
            found.append({str(v) for v in x.PV})
            return
        for v in x.values():
            find(v)

    find(alg)
    return found[0] if found else set()


def _unescape(t):
    return URIRef(_ESC.sub(r"\1", t)) if isinstance(t, URIRef) and "\\" in t else t


def _translate(q: str, rename: dict | None, keep: set[str] | None):
    query = translateQuery(parseQuery(q))
    f = (lambda t: rename.get(str(t), t) if isinstance(t, Variable) else _unescape(t)) if rename else _unescape
    query.algebra = _walk(query.algebra, f)
    mask = lambda t: "?_" if isinstance(t, Variable) and keep is not None and str(t) not in keep else t.n3()  # noqa: E731
    for b in _bgps(query.algebra, []):
        b["triples"] = sorted(b["triples"], key=lambda tr: tuple(mask(t) for t in tr))
    return query


def _step(q: str) -> str:
    query = translateQuery(parseQuery(q))
    keep = _projected(query.algebra) if query.algebra.name == "SelectQuery" else None
    text = translateAlgebra(_translate(q, None, keep))
    if keep is not None:
        order: list[str] = []
        for m in _VAR.finditer(text):
            if m.group(1) not in keep and m.group(1) not in order:
                order.append(m.group(1))
        rename = {n: Variable(f"v{i}") for i, n in enumerate(order)}
        if rename and not any(str(v) in keep for v in rename.values()):
            text = translateAlgebra(_translate(q, rename, keep))
    return re.sub(r"\s+", " ", text).strip()


def canonical(query: str) -> str | None:
    """The canonical text, or None (unparsable, or not a fixed point)."""
    try:
        c = _step(query)
        return c if _step(c) == c else None
    except Exception:  # noqa: BLE001  any parser or serializer failure: no canonical form
        return None
