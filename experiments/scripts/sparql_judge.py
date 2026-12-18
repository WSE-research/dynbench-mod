"""A SPARQL syntax judge in the loop (2026-11-04): when the query in a
model's answer is not valid SPARQL 1.1 (rdflib's parser; the query as the
model wrote it, before `compare_results.prepare`), the model is told the
parser's error in the same conversation and asked to rewrite the query, up
to `max_rounds` times. Nothing is repaired automatically here: the model
writes every query it is scored on.

rdflib only parses (prefixes need not be declared: Virtuoso knows dbo:,
dbr:, ...); it rejects what SPARQL 1.1 rejects and Virtuoso may accept
(a sub-SELECT as a FILTER operand, `dbr:Model_(person)` unescaped, ...).

`judged(...)` returns the final answer and a trace for the output row:
`judge = {"max_rounds": N, "rounds": n, "syntax_errors": [...], "raws": [...]}` (`raws`: the
answers before the last one; `syntax_errors[i]`: the error of answer i,
None for a valid one; `stopped`: why a rewrite failed -- an error of
`ask`, such as a conversation longer than the context: the last answer is
kept). The first answer's error is not caught.
"""
from __future__ import annotations

import warnings
from typing import Callable

from pyparsing import ParseException
from rdflib.plugins.sparql.parser import parseQuery

MAX_ROUNDS = 3  # rewrites after the first answer

FEEDBACK = """The query you wrote is not valid SPARQL 1.1. A SPARQL parser reports:

{error}

Rewrite the query so that it is valid SPARQL 1.1 and still answers the question. \
Return only the query, with no explanation."""


def syntax_error(query: str) -> str | None:
    """None if `query` parses as SPARQL 1.1, else the parser's message."""

    if not query.strip():
        return "no query in the answer"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parseQuery(query)
        except ParseException as exc:
            return f"{exc.msg} (line {exc.lineno}, column {exc.col}): {exc.line.strip()}"
        except Exception as exc:  # noqa: BLE001  (rdflib raises plain exceptions too)
            return str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    return None


def judged(ask: Callable[[list[dict], str], str], prompt: str, extract: Callable[[str], str], *,
           first: str | None = None, max_rounds: int = MAX_ROUNDS) -> tuple[str, dict]:
    """The answer to `prompt` after up to `max_rounds` rewrites.

    `ask(history, message)` calls the model (it may raise; the caller
    handles that); `first` is an answer already given to `prompt` (an
    earlier run's, replayed instead of asking again: at T = 0 the same
    answer). Returns `(raw, trace)`."""

    raw = first if first is not None else ask([], prompt)
    history = [{"role": "user", "content": prompt}]
    raws, errors, stopped = [], [], None
    while True:
        error = syntax_error(extract(raw) if raw else "")
        errors.append(error)
        if error is None or len(raws) == max_rounds:
            break
        raws.append(raw)
        history.append({"role": "assistant", "content": raw})
        message = FEEDBACK.format(error=error)
        try:
            raw = ask(history, message)
        except Exception as exc:  # noqa: BLE001  (e.g. the conversation outgrew the context)
            # keep the last answer; `rounds` counts the rewrites that came back
            stopped = str(exc)
            raw = raws.pop()
            break
        history.append({"role": "user", "content": message})
    trace = {"max_rounds": max_rounds, "rounds": len(raws), "syntax_errors": errors, "raws": raws}
    if stopped:
        trace["stopped"] = stopped
    return raw, trace
