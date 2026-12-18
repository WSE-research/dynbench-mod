#!/usr/bin/env python3
"""Ask one model the questions of `levels.jsonl` (a base query and its
one-step mutants, `stream.py --siblings`), base query by base query, with a
DBpedia slice of that base query in the prompt, and score the answers as
complexity-4's `ask_with_kg.py` does: P/R/F1 against `gold`, or for a
"Name a few ..." level the list rule. `solved` is F1 = 1.

The slice of a base query (`<dir>/slices/<base_id>.ttl`, shared by all models):
the IRIs named in the queries of the base query and all its siblings, their
English labels and the triples between two of them (as complexity-4's
`make_slice.py`). One slice per base query keeps it small and lets all its
levels share one prompt prefix (the llama-server prompt cache).

`--follow`: wait for base queries the stream has not finished yet, until
`STOP` exists and every finished base query is asked (the stream and this
run side by side, overnight).

`--judge N` (default 3; 2026-11-04): a query that is not valid SPARQL 1.1
(rdflib) goes back to the model with the parser's error, up to N rewrites
(`complexity-0/sparql_judge.py`); the row keeps the trace (`judge`).
`--replay RUN`: take each question's first answer from an earlier run's
`levels.jsonl` instead of asking it again (at T = 0 the same answer), so
only the rewrites call the model.

Every model call goes to the generation cache (`sparql_common.gencache`,
`--cache`, default `<data>/gencache.sqlite`; 2026-11-05): run = `--out`
relative to the data directory, with the model and its params. At T = 0
an answer to the same prompt by the same model and params is taken from
the cache (any run: the server is deterministic for an identical prompt)
and recorded in this run (`reused_from`); at T > 0 only this run's own
answers are reused (a resumed run). `--cache-reuse run|off`, `--no-cache`.
After scoring, the kept answer's cache entry gets `solved`, `f1`, `error`.

`--samples M` (T > 0): every question is asked M times; a row per sample
(`sample` 0..M-1, also in the cache entries' meta), resumable per
(id, sample); the samples of one question are asked one after another.

`--probs` (2026-11-06): every model call asks llama-server for
`logprobs` with `post_sampling_probs: true` — each answer token's
probability after the sampler chain (top_k / top_p / min_p), the
distribution the answer is drawn from; the row's `probs` holds one entry
per model call (round): `logprob` (Σ log p), `prob`, `tokens` ([token, p]
pairs; with `--top-probs K` also the K best alternatives per token). Summed
over the distinct correct answers it estimates P(correct) of a question
with ~4–6× fewer samples than counting (probes/logprob_check.py). Use a
non-MTP preset: with MTP only the first token gets a probability; at
T = 0 the sampler keeps one token, every probability is 1 (meaningful at
T > 0 only).
`--hints` (2026-11-06): the prompt with technical hints
(`kgqa_ollama.KG_PROMPT_HINTS`: LIMIT for "Name a few", date/gYear
literals, occupations not classes, the "not X" convention, DESC); params
`prompt: kg-hints-v1`. `--hints v2`: the "not X" note replaced by how MINUS,
FILTER NOT EXISTS and != evaluate (no query prescribed); `kg-hints-v2`.
`--fresh-prompt`: `cache_prompt: false` — the server computes every prompt
whole; otherwise a prompt repeated right after itself (the samples of a
question) is computed on the cached prefix and gets other probabilities
(probes/cache_effect.py). Both go into the run's params, so T = 0 answers
are reused only from runs with the same settings; cached answers keep
their `probs` in the generation's meta.

Asynchronous (`engine.py`, 2026-11-05): each question runs in a worker
thread; model calls go through the LLM lane (one at a time, the current
base query's questions first, so its prompt prefix stays cached), DBpedia
queries (slices, scoring, check queries) through the KG lane. Up to
`--lookahead` base queries are in flight, so the LLM never waits for
DBpedia. Rows are written as they finish (order within a base query may
differ from `levels.jsonl`'s).

Code lives in `experiments/scripts/`, data under `experiments/data/`
(`EXPERIMENTS_DATA`), see `paths.py`.

`--extra-slices LO-HI` (2026-11-07): the own slice names exactly the
IRIs of the question's query, a strong hint; this merges it, in memory,
with k other base queries' slices of `<dir>/slices` (k uniform in LO..HI,
the k drawn by `random.Random(f"{--slice-seed}:{base_id}")`, k and the
slices fixed per base query), one rdflib graph (no duplicate triples), and
the prompt says the part holds the question's resources "among others"
(`kgqa_ollama.KG_PROMPT_HINTS_HEADS["mixed"]`). Rows get `extra_slices`.
`--extra-slices all`: every slice of `<dir>/slices` merged, the same part for
every question (one shared prompt prefix); rows get `slice: "all"`.
`--no-slice`: no slice in the prompt (head "none"), and none fetched. `--extra-slices` needs `--hints`;
`--no-slice` without `--hints` (2026-11-21, controlled-1): the "none" head with no hints at all (KG_PROMPT_NONE);
the mode goes into the params (`slice`).

Writes `<out>/levels.jsonl` (resumes where it stopped).

Usage (repo root):
    python experiments/scripts/ask.py --model gemma-4-26B-A4B-32K-MTP-2 --dir DATA_DIR/<exp> \
        --out DATA_DIR/<exp>/kg-<model>-t0 [--temperature 0] [--follow]
"""
from __future__ import annotations

import argparse
import itertools
import asyncio
import threading
import json
import math
import random
import re
import sys
import time
from datetime import date
from pathlib import Path

from rdflib import Graph

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from paths import DATA, GENCACHE  # noqa: E402
from sparql_common.gencache import GenCache, prompt_key  # noqa: E402
from engine import Engine, Lane  # noqa: E402
import stream  # noqa: E402  (puts complexity-0 and the text generator on the path)
from make_slice import NOISE, named_iris, term, values  # noqa: E402
from stream import check_query, cr, jsonl_lines, kq, split_query  # noqa: E402
from _llm import LLMError, chat_full  # noqa: E402
from sparql_judge import MAX_ROUNDS, judged  # noqa: E402

# DBpedia answers: the common store `compare_results.open_cache()` (sparql_common.kgcache,
# experiments/data/kgcache.sqlite; until 2026-11-05 a JSONL file of ask.py's own, as two
# processes could not append to one file -- the store is safe for both)
CHUNK = 100  # IRIs per VALUES block


def make_slice(rows: list[dict], endpoint: cr.Endpoint) -> str:
    """The slice of one base query's levels (`rows`), as Turtle."""

    iris = sorted(set().union(*(named_iris(r["query"]) for r in rows)))
    chunks = [iris[i:i + CHUNK] for i in range(0, len(iris), CHUNK)]
    graph = Graph()
    for prefix, ns in (("dbo", "http://dbpedia.org/ontology/"), ("dbr", "http://dbpedia.org/resource/"),
                       ("dbp", "http://dbpedia.org/property/")):
        graph.bind(prefix, ns)

    def add(query: str) -> None:
        _, bindings = endpoint.select(query)
        for b in bindings:
            triple = tuple(term(b[v]) for v in ("s", "p", "o"))
            if None not in triple and triple[1] != NOISE and triple[0] != triple[2]:
                graph.add(triple)

    for chunk in chunks:
        add("SELECT ?s ?p ?o WHERE { %s ?s rdfs:label ?o . BIND(rdfs:label AS ?p) "
            "FILTER(langMatches(lang(?o), \"en\")) }" % values("s", chunk))
    for subjects in chunks:
        for objects in chunks:
            add("SELECT ?s ?p ?o WHERE { %s %s ?s ?p ?o . }" % (values("s", subjects), values("o", objects)))
    header = (f"# DBpedia slice of base query {rows[0]['base_id']} (experiments/complexity-5), fetched "
              f"{date.today().isoformat()}: {len(iris)} IRIs named in {len(rows)} queries, their English labels\n"
              f"# and the triples between two of them.\n")
    return header + graph.serialize(format="turtle")


def token_probs(logprobs: list[dict] | None, alternatives: bool = False) -> dict | None:
    """llama-server's per-token list with `post_sampling_probs` (`prob`, `top_probs`)
    as {"logprob": Σ log p, "prob": Π p, "tokens": [[token, p, [[alt, p], ...]?], ...]}."""
    if not logprobs:
        return None
    logp, tokens = 0.0, []
    for t in logprobs:
        p = t.get("prob")
        if p is None and t.get("logprob") is not None:  # a server without post_sampling_probs
            p = math.exp(t["logprob"])
        logp += math.log(max(p or 0.0, 1e-300))
        alts = t.get("top_probs") or t.get("top_logprobs")
        tokens.append([t["token"], p] + ([[[a["token"], a.get("prob", math.exp(a.get("logprob", -700)))]
                                            for a in alts]] if alternatives and alts else []))
    return {"logprob": logp, "prob": math.exp(logp), "tokens": tokens}


def _answers(text: str, endpoint: cr.Endpoint, cache) -> set[str] | None:
    result = cr.run(endpoint, text, cache)
    return None if result["error"] is not None else set(result["columns"].get("uri", []))

def limit_scores(text: str, generated: str, columns: dict, failed: bool, endpoint: cr.Endpoint, cache) -> dict:
    """A LIMIT-scored ("a few") question: solved when the answer has a LIMIT and
    every returned IRI passes the check query (`check_query`), > 1 of them."""
    best = {"column": None, "precision": 0.0, "recall": 0.0, "f1": 0.0, "returned": 0, "accepted": 0}
    if failed:
        return best
    try:
        tail = split_query(generated)[2]
    except ValueError:
        tail = generated
    if not re.search(r"\bLIMIT\s+\d+", tail, re.I):
        return {**best, "no_limit": True}
    chosen = None
    for name, values_ in (columns or {"": []}).items():
        returned = set(values_)
        iris = sorted(v for v in returned if v.startswith(("http://", "https://")))
        accepted: set[str] = set()
        for i in range(0, len(iris), stream.VALUES_CHUNK):
            accepted |= _answers(check_query(text, iris[i:i + stream.VALUES_CHUNK]), endpoint, cache) or set()
        ok = len(returned) > 1 and accepted == returned
        entry = {"column": name or None, "precision": len(accepted) / len(returned) if returned else 0.0,
                 "recall": float(ok), "f1": float(ok), "returned": len(returned), "accepted": len(accepted)}
        if chosen is None or (entry["f1"], entry["precision"], entry["returned"]) > (
                chosen["f1"], chosen["precision"], chosen["returned"]):
            chosen = entry
    return chosen or best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out", type=Path, required=True, help="where to write levels.jsonl")
    parser.add_argument("--follow", action="store_true", help="wait for the stream until STOP exists")
    parser.add_argument("--dir", type=Path, required=True, help="the stream's output (levels.jsonl, bases.jsonl, STOP)")
    parser.add_argument("--delay", type=float, default=1.5, help="seconds between DBpedia calls")
    parser.add_argument("--judge", type=int, default=MAX_ROUNDS, metavar="N",
                        help="rewrites asked for a query that is not valid SPARQL (0: none)")
    parser.add_argument("--replay", type=Path, metavar="RUN",
                        help="an earlier run's directory: its first answers instead of asking again")
    parser.add_argument("--replay-rounds", type=Path, metavar="FILE",
                        help="every model answer from FILE (JSONL: id, model, temperature, rounds = the answer of each "
                             "judge round, e.g. openai_batch.py's replay.jsonl), none asked; a round not in it: an "
                             "LLM error (2026-12-12, OpenAI Batch API runs)")
    parser.add_argument("--cache", type=Path, default=GENCACHE,
                        help="the LLM generation cache (sparql_common.gencache); every call is recorded there")
    parser.add_argument("--no-cache", action="store_true", help="neither read nor write the generation cache")
    parser.add_argument("--cache-reuse", choices=["auto", "run", "off"], default="auto",
                        help="auto: at T = 0 reuse any run's answer to the same prompt by the same model and params "
                             "(the server is deterministic), else only this run's (a resumed run); run: only this "
                             "run's; off: always ask (and record)")
    parser.add_argument("--samples", type=int, default=1, metavar="M",
                        help="ask every question M times (T > 0): rows with `sample` 0..M-1; the samples of a "
                             "question are asked one after another (its prompt prefix stays cached)")
    parser.add_argument("--probs", action="store_true",
                        help="record each answer token's probability after the sampler chain (post_sampling_probs)")
    parser.add_argument("--top-probs", type=int, default=0, metavar="K",
                        help="with --probs: also the K best alternatives per token")
    parser.add_argument("--hints", nargs="?", const="v1", choices=sorted(kq.HINTS_VERSIONS),
                        help="the prompt with the technical hints, version v1 (default) or v2 (kgqa_ollama.HINTS_VERSIONS)")
    parser.add_argument("--extra-slices", metavar="LO-HI",
                        help="merge the own slice with LO..HI random other slices of <dir>/slices (per base query)")
    parser.add_argument("--slice-seed", type=int, default=7)
    parser.add_argument("--no-slice", action="store_true", help="no slice in the prompt")
    parser.add_argument("--fresh-prompt", action="store_true",
                        help="cache_prompt: false — the server computes every prompt whole")
    parser.add_argument("--mirror", metavar="SNAPSHOT",
                        help="KG answers: trusted queries from this frozen mirror snapshot (mirror_endpoint.py), "
                             "doubtful ones from live DBpedia (2026-11-22)")
    parser.add_argument("--kg-offline", action="store_true",
                        help="no DBpedia calls (2026-11-13, DBpedia down): answers are scored from the KG cache only; "
                             "a row that needed an uncached query gets kg_pending (solved False). Score it later with "
                             "a normal run to another --out: at T = 0 the generation cache gives the same answers")
    parser.add_argument("--lookahead", type=int, default=3,
                        help="base queries in flight: slices fetched and answers scored on DBpedia while the LLM "
                             "answers (engine.py)")
    args = parser.parse_args()
    if args.samples > 1 and args.temperature == 0:
        parser.error("--samples > 1 needs --temperature > 0 (the server is deterministic at T = 0)")

    if args.extra_slices and not args.hints:
        parser.error("--extra-slices needs --hints")
    if args.extra_slices and args.no_slice:
        parser.error("--extra-slices or --no-slice")
    extra_range = (None if not args.extra_slices else "all" if args.extra_slices == "all"
                   else tuple(map(int, args.extra_slices.split("-"))))
    if args.top_probs and not args.probs:
        parser.error("--top-probs needs --probs")
    if args.probs and args.temperature == 0:
        print("warning: --probs at T = 0: after the sampler chain every probability is 1", file=sys.stderr, flush=True)
    if args.probs and "MTP" in args.model:
        print(f"warning: {args.model}: with MTP only the first token gets a probability (--probs)",
              file=sys.stderr, flush=True)
    params = {"temperature": args.temperature, "backend": "llama.cpp", "thinking": False, "json_mode": False}
    extra: dict = {}
    if args.probs:  # in the params only when set: earlier runs' params stay comparable
        params["post_sampling_probs"] = True
        extra.update(logprobs=True, post_sampling_probs=True, **({"top_logprobs": args.top_probs} if args.top_probs else {}))
    if args.hints:  # in the params only when set
        params["prompt"] = f"kg-hints-{args.hints}"
    slice_mode = "none" if args.no_slice else "mixed" if extra_range else "own"
    if slice_mode != "own":  # in the params only when set
        params["slice"] = "none" if args.no_slice else f"mixed-{args.extra_slices}-seed{args.slice_seed}"
    template = (kq.kg_prompt_hints(args.hints, slice_mode) if args.hints
                else kq.KG_PROMPT_NONE if args.no_slice else kq.KG_PROMPT)  # --no-slice alone: no aids (controlled-1)
    if args.fresh_prompt:
        params["cache_prompt"] = False
        extra["cache_prompt"] = False
    gen = None if args.no_cache else GenCache(args.cache, check_same_thread=False)
    gen_lock = threading.Lock()  # worker threads share the cache connection
    eng = Engine(llm=Lane("llm"), kg=Lane("kg", affinity=False))
    if gen is not None:
        out_abs = args.out.resolve()
        run_name = str(out_abs.relative_to(DATA.resolve())) if out_abs.is_relative_to(DATA.resolve()) else str(out_abs)
        run_id = gen.run(run_name, args.model, params=params,
                         meta={"experiment": run_name.split("/")[0], "script": "experiments/scripts/ask.py",
                               "dir": str(args.dir), "judge": args.judge})
        gen.commit()
    reuse = "off" if args.cache_reuse == "off" else (
        "any" if args.cache_reuse == "auto" and args.temperature == 0 else "run")

    endpoint, cache = cr.Endpoint(cr.ENDPOINT, args.delay), cr.open_cache()
    if args.mirror:  # 2026-11-22: trusted queries from the frozen mirror snapshot, doubtful ones live
        import atexit
        import mirror_endpoint as me
        endpoint = me.MirrorEndpoint(args.mirror, args.delay)
        atexit.register(lambda: print(endpoint.report(), flush=True))
    kg_misses = threading.local()
    if args.kg_offline:
        class OfflineEndpoint(cr.Endpoint):
            def select(self, query: str):
                kg_misses.n = getattr(kg_misses, "n", 0) + 1
                raise RuntimeError("kg-offline: not in the KG cache")  # cr.run: an uncached error
        endpoint = OfflineEndpoint(cr.ENDPOINT, args.delay)
    args.out.mkdir(parents=True, exist_ok=True)
    slices = args.dir / "slices"
    slices.mkdir(exist_ok=True)
    pool = sorted(p.stem for p in slices.glob("*.ttl"))  # --extra-slices: the other slices, as at the start
    extra_of: dict[str, list[str]] = {}

    merged_all: list[str] = []

    def mixed_slice(base_id: str, own: str) -> str:
        if extra_range == "all":
            if not merged_all:
                graph = Graph()
                for b in pool:
                    graph.parse(slices / f"{b}.ttl", format="turtle")
                merged_all.append(f"# A part of DBpedia: {len(pool)} slices merged, {len(graph)} triples.\n"
                                  + graph.serialize(format="turtle"))
            return merged_all[0]
        rng = random.Random(f"{args.slice_seed}:{base_id}")
        others = [b for b in pool if b != base_id]
        picked = rng.sample(others, rng.randint(*extra_range))
        extra_of[base_id] = picked
        graph = Graph()
        graph.parse(data=own, format="turtle")
        for b in picked:
            graph.parse(slices / f"{b}.ttl", format="turtle")
        return (f"# A part of DBpedia: {len(picked) + 1} slices merged, {len(graph)} triples.\n"
                + graph.serialize(format="turtle"))
    target = args.out / "levels.jsonl"
    # (row id, sample): rows of runs without --samples are sample 0
    done = {(r["id"], r.get("sample", 0)) for r in map(json.loads, jsonl_lines(target))} if target.exists() else set()
    replay = {}
    if args.replay:
        for line in jsonl_lines(args.replay / "levels.jsonl"):
            old = json.loads(line)
            assert old["model"] == args.model and old["temperature"] == args.temperature, args.replay
            # the first answer, before an earlier judge's rewrites
            first = (old["judge"]["raws"] or [old["raw"]])[0] if old.get("judge") else old["raw"]
            if first:  # an empty one: the model call failed, ask again
                replay[old["id"]] = first

    replay_rounds: dict[str, list[str]] = {}
    if args.replay_rounds:
        for line in jsonl_lines(args.replay_rounds):
            old = json.loads(line)
            assert old["model"] == args.model and old["temperature"] == args.temperature, args.replay_rounds
            replay_rounds[old["id"]] = old["rounds"]

    def list_scores(text: str, generated: str, columns: dict, failed: bool) -> dict:
        return limit_scores(text, generated, columns, failed, endpoint, cache)

    def ask(row: dict, kg: str, key: tuple, group: str, sample: int = 0) -> dict:
        """One question, in a worker thread: the model calls go through the LLM
        lane, the DBpedia queries through the KG lane."""
        prompt = template.format(kg=kg, question=row["question"], answer_form=kq.ANSWER_FORM)
        started = time.monotonic()
        busy = [0.0]  # the model's own time (in the lane), without the queue: llm_seconds
        probs: list[dict | None] = []  # --probs: per model call (round), in order
        raw, error, trace = "", None, None
        head, rest = prompt.rsplit(row["question"], 1)
        tail = row["question"] + rest
        gids: list[int] = []

        def seg(m: dict) -> dict:
            # the first prompt as [template + slice, question]: one prefix-tree path per base query
            return {"role": m["role"], "content": [head, tail]} if m["content"] == prompt else m

        def call(history: list[dict], message: str) -> str:
            msgs = [seg(m) for m in history] + [seg({"role": "user", "content": message})]
            meta = {"id": row["id"], "base_id": row["base_id"], "round": len(history) // 2, "sample": sample}
            if args.replay_rounds:
                rounds = replay_rounds.get(row["id"], [])
                if len(history) // 2 >= len(rounds):
                    raise LLMError(f"--replay-rounds: no answer for round {len(history) // 2}")
                return rounds[len(history) // 2]
            if gen is not None and reuse != "off":
                with gen_lock:
                    # this run's answer for this sample (a resumed run); `sample` absent: 0
                    own = list(gen.where("p.hash = ? AND g.run = ? AND coalesce(json_extract(g.meta, '$.sample'), 0) = ?",
                                         prompt_key(msgs), run_id, sample))
                    other = [] if own or reuse != "any" else gen.get(msgs, model=args.model, **params)
                    if own or other:
                        hit = (own or other)[0]
                        hit_probs = hit.meta.get("probs")
                        gids.append(hit.id if own else gen.add(
                            msgs, run_id, hit.answer, query=hit.query,
                            meta={**meta, "reused_from": hit.id, **({"probs": hit_probs} if hit_probs else {})}))
                        gen.commit()
                        probs.append(hit_probs)
                        return hit.answer
            answer, p = ask_model(history, message)
            probs.append(p)
            if gen is not None:
                with gen_lock:
                    gids.append(gen.add(msgs, run_id, answer, query=kq.extract_sparql(answer),
                                        meta={**meta, **({"probs": p} if p else {})}))
                    gen.commit()
            return answer

        def timed_chat(*a, **kw) -> tuple[str, dict | None]:
            t = time.monotonic()
            try:
                out = chat_full(*a, extra=extra, **kw)
            finally:
                busy[0] += time.monotonic() - t
            return out["content"], token_probs(out["logprobs"], bool(args.top_probs)) if args.probs else None

        def ask_model(history: list[dict], message: str) -> tuple[str, dict | None]:
            for attempt in range(5):
                try:
                    return eng.llm.blocking(timed_chat, args.model, message, json_mode=False, timeout=1800,
                                            temperature=args.temperature, history=history,
                                            key=key + (sample, len(history) // 2), group=group)
                except LLMError as exc:
                    print(f"  llm, attempt {attempt + 1}: {exc}", file=sys.stderr, flush=True)
                    if attempt == 4 or "exceeds the available context" in str(exc):
                        raise
                    time.sleep(30 * (attempt + 1))
            raise AssertionError

        try:
            first = replay.get(row["id"]) if sample == 0 else None
            if first:
                probs.append(None)  # the replayed first answer: no model call, no probabilities
            raw, trace = judged(call, prompt, kq.extract_sparql, first=first, max_rounds=args.judge)
        except LLMError as exc:
            error = str(exc)
        sparql = kq.extract_sparql(raw) if raw else ""
        seconds = round(time.monotonic() - started, 1)
        if sparql:
            prepared, repairs = cr.prepare(sparql, names=not args.judge)
        else:
            prepared, repairs = "", []

        def score() -> tuple[dict, dict]:  # on the KG lane: the answer's query and the check queries
            kg_misses.n = 0
            result = (cr.run(endpoint, prepared, cache) if sparql
                      else {"error": error or "no query", "rows": 0, "columns": {}})
            failed = result["error"] is not None
            scored = (list_scores(row["query"], prepared, result["columns"], failed) if "limited_query" in row
                      else cr.scores(set(row["gold"]), result["columns"], failed))
            return result, ({**scored, "kg_pending": True} if getattr(kg_misses, "n", 0) else scored)

        result, scores = eng.kg.blocking(score, key=key)
        entry = {"id": row["id"], "sample": sample, "base_id": row["base_id"], "mutation_count": row["mutation_count"],
                "step": (f"{row['chain'][-1]['name']}:{row['chain'][-1]['kind']}" if row["chain"] else None),
                "question": row["question"], "query": row["query"], "limited": "limited_query" in row,
                "gold_count": row["gold_count"], "model": args.model, "temperature": args.temperature,
                "raw": raw, "judge": trace, "generated_query": sparql, "prepared_query": prepared, "repairs": repairs,
                "llm_seconds": round(busy[0], 2), "wall_seconds": seconds,
                **({"probs": probs} if args.probs else {}), "llm_error": error, "error": result["error"], "rows": result["rows"],
                **scores, "solved": scores["f1"] == 1.0,
                **({"slice": "all"} if extra_range == "all" else
                   {"extra_slices": extra_of[row["base_id"]]} if slice_mode == "mixed" else {})}
        if gen is not None and gids:  # the scores on the answer the row keeps (the last round)
            with gen_lock:
                gen.update_generation(gids[-1], meta={"solved": scores["f1"] == 1.0, "f1": scores["f1"],
                                                      "error": result["error"]})
                gen.commit()
        return entry

    async def bases():
        """The kept base queries with their levels, as the stream finishes them (`--follow`)."""
        asked: set[str] = set()
        while True:
            finished = [json.loads(line) for line in jsonl_lines(args.dir / "bases.jsonl")] \
                if (args.dir / "bases.jsonl").exists() else []
            kept = [b["id"] for b in finished if "depth" in b and "skipped" not in b and b["id"] not in asked]
            stopped = (args.dir / "STOP").exists()  # read before the levels: a base finished after it is seen next round
            rows = [json.loads(line) for line in jsonl_lines(args.dir / "levels.jsonl")] if kept else []
            for base_id in kept:
                asked.add(base_id)
                levels = [r for r in rows if r["base_id"] == base_id]
                if levels and not all((r["id"], k) in done for r in levels for k in range(args.samples)):
                    yield base_id, levels
            if not args.follow or (stopped and not kept):
                return
            if not kept:
                await asyncio.sleep(60)

    order = itertools.count()
    out = target.open("a")

    async def base(item: tuple[str, list[dict]]) -> None:
        base_id, levels = item
        i = next(order)
        path = slices / f"{base_id}.ttl"
        if slice_mode == "none":  # no slice in the prompt: none fetched (2026-11-21)
            path = None
        elif not path.exists() and args.kg_offline:
            print(f"{base_id}: no slice yet (--kg-offline), skipped", flush=True)
            return
        if path is not None and not path.exists():
            path.write_text(await eng.kg.call(make_slice, levels, endpoint, key=(i,)))
        kg = path.read_text() if path is not None else ""
        if slice_mode == "mixed":
            kg = mixed_slice(base_id, kg)
        todo = [(j, row, k) for j, row in enumerate(levels) for k in range(args.samples) if (row["id"], k) not in done]
        line = []
        for next_entry in asyncio.as_completed([eng.thread(ask, row, kg, (i, j), base_id, k) for j, row, k in todo]):
            entry = await next_entry
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out.flush()
            done.add((entry["id"], entry["sample"]))
            line.append(f"{entry['step'] or 'base'}" + (f"#{entry['sample']}" if args.samples > 1 else "")
                        + f" {int(entry['solved'])}")
        print(f"{base_id}: " + ", ".join(line), flush=True)

    eng.run(eng.window(base, bases(), size=args.lookahead))
    out.close()
    print(eng.report(), flush=True)
    if gen is not None:
        gen.close()
    got = [json.loads(line) for line in jsonl_lines(target)]
    for k in (0, 1):
        level = [r for r in got if r["mutation_count"] == k]
        if level:
            print(f"m{k}: {len(level)} questions, solved {sum(r['solved'] for r in level) / len(level):.3f}")


if __name__ == "__main__":
    main()
