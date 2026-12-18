#!/usr/bin/env python3
"""The ladder questions (harder-11, setting A: KG slice, hints, T 0) for an OpenAI model via the Batch API
(2026-12-12: a cheap weak OpenAI model, scouting first; rules: developers.openai.com/api/docs/guides/batch).

No API key is needed here: this script only writes batch input files and reads the result files; the operator uploads
and downloads on the host. The prompt is ask.py's, built by the same code (template kq.kg_prompt_hints(v, "own"),
the base's slice from <source>/slices, the question), as one user message to /v1/chat/completions.

The syntax judge (ask.py --judge 3) runs as rounds of batches: after round k is ingested, every answer whose query
is not valid SPARQL 1.1 (sparql_judge.syntax_error) goes into round k+1 with the conversation so far and the judge's
FEEDBACK message, at most 3 rewrites, as in sparql_judge.judged. When no round is pending, `ingest` writes
replay.jsonl ({id: rounds}); scoring is ask.py on it (--replay-rounds), offline for the model, live DBpedia for the
answers, the same scoring as the local models.

  prepare --name scout-h11 --bases 40 [--skip 0] [--model gpt-4o-mini] [--hints v4]
      -> data/openai/NAME/round0.jsonl, manifest.json, feeder/ (bases.jsonl subset; levels.jsonl, slices -> source)
  ingest --name NAME --round K OUTPUT.jsonl [ERRORS.jsonl]
      -> answers.json; round{K+1}.jsonl if some queries need a rewrite, else replay.jsonl + the ask.py command
  status --name NAME
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paths import DATA  # noqa: E402
from stream import jsonl_lines, kq  # noqa: E402
from sparql_judge import FEEDBACK, MAX_ROUNDS, syntax_error  # noqa: E402

OUT = DATA / "openai"
URL = "/v1/chat/completions"
# USD per 1M tokens, Batch API (pricing page, 2026-12-12): input, output
PRICES = {"gpt-4o-mini": (0.075, 0.30), "gpt-6-luna": (0.05, 0.25), "gpt-5.4-nano": (0.10, 0.625),
          "gpt-4.1-mini": (0.20, 0.80)}
MAX_TOKENS = 2048  # an answer is one SPARQL query with a few lines around it


def line(cid: str, model: str, messages: list[dict]) -> str:
    body = {"model": model, "messages": messages, "temperature": 0, "seed": 7, "max_tokens": MAX_TOKENS}
    return json.dumps({"custom_id": cid, "method": "POST", "url": URL, "body": body}, ensure_ascii=False)


def write_round(d: Path, k: int, man: dict, convs: dict[str, list[dict]]) -> None:
    path = d / f"round{k}.jsonl"
    chars = 0
    with path.open("w") as f:
        for i, msgs in convs.items():
            f.write(line(f"{man['cid'][i]}-r{k}", man["model"], msgs) + "\n")
            chars += sum(len(m["content"]) for m in msgs)
    tok_in = chars / 3.5  # rough: SPARQL and Turtle tokenise densely
    tok_out = len(convs) * 250
    pin, pout = PRICES.get(man["model"], (float("nan"),) * 2)
    print(f"{path}: {len(convs)} requests, {path.stat().st_size / 1e6:.1f} MB, ~{tok_in / 1e6:.2f}M input tokens, "
          f"~${tok_in / 1e6 * pin + tok_out / 1e6 * pout:.2f} (batch prices, output ~250 tokens per answer)")


def prepare(a) -> None:
    src = DATA / a.source
    d = OUT / a.name
    if (d / "manifest.json").exists():
        sys.exit(f"{d} exists")
    kept = [json.loads(x) for x in jsonl_lines(src / "bases.jsonl")]
    kept = [b for b in kept if "depth" in b and "skipped" not in b][a.skip: a.skip + a.bases]
    ids = {b["id"] for b in kept}
    rows = [r for r in map(json.loads, jsonl_lines(src / "levels.jsonl")) if r["base_id"] in ids]
    feeder = d / "feeder"
    feeder.mkdir(parents=True)
    with (feeder / "bases.jsonl").open("w") as f:
        for b in kept:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")
    (feeder / "levels.jsonl").symlink_to((src / "levels.jsonl").resolve())
    (feeder / "slices").symlink_to((src / "slices").resolve())
    template = kq.kg_prompt_hints(a.hints, "own")
    man = {"model": a.model, "source": a.source, "hints": a.hints, "bases": [b["id"] for b in kept],
           "cid": {}, "prompt": {}, "max_rounds": MAX_ROUNDS}
    convs = {}
    for n, r in enumerate(rows):
        kg = (src / "slices" / f"{r['base_id']}.ttl").read_text()
        prompt = template.format(kg=kg, question=r["question"], answer_form=kq.ANSWER_FORM)
        man["cid"][r["id"]] = f"q{n:05d}"  # custom_id: short, unique
        convs[r["id"]] = [{"role": "user", "content": prompt}]
    (d / "prompts.json").write_text(json.dumps({i: m[0]["content"] for i, m in convs.items()}, ensure_ascii=False))
    (d / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    (d / "answers.json").write_text("{}")
    steps = {}
    for r in rows:
        s = f"{r['chain'][-1]['name']}:{r['chain'][-1]['kind']}" if r["chain"] else "base"
        steps[s] = steps.get(s, 0) + 1
    print(f"{len(kept)} bases ({a.source}, kept, from #{a.skip + 1}), {len(rows)} questions: {steps}")
    write_round(d, 0, man, convs)


def ingest(a) -> None:
    d = OUT / a.name
    man = json.loads((d / "manifest.json").read_text())
    answers: dict[str, list[str]] = json.loads((d / "answers.json").read_text())
    by_cid = {f"{c}-r{a.round}": i for i, c in man["cid"].items()}
    asked = {json.loads(x)["custom_id"] for x in (d / f"round{a.round}.jsonl").open()}
    got, failed = 0, []
    for path in a.files:
        for x in open(path):
            o = json.loads(x)
            i = by_cid.get(o["custom_id"])
            if i is None:
                sys.exit(f"{path}: custom_id {o['custom_id']} is not in round {a.round}")
            resp = o.get("response") or {}
            if o.get("error") or resp.get("status_code") != 200:
                failed.append((o["custom_id"], o.get("error") or resp.get("body", {}).get("error")))
                continue
            choice = resp["body"]["choices"][0]
            text = choice["message"].get("content") or ""
            rounds = answers.setdefault(i, [])
            if len(rounds) != a.round:
                sys.exit(f"{i}: has {len(rounds)} rounds, ingesting round {a.round} (twice?)")
            rounds.append(text)
            got += 1
            if choice.get("finish_reason") != "stop":
                print(f"  {o['custom_id']}: finish_reason {choice.get('finish_reason')}")
    missing = asked - {f"{man['cid'][i]}-r{a.round}" for i, r in answers.items() if len(r) > a.round}
    print(f"round {a.round}: {got} answers, {len(failed)} failed, {len(missing)} of {len(asked)} without an answer")
    for cid, err in failed[:10]:
        print(f"  {cid}: {err}")
    (d / "answers.json").write_text(json.dumps(answers, ensure_ascii=False))
    if missing:
        print("resubmit the missing ones before the next round (same round file, filtered by custom_id)")
        return
    prompts = json.loads((d / "prompts.json").read_text())
    nxt = {}
    for i, rounds in answers.items():
        if len(rounds) != a.round + 1 or len(rounds) > man["max_rounds"]:
            continue  # stopped earlier, or the rewrites are used up
        err = syntax_error(kq.extract_sparql(rounds[-1]) if rounds[-1] else "")
        if err is None:
            continue
        msgs = [{"role": "user", "content": prompts[i]}]
        for k, raw in enumerate(rounds):
            msgs.append({"role": "assistant", "content": raw})
            e = err if k == len(rounds) - 1 else syntax_error(kq.extract_sparql(raw) if raw else "")
            msgs.append({"role": "user", "content": FEEDBACK.format(error=e)})
        nxt[i] = msgs
    if nxt:
        print(f"{len(nxt)} queries are not valid SPARQL 1.1: judge round {a.round + 1}")
        write_round(d, a.round + 1, man, nxt)
        return
    with (d / "replay.jsonl").open("w") as f:
        for i, rounds in answers.items():
            f.write(json.dumps({"id": i, "model": man["model"], "temperature": 0.0, "rounds": rounds},
                               ensure_ascii=False) + "\n")
    print(f"done: {d / 'replay.jsonl'} ({len(answers)} questions). Score (repo root):\n"
          f"  python experiments/scripts/ask.py --model {man['model']} --dir {d.relative_to(DATA.parent.parent)}/feeder "
          f"--temperature 0 --hints {man['hints']} --delay 2 --no-cache --replay-rounds {d.relative_to(DATA.parent.parent)}/replay.jsonl "
          f"--out experiments/data/{man['source']}/kg-{man['model']}-t0-hints-{man['hints']}-{a.name}")


def status(a) -> None:
    d = OUT / a.name
    man = json.loads((d / "manifest.json").read_text())
    answers = json.loads((d / "answers.json").read_text())
    rounds = sorted(int(p.stem[5:]) for p in d.glob("round*.jsonl"))
    print(f"{a.name}: {man['model']}, {len(man['cid'])} questions, rounds written {rounds}, answered {len(answers)}, "
          f"replay {'ready' if (d / 'replay.jsonl').exists() else 'not yet'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--name", required=True)
    q.add_argument("--source", default="harder-11")
    q.add_argument("--bases", type=int, required=True)
    q.add_argument("--skip", type=int, default=0)
    q.add_argument("--model", default="gpt-4o-mini")
    q.add_argument("--hints", default="v4")
    q = sub.add_parser("ingest")
    q.add_argument("--name", required=True)
    q.add_argument("--round", type=int, required=True)
    q.add_argument("files", nargs="+")
    q = sub.add_parser("status")
    q.add_argument("--name", required=True)
    a = p.parse_args()
    {"prepare": prepare, "ingest": ingest, "status": status}[a.cmd](a)


if __name__ == "__main__":
    main()
