# Measuring the Difficulty of SPARQL Questions — code and data

Code, questions and model answers for the paper *What Makes a Knowledge Graph Question Hard for LLMs?* (draft; citation to follow).

## Experiments

| short | experiment | purpose | data |
|---|---|---|---|
| LC | Ladder Confirmation | the pre-registered test of the five-level difficulty ladder on 500 fresh bases; answered by gemma-4-26B-A4B (reference), Qwen3.8-Flash-Next, gemma-4-31B, gpt-4o-mini | `experiments/data/ladder-confirmation/` |
| LR | Ladder Replication | the same test on 261 bases of an earlier run, reference model | `experiments/data/ladder-replication/` |

## Reproducing the tables from the published answers

No LLM and no DBpedia access is needed for this part. Python ≥ 3.11 with `numpy` and `scipy`.

```bash
export EXPERIMENTS_DATA=$PWD/experiments/data
L=DateCondition:after,Count:all,MultiValue:all,LocationCondition:elsewhere,Alive:all
# Tables 2-3: reference model, LC and LR
python experiments/scripts/kind_tiers.py ladder-confirmation/kg-gemma-4-26B-A4B-32K-MTP-2-t0-hints-v4-conv-strict --ladder $L
python experiments/scripts/kind_tiers.py ladder-replication/kg-gemma-4-26B-A4B-32K-MTP-2-t0-hints-v4-conv-strict --ladder $L
# Table 5: the other models on LC (likewise for Qwen3.8 and gpt-4o-mini)
python experiments/scripts/kind_tiers.py ladder-confirmation/kg-gemma-4-31B-32K-MTP-3-t0-hints-v4-conv-strict --ladder $L
# Section 7 (Tables 6-7, reliability, Kendall's W) and Appendix A
python analysis/modification_catalogue.py --appendix
```

## Re-running the pipeline

Generation and scoring query DBpedia (https://dbpedia.org/sparql) and need an OpenAI-compatible LLM server
(`LLM_BASE_URL`; llama.cpp in our runs). The DBpedia mirror snapshot used in MC (24 GB) and the query caches are not
part of this repository. Please keep the load on the public DBpedia endpoint low: the scripts wait 1.5–2 s between
requests.

## Data formats

One JSON object per line. A question row (`levels.jsonl`, `cases.jsonl`): `id`, `base_id`/`base`, `chain` (the
modification: class, kind, predicate), `question`, `query`, `gold`, `gold_count`, and `limited_query` for "Name a
few" questions. A run row adds `raw` (the model's text), `generated_query`, `judge` (rewrites), `error`, `precision`,
`recall`, `f1`, `solved`, and the rescoring fields (`solved_raw`, `rescored_by`).
`experiments/data/classes-1b/` is an auxiliary file: the country resources used by the pre-registered exclusions.

## Licences

- Code: MIT (`LICENSE`).
- Data (`experiments/data/`) and documents (`docs/`): CC BY-SA 4.0 (`LICENSE-DATA.md`); the gold answers and KG slices
  are derived from DBpedia (CC BY-SA 3.0 / GFDL).
