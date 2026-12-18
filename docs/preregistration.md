# Pre-registration of the difficulty ladder

The ladder and its test were written in the lab notebook before the answers of the Ladder Confirmation experiment
(LC) were seen. The timestamp is that of the notebook entry (UTC); the notebook was committed to version control
later, together with the results, so the timestamp is not independently verifiable.

## The hypothesis

For gemma-4-26B-A4B (temperature 0, ladder protocol: KG slice and hints in the prompt), the five modification classes
are strictly ordered by difficulty:

**DateCondition:after < Count < MultiValue < LocationCondition:elsewhere < Alive**

## The test

- Difficulty: h = P(modified question failed | base question solved), per base and class.
- Scoring fixed in advance: convention pass (`dbp:` twin of a `dbo:` property), strict pass for "Name a few"
  questions (the query re-run without its LIMIT, every returned IRI must be gold), F1 = 1 otherwise, row-capped gold
  answers recomputed with DISTINCT (`rescore_conventions.py`, `rescore_strict.py`).
- Four one-sided paired McNemar tests, one per consecutive step, over the bases where both classes were asked;
  Holm correction over the four; the exclusions of `relative_hazard.units` (`kind_tiers.py --ladder`).
- Bases: 100 per predicate, seed 12, disjoint from every base of all earlier runs; 500 kept.

## Before LC

The same ladder had held 4 of 4 steps as a secondary hypothesis on the 261 bases of an earlier run, published as the
Ladder Replication experiment (LR).

## Entry and result

- Notebook entry: 2026-11-15 18:39 UTC.
- Result (notebook 2026-11-17 00:30 UTC): 4 of 4 steps significant — Table 3 of the paper:

| step | a / b | Holm p |
|---|---|---|
| DateCondition:after < Count | 1 / 17 | 0.0003 |
| Count < MultiValue | 13 / 34 | 0.003 |
| MultiValue < LocationCondition:elsewhere | 13 / 62 | < 10⁻⁴ |
| LocationCondition:elsewhere < Alive | 4 / 104 | < 10⁻⁴ |

a / b: bases where only the easier / only the harder class failed. Reproduce with

```bash
EXPERIMENTS_DATA=$PWD/experiments/data python experiments/scripts/kind_tiers.py \
  ladder-confirmation/kg-gemma-4-26B-A4B-32K-MTP-2-t0-hints-v4-conv-strict \
  --ladder DateCondition:after,Count:all,MultiValue:all,LocationCondition:elsewhere,Alive:all
```

## Later runs

The same test, unchanged, was applied to Qwen3.8-Flash-Next, gemma-4-31B and gpt-4o-mini on the LC questions
(Table 5 of the paper).
