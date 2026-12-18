# Data licence

Everything under `experiments/data/` and `docs/` is licensed under the
**Creative Commons Attribution-ShareAlike 4.0 International** licence (CC BY-SA 4.0).

Full legal text: https://creativecommons.org/licenses/by-sa/4.0/legalcode
Summary: https://creativecommons.org/licenses/by-sa/4.0/

You may share and adapt the data for any purpose, including commercially, provided that you give appropriate credit
(cite the paper, see `README.md`), indicate changes, and distribute your contributions under the same licence.

## Sources

- **DBpedia.** The gold answers, the knowledge-graph slices (`slices/*.ttl`), the resource types and the ontology
  axioms (`dbpedia-2022.12/ontology.nt`) were retrieved from DBpedia (https://www.dbpedia.org/), whose data are
  licensed under CC BY-SA 3.0 and the GNU Free Documentation License. The share-alike terms of that licence are why
  these data are released under CC BY-SA.
- **Model outputs.** The `raw` and `generated_query` fields contain answers produced by the language models named in
  the run directory names (gemma-4, Qwen3.8, Qwen4, Mistral-Small-4 run locally; gpt-4o-mini through the OpenAI
  API). They are released as research data under the same licence, subject to the terms of the respective model
  providers.
