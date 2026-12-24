# Eval data

`eval_sets.json` lists question IDs only. To rebuild the data, run `make data`.

| Source | Used for | Licence |
|---|---|---|
| [MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) | 400 sampled questions, stratified by type | ODC-BY |
| [FinanceBench](https://github.com/patronus-ai/financebench) | All 150 questions | CC BY-NC 4.0: not committed here |

Sampling: seed 20261115 in `src/evidence_rag/eval_sets.py`.
Gold labels are the benchmarks' own. Human answer labels stay local in `evals/labels/`,
because they contain FinanceBench text.
