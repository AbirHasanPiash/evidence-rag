# Evidence RAG: cited answers over news and SEC filings

[![CI](https://github.com/AbirHasanPiash/evidence-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/AbirHasanPiash/evidence-rag/actions/workflows/ci.yml)

> **Status: in progress.** Search, cited answers and a frozen eval set work today.
> Every number below was measured with the code in this repo.

Ask a question about 609 news articles and 84 SEC filings. The answer cites the passages it
came from, or says that the documents don't hold it.

## Problem

Analysts ask questions whose answers are spread over several documents. A chatbot answers
quickly, but nobody can check it. This one shows its sources, and I measure how often search
and answers fail.

## Results so far

| Version | recall@10 (news) | recall@10 (filings) | all-evidence@10 | p95 latency | Cost / 1k questions |
|---|---|---|---|---|---|
| Baseline: 200-word chunks, vector search | 0.48 (0.41-0.56) | 0.51 (0.36-0.67) | 0.29 (0.21-0.38) | 5.1 s | $0.56 |

- **Eval set:** 550 benchmark questions, split before the first score. 136 are for development
  and 414 stay sealed for one final test. The search columns use the 111 development questions
  that have evidence.
- **recall@10** is the share of a question's evidence found in the top 10 results.
  **all-evidence@10** is how often the top 10 hold all of it. Brackets are 95% bootstrap intervals.
- **Latency and cost** cover the model call only: `gemini-3.5-flash-lite` at its paid price.

## What doesn't work yet

- **Search misses too much.** For 71% of the questions, some evidence isn't in the top 10.
- **It declines too often.** It declined all 25 questions that have no answer, but also 72 of
  the 111 that have one.
- **Of 50 answers I graded by hand, 20 passed** (40%, 95% interval 26%-54%). In 24 of the 30
  fails, the passages that search returned didn't hold the answer.

## How it works

1. **Parse and chunk.** Docling reads the PDFs. Each 200-word chunk keeps its page and section.
   That gives 43,454 chunks.
2. **Search.** Qwen3-Embedding-0.6B runs locally. Postgres with pgvector finds the closest chunks.
3. **Answer.** A small Gemini model gets the top five chunks. It's told to cite them or decline.
4. **Measure.** Search and answers are scored separately, because their fixes are different.

## Next

- Read the failures one by one, and count the reasons
- Keyword search and reranking, each compared with this baseline on the same questions
- An LLM judge, checked against my own labels
- A CI gate that blocks a pull request when search gets worse

## Security and privacy

- Retrieved text is reference material: the prompt tells the model to ignore instructions in it.
- Keys stay in `.env`, and a gitleaks hook checks every commit for secrets.
- Questions and passages from two public benchmarks go to Google's API, and to Langfuse if its
  keys are set. No private data is used.

## Run it

Needs Docker, uv, pre-commit and a Gemini API key. Tested on a MacBook with an M4 chip.

```bash
git clone https://github.com/AbirHasanPiash/evidence-rag.git && cd evidence-rag
cp .env.example .env   # then add your Gemini key
make setup             # dependencies and git hooks
make check             # lint, format check, tests: needs no key
make up                # Postgres with pgvector
make data              # download both benchmarks
make parse ingest      # a few hours: read the PDFs, then embed everything
make score             # the search columns of the table
make answer            # cited answers for the 50 pilot questions
```

## Data

- News articles and questions: [MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG), ODC-BY
- Filings and questions: [FinanceBench](https://github.com/patronus-ai/financebench), CC BY-NC 4.0.
  `make data` downloads them. They aren't stored in this repo.

---

License: MIT. Part of a year-long build plan by [AbirHasanPiash](https://github.com/AbirHasanPiash).
