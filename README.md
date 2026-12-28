# Uncertainty-Aware RAG

**A research-paper assistant on a free, local LLM that knows when it doesn't know.**

[![CI](https://github.com/Sepideh-Adamiat/uncertainty-aware-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Sepideh-Adamiat/uncertainty-aware-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> 🚧 **Work in progress.** This README describes the goal of the project. Results will be added
> as they are measured; nothing below is a claimed result yet.

## The problem

Retrieval-augmented generation (RAG) assistants answer questions about documents, but they answer
*every* question, and they sound just as confident when they are wrong. For scientific papers,
a fluent but unsupported answer is worse than no answer.

## The idea

This assistant estimates the **probability that its answer is correct**, and acts on it:

| Calibrated confidence | Action |
|---|---|
| High | Answer, with citations to the paper |
| Medium | Answer, flagged as uncertain |
| Low, weak evidence | Rewrite the query and retrieve again |
| Still low | Say *"I don't know"* and show the closest evidence |

How the confidence is computed:

1. **Uncertainty signals**: retrieval similarity, *semantic entropy* over several sampled answers
   (do the answers agree in meaning?), and groundedness (does the retrieved text support the answer?).
2. **Bayesian calibration**: a Bayesian logistic regression turns the signals into one probability,
   which stays well calibrated even with a small calibration set.
3. **Conformal risk control**: the abstention threshold is chosen so that the error rate on answered
   questions stays below a target level (e.g. 10%) with a finite-sample statistical guarantee.

Everything runs locally on a laptop with open models through [Ollama](https://ollama.com): no API
costs, and no data leaves the machine.

## Planned evaluation

- **Benchmark:** [QASPER](https://huggingface.co/datasets/allenai/qasper), questions written by
  researchers about NLP papers, including unanswerable ones.
- **Baselines:** no retrieval, plain RAG, RAG with self-reported confidence, best single signal.
- **Metrics:** risk–coverage curve (error rate vs. share of questions answered), AUROC for error
  detection, calibration error, abstention quality, latency.
- **Grading:** LLM judge validated against 100 hand-labelled answers.

## Quickstart (current state)

Requirements: [Ollama](https://ollama.com/download) and [uv](https://docs.astral.sh/uv/).

```bash
ollama pull qwen3:4b-instruct
ollama pull nomic-embed-text

git clone https://github.com/Sepideh-Adamiat/uncertainty-aware-rag.git
cd uncertainty-aware-rag
uv sync
uv run uarag check                 # is Ollama running, are the models installed?
uv run uarag index paper.pdf       # parse, chunk and embed once (cached)
uv run uarag ask --pdf paper.pdf "Which environment is used to evaluate the method?"
```

Example output:

```text
The Mountain Car environment is used to evaluate the method. [1][2][3]

Sources:
  [1] pp. 14-15: the proposed controller (right) for the Mountain Car environment. ...
  [2] pp. 13-14: Inference in the Mountain Car Agent ...
  [3] pp. 2-3: environment is shown in Fig. 1 (left), illustrating the mountain profile ...
```

A question the paper cannot answer gets *"I don't know based on the provided passages."*
Add `--show-passages` to see every retrieved passage with its similarity score.

Settings can be changed with environment variables, e.g. `UARAG_MODEL=gemma3:4b`,
`UARAG_TOP_K=8` or `UARAG_CHUNK_WORDS=300` (see `src/uarag/config.py`).

## How it is built

```text
PDF ─► pages (PyMuPDF, headers/footers removed) ─► overlapping chunks with page ranges
    ─► embeddings (nomic-embed-text) ─► cosine search ─► prompt with numbered passages
    ─► local LLM answer ─► citations parsed back to pages, abstention detected
```

- One small `OllamaClient` is the only code that talks to the model, so tests run without it.
- Model responses are cached in SQLite when they are reproducible (greedy, or sampled with
  a fixed seed): evaluation runs can be re-analysed without re-running the model.
- The index of each PDF is cached on disk, keyed by file contents, embedding model and
  chunk settings.

## Roadmap

- [x] Project setup: packaging, tests, CI, local model client
- [x] Core RAG: PDF parsing, chunking, embeddings, retrieval with page citations
- [ ] Evaluation harness on QASPER and baselines
- [ ] Uncertainty signals, Bayesian calibration, conformal abstention, retrieve-again loop
- [ ] Demo UI (Streamlit), API (FastAPI) and Docker Compose
- [ ] Results, plots and write-up

## Development

```bash
uv sync                        # install dependencies, including dev tools
uv run pytest                  # unit tests (no model server needed)
uv run ruff check . && uv run ruff format --check .
uv run pre-commit install      # run the linters automatically before each commit
```

## Background

Built by Sepideh Adamiat, whose PhD (Eindhoven University of Technology) is on Bayesian inference
and message passing. This project applies the same principle, knowing what you don't know, to
LLM systems.

## License

MIT
