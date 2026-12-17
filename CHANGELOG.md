# Changelog

## Unreleased

- PDFs parse with PDFium (pypdfium2) instead of pypdf: 41 of 84 FinanceBench filings failed before (owner-password encryption, oversized layout text, NUL characters); all now ingest, 16x faster, with more gold evidence numbers kept. `ingest --parser docling` adds Docling's Markdown tables and headings, parsing one PDF at a time (on 4 FinanceBench filings: one more gold page found in 10 questions, at 16x the indexing time). Indexes rebuild once (extraction signature v5).
- `--profile auto|laptop|workstation|server` and `doctor`: per-stage capability tiers from hosted services and llama-server down to local ONNX and BM25, with the plan recorded in the index and the encoder pinned.
- Hosted adapters: Voyage 4 Large, Gemini Embedding, Cohere Rerank 4 Pro, zerank-2, Claude (official SDK, `anthropic` extra), OpenAI and Gemini chat; llama-server components for encoder, reranker and chat.
- `serve`: HTTP API with one index per tenant, bearer keys, admin-only ingest and an audit log. `mcp`: read-only MCP tools for agents (`mcp` extra).
- `ask --agent`: model-driven search, reading, citation extraction and calculation; malformed steps are reported back to the model instead of failing the answer, and running out of steps answers from gathered evidence.
- `--domain finance|law|healthcare|trading`: domain packs with answer guidance; healthcare stays local-only unless `RAG_ALLOW_NETWORK=1`.
- `--as-of` / `search(as_of=...)`: point-in-time retrieval over ISO `published` metadata, excluding undated and later documents. SEC XBRL company-facts JSON ingests as one section per concept.
- `--preset quality`: EmbeddingGemma-300M int8 hybrid, the best measured local retrieval (FiQA NDCG@10 0.459 against 0.395 for `hybrid`; CUAD -0.7 points), and the first local encoder in the workstation and server profiles. `hybrid` is unchanged.
- `Answer.detail` reports why generation failed validation; a citation rejection names the unknown source_id or the quote that wasn't found.
- Cited-answer validation, tuned on real FinanceBench answers (0 of 10 accepted before): quotes match across PDF line breaks while numbers must stay whole; a parenthesized quote number "(1,577)" supports its absolute value; claims may restate years and identifier numbers from the question and numbers in the cited documents' metadata (never an amount the question asks about); units may come from anywhere in the cited evidence window (a table's "(Millions)" header), never from the question; a rejected answer gets one repair turn with the reason; at most 5 one-sentence claims.
- `pg_store.PgIndex` and `serve --postgres DSN`: a Postgres store with FORCE ROW LEVEL SECURITY per tenant, BM25 computed in SQL over a postings table (SciFact NDCG@10 0.687 against FTS5's 0.682), pgvector HNSW, and the same staging, fusion and windows as the SQLite store (`postgres` extra).
- `ingest --enrich`: an LLM context sentence per chunk for search and ranking, never cited, cached by content hash. `evaluate(enricher=...)` and `scripts/benchmark_enrich.py` measure it on a judged dataset.

- Add named presets: `--preset lexical|hybrid|rerank` on the CLI and `rag_pipeline.preset(name)` in Python. A preset is a bundled configuration; `--config` sections override its sections, and nothing is selected unless a preset or provider is named. Measurements are in [testing](docs/TESTING.md).
- Add relative-score fusion (`fusion="relative"`, min-max normalized BM25 and cosine) and `dense_weight` for both fusion methods. Defaults keep the previous unweighted RRF ranking exactly.
- Add `rerank_candidates`: the reranker rescores only the top fused chunks and the rest keep their fused order below them.
- Filtered dense queries select rows of the in-memory vector matrix instead of streaming every scoped vector from SQLite; streamed blocks unpack in one buffer per 4,096 rows.
- ONNX adapters run small batches as concurrent single-threaded sessions on every available CPU (`threads=None`), and ingest encodes 256-chunk windows sorted by length. With int8 weights, SciFact ingest with a bge-small-sized encoder fell from 660 s to 118 s on 4 cores.
- Documents parse a bounded window ahead on worker threads, so PDF extraction subprocesses overlap each other and encoding.
- `evaluate_rankings` accepts graded judgments and computes NDCG with linear gains; `scripts/prepare_beir.py` and `scripts/benchmark_beir.py` reproduce the BEIR SciFact, NFCorpus and FiQA measurements from pinned mirrors.

- Python 3.10 reached end of life in October 2026 and is no longer supported; `requires-python` is now `>=3.11` and CI tests 3.11 and 3.12. On 3.10 the audit tooling could only resolve `filelock` 4.1.0, which has unfixed CVEs (fixes need 3.11+).

- Heading context (`--contextual`) now applies only to Markdown and plain-text sources. Python/SQL comments, CSV/JSON records and PDF lines no longer become section headings or navigation nodes. Contextual indexes rebuild once on the next ingest; plain indexes are unaffected.
- Fenced code blocks follow CommonMark closing rules: a line such as ```` ```python ```` inside a block is content, not a closing fence, so code comments after it are no longer treated as headings.
- A metadata sidecar may use all 32 documented fields; the implicit default `title` no longer causes ingestion to fail.
- Citation unit checks treat `ms` and `milliseconds` as the same unit instead of rejecting correctly cited claims.
- `calculate` rejects non-string operand fields with a clear `ValueError` instead of an internal `AttributeError`.
- Verified per-query rankings are identical to 0.6.1 on the FinQA, CUAD and SciFact lexical proxies. Phrase/proximity queries, pseudo-relevance feedback, metadata-prefix changes and convex hybrid fusion were measured and not adopted because none improved all three benchmarks.

## 0.6.1

- Encode ordinary dense/hybrid queries before opening the evidence snapshot, then recheck model and dimension compatibility. Concurrent publication can checkpoint the WAL during encoding; explicit caller-owned snapshots remain intact.
- Verify the complete 98-question static FinQA retrieval replay and concurrent-writer regressions; no answer-quality gain claimed.

## 0.6.0

- Add source-bound numerical catalogs, deterministic Decimal programs and a bounded expression compiler, with original spans/revisions and explicit approved constants.
- Add scoped complete-context reasoning, configurable context budgets and provider request options; bound normalized extraction amplification and remove quadratic catalog/annotation copying.
- Publish real FinQA numerical QA calls, intervals, unsuccessful format controls and reproduction manifests. Execution validity does not establish semantic correctness or market leadership.

## 0.5.0

- Require explicit independent embedding/reranking/generation providers; remove CLI model lists and implicit model/vendor defaults. Add strict JSON configuration, installed factories, generic ONNX pooling/output/device settings and bounded server chat/reranking protocols.
- Make query/passage formatting explicit and signed; accept operator-declared immutable server versions. Dense/hybrid mode no longer silently falls back. Evaluation applies and records configured search budgets.
- Stage changed-document and token inference on disk before atomic live publication; detect peer-write conflicts and retain whole-update rollback. Batch candidate metadata queries. Fix metadata/heading shadowing and remove checkpoint-specific token-cache geometry caps in favor of a byte budget.
- Add end-to-end configured-provider/CLI contract checks, real concurrent-writer regressions and actual configurable ONNX verification. Record unresolved architecture limitations explicitly.

## 0.4.0

- Add opt-in extractive heading context, transactional 0.3 schema migration, exact software symbols and Python/SQL ingestion.
- Batch embeddings across documents, prune dense block losers with exact tie handling, and suppress overlapping returned evidence windows.
- Add optional pinned E5 query/passage encoding and adjacent numeric measurement/currency unit validation.
- Add full SciFact retrieval preparation/evaluation, six-domain context regressions and a synthetic dense scan ablation; document measured tradeoffs.
- Add projected ColBERT/ModernColBERT candidate scoring with transactional passage-token preparation; preserve original evidence/checkpoint compatibility.
- Add scoped bounded document navigation, source-ordered evidence and deterministic calculation tools; support contemporary self-hosted embedding models.
- Remove unnecessary reader-open schema writes so readers can open during long WAL indexing; document paper/OSS protocols and unsuccessful comparisons.

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog and this project follows Semantic Versioning.

## [0.3.0] - 2026-10-02

Breaking replacement of the split JSON/Chroma/LightRAG architecture with transactional SQLite FTS5 and optional pinned ONNX dense/reranking models. Removed vulnerable optional stack, graph rebuild/cleanup layers, redundant scripts/tests and obsolete plans. Original stores remain on disk for rollback; reingest source files using the new CLI/API.

Added explicit indexed company/year/jurisdiction filters, TXT/MD/CSV/JSON/JSONL ingestion, bounded PDF worker, original locators/offsets, evidence-only answers, quote-checked optional generation, source-bound decimal calculations and independently labeled row/span evaluations. Models/reranking/generation remain opt-in. See operations, testing and research for measured results and limitations.

## [0.2.0] - 2026-10-02

### Added
- Local `ingest --base-dir` command with bounded PDF chunks and automatic extraction-setting invalidation.
- Structured `QueryResult` with document/page citations and explicit failure states.
- Retrieval quality metrics (recall, precision, MRR, NDCG) for judged query sets.
- Package graph synchronization with isolated generations and atomic publication.
- Real persistent Chroma regression tests and Python 3.10/3.12 CI.
- Repeated benchmarks with median/p95 latency, correctness assertions, and a mutable backend simulator.

### Fixed
- Failed writes and malformed checkpoints no longer silently become successful/empty state.
- Unique temporary files, portable manifest locks, and validated manifest names.
- Removed/empty documents are pruned; stale vectors are deleted after replacement succeeds.
- Cleanup snapshots IDs before deletion to avoid offset-pagination skips.
- Index fingerprints include extraction versions, enriched text, and embedding signatures.
- Enrichment failures remain retryable; empty BM25 corpora no longer crash.
- Independent retrieval fallback, deterministic top-k ties, finite-score handling, async thread offloading, bounded prompts, and redacted generation errors.
- Installed-wheel smoke/ingestion commands no longer depend on repository scripts.

### Changed
- Dependabot version-update PRs disabled for pip and Actions; CI remains enabled with read-only permissions and pinned actions.
- Notebook dependencies moved to a modern optional extra; remote shell installation removed.
- See `docs/AUDIT-2026-10-02.md` for evidence, migration requirements, and remaining upstream advisories.

## [0.1.0] - 2026-03-10

### Added
- Modular `src/rag_pipeline` package extraction from notebook logic.
- CLI entrypoint (`rag-pipeline`) for test, validate, audit, smoke, and benchmark.
- Offline and env-gated live smoke framework.
- Notebook validation and pattern-audit scripts.
- Benchmark harness with memory and latency output.
- CI workflow with tests, notebook checks, and smoke checks.
- Integration tests verifying notebook wrapper delegation.
- Contributor/community docs and GitHub templates.

### Changed
- `Python3finale.ipynb` converted to thin orchestration wrappers over package logic.
- Documentation expanded to architecture, operations, testing, and roadmap.

### Removed
- Obsolete remediation backup assets and redundant helper code paths.
