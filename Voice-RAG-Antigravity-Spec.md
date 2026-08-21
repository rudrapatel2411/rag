# Voice-Enabled RAG Pipeline — Engineering Spec for Antigravity
### Project: #RAGInGoa Hackathon Build

---

## 0. Project Brief (context for the agent)

Build a voice-to-answer RAG pipeline: user speaks a question → transcribed → retrieved against a knowledge base → grounded answer generated → returned with latency metrics. Must run inside a real harness (retries, structured I/O, error recovery) with guardrails that refuse to answer when retrieval confidence is low.

**Confirmed Tech Stack:**

| Layer | Choice | Notes |
|---|---|---|
| STT | **Sarvam AI** — `saaras:v3` model, REST `/speech-to-text` endpoint, `mode="transcribe"` | Cloud API, needs `SARVAM_API_KEY`. Best-in-class for Hindi/Indic + code-mixed (Hinglish) speech. NOT fully open source — flag this to the user in Phase 1. |
| Chunking | Custom Python (fixed / recursive / semantic strategies) | Open source, no dependency |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Open source, local |
| Vector DB | **Supabase pgvector** | Already provisioned per user's existing stack. Needs `SUPABASE_URL` + `SUPABASE_SERVICE_KEY` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Open source, local |
| LLM Generation | **Ollama** (local) — `llama3.2:3b` or `qwen2.5:3b` | Fully free, local, no API key |
| Backend | **FastAPI** (Python) | REST endpoints + WebSocket option for streaming |
| Orchestration | Plain Python + `pydantic` (structured I/O) + `tenacity` (retries) | No heavy framework |
| Benchmarking | `numpy` percentile calc over real test queries | P50/P70/P100 |

**Note on "open source":** Sarvam AI and Supabase (hosted) are cloud services, not self-hostable open-source components in this setup. If a fully open-source alternative is needed later, swap Sarvam → `faster-whisper` and Supabase pgvector → local `FAISS`. Flagging this now so it's a documented trade-off, not a surprise later.

---

## 1. Required Credentials (gather before Phase 1)

- `SARVAM_API_KEY` — from https://dashboard.sarvam.ai
- `SUPABASE_URL` and `SUPABASE_SERVICE_KEY` — from existing Supabase project
- Ollama installed locally + model pulled (`ollama pull llama3.2:3b`) — no key needed

---

## 2. Folder Structure (target end state)

```
voice-rag-goa/
├── app/
│   ├── __init__.py
│   ├── config.py            # env vars, settings via pydantic-settings
│   ├── schemas.py           # Pydantic models — structured I/O contracts
│   ├── stt.py                # Sarvam AI STT client
│   ├── chunking.py           # fixed / recursive / semantic strategies
│   ├── embeddings.py         # sentence-transformers wrapper
│   ├── vectorstore.py        # Supabase pgvector client (insert + similarity search)
│   ├── retrieval.py          # search + cross-encoder rerank
│   ├── guardrails.py         # confidence threshold logic
│   ├── generation.py         # Ollama client
│   └── harness.py            # orchestrator: retries + timing + structured pipeline
├── scripts/
│   ├── setup_supabase.sql    # pgvector extension + table + index
│   └── ingest.py             # load knowledge_base.txt → chunk → embed → insert
├── data/
│   ├── knowledge_base.txt
│   └── test_audio/           # sample .wav files for benchmarking
├── benchmark.py               # P50/P70/P100 latency script
├── main.py                    # FastAPI app entrypoint
├── requirements.txt
├── .env.example
└── README.md
```

---

## 3. Build Phases

Each phase = one working, testable increment. Agent should NOT move to next phase until current phase's "Definition of Done" is verifiable.

---

### **Phase 0 — Environment & Scaffolding**

**Goal:** Empty-but-runnable project skeleton.

**Tasks:**
1. Create folder structure above.
2. `requirements.txt` with: `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `tenacity`, `sentence-transformers`, `supabase`, `numpy`, `requests`, `python-multipart`, `python-dotenv`.
3. `app/config.py` — load `SARVAM_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, `OLLAMA_MODEL` (default `llama3.2:3b`) via `pydantic-settings`.
4. `.env.example` with placeholder keys.
5. `main.py` — bare FastAPI app with a `/health` endpoint returning `{"status": "ok"}`.

**Definition of Done:** `uvicorn main:app --reload` runs, `GET /health` returns 200.

---

### **Phase 1 — Speech-to-Text (Sarvam AI)**

**Goal:** Audio file in → transcribed text out, with retries.

**Tasks:**
1. `app/schemas.py` → `TranscriptionResult(text: str, language_code: str, duration_ms: float)`.
2. `app/stt.py`:
   - Function `transcribe(audio_path: str) -> TranscriptionResult`
   - POST to Sarvam `/speech-to-text` REST endpoint, model=`saaras:v3`, `mode="transcribe"`, `language_code="unknown"` (auto-detect — handles Hinglish/code-mixed input well)
   - Auth header: `api-subscription-key: {SARVAM_API_KEY}`
   - Audio constraint: REST endpoint is sync and best for ≤30s clips — document this limit in code comments; note Batch API as the upgrade path for longer audio.
3. Wrap with `tenacity` retry (3 attempts, exponential backoff) for network/5xx errors.
4. Add `POST /transcribe` endpoint in `main.py` accepting file upload, returns `TranscriptionResult`.

**Definition of Done:** Upload a real `.wav`/`.mp3` file (Hindi, English, or Hinglish) via `/transcribe`, get back accurate JSON transcript.

---

### **Phase 2 — Engineered Chunking**

**Goal:** Three distinct chunking strategies, selectable, tested on the same source document.

**Tasks:**
1. `app/chunking.py`:
   - `fixed_size_chunking(text, chunk_size, overlap)`
   - `recursive_structure_chunking(text, max_len)` — respects paragraph/sentence boundaries
   - `semantic_chunking(text, similarity_threshold)` — breaks on embedding-similarity drop between sentences
   - `chunk_document(text, strategy: Literal["fixed","recursive","semantic"])` dispatcher
2. `app/schemas.py` → `Chunk(id: str, text: str, source: str, strategy: str)`.
3. Populate `data/knowledge_base.txt` with real domain content (ask user what domain — healthcare/MedLink docs, hackathon rules, whatever the demo covers).

**Definition of Done:** Running each strategy on `knowledge_base.txt` produces visibly different chunk boundaries; write a short comparison note (chunk count + avg length per strategy) to console for the demo slide.

---

### **Phase 3 — Embeddings + Supabase pgvector**

**Goal:** Chunks embedded and stored in Supabase, queryable by similarity.

**Tasks:**
1. `scripts/setup_supabase.sql`:
   ```sql
   create extension if not exists vector;
   create table if not exists rag_chunks (
     id uuid primary key default gen_random_uuid(),
     content text not null,
     source text,
     strategy text,
     embedding vector(384)
   );
   create index if not exists rag_chunks_embedding_idx
     on rag_chunks using ivfflat (embedding vector_cosine_ops) with (lists = 100);
   ```
   Run this manually in Supabase SQL editor first — agent should prompt user to confirm it's applied.
2. `app/embeddings.py` — `embed_texts(texts: list[str]) -> list[list[float]]` using `all-MiniLM-L6-v2`, `normalize_embeddings=True`.
3. `app/vectorstore.py`:
   - `insert_chunks(chunks: list[Chunk])` — embed + insert into `rag_chunks` via Supabase client
   - `similarity_search(query: str, k: int = 5) -> list[tuple[Chunk, float]]` — use Supabase RPC (`match_documents` function, cosine distance) or client-side `.rpc()` call
4. `scripts/ingest.py` — CLI script: read `knowledge_base.txt` → chunk (chosen strategy) → `insert_chunks`.

**Definition of Done:** `python scripts/ingest.py` populates Supabase table; a manual test query returns relevant chunks ranked by similarity.

---

### **Phase 4 — Retrieval + Reranking**

**Goal:** Better-than-raw-vector-search relevance via cross-encoder rerank.

**Tasks:**
1. `app/retrieval.py`:
   - `retrieve(query: str, k: int = 5, rerank_top: int = 3) -> list[tuple[Chunk, float]]`
   - Calls `vectorstore.similarity_search`, then reranks candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`
2. `app/schemas.py` → `RetrievalResult(chunks: list[Chunk], scores: list[float], query: str)`.

**Definition of Done:** Same query through `retrieve()` returns top-3 reranked chunks with scores; qualitatively better ordering than raw vector search alone (spot check 5 queries).

---

### **Phase 5 — Guardrails**

**Goal:** Pipeline refuses to answer when retrieval confidence is low.

**Tasks:**
1. `app/guardrails.py`:
   - `check_guardrail(results: list[tuple[Chunk, float]], min_score: float = 0.3) -> GuardrailDecision`
2. `app/schemas.py` → `GuardrailDecision(should_answer: bool, reason: str, max_score: float)`.
3. Tune `min_score` empirically: run 10 in-domain + 5 out-of-domain queries, pick threshold that separates them.

**Definition of Done:** In-domain query → `should_answer=True`. Deliberately out-of-scope query → `should_answer=False` with clear reason.

---

### **Phase 6 — Generation (Ollama)**

**Goal:** Grounded answer generation, context-restricted.

**Tasks:**
1. `app/generation.py`:
   - `generate_answer(query: str, context_chunks: list[str], model: str) -> str`
   - POST to `http://localhost:11434/api/generate`, `stream=False`, low temperature (0.1), prompt instructs model to answer ONLY from context and say "I don't have enough information" otherwise.
2. Wrap with `tenacity` retry (2 attempts) for connection errors (Ollama not running, etc.).

**Definition of Done:** Given retrieved chunks + query, returns a grounded answer; when context doesn't contain the answer, model correctly declines.

---

### **Phase 7 — Harness (Full Pipeline Orchestration)**

**Goal:** Wire everything together — audio in, structured response out, with per-stage timing.

**Tasks:**
1. `app/harness.py`:
   - `run_pipeline(audio_path: str) -> PipelineResponse`
   - Sequence: `safe_transcribe` → `retrieve` → `check_guardrail` → (if pass) `safe_generate` → assemble response
   - Capture `latency_ms` dict per stage: `stt_ms`, `retrieval_ms`, `guardrail_ms`, `generation_ms`, `total_ms`
   - On any stage failure, return structured error response (never raw exception).
2. `app/schemas.py` → `PipelineResponse(query, answer, grounded, latency_ms, sources)`.
3. `main.py` → `POST /ask` endpoint: accepts audio upload, calls `run_pipeline`, returns `PipelineResponse`.

**Definition of Done:** End-to-end call — upload audio → get grounded answer + full latency breakdown in one JSON response.

---

### **Phase 8 — Benchmarking (P50/P70/P100)**

**Goal:** Honest, reproducible latency numbers across real queries.

**Tasks:**
1. Record/collect ≥15 real test audio clips into `data/test_audio/` (mix of answerable + out-of-scope questions).
2. `benchmark.py`:
   - Run `run_pipeline` on each clip
   - Collect `total_ms` (and per-stage breakdown) into arrays
   - Compute P50/P70/P100 via `numpy.percentile`
   - Print a clean summary table + save to `benchmark_results.json`
3. Report `stt_ms`, `retrieval_ms`, `generation_ms` percentiles separately, not just total — this is what makes the benchmark credible.

**Definition of Done:** `python benchmark.py` outputs a full latency report from ≥15 real runs, not synthetic/mocked data.

---

### **Phase 9 — Demo Polish**

**Goal:** Judge-facing presentation layer.

**Tasks:**
1. Simple HTML/JS page (or reuse FastAPI + Jinja2) with a "Record" button (browser `MediaRecorder` API) → sends audio to `/ask` → displays transcript, retrieved chunks + scores, guardrail decision, final answer, and latency breakdown live.
2. Prepare one deliberately out-of-scope demo query to showcase the guardrail rejecting gracefully.
3. Final README with setup instructions, architecture diagram (ASCII or Mermaid), and the benchmark results table.
4. Every deliverable/post tagged **#RAGInGoa**.

**Definition of Done:** Live demo-able end-to-end in front of judges with visible metrics.

---

## 4. Guardrail Reminders for the Agent

- Never fabricate Sarvam AI or Supabase response shapes — check actual API responses during Phase 1/3 and adjust `schemas.py` if field names differ from assumptions above.
- Keep every external call wrapped in `tenacity` retry — no bare `requests.post` calls in the final harness.
- Every pipeline stage must return a `pydantic` model — no raw dicts crossing module boundaries.
- Do not claim sub-200ms full-pipeline latency unless the benchmark data actually shows it — report real P50/P70/P100 numbers even if they're higher, and call out `stt_ms` vs `generation_ms` as the dominant cost.
