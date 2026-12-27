# Async LLM Gateway with Rate Limiting and Conservative Caching

A local AI-infrastructure prototype that puts authentication, request quotas,
bounded inference admission and conservative response reuse in front of an LLM.
It exposes a small non-streaming chat API through FastAPI and pooled async HTTPX.

Use it to inspect resource protection, tenant isolation and failure cleanup, or
demonstrate those behaviors in a technical interview. Genuine Ollama Gemma 3 1B
inference is verified on Linux and Apple M5/macOS. The default demo uses a
deterministic mock HTTP backend and needs no model weights or Ollama server.

**Operating scope — one worker, loopback only, process-local state.**
M01–M09 are complete. The product-polish regression pass has **306 passing tests,
zero failures and zero skips**. Historical release evidence and the current
validation record are in [PLAN.md](PLAN.md).

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).
From a fresh checkout, run

```sh
git clone https://github.com/Sharvil9/04-llm-gateway.git
cd 04-llm-gateway
export UV_CACHE_DIR="$PWD/.cache/uv"
uv sync --locked
.venv/bin/python -m devtools.demo
```

The command starts owned temporary services on loopback, generates ephemeral
credentials, runs real HTTP checks and prints observed results. It cleans up
its services and temporary configuration on exit. Run it again to repeat the
demonstration, or press Ctrl-C to stop it.

The default installation includes the core gateway and development tools.
The optional semantic dependencies and embedding assets are separate.

## What the demo shows

| Scenario | Observable behavior |
| --- | --- |
| Authenticated forwarding | HTTP 200 from the deterministic mock |
| Authentication rejection | HTTP 401 |
| Exact response reuse | MISS followed by HIT, with fewer upstream calls |
| Ineligible cache request | BYPASS reaches the backend |
| Per-client request quota | HTTP 429 and Retry-After |
| Full inference capacity | HTTP 503 with bounded active operations |
| Backend deadline | HTTP 504 and released gateway capacity |
| Recovery | A subsequent request succeeds after controlled overload rejection |

The terminal summary shows expected and actual statuses, cache dispositions,
upstream-call counts and pass/fail outcomes. An unsuccessful required check
returns a nonzero exit status. Mock forwarding, cached replay and rejected
requests are labeled separately.

For persistent mock servers, a manual request and explicit shutdown commands,
use the [usage guide](docs/usage.md#manual-mock-server).

## Implemented capabilities

- Bearer authentication and stable client identities, with fixed operator-configured
  model/backend routes and strict request/response validation.
- Per-client token-bucket request quotas and global inference admission with no
  admission waiting queue.
- Cooperative upstream deadlines, cancellation propagation and cleanup before
  releasing inference capacity.
- Opt-in exact-response caching with tenant/settings/revision partitions, bounded
  TTL/LRU storage and complete-response insertion after a successful ASGI send.
- Optional semantic reuse within reviewed phrase families, using pinned quantized
  MiniLM L3 ONNX embeddings as a retrieval filter.
- Operator-only aggregate metrics, request timing and upstream-attempt accounting.
- Deterministic HTTP fixtures, real Gemma integration, regression tests and
  preserved evaluation/benchmark artifacts.

## Request lifecycle

```mermaid
flowchart TD
    Client[Client completion request] --> Auth[Bearer authentication]
    Auth -->|accepted| Quota[Per-client request quota]
    Auth -->|401| Error[Send sanitized error]
    Quota -->|allowed| Validate[Body-size and strict schema validation]
    Quota -->|429| Error
    Validate -->|valid| Route[Fixed model and backend resolution]
    Validate -->|invalid| Error
    Route -->|known alias| Exact[Eligible exact-cache lookup]
    Route -->|unknown alias| Error
    Exact -->|hit| Replay[Replay cached response bytes]
    Exact -->|miss or bypass| Semantic[Optional reviewed-family semantic lookup]
    Semantic -->|hit| Replay
    Semantic -->|miss, bypass or busy| Admission[Global inference admission]
    Admission -->|503 when full| Error
    Admission -->|admitted| Backend[Configured HTTP backend]
    Backend --> Normalize[Validate and normalize response]
    Normalize --> Cleanup[Finish HTTP cleanup and release permit]
    Backend -->|failure or deadline| Cleanup
    Cleanup -->|success| Send[Send response]
    Cleanup -->|error| Error
    Replay --> Send
    Send -->|eligible upstream response after final send| Commit[Conditional cache insertion]
    Send -.-> Metrics[Aggregate operational metrics]
    Error -.-> Metrics
```

Cache hits still consume the applicable authenticated client's request quota.
They bypass inference admission and create no upstream call. Cache insertion
requires a complete eligible response, successful final ASGI send and compatibility
recheck. All state belongs to one process. The diagram shows the completion path
for `POST /v1/chat/completions`.

## Stack and API

Python 3.12+, FastAPI, Pydantic v2, HTTPX and Uvicorn. The semantic extra adds
NumPy, ONNX Runtime and Tokenizers. Models are explicit local assets.

| Endpoint | Access and purpose |
| --- | --- |
| `GET /healthz` | Public liveness |
| `GET /v1/models` | Client bearer key, public model aliases |
| `POST /v1/chat/completions` | Client bearer key, supported text-only chat fields |
| `GET /v1/metrics` | Separate operator key, aggregate metrics |

Unknown fields and coercions are rejected. Supported generation fields include
`temperature`, `top_p`, `max_tokens`, optional `seed` and `stream: false`.
See the [API contract](SPEC.md#supported-contract) and
[configuration reference](docs/reference.md#configuration-and-api).

## Optional semantic demonstration

Install the optional dependencies and provide the pinned L3 model files and a
matching evaluation report, then run

```sh
uv sync --locked --extra semantic
.venv/bin/python -m devtools.demo --semantic
```

This mode uses actual local MiniLM embeddings with the deterministic HTTP
backend. It requires `artifacts/embeddings/l3` and checks its fingerprint against
the evaluation report. Missing assets, incompatible reports or failed checks
produce an explicit failure. The command performs no implicit download.

The [semantic setup procedure](docs/usage.md#optional-minilm-semantic-demo)
covers asset preparation and evaluation on a compatible environment. Reviewed
phrases authorize reuse. Similarity alone cannot authorize an answer.

## Optional real Ollama usage

The verified integration uses **Ollama 0.40.11**, **Gemma 3 1B Q4_K_M**, context
**2048**, one loaded model and one inference at a time. An existing Ollama
installation must satisfy the pinned runtime and artifact prerequisites before
using the tracked configuration.

Follow the [real-model usage guide](docs/usage.md#real-ollama-backend) for startup,
an authenticated request and shutdown. Full Linux setup commands and the
isolated Mac verification are retained in the
[technical reference](docs/reference.md#real-model-verified-milestone-2).

## Selected verification and measurements

| Evidence | Recorded result | Scope |
| --- | --- | --- |
| M09 regression baseline | 296 passed, zero failures/skips | Full semantic extra installed |
| M08 mock uncached, c8 | 293.6 median successful RPS | Three shared-host Linux trials |
| M08 exact replay, c1 | 444.1 median successful RPS | Warm gateway replay, zero model calls |
| M08 Gemma uncached, c1 | 0.77–0.88 successful RPS | Two 20-request CPU-only trials |
| M09 original Gemma on Mac | Direct and gateway HTTP 200, `Paris`, usage 23/2/25 | Exact pinned model, Apple M5/Metal |

Mock/cache RPS measures fixture forwarding or response replay. Real inference
has a separate workload and resource profile. Shared-host contention, provider
KV reuse and small samples limit comparisons. All conditions, raw results and
excluded trials remain in the [benchmark reference](docs/reference.md#independent-load-characterization-milestone-8).

## Technical limits

Run with `--workers 1` on loopback. Quotas, caches, metrics and admission state
reset on restart and have no distributed or multi-worker consistency.

The API is non-streaming and excludes tools and multimodal input. Deadlines and
cancellation are cooperative. HTTP cleanup may extend the budget, and closing an
upstream request cannot guarantee that remote computation stops.

Semantic caching accepts only reviewed literal phrases. The M07 candidate had
zero useful reuse on its final unseen positives and was rejected. No reliable
unseen-paraphrase generalization or production capacity guarantee is established.
Cache values remain plaintext in process memory. See
[security and cache boundaries](SPEC.md) for the full contract.

## Documentation and maintenance

- [Usage guide](docs/usage.md) — manual mock, semantic prerequisites and real backend.
- [Technical reference and verification history](docs/reference.md) — all historical
  commands, model provenance, measurements and caveats retained from the release.
- [Specification](SPEC.md) — architecture, security, cache and traffic contracts.
- [Milestone record](PLAN.md) — M01–M09 decisions, rejected experiments and actual checks.
- [Evaluation data and results](evaluation/) — calibration, held-out safety and generalization.
- [Benchmark evidence](benchmarks/) — summaries, raw compressed reports and hash manifests.
- [Operating instructions](AGENTS.md) — repository constraints for future maintenance.

To validate a change, use the locked semantic environment and existing checks

```sh
uv sync --locked --extra semantic
.venv/bin/pytest
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/python -m devtools.smoke
git diff --check
```
