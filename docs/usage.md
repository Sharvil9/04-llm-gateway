# Usage guide

Run these commands from the repository root. The unified demo is the quickest
path. Manual operation is useful when you want to send your own requests and
inspect response headers.

## Manual mock server

Install the core environment

```sh
export UV_CACHE_DIR="$PWD/.cache/uv"
uv sync --locked
```

In terminal 1, start the deterministic backend in the foreground

```sh
.venv/bin/python -m uvicorn devtools.mock_backend:app \
  --host 127.0.0.1 --port 9001 --no-access-log
```

In terminal 2, generate a key and start one gateway worker

```sh
export GATEWAY_DEMO_KEY="$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export GATEWAY_CLIENT_KEYS_JSON="{\"demo-client\":\"$GATEWAY_DEMO_KEY\"}"
export GATEWAY_CONFIG=config/mock.toml
.venv/bin/python -m uvicorn llm_gateway.app:create_app --factory \
  --host 127.0.0.1 --port 8000 --workers 1 --no-access-log &
GATEWAY_DEMO_PID=$!
```

Wait for the gateway startup message. From terminal 2, send

```sh
curl --fail --silent --show-error --noproxy 127.0.0.1 \
  http://127.0.0.1:8000/healthz
curl --fail --silent --show-error --noproxy 127.0.0.1 \
  http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_DEMO_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"demo","messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":64}'
```

Expected text is `Deterministic mock response.` The fixture reports no token
usage. Use `devtools.demo` for controlled caching, quota, admission, deadline and
recovery scenarios with their own isolated configuration.

Stop the gateway from terminal 2 and the mock with Ctrl-C in terminal 1

```sh
kill "$GATEWAY_DEMO_PID"
wait "$GATEWAY_DEMO_PID"
unset GATEWAY_DEMO_PID GATEWAY_DEMO_KEY GATEWAY_CLIENT_KEYS_JSON GATEWAY_CONFIG
```

A normal shutdown may make `wait` report the terminated process's status.
If a port is already occupied, choose an unused gateway port or stop your own
previous command. The gateway's configured backend port must match your mock
server. The unified demo selects temporary ports automatically.

## Optional MiniLM semantic demo

The semantic demo uses the deterministic HTTP backend and genuine local MiniLM
L3 embeddings. It needs the semantic extra, pinned model/tokenizer files under
`artifacts/embeddings/l3`, and a matching evaluation report.

```sh
uv sync --locked --extra semantic
.venv/bin/python -m devtools.demo --semantic
```

The command verifies the files and the model/pipeline fingerprint. It exits
nonzero if assets are unavailable or incompatible. It never downloads them.
The checked-in `evaluation/l3_results.json` records the original locked Linux
evaluation. A different package fingerprint requires an explicit local evaluation.

If you choose to obtain the small pinned embedding assets, the existing
downloader verifies every file against its source pins. This is a separate,
explicit download step

```sh
.venv/bin/python -m devtools.embedding_models --model l3
.venv/bin/python -m devtools.semantic_eval \
  --model-dir artifacts/embeddings/l3 \
  --output artifacts/l3-evaluation.json
.venv/bin/python -m devtools.demo --semantic \
  --model-dir artifacts/embeddings/l3 \
  --evaluation artifacts/l3-evaluation.json
```

The evaluator uses the frozen dataset and calibration-only threshold selection.
A report must satisfy the existing safety gates before the probe serves semantic
reuse. Keep local output under ignored `artifacts/`. Run model work sequentially.

The probe demonstrates reviewed-family semantic replay, exact replay, tenant
isolation and unapproved-wording/sampling bypass. It reports the actual hit mix
and backend calls. Its HTTP fixture responses are simulated inference. Embedding
execution alone does not establish LLM answer quality or unseen equivalence.
Full [evaluation methods and caveats](reference.md#evaluation-driven-semantic-reuse)
remain in the reference.

## Real Ollama backend

The real integration requires a dedicated loopback **Ollama 0.40.11** runtime,
the exact **Gemma 3 1B Q4_K_M** artifact, effective context **2048**, and one
loaded model/parallel worker. Verify your installation before starting the gateway.
A matching model name alone is insufficient.

| Setting | Required value |
| --- | --- |
| Physical model | `gemma3:1b` |
| Public gateway alias | `gemma` |
| Manifest SHA-256 | `97558784bdc9175075a72655bf360b15da17df6b3b9e5182af9f8c0c8e58ba7c` |
| Weight SHA-256 | `2f8c3d137f2496dcb4019e17a50f2974b89c1be1a742db3c80cc86f91cafeeef` |
| Backend revision | `ollama-0.40.11-ctx2048-template-default-v1` |
| Tracked endpoint | `http://127.0.0.1:11434/v1` |

The [verified Linux installation](reference.md#linux-setup-used) records the
official runtime archive/checksum, bounded pull and isolated server setup.
The [Mac verification](reference.md#original-pin-macos-verification-milestone-9)
records native arm64 support, a separate HOME/store on port 11435, exact artifact
checks, context and Metal evidence. Choose the procedure for your platform and
provide the required files explicitly. These actions are separate from the demo.

For an existing dedicated compatible runtime at port 11434, inspect

```sh
curl --fail --silent --show-error --noproxy 127.0.0.1 \
  http://127.0.0.1:11434/api/version
curl --fail --silent --show-error --noproxy 127.0.0.1 \
  http://127.0.0.1:11434/api/tags
curl --fail --silent --show-error --noproxy 127.0.0.1 \
  http://127.0.0.1:11434/api/ps
```

Check the exact version and full digest. After model loading, `/api/ps` must
show effective context 2048. The model's trained maximum context is a different
property. Configure a dedicated server with `OLLAMA_CONTEXT_LENGTH=2048`,
`OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1` and `OLLAMA_NO_CLOUD=1`.
An existing unrelated daemon may use different settings. Resolve that prerequisite
before using the pinned configuration.

Once those prerequisites hold, generate credentials and start the gateway

```sh
export GATEWAY_DEMO_KEY="$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export GATEWAY_CLIENT_KEYS_JSON="{\"demo-client\":\"$GATEWAY_DEMO_KEY\"}"
export GATEWAY_CONFIG=config/ollama.toml
.venv/bin/python -m uvicorn llm_gateway.app:create_app --factory \
  --host 127.0.0.1 --port 8000 --workers 1 --no-access-log &
GATEWAY_DEMO_PID=$!
```

Wait for startup, then request the public model alias

```sh
curl --fail --silent --show-error --noproxy 127.0.0.1 \
  http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_DEMO_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma","messages":[{"role":"user","content":"What is the capital of France? Answer with only the city name."}],"temperature":0,"top_p":1,"seed":42,"max_tokens":32,"stream":false}'
```

The verified response is `Paris`. Token usage, when present, is provider-reported.
Both caches are disabled in the tracked Ollama configuration. Stop only the
gateway you started

```sh
kill "$GATEWAY_DEMO_PID"
wait "$GATEWAY_DEMO_PID"
unset GATEWAY_DEMO_PID GATEWAY_DEMO_KEY GATEWAY_CLIENT_KEYS_JSON GATEWAY_CONFIG
```

If you also launched a dedicated Ollama server, stop that owned process using its
recorded PID or Ctrl-C in its terminal. Leave unrelated services available.
For the isolated port 11435 procedure, use an ignored configuration copy changing
only the backend URL, as recorded in [M09](../PLAN.md#9--target-macos-and-release-validation-complete).
The tracked model/backend pins remain the compatibility contract.

## Operational reference

- [Request fields and error codes](reference.md#configuration-and-api)
- [Quotas and inference admission](reference.md#request-quotas-and-inference-admission)
- [Exact-cache approval and opt-in](reference.md#safe-exact-response-caching)
- [Semantic cache policy and fingerprints](../SPEC.md#reviewed-domain-semantic-cache-milestone-5)
- [Operator metrics and timing scopes](reference.md#operational-metrics)
- [Historical experiments and raw measurements](reference.md#reproducible-benchmarks-and-semantic-audit)
