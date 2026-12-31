# TinyLLM Inference Engine

A toy version of an LLM serving engine (think vLLM / TGI, but small enough to read in an
afternoon), built from scratch in PyTorch on CPU:

* a **1.84M-parameter GPT** (decoder-only transformer, attention written by hand) trained on a
  26 KB story corpus, character-level;
* an **inference engine** with a per-sequence **KV cache**, separate and timed **prefill / decode**
  phases, and a **continuous (iteration-level) batching** scheduler;
* **sampling**: greedy, temperature, top-k, top-p, max tokens, stop strings, per-request seeds;
* an **OpenAI-style HTTP API** (`POST /v1/completions`, streaming over Server-Sent Events),
  live **metrics** (TTFT, inter-token latency, tokens/sec, queue depth, batch size, KV memory,
  p50/p95) and a **benchmark** endpoint;
* a **dark-mode web UI** (vanilla JS, charts hand-drawn on `<canvas>`): Playground, Live
  Metrics, Benchmarks, How it works;
* **tests** that prove the optimisations do not change the model's output.

No external services, no downloads, no GPU. Dependencies: `torch numpy fastapi uvicorn pytest`.

## Architecture

```
 HTTP client                       FastAPI (server.py, asyncio event loop)
 ───────────                       ──────────────────────────────────────
 POST /v1/completions ──────────►  CompletionRequest ─► SamplingParams
                                         │
                                         ▼  engine.add_request()      (thread-safe)
                              ┌────────────────────────┐
                              │  waiting queue (FIFO)  │
                              └───────────┬────────────┘
                                          │  admit while batch < max_batch_size
                                          │  and reserved KV slots < max_kv_tokens
                 engine thread            ▼
   ┌─────────────────────── Engine.step()  (one scheduler iteration) ──────────────────┐
   │  PREFILL  new requests: whole prompt in one forward pass -> fill its KV cache,     │
   │           sample token #1  (this is the time-to-first-token)                       │
   │  DECODE   all running requests together: 1 token each, right-padded KV caches +   │
   │           key mask, one batched forward pass, append new K/V to each cache        │
   │  SAMPLE   per request: greedy / temperature / top-k / top-p, stop strings          │
   │  RETIRE   finished requests leave the batch -> room for the next waiting request  │
   └───────────────────────────────┬───────────────────────────────────────────────────┘
                                   │ on_update(seq, delta_text, finished)
                                   ▼ loop.call_soon_threadsafe(queue.put_nowait, ...)
                      asyncio.Queue per request ─► SSE "data: {...}\n\n" per token
                                                   or one JSON response at the end
                      Metrics ◄── every prefill / decode step / finished request
                      GET /metrics, POST /benchmark, static UI at /
```

The model runs in one dedicated **engine thread**; FastAPI's event loop only enqueues requests
and forwards tokens, so slow clients never block generation.

## Key concepts (and where they live in the code)

| Concept | What it means here | Code |
|---|---|---|
| Causal self-attention | `softmax(QKᵀ/√d + causal mask)·V`, 6 heads, written out explicitly | `model.py: CausalSelfAttention` |
| KV cache | keys/values of past tokens are stored, so a decode step feeds 1 token instead of the whole sequence | `engine.py: _prefill, _decode` |
| Prefill vs decode | prefill = whole prompt in one pass (sets TTFT); decode = 1 token/step (sets inter-token latency). Both are timed separately | `engine.py`, `metrics.py` |
| Continuous batching | the batch is re-planned **every** step: finished sequences leave, waiting ones join immediately | `engine.py: step, _admit` |
| Different lengths in a batch | each sequence owns a preallocated cache `(layers, heads, capacity, head_dim)`. At decode time caches are copied into one right-padded tensor and a boolean **key mask** sets padded scores to `-inf`; positions are passed per sequence | `engine.py: _decode`, `model.py: forward(key_mask, positions)` |
| Admission control | `max_batch_size` sequences and `max_kv_tokens` reserved cache slots (prompt + max_new_tokens per request); FIFO, no skipping | `engine.py: _admit` |
| Sampling | temperature scaling, top-k, top-p (nucleus), greedy when temperature = 0 | `engine/sampling.py` |
| Stop strings while streaming | text that could still become a stop string is held back until it is safe to send | `engine.py: safe_emit_len` |

**Why per-sequence caches + padding instead of one big cache?** It is the simplest design that
is obviously correct: each request's cache is independent, so requests can join and leave at
any step. The cost is a copy of every cache into the padded batch tensor each step. Production
engines avoid that copy with **PagedAttention** (vLLM): the cache is split into fixed-size
blocks, and the attention kernel reads them through a block table, like virtual memory.

**Why no batched prefill?** Prompts have very different lengths; prefilling them one at a time
keeps the causal mask trivial. Decode steps (where the time goes for long outputs) are batched.

## How to run

```bash
pip install -r requirements.txt          # torch (CPU), numpy, fastapi, uvicorn, pytest

python train.py                          # optional: retrain (~10 min CPU), writes checkpoints/tinygpt.pt
python -m pytest -q                      # correctness tests
python -m uvicorn server:app --host 0.0.0.0 --port 8000   # then open http://localhost:8000
python loadtest.py --requests 32 --concurrency 8 --max-tokens 64
```

The trained checkpoint (`checkpoints/tinygpt.pt`, 7 MB) is committed, so the server starts
immediately. On Replit, the `.replit` file runs the same uvicorn command.

Environment variables: `TINYLLM_MAX_BATCH` (default 8), `TINYLLM_MAX_KV_TOKENS` (4096),
`TINYLLM_THREADS` (torch CPU threads; fewer threads can be faster on a busy or small machine),
`TINYLLM_CHECKPOINT`.

### API examples

```bash
# one JSON response
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"Once upon a time","max_tokens":80,"temperature":0.8,"top_p":0.95}'

# streaming: one SSE event per token, then "data: [DONE]"
curl -sN localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"The fox","max_tokens":40,"stream":true,"stop":["\n\n"]}'

curl -s localhost:8000/metrics
curl -s -X POST localhost:8000/benchmark -H 'Content-Type: application/json' \
  -d '{"kind":"kv_cache","num_requests":4,"max_new_tokens":128}'      # or "kind":"batching"
```

## Streamlit demo (locked)

`demo/streamlit_app.py` runs this project as one Streamlit app, without FastAPI. It opens only with an
access code of 32 or more characters. The code lives in Streamlit's Secrets and never in this repository.

```bash
pip install -r demo/requirements.txt
mkdir -p .streamlit
python -c "import secrets; print(f'ACCESS_CODE = \"{secrets.token_urlsafe(32)}\"')" > .streamlit/secrets.toml   # git ignores this file
streamlit run demo/streamlit_app.py
```

On Streamlit Community Cloud: main file `demo/streamlit_app.py`, Python 3.12, and the same
`ACCESS_CODE = "..."` line under **Advanced settings > Secrets**. Changing the code locks every open page.

## File-by-file guide

| File | What is in it |
|---|---|
| `model.py` | `CharTokenizer`, `GPTConfig`, `CausalSelfAttention` (explicit Q/K/V, causal + padding masks, returns new K/V), `MLP`, `Block` (pre-LayerNorm, residuals), `GPT` (token + learned positional embeddings, weight tying), checkpoint save/load |
| `train.py` | Character-level training on `data/corpus.txt`: random 256-char windows, AdamW, warmup + cosine LR, grad clipping, train/val loss, time budget, saves the checkpoint and `train_log.json` |
| `engine/engine.py` | `Sequence` (per-request state and cache), `Engine` (waiting queue, `step()` = admit, prefill, batched decode, retire), KV cache on/off flag, stop strings, streaming callbacks, background thread |
| `engine/sampling.py` | `SamplingParams`, `top_k_filter`, `top_p_filter`, `sample_next` |
| `engine/metrics.py` | Thread-safe TTFT / inter-token / end-to-end latency percentiles, prefill and decode timings, tokens/sec, time series for the charts |
| `server.py` | FastAPI app: `/v1/completions` (JSON or SSE), `/metrics`, `/benchmark` (runs a fixed workload on a private engine), static UI |
| `loadtest.py` | N concurrent streaming requests using asyncio + urllib in worker threads; prints throughput, TTFT and latency percentiles |
| `static/` | `index.html`, `app.js` (SSE over fetch, polling, canvas line/bar charts), `style.css` |
| `tests/test_engine.py` | KV cache == full recompute, batched == one-at-a-time, logits match, top-k/top-p, seeded sampling, scheduler admission/retirement, KV budget, stop strings + streaming |
| `data/corpus.txt` | ~26 KB of simple original stories, fables and poems |
| `checkpoints/` | `tinygpt.pt` (weights + tokenizer + training summary), `train_log.json` |

## Results

All numbers below were measured on the machine this was built on: a 4-vCPU Intel Xeon
@ 2.1 GHz VM, PyTorch 2.15 on CPU, fp32, server with default 4 torch threads, greedy decoding
for the benchmarks. They are small-model numbers: at 1.8M parameters, per-step overhead
(Python, kernel launches, cache copies) matters more than FLOPs, so treat the ratios as the
interesting part. Re-run them yourself from the Benchmarks page or `POST /benchmark`.

**Training** (`python train.py --threads 3`, 3 threads because the VM was shared with another
CPU-heavy job at the time): 864 steps in 603 s, batch 16 x 256 chars. Best validation loss at
step 750 (early stopping): **train loss 1.21, val loss 1.79** (cross-entropy per character, nats;
random guessing = ln 60 = 4.09). Val loss stopped improving after ~750 steps because a 26 KB
corpus is easy to memorise. Full curve in `checkpoints/train_log.json`.

**KV cache on vs off** (`POST /benchmark {"kind":"kv_cache","num_requests":4,"max_new_tokens":200}`,
batch size 1, two runs):

| | tokens/sec | wall time for 4 x 200 tokens |
|---|---|---|
| KV cache OFF (recompute whole sequence every step) | 97 - 99 | 8.1 - 8.2 s |
| KV cache ON | 208 - 214 | 3.7 - 3.8 s |
| speedup | **2.1x - 2.2x** | |

**Continuous batching: batch 1 vs 8** (`{"kind":"batching","num_requests":8,"max_new_tokens":128,"batch_size":8}`,
KV cache on, all 8 requests arrive at once, two runs):

| | tokens/sec | wall time | latency p50 | TTFT p50 (incl. queueing) |
|---|---|---|---|---|
| max_batch_size = 1 | 232 - 235 | 4.4 s | 2.76 - 2.82 s | 2.27 - 2.32 s |
| max_batch_size = 8 | 953 - 1062 | 1.0 - 1.1 s | 0.96 - 1.07 s | 23 - 25 ms |
| speedup | **4.1x - 4.5x** | | | |

**HTTP load test** (`python loadtest.py`, streaming SSE, temperature 0.8, 64 new tokens,
max_batch_size 8; TTFT and latency measured by the client, including HTTP):

| requests / concurrency | throughput | TTFT p50 / p95 | latency p50 / p95 |
|---|---|---|---|
| 8 / 1 | 203 tokens/s | 8.6 / 26.7 ms | 319 / 344 ms |
| 32 / 8 | 740 - 749 tokens/s | 29 / 204 - 247 ms | 635 - 639 / 840 - 854 ms |
| 64 / 16 (queueing: 16 clients, 8 slots) | 657 tokens/s | 735 / 1073 ms | 1450 / 1790 ms |

Server-side `/metrics` snapshot after the 8/1, 32/8 and one 64-request run (107 requests): TTFT p50 12.2 ms / p95 35.1 ms,
inter-token latency p50 8.8 ms / p95 15.2 ms, prefill 6.0 ms average per prompt, batched
decode step 7.6 ms average, peak KV cache reserved 3.8 MB (8 sequences), 6 KB per token.

Correctness: `python -m pytest` -> 10 passed (greedy output with cache == without cache,
batched == one-at-a-time, cached logits match a full forward pass within 1e-4, sampling
filters, scheduler and KV budget, stop strings).

## Limitations (on purpose)

* Character-level model trained on 26 KB: it produces English-looking story text, not facts.
* CPU only, fp32, no custom kernels; the padded-cache copy each step is O(batch × context).
* Prefill is not batched and not chunked; no preemption or swapping when the KV budget is full
  (requests simply wait in FIFO order).
* Benchmarks share the CPU with any live traffic on the same server.
