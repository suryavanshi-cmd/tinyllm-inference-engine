"""FastAPI server: OpenAI-style completions (with SSE streaming), metrics, benchmarks, UI.

Run:  python -m uvicorn server:app --host 0.0.0.0 --port 8000
"""
import asyncio
import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import Engine, Metrics, SamplingParams, percentile
from model import load_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.environ.get("TINYLLM_CHECKPOINT", os.path.join(HERE, "checkpoints", "tinygpt.pt"))
MODEL_NAME = "tinygpt-char"
if os.environ.get("TINYLLM_THREADS"):   # small decode batches often run best on few threads
    torch.set_num_threads(int(os.environ["TINYLLM_THREADS"]))

model, tokenizer, train_info = load_checkpoint(CKPT)
engine = Engine(model, tokenizer,
                max_batch_size=int(os.environ.get("TINYLLM_MAX_BATCH", 8)),
                max_kv_tokens=int(os.environ.get("TINYLLM_MAX_KV_TOKENS", 4096)),
                metrics=Metrics())
benchmark_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    engine.start()
    yield
    engine.stop()


app = FastAPI(title="TinyLLM Inference Engine", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(100, ge=1, le=255)
    temperature: float = Field(0.8, ge=0.0, le=5.0)
    top_k: int = Field(0, ge=0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    stop: str | list[str] | None = None
    stream: bool = False
    seed: int | None = None


def to_params(req: CompletionRequest) -> SamplingParams:
    stop = [req.stop] if isinstance(req.stop, str) else (req.stop or [])
    return SamplingParams(max_new_tokens=req.max_tokens, temperature=req.temperature,
                          top_k=req.top_k, top_p=req.top_p, stop=stop, seed=req.seed)


def usage_and_timing(seq):
    ttft = (seq.first_token_time - seq.arrival_time) * 1000 if seq.first_token_time else None
    total = ((seq.finish_time or time.time()) - seq.arrival_time) * 1000
    return ({"prompt_tokens": len(seq.prompt_ids), "completion_tokens": len(seq.out_ids),
             "total_tokens": len(seq.prompt_ids) + len(seq.out_ids)},
            {"ttft_ms": None if ttft is None else round(ttft, 2), "total_ms": round(total, 2)})


@app.post("/v1/completions")
async def completions(req: CompletionRequest, request: Request):
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    # Called from the engine thread -> hand the event over to the asyncio loop safely.
    def on_update(seq, delta, finished):
        loop.call_soon_threadsafe(queue.put_nowait, (delta, finished))

    seq = engine.add_request(req.prompt, to_params(req), on_update=on_update)
    cid, created = f"cmpl-{uuid.uuid4().hex[:12]}", int(time.time())

    if not req.stream:
        finished = False
        while not finished:
            _, finished = await queue.get()
        usage, timing = usage_and_timing(seq)
        return {"id": cid, "object": "text_completion", "created": created, "model": MODEL_NAME,
                "choices": [{"index": 0, "text": seq.text, "finish_reason": seq.finish_reason}],
                "usage": usage, "timing": timing}

    async def event_stream():
        try:
            finished = False
            while not finished:
                delta, finished = await queue.get()
                chunk = {"id": cid, "object": "text_completion", "created": created,
                         "model": MODEL_NAME,
                         "choices": [{"index": 0, "text": delta,
                                      "finish_reason": seq.finish_reason if finished else None}]}
                if finished:
                    chunk["usage"], chunk["timing"] = usage_and_timing(seq)
                yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            if not seq.finished:       # client went away: free the slot
                seq.cancelled = True

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@app.get("/metrics")
def metrics():
    snap = engine.metrics.snapshot(engine.state())
    snap["model"] = {"name": MODEL_NAME, "params": model.num_params(), **vars(model.cfg),
                     "train": train_info}
    return snap


class BenchmarkRequest(BaseModel):
    kind: str = Field("kv_cache", pattern="^(kv_cache|batching)$")
    num_requests: int = Field(8, ge=1, le=32)
    max_new_tokens: int = Field(64, ge=1, le=200)
    batch_size: int = Field(8, ge=1, le=32)


BENCH_PROMPTS = ["Once upon a time", "The old lighthouse keeper", "A fox saw a crow",
                 "In the morning the sea was calm", "The little robot said",
                 "Every night he climbed", "The baker", "Far out in the storm"]


def run_offline(num_requests, max_new_tokens, batch_size, use_kv_cache):
    """Run a fixed workload on a private Engine (same code path as the live server)."""
    eng = Engine(model, tokenizer, max_batch_size=batch_size, max_kv_tokens=1 << 20,
                 use_kv_cache=use_kv_cache, metrics=Metrics())
    prompts = [BENCH_PROMPTS[i % len(BENCH_PROMPTS)] for i in range(num_requests)]
    params = SamplingParams(max_new_tokens=max_new_tokens, temperature=0.0)
    t0 = time.time()
    seqs = eng.generate(prompts, params)
    wall = time.time() - t0
    tokens = sum(len(s.out_ids) for s in seqs)
    lat = [s.finish_time - s.arrival_time for s in seqs]
    ttft = [s.first_token_time - s.arrival_time for s in seqs]
    return {"use_kv_cache": use_kv_cache, "batch_size": batch_size, "requests": num_requests,
            "tokens": tokens, "wall_s": round(wall, 3), "tokens_per_sec": round(tokens / wall, 1),
            "latency_p50_ms": round(percentile(lat, 50) * 1000, 1),
            "latency_p95_ms": round(percentile(lat, 95) * 1000, 1),
            "ttft_p50_ms": round(percentile(ttft, 50) * 1000, 1)}


def run_benchmark(b: BenchmarkRequest):
    with benchmark_lock:  # one benchmark at a time
        torch.manual_seed(0)
        if b.kind == "kv_cache":   # single stream: is caching K/V worth it?
            runs = [run_offline(b.num_requests, b.max_new_tokens, 1, False),
                    run_offline(b.num_requests, b.max_new_tokens, 1, True)]
        else:                      # same workload, serial vs continuously batched
            runs = [run_offline(b.num_requests, b.max_new_tokens, 1, True),
                    run_offline(b.num_requests, b.max_new_tokens, b.batch_size, True)]
        # runs[0] is the baseline, runs[1] the optimisation
        speedup = runs[0]["tokens_per_sec"] and runs[1]["tokens_per_sec"] / runs[0]["tokens_per_sec"]
        return {"kind": b.kind, "runs": runs, "speedup": round(speedup, 2),
                "note": "Runs in-process on a private engine; live traffic shares the same CPU."}


@app.post("/benchmark")
async def benchmark(b: BenchmarkRequest):
    if benchmark_lock.locked():
        raise HTTPException(409, "a benchmark is already running")
    return await run_in_threadpool(run_benchmark, b)


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))
