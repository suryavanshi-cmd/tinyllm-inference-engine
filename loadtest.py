"""Load test: N concurrent streaming requests against /v1/completions.

Uses only the standard library: asyncio drives the concurrency, and each blocking
urllib request runs in a worker thread (asyncio.to_thread).

Usage:  python loadtest.py --requests 32 --concurrency 8 --max-tokens 64
"""
import argparse
import asyncio
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = ["Once upon a time", "The fox said", "In the morning", "The little robot",
           "Every night the keeper", "A girl named Mira", "The river runs", "The old tree"]


def one_request(url, prompt, max_tokens, temperature):
    """Blocking streaming request. Returns (ttft_s, total_s, n_chunks, completion_tokens)."""
    body = json.dumps({"prompt": prompt, "max_tokens": max_tokens, "temperature": temperature,
                       "stream": True}).encode()
    req = urllib.request.Request(url + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, chunks, tokens = None, 0, 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:                         # SSE: one "data: ..." line per event
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event["choices"][0]["text"] and ttft is None:
                ttft = time.perf_counter() - t0
            chunks += 1
            if "usage" in event:
                tokens = event["usage"]["completion_tokens"]
    return ttft or (time.perf_counter() - t0), time.perf_counter() - t0, chunks, tokens


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.8)
    a = p.parse_args()

    # asyncio.to_thread uses the default executor (only cpu_count+4 threads): size it so
    # that `concurrency` blocking requests can really be in flight at the same time.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(a.concurrency))
    sem = asyncio.Semaphore(a.concurrency)   # at most `concurrency` requests in flight

    async def worker(i):
        async with sem:
            return await asyncio.to_thread(one_request, a.url, PROMPTS[i % len(PROMPTS)],
                                           a.max_tokens, a.temperature)

    t0 = time.perf_counter()
    results = await asyncio.gather(*(worker(i) for i in range(a.requests)))
    wall = time.perf_counter() - t0

    ttft = [r[0] * 1000 for r in results]
    lat = [r[1] * 1000 for r in results]
    tokens = sum(r[3] for r in results)
    print(f"requests={a.requests} concurrency={a.concurrency} max_tokens={a.max_tokens}")
    print(f"wall time        {wall:8.2f} s")
    print(f"throughput       {tokens / wall:8.1f} tokens/s   {a.requests / wall:6.2f} req/s")
    print(f"TTFT     p50 {pct(ttft, 50):8.1f} ms   p95 {pct(ttft, 95):8.1f} ms")
    print(f"latency  p50 {pct(lat, 50):8.1f} ms   p95 {pct(lat, 95):8.1f} ms   "
          f"p99 {pct(lat, 99):8.1f} ms")


if __name__ == "__main__":
    asyncio.run(main())
