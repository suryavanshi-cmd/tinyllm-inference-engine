# Resume bullets (personal project)

**TinyLLM Inference Engine** (personal project; Python, PyTorch, FastAPI, vanilla JS)

- Built a from-scratch LLM inference engine in Python/PyTorch: a 1.8M-parameter GPT-style transformer with hand-written multi-head causal attention (trained on CPU to 1.79 validation loss), a per-sequence KV cache with separately timed prefill/decode phases, and a continuous-batching scheduler with KV-budget admission control; tests verify cached and batched greedy outputs match the naive baseline token for token.
- Served it through an OpenAI-style FastAPI API with Server-Sent Events token streaming, live metrics (TTFT, inter-token latency, p50/p95) and a canvas-based dashboard; on a 4-vCPU CPU VM, measured 2.1x higher decode throughput from the KV cache and 4.1-4.5x from batching 8 requests (~1,000 tokens/s vs ~230), with ~740 tokens/s under an 8-client streaming load test and a 12 ms median server-side time-to-first-token across the load-test runs.
