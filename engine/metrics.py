"""Thread-safe metrics: per-request latencies and a time series of engine state."""
import threading
import time
from collections import deque


def percentile(values, q):
    """Nearest-rank percentile (q in 0..100). Returns None for an empty list."""
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q / 100 * (len(s) - 1)))))
    return s[idx]


class Metrics:
    def __init__(self, window=500, series_len=240, sample_every=0.5):
        self.lock = threading.Lock()
        self.start = time.time()
        self.ttft = deque(maxlen=window)        # seconds: arrival -> first token
        self.itl = deque(maxlen=window * 20)    # seconds between consecutive tokens
        self.e2e = deque(maxlen=window)         # seconds: arrival -> finished
        self.prefill = deque(maxlen=window)     # seconds per prefill
        self.decode_step = deque(maxlen=window) # seconds per batched decode step
        self.requests_finished = 0
        self.tokens_total = 0
        self.series = deque(maxlen=series_len)  # sampled points for the live charts
        self.sample_every = sample_every
        self._last_sample = time.time()
        self._tokens_since_sample = 0
        self._max_batch_since_sample = 0
        self._recent_tokens = deque()           # (timestamp, n) for a sliding tokens/sec

    def record_prefill(self, seconds):
        with self.lock:
            self.prefill.append(seconds)

    def record_decode_step(self, seconds, batch_size):
        with self.lock:
            self.decode_step.append(seconds)
            self._max_batch_since_sample = max(self._max_batch_since_sample, batch_size)

    def record_tokens(self, n):
        now = time.time()
        with self.lock:
            self.tokens_total += n
            self._tokens_since_sample += n
            self._recent_tokens.append((now, n))

    def record_finished(self, seq):
        with self.lock:
            self.requests_finished += 1
            if seq.first_token_time:
                self.ttft.append(seq.first_token_time - seq.arrival_time)
            t = seq.token_times
            self.itl.extend(b - a for a, b in zip(t, t[1:]))
            self.e2e.append(seq.finish_time - seq.arrival_time)

    def maybe_sample(self, queue_depth, batch_size, kv_bytes):
        """Called from the engine loop; appends one point every `sample_every` seconds."""
        now = time.time()
        with self.lock:
            dt = now - self._last_sample
            if dt < self.sample_every:
                return
            self.series.append({
                "t": round(now - self.start, 2),
                "tokens_per_sec": round(self._tokens_since_sample / dt, 1),
                "batch_size": max(batch_size, self._max_batch_since_sample),
                "queue_depth": queue_depth,
                "kv_cache_mb": round(kv_bytes / 2**20, 3),
            })
            self._last_sample, self._tokens_since_sample, self._max_batch_since_sample = now, 0, 0

    def snapshot(self, engine_state):
        now = time.time()
        with self.lock:
            while self._recent_tokens and now - self._recent_tokens[0][0] > 10:
                self._recent_tokens.popleft()
            recent = sum(n for _, n in self._recent_tokens)

            def ms(values, q):
                v = percentile(list(values), q)
                return None if v is None else round(v * 1000, 2)

            def avg_ms(values):
                return round(sum(values) / len(values) * 1000, 2) if values else None

            return {
                "uptime_s": round(now - self.start, 1),
                "requests_finished": self.requests_finished,
                "tokens_generated_total": self.tokens_total,
                "tokens_per_sec_10s": round(recent / 10, 1),
                "ttft_ms": {"p50": ms(self.ttft, 50), "p95": ms(self.ttft, 95)},
                "inter_token_latency_ms": {"p50": ms(self.itl, 50), "p95": ms(self.itl, 95)},
                "e2e_latency_ms": {"p50": ms(self.e2e, 50), "p95": ms(self.e2e, 95)},
                "prefill_ms_avg": avg_ms(self.prefill),
                "decode_step_ms_avg": avg_ms(self.decode_step),
                **engine_state,
                "series": list(self.series),
            }
