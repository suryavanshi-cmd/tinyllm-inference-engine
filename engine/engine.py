"""The inference engine: request queue + continuous-batching scheduler + KV cache.

One call to Engine.step() is one scheduler iteration:
  1. ADMIT   - move waiting requests into the running batch while there is room
               (max_batch_size sequences and max_kv_tokens of reserved KV-cache slots).
  2. PREFILL - run each newly admitted prompt through the model once (all prompt tokens
               in parallel), store its keys/values in its own cache, sample token #1.
  3. DECODE  - run ONE forward pass for all previously running sequences together,
               each feeding only its last token; append each new K/V to its cache.
  4. RETIRE  - finished sequences (max tokens / stop string / cancelled) leave the batch,
               which frees room so the next step can admit someone new.
Because admission happens every iteration (not once per batch), a short request never
waits for a long one to finish: this is continuous (iteration-level) batching.

Different lengths in one batch: each sequence owns a preallocated cache of shape
(n_layer, n_head, capacity, head_dim). At decode time the caches are copied into one
right-padded tensor (B, H, max_len, hd) and a boolean key mask hides the padding.
Positions are passed per sequence, so padding never shifts a token's position.
"""
import dataclasses
import itertools
import threading
import time
import traceback
from collections import deque

import torch

from .metrics import Metrics
from .sampling import SamplingParams, sample_next

_next_id = itertools.count()


class Sequence:
    """One request and everything the engine tracks about it."""

    def __init__(self, prompt_ids, params: SamplingParams, capacity, on_update=None):
        self.id = next(_next_id)
        self.prompt_ids = prompt_ids
        self.params = params
        self.capacity = capacity          # KV slots reserved: prompt + max_new_tokens
        self.on_update = on_update        # callback(seq, delta_text, finished)
        self.out_ids = []
        self.text = ""                    # generated text (after stop-string cut)
        self.emitted = 0                  # how many chars of text were already streamed
        self.k_cache = self.v_cache = None
        self.cache_len = 0                # how many tokens currently live in the cache
        self.finished, self.finish_reason, self.cancelled = False, None, False
        self.arrival_time = time.time()
        self.first_token_time, self.finish_time = None, None
        self.token_times = []
        self.generator = (torch.Generator().manual_seed(params.seed)
                          if params.seed is not None else None)


def safe_emit_len(text, stops):
    """Chars of `text` that can be streamed now. If the tail could still turn into a stop
    string (e.g. text ends in "TH" and a stop is "THE END") hold that tail back."""
    longest = max((len(s) for s in stops), default=0)
    for k in range(min(len(text), longest - 1), 0, -1):
        if any(s.startswith(text[-k:]) for s in stops):
            return len(text) - k
    return len(text)


class Engine:
    def __init__(self, model, tokenizer, max_batch_size=8, max_kv_tokens=4096,
                 use_kv_cache=True, metrics=None):
        self.model, self.tok = model, tokenizer
        cfg = model.cfg
        self.n_layer, self.n_head = cfg.n_layer, cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.block_size = cfg.block_size
        self.max_batch_size = max_batch_size
        self.max_kv_tokens = max_kv_tokens
        self.use_kv_cache = use_kv_cache
        self.bytes_per_token = 2 * cfg.n_layer * cfg.n_embd * 4  # K and V, fp32, all layers
        self.metrics = metrics or Metrics()
        self.waiting = deque()
        self.running = []
        self.cv = threading.Condition()
        self._thread, self._stop = None, False

    # ------------------------------------------------------------------ public API
    def add_request(self, prompt, params: SamplingParams, on_update=None):
        params = dataclasses.replace(params)  # never mutate the caller's object
        params.max_new_tokens = max(1, min(params.max_new_tokens, self.block_size - 1))
        ids = self.tok.encode(prompt) or self.tok.encode("\n") or [0]
        ids = ids[-(self.block_size - params.max_new_tokens):]   # keep the END of long prompts
        seq = Sequence(ids, params, capacity=len(ids) + params.max_new_tokens, on_update=on_update)
        with self.cv:
            self.waiting.append(seq)
            self.cv.notify()
        return seq

    def generate(self, prompts, params: SamplingParams):
        """Offline helper: run a list of prompts to completion, return finished Sequences."""
        seqs = [self.add_request(p, params) for p in prompts]
        self.run_until_done()
        return seqs

    def run_until_done(self):
        while self.waiting or self.running:
            self.step()

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True, name="engine")
        self._thread.start()

    def stop(self):
        self._stop = True
        with self.cv:
            self.cv.notify()
        if self._thread:
            self._thread.join(timeout=5)

    def kv_tokens_reserved(self):
        return sum(s.capacity for s in self.running)

    def state(self):
        running = list(self.running)
        used = sum(s.cache_len for s in running) * self.bytes_per_token
        return {"queue_depth": len(self.waiting), "batch_size": len(running),
                "max_batch_size": self.max_batch_size, "max_kv_tokens": self.max_kv_tokens,
                "use_kv_cache": self.use_kv_cache, "kv_bytes_per_token": self.bytes_per_token,
                "kv_cache_reserved_mb": round(self._kv_bytes_reserved() / 2**20, 3),
                "kv_cache_used_mb": round(used / 2**20, 3)}

    # ------------------------------------------------------------------ scheduler
    def step(self):
        """One iteration of continuous batching (see module docstring)."""
        for s in self.running:
            if s.cancelled and not s.finished:
                self._finish(s, "cancelled")
        already_running = [s for s in self.running if not s.finished]
        for seq in self._admit():
            self._prefill(seq)
            self.running.append(seq)
        if already_running:
            self._decode(already_running)
        self.running = [s for s in self.running if not s.finished]

    def _admit(self):
        admitted = []
        with self.cv:
            while self.waiting and len(self.running) + len(admitted) < self.max_batch_size:
                seq = self.waiting[0]
                if seq.cancelled:
                    self.waiting.popleft()
                    continue
                reserved = self.kv_tokens_reserved() + sum(s.capacity for s in admitted)
                busy = self.running or admitted
                if busy and reserved + seq.capacity > self.max_kv_tokens:
                    break  # not enough KV budget; wait for someone to finish (FIFO, no skipping)
                admitted.append(self.waiting.popleft())
        return admitted

    # ------------------------------------------------------------------ model calls
    @torch.inference_mode()
    def _prefill(self, seq):
        t0 = time.perf_counter()
        ids = torch.tensor([seq.prompt_ids])
        logits, present = self.model(ids)           # all prompt tokens in ONE forward pass
        if self.use_kv_cache:
            T = ids.size(1)
            shape = (self.n_layer, self.n_head, seq.capacity, self.head_dim)
            seq.k_cache, seq.v_cache = torch.empty(shape), torch.empty(shape)
            for layer, (k, v) in enumerate(present):
                seq.k_cache[layer, :, :T] = k[0]
                seq.v_cache[layer, :, :T] = v[0]
            seq.cache_len = T
        self.metrics.record_prefill(time.perf_counter() - t0)
        self._append_token(seq, sample_next(logits[0, -1], seq.params, seq.generator))

    @torch.inference_mode()
    def _decode(self, batch):
        t0 = time.perf_counter()
        B = len(batch)
        if self.use_kv_cache:
            P = max(s.cache_len for s in batch)                         # longest cache
            last = torch.tensor([[s.out_ids[-1]] for s in batch])       # (B, 1) newest token
            pos = torch.tensor([[s.cache_len] for s in batch])          # (B, 1) its position
            shape = (self.n_layer, B, self.n_head, P, self.head_dim)
            k, v = torch.zeros(shape), torch.zeros(shape)
            key_mask = torch.zeros(B, P + 1, dtype=torch.bool)
            for b, s in enumerate(batch):                                # right-pad each cache
                n = s.cache_len
                k[:, b, :, :n] = s.k_cache[:, :, :n]
                v[:, b, :, :n] = s.v_cache[:, :, :n]
                key_mask[b, :n] = True
            key_mask[:, P] = True                                       # the new token itself
            past = [(k[layer], v[layer]) for layer in range(self.n_layer)]
            logits, present = self.model(last, positions=pos, past_kvs=past, key_mask=key_mask)
            new_k = torch.stack([kv[0][:, :, 0] for kv in present], dim=1)  # (B, L, H, hd)
            new_v = torch.stack([kv[1][:, :, 0] for kv in present], dim=1)
            for b, s in enumerate(batch):                                # append to own cache
                s.k_cache[:, :, s.cache_len] = new_k[b]
                s.v_cache[:, :, s.cache_len] = new_v[b]
                s.cache_len += 1
            next_logits = logits[:, -1]
        else:
            # No KV cache: every step recomputes attention over the WHOLE sequence.
            rows = []
            for s in batch:
                lg, _ = self.model(torch.tensor([s.prompt_ids + s.out_ids]))
                rows.append(lg[0, -1])
            next_logits = torch.stack(rows)
        self.metrics.record_decode_step(time.perf_counter() - t0, B)
        for b, s in enumerate(batch):
            self._append_token(s, sample_next(next_logits[b], s.params, s.generator))

    # ------------------------------------------------------------------ bookkeeping
    def _append_token(self, seq, token):
        now = time.time()
        if seq.first_token_time is None:
            seq.first_token_time = now
        seq.token_times.append(now)
        seq.out_ids.append(token)
        self.metrics.record_tokens(1)

        text = seq.text + self.tok.decode([token])
        reason = None
        stops = [s for s in seq.params.stop if s]
        hits = [i for i in (text.find(s) for s in stops) if i >= 0]
        if hits:
            text, reason = text[:min(hits)], "stop"
        elif len(seq.out_ids) >= seq.params.max_new_tokens:
            reason = "length"
        seq.text = text
        safe = len(text) if reason else safe_emit_len(text, stops)
        delta = text[seq.emitted:safe]
        seq.emitted = max(seq.emitted, safe)
        if reason:
            self._finish(seq, reason)
        if seq.on_update and (delta or reason):
            seq.on_update(seq, delta, reason is not None)

    def _finish(self, seq, reason):
        seq.finished, seq.finish_reason, seq.finish_time = True, reason, time.time()
        seq.k_cache = seq.v_cache = None   # free the cache memory
        self.metrics.record_finished(seq)
        if reason == "cancelled" and seq.on_update:
            seq.on_update(seq, "", True)

    def _kv_bytes_reserved(self):
        if not self.use_kv_cache:
            return 0
        return sum(s.capacity for s in self.running if s.k_cache is not None) * self.bytes_per_token

    def _loop(self):
        while not self._stop:
            with self.cv:
                if not self.waiting and not self.running:
                    self.cv.wait(timeout=self.metrics.sample_every)
            if self.waiting or self.running:
                try:
                    self.step()
                except Exception:  # never let one bad request kill the engine thread
                    traceback.print_exc()
                    for s in self.running:
                        if not s.finished:
                            self._finish(s, "error")
                            if s.on_update:
                                s.on_update(s, "", True)
                    self.running = []
            self.metrics.maybe_sample(len(self.waiting), len(self.running),
                                      self._kv_bytes_reserved())
