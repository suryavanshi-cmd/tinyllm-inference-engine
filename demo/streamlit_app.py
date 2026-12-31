"""TinyLLM as a Streamlit app. Run from the repository root:

    streamlit run demo/streamlit_app.py
"""
import os
import queue
import sys
import threading
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "demo")) if p not in sys.path]

from access_gate import lock_button, require_access  # noqa: E402

st.set_page_config(page_title="TinyLLM", page_icon="⚡")
require_access("TinyLLM")

# Heavy imports come after the lock, so the lock page opens at once.
import torch  # noqa: E402

from engine import Engine, SamplingParams  # noqa: E402
from model import load_checkpoint  # noqa: E402

PROMPTS = ["Once upon a time", "The old lighthouse keeper", "A fox saw a crow",
           "In the morning the sea was calm", "The little robot said",
           "Every night he climbed", "The baker", "Far out in the storm"]
MAX_WAITING = 16


@st.cache_resource(show_spinner="Loading the model…")
def load():
    """One model and one engine for all visitors: their requests share a batch."""
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    model, tokenizer, _ = load_checkpoint(str(ROOT / "checkpoints" / "tinygpt.pt"))
    engine = Engine(model, tokenizer, max_batch_size=8, max_kv_tokens=4096)
    engine.start()
    return model, tokenizer, engine, threading.Lock()


def stream(engine, prompt, params, result):
    """Yield text as the engine writes it, joining tokens that arrive close together."""
    updates = queue.SimpleQueue()
    seq = engine.add_request(prompt, params, on_update=lambda _s, text, done: updates.put((text, done)))
    result["seq"] = seq
    try:
        yield prompt
        done = False
        while not done:
            text, done = updates.get(timeout=60)
            time.sleep(0.03)
            while not done and not updates.empty():
                more, done = updates.get()
                text += more
            yield text
    finally:
        if not seq.finished:
            seq.cancelled = True      # the visitor left: free the slot


def speed(model, tokenizer, requests, batch_size, use_cache):
    engine = Engine(model, tokenizer, max_batch_size=batch_size, max_kv_tokens=1 << 20, use_kv_cache=use_cache)
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(requests)]
    start = time.perf_counter()
    done = engine.generate(prompts, SamplingParams(max_new_tokens=64, temperature=0.0))
    return sum(len(s.out_ids) for s in done) / (time.perf_counter() - start)


model, tokenizer, engine, speed_lock = load()

st.title("TinyLLM")
st.write("A small GPT and the engine that runs it, both written from scratch. "
         "It learned from a few short stories, so it writes story-like text, not facts.")
write_tab, speed_tab = st.tabs(["Write", "Speed test"])

with write_tab:
    with st.form("write"):
        prompt = st.text_input("Start of the story", PROMPTS[0], max_chars=200)
        left, right = st.columns(2)
        length = left.slider("Length (characters)", 20, 200, 160)
        temperature = right.slider("Creativity", 0.0, 1.5, 0.7, 0.1, help="0 always picks the most likely letter.")
        go = st.form_submit_button("Write", type="primary")
    if go:
        if len(engine.waiting) >= MAX_WAITING:
            st.warning("The demo is busy. Try again in a few seconds.")
        else:
            result = {}
            st.write_stream(stream(engine, prompt, SamplingParams(max_new_tokens=length, temperature=temperature,
                                                                  top_k=20), result))
            seq = result["seq"]
            if seq.finish_reason == "error":
                st.error("Something went wrong. Please try again.")
            else:
                a, b = st.columns(2)
                a.metric("First letter", f"{(seq.first_token_time - seq.arrival_time) * 1000:.0f} ms")
                b.metric("Tokens per second", f"{len(seq.out_ids) / (seq.finish_time - seq.arrival_time):,.0f}")

with speed_tab:
    st.write("Runs the same work three ways, on this server, right now. Numbers are tokens per second.")
    if st.button("Run the speed test"):
        if not speed_lock.acquire(blocking=False):
            st.warning("Someone else is running it. Try again in a few seconds.")
        else:
            try:
                with st.spinner("Running…"):
                    plain = speed(model, tokenizer, 2, 1, False)
                    cached = speed(model, tokenizer, 4, 1, True)
                    batched = speed(model, tokenizer, 16, 8, True)
            finally:
                speed_lock.release()
            a, b, c = st.columns(3)
            a.metric("Simple version", f"{plain:,.0f}")
            b.metric("With KV cache", f"{cached:,.0f}", f"{cached / plain:.1f}x faster")
            c.metric("8 together", f"{batched:,.0f}", f"{batched / cached:.1f}x faster again")
            st.caption("Results depend on this server and on who else is using it.")

lock_button()
