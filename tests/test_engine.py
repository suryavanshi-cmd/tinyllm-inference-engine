"""Correctness tests for the inference engine."""
import torch

from engine import Engine, SamplingParams, safe_emit_len, top_k_filter, top_p_filter

PROMPTS = ["Once upon a time", "The fox", "A", "In the middle of a dark forest lived a wise old owl."]
GREEDY = SamplingParams(max_new_tokens=40, temperature=0.0)


def outputs(seqs):
    return [s.out_ids for s in seqs]


def test_kv_cache_matches_full_recompute(model_and_tok):
    """Greedy decoding with and without the KV cache must give identical tokens."""
    model, tok = model_and_tok
    with_cache = Engine(model, tok, max_batch_size=1, use_kv_cache=True).generate(PROMPTS, GREEDY)
    no_cache = Engine(model, tok, max_batch_size=1, use_kv_cache=False).generate(PROMPTS, GREEDY)
    assert outputs(with_cache) == outputs(no_cache)
    assert all(len(s.out_ids) == 40 for s in with_cache)


def test_batched_matches_one_at_a_time(model_and_tok):
    """Padding + key masks must not change results: batch of 4 == 4 runs of batch 1."""
    model, tok = model_and_tok
    batched = Engine(model, tok, max_batch_size=4).generate(PROMPTS, GREEDY)
    single = Engine(model, tok, max_batch_size=1).generate(PROMPTS, GREEDY)
    assert outputs(batched) == outputs(single)


def test_logits_match_between_cached_and_full_forward(model_and_tok):
    """Stronger check: logits of the last position agree numerically."""
    model, tok = model_and_tok
    ids = torch.tensor([tok.encode("The little robot said hello")])
    with torch.no_grad():
        full, _ = model(ids)
        _, present = model(ids[:, :-1])
        step, _ = model(ids[:, -1:], past_kvs=present)
    assert torch.allclose(full[0, -1], step[0, -1], atol=1e-4)


def test_top_k_keeps_exactly_k():
    logits = torch.tensor([1.0, 5.0, 3.0, 4.0, 2.0])
    out = top_k_filter(logits, 2)
    assert torch.isfinite(out).tolist() == [False, True, False, True, False]
    assert torch.equal(top_k_filter(logits, 0), logits)


def test_top_p_keeps_smallest_nucleus():
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    logits = probs.log()
    # p=0.7: 0.5 alone is not enough, 0.5+0.3 >= 0.7 -> keep 2 tokens
    assert torch.isfinite(top_p_filter(logits, 0.7)).tolist() == [True, True, False, False]
    # p=0.5: the top token alone reaches 0.5
    assert torch.isfinite(top_p_filter(logits, 0.5)).tolist() == [True, False, False, False]
    # order must be restored when the input is not sorted
    shuffled = logits[[2, 0, 3, 1]]
    assert torch.isfinite(top_p_filter(shuffled, 0.7)).tolist() == [False, True, False, True]
    assert torch.equal(top_p_filter(logits, 1.0), logits)


def test_seeded_sampling_is_reproducible(model_and_tok):
    model, tok = model_and_tok
    p = SamplingParams(max_new_tokens=30, temperature=0.9, top_k=20, top_p=0.95, seed=7)
    a = Engine(model, tok).generate(["The sea"], p)[0].out_ids
    b = Engine(model, tok).generate(["The sea"], p)[0].out_ids
    assert a == b


def test_scheduler_admits_and_finishes(model_and_tok):
    model, tok = model_and_tok
    eng = Engine(model, tok, max_batch_size=2)
    lengths = [5, 12, 3, 8, 1]
    seqs = [eng.add_request("Once", SamplingParams(max_new_tokens=n, temperature=0)) for n in lengths]
    max_seen, steps = 0, 0
    while eng.waiting or eng.running:
        eng.step()
        steps += 1
        max_seen = max(max_seen, len(eng.running))
        assert len(eng.running) <= 2
        # finished requests are retired immediately, running ones are never finished
        assert all(not s.finished for s in eng.running)
    assert max_seen == 2
    assert all(s.finished and s.finish_reason == "length" for s in seqs)
    assert [len(s.out_ids) for s in seqs] == lengths
    # continuous batching: request 3 (3 tokens) must be admitted before request 2 (12) finishes
    assert seqs[2].first_token_time < seqs[1].finish_time
    assert steps < sum(lengths)  # batching needed fewer iterations than serial decoding


def test_scheduler_respects_kv_budget(model_and_tok):
    model, tok = model_and_tok
    eng = Engine(model, tok, max_batch_size=8, max_kv_tokens=60)
    for _ in range(4):
        eng.add_request("Hello", SamplingParams(max_new_tokens=20, temperature=0))  # 25 slots each
    eng.step()
    assert len(eng.running) == 2 and len(eng.waiting) == 2   # 50 <= 60 < 75
    eng.run_until_done()
    assert not eng.running and not eng.waiting


def test_stop_strings_and_streaming(model_and_tok):
    model, tok = model_and_tok
    full = Engine(model, tok).generate(["Once upon a time"], GREEDY)[0].text
    stop = full[10:13]
    chunks = []
    eng = Engine(model, tok)
    seq = eng.add_request("Once upon a time", SamplingParams(max_new_tokens=40, temperature=0, stop=[stop]),
                          on_update=lambda s, d, done: chunks.append(d))
    eng.run_until_done()
    assert seq.finish_reason == "stop"
    assert seq.text == full[:full.find(stop)]
    assert "".join(chunks) == seq.text          # streamed deltas reassemble the final text


def test_safe_emit_len_holds_back_partial_stop():
    assert safe_emit_len("hello TH", ["THE END"]) == 6
    assert safe_emit_len("hello", ["THE END"]) == 5
    assert safe_emit_len("abc", []) == 3
