"""Turning logits into the next token: greedy, temperature, top-k, top-p."""
from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    max_new_tokens: int = 100
    temperature: float = 1.0      # 0 means greedy (argmax)
    top_k: int = 0                # 0 = disabled
    top_p: float = 1.0            # 1.0 = disabled
    stop: list = field(default_factory=list)   # stop strings
    seed: int | None = None       # per-request RNG seed for reproducible sampling


def top_k_filter(logits, k):
    """Keep the k highest logits, set the rest to -inf. logits: (..., V)."""
    if k <= 0 or k >= logits.size(-1):
        return logits
    kth_value = torch.topk(logits, k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth_value, float("-inf"))


def top_p_filter(logits, p):
    """Nucleus sampling: keep the smallest set of tokens whose probability sums to >= p."""
    if p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum_before = torch.cumsum(probs, dim=-1) - probs   # mass of strictly better tokens
    remove = cum_before >= p                           # first token is never removed
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    # Undo the sort: put every filtered logit back at its original vocabulary index.
    return torch.empty_like(logits).scatter(-1, sorted_idx, sorted_logits)


def sample_next(logits, params: SamplingParams, generator=None):
    """logits: (V,) for one sequence -> int token id."""
    if params.temperature <= 0:
        return int(torch.argmax(logits))
    logits = logits / params.temperature
    logits = top_k_filter(logits, params.top_k)
    logits = top_p_filter(logits, params.top_p)
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator))
