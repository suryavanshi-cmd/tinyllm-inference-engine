"""TinyGPT: a small decoder-only transformer written from scratch in PyTorch.

Everything an inference engine needs from the model is here:
  * a character-level tokenizer,
  * multi-head causal self-attention written out by hand (no nn.MultiheadAttention,
    no F.scaled_dot_product_attention), so the KV cache logic is fully visible,
  * a forward() that can take past keys/values, per-sequence positions and a
    key-padding mask, and returns the new keys/values so the caller can cache them.
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 64
    block_size: int = 256   # maximum context length (tokens)
    n_layer: int = 4
    n_head: int = 6
    n_embd: int = 192
    dropout: float = 0.0


class CharTokenizer:
    """One token per character. Vocabulary = sorted set of characters in the corpus."""

    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        # Characters the model never saw are mapped to a space (if it exists) or dropped.
        fallback = self.stoi.get(" ")
        ids = [self.stoi.get(c, fallback) for c in text]
        return [i for i in ids if i is not None]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # Q, K, V projections fused
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)      # output projection
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, past_kv=None, key_mask=None):
        """
        x:        (B, T, C) hidden states of the NEW tokens only
        past_kv:  optional (k, v), each (B, H, P, hd): cached keys/values of earlier tokens
        key_mask: optional (B, P+T) bool, False = padding slot that must not be attended to
        returns:  y (B, T, C) and (k_new, v_new) for the T new tokens (to be cached)
        """
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, H, T, hd): every head works on its own slice of the channels
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        new_kv = (k, v)

        if past_kv is not None:  # KV cache: reuse keys/values of all previous tokens
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        S = k.size(2)  # total number of keys = past + new

        # Attention scores: how much each query token looks at each key token.
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)          # (B, H, T, S)
        # Causal mask: new token i sits at absolute slot S-T+i and may only see slots <= that.
        causal = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
        att = att.masked_fill(~causal, float("-inf"))
        if key_mask is not None:  # hide padding slots of shorter sequences in a batch
            att = att.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)
        y = att @ v                                                        # (B, H, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                   # merge heads
        return self.proj(y), new_kv


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.out = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.out(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-LayerNorm transformer block: x + attn(ln(x)), then x + mlp(ln(x))."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, past_kv=None, key_mask=None):
        a, new_kv = self.attn(self.ln1(x), past_kv, key_mask)
        x = x + a                      # residual connection
        x = x + self.mlp(self.ln2(x))  # residual connection
        return x, new_kv


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying: fewer params, trains better
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, positions=None, past_kvs=None, key_mask=None):
        """
        idx:       (B, T) token ids of the new tokens
        positions: (B, T) absolute positions; default 0..T-1 (offset by cache length if any)
        past_kvs:  list with one (k, v) per layer, or None for a full (prefill / no-cache) pass
        key_mask:  (B, P+T) bool padding mask over all keys, or None if nothing is padded
        returns:   logits (B, T, vocab) and a list of per-layer (k_new, v_new)
        """
        B, T = idx.shape
        if positions is None:
            start = 0 if past_kvs is None else past_kvs[0][0].size(2)
            positions = torch.arange(start, start + T, device=idx.device).expand(B, T)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))
        present = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if past_kvs is None else past_kvs[i], key_mask)
            present.append(kv)
        logits = self.lm_head(self.ln_f(x))
        return logits, present


def save_checkpoint(path, model, tokenizer, extra=None):
    torch.save({"config": asdict(model.cfg), "chars": tokenizer.chars,
                "state_dict": model.state_dict(), "extra": extra or {}}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    cfg.dropout = 0.0  # inference: no dropout
    model = GPT(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, CharTokenizer(ckpt["chars"]), ckpt.get("extra", {})
