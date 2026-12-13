import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model import GPT, CharTokenizer, GPTConfig, load_checkpoint  # noqa: E402


@pytest.fixture(scope="session")
def model_and_tok():
    """Use the trained checkpoint if present, otherwise a small random model (seeded)."""
    path = os.path.join(ROOT, "checkpoints", "tinygpt.pt")
    if os.path.exists(path):
        model, tok, _ = load_checkpoint(path)
        return model, tok
    torch.manual_seed(0)
    tok = CharTokenizer.from_text("abcdefghijklmnopqrstuvwxyz .,\n")
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=128, n_layer=2, n_head=4, n_embd=64))
    return model.eval(), tok
