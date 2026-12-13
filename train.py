"""Train TinyGPT on data/corpus.txt on CPU and save checkpoints/tinygpt.pt.

Keeps the weights with the lowest validation loss (early stopping).

Usage:  python train.py                 # default: up to 1000 steps or 10 minutes
        python train.py --steps 200     # quick smoke run
"""
import argparse
import json
import math
import os
import time

import torch

from model import GPT, CharTokenizer, GPTConfig, save_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))


def get_batch(data, block_size, batch_size):
    """Random windows of block_size+1 chars; target is the input shifted by one."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, iters=10):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, block_size, batch_size)
        logits, _ = model(x)
        losses.append(torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten()).item())
    model.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--minutes", type=float, default=10.0, help="wall-clock training budget")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    args = p.parse_args()
    if args.threads:  # on a busy/shared machine fewer threads can be much faster
        torch.set_num_threads(args.threads)

    torch.manual_seed(1337)
    text = open(os.path.join(HERE, "data", "corpus.txt"), encoding="utf-8").read()
    tok = CharTokenizer.from_text(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))                      # 90% train / 10% validation
    train_data, val_data = data[:n], data[n:]

    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=256, n_layer=4, n_head=6,
                    n_embd=192, dropout=args.dropout)
    model = GPT(cfg)
    print(f"params: {model.num_params() / 1e6:.2f}M  vocab: {tok.vocab_size}  "
          f"corpus: {len(text)} chars  threads: {torch.get_num_threads()}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.99))
    warmup = 100

    def lr_at(step):  # linear warmup, then cosine decay to 10%
        if step < warmup:
            return args.lr * (step + 1) / warmup
        frac = min(1.0, (step - warmup) / max(1, args.steps - warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))

    # The corpus is tiny, so the model starts to memorise it after a few hundred steps.
    # Early stopping: keep the weights with the best validation loss.
    log, t0, step = [], time.time(), 0
    best_val, best_step, best_state = float("inf"), 0, None
    budget = args.minutes * 60
    while step < args.steps and time.time() - t0 < budget:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = get_batch(train_data, cfg.block_size, args.batch_size)
        logits, _ = model(x)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % args.eval_every == 0 or step == 1:
            vl = estimate_loss(model, val_data, cfg.block_size, args.batch_size)
            print(f"step {step:5d}  train {loss.item():.3f}  val {vl:.3f}  "
                  f"{time.time() - t0:6.1f}s", flush=True)
            log.append({"step": step, "train_loss": loss.item(), "val_loss": vl})
            if vl < best_val:
                best_val, best_step = vl, step
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    train_loss = estimate_loss(model, train_data, cfg.block_size, args.batch_size)
    val_loss = estimate_loss(model, val_data, cfg.block_size, args.batch_size)
    elapsed = time.time() - t0
    summary = {"steps": step, "best_step": best_step, "threads": torch.get_num_threads(),
               "seconds": round(elapsed, 1), "final_train_loss": round(train_loss, 4),
               "final_val_loss": round(val_loss, 4), "params": model.num_params(),
               "batch_size": args.batch_size, "block_size": cfg.block_size,
               "dropout": args.dropout}
    print("final:", summary)

    os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
    save_checkpoint(os.path.join(HERE, "checkpoints", "tinygpt.pt"), model, tok, extra=summary)
    with open(os.path.join(HERE, "checkpoints", "train_log.json"), "w") as f:
        json.dump({"summary": summary, "log": log}, f, indent=1)

    # Quick sample so you can eyeball quality.
    model.eval()
    idx = torch.tensor([tok.encode("Once upon a time")])
    with torch.no_grad():
        for _ in range(120):
            logits, _ = model(idx[:, -cfg.block_size:])
            nxt = torch.multinomial(torch.softmax(logits[0, -1] / 0.8, -1), 1)
            idx = torch.cat([idx, nxt[None]], dim=1)
    print("sample:", tok.decode(idx[0].tolist()))


if __name__ == "__main__":
    main()
