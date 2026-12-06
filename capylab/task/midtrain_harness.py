"""Mid-training checkpoint branching harness.

Demonstrates why Modal Sandbox directory snapshots are more than git:
  --phase pretrain: trains the model halfway, saves live weights + optimizer state
                    into /lab/checkpoint.pt so the sandbox directory can be snapshotted.
  --phase resume:   loads /lab/checkpoint.pt from the mounted snapshot, applies a
                    second-half training regime (/lab/regime.json), trains the rest
                    of the budget, and scores val + hidden test loss.
"""
import argparse
import json
import math
import pathlib
import time
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

from harness import score


class Block(nn.Module):
    def __init__(self, n_embd, n_head, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = nn.MultiheadAttention(n_embd, n_head, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size, n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, n_embd)
        self.pos = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), 1)
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln(x))


def load_data():
    text = open("/data/input.txt").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = len(data)
    return data[: int(0.8 * n)], data[int(0.8 * n) : int(0.9 * n)], data[int(0.9 * n) :], len(chars)


def train_loop(model, opt, tr, budget_s, seed, device, batch_size=64, base_lr=1e-3,
               schedule="constant", lr_min_mult=0.1, grad_clip=0.0):
    torch.manual_seed(seed)
    tr = tr.to(device)
    B, T = int(batch_size), model.block_size
    offs = torch.arange(T, device=device)
    model.train()
    t0 = time.time()
    steps = 0
    while True:
        elapsed = time.time() - t0
        if elapsed >= budget_s - 0.5:
            break
        frac = min(1.0, elapsed / max(0.1, budget_s - 0.5))
        if schedule == "cosine":
            lr = base_lr * (lr_min_mult + 0.5 * (1.0 - lr_min_mult) * (1.0 + math.cos(math.pi * frac)))
        elif schedule == "linear":
            lr = base_lr * (1.0 - (1.0 - lr_min_mult) * frac)
        elif schedule == "late_anneal":
            lr = base_lr if frac < 0.6 else base_lr * (lr_min_mult + (1.0 - lr_min_mult) * (1.0 - (frac - 0.6) / 0.4))
        else:
            lr = base_lr
        for pg in opt.param_groups:
            pg["lr"] = lr
        ix = torch.randint(len(tr) - T - 1, (B,), device=device)
        idx = ix[:, None] + offs[None, :]
        x = tr[idx]
        y = tr[idx + 1]
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        steps += 1
    return steps, round(time.time() - t0, 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["pretrain", "resume"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=float, default=15.0)
    p.add_argument("--ckpt", default="/lab/checkpoint.pt")
    p.add_argument("--regime", default="/lab/regime.json")
    a = p.parse_args()
    res = {"seed": a.seed, "phase": a.phase, "ok": False}
    try:
        tr, va, te, vocab_size = load_data()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if a.phase == "pretrain":
            torch.manual_seed(a.seed)
            model = GPT(vocab_size).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
            steps, train_s = train_loop(model, opt, tr, a.budget, a.seed, device, batch_size=64, base_lr=1e-3)
            torch.save({
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "vocab_size": vocab_size,
                "steps": steps,
                "base_lr": 1e-3,
            }, a.ckpt)
            res["ckpt_bytes"] = pathlib.Path(a.ckpt).stat().st_size
            res["steps"] = steps
            res["train_s"] = train_s
            res["val"] = score(model, va, device)
            res["test"] = score(model, te, device)
            res["ok"] = res["val"] == res["val"]
        else:
            ckpt = torch.load(a.ckpt, map_location=device, weights_only=True)
            cfg = json.loads(pathlib.Path(a.regime).read_text()) if pathlib.Path(a.regime).exists() else {}
            dropout = float(cfg.get("dropout", 0.0))
            model = GPT(ckpt["vocab_size"], dropout=dropout).to(device)
            model.load_state_dict(ckpt["model"])
            base_lr = float(cfg.get("lr", ckpt["base_lr"]))
            wd = float(cfg.get("weight_decay", 0.01))
            opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=wd)
            if not cfg.get("reset_opt", False):
                opt.load_state_dict(ckpt["opt"])
                for pg in opt.param_groups:
                    pg["lr"] = base_lr
                    pg["weight_decay"] = wd
            steps, train_s = train_loop(
                model, opt, tr, a.budget, a.seed, device,
                batch_size=int(cfg.get("batch_size", 64)),
                base_lr=base_lr,
                schedule=str(cfg.get("schedule", "constant")),
                lr_min_mult=float(cfg.get("lr_min_mult", 0.1)),
                grad_clip=float(cfg.get("grad_clip", 0.0)),
            )
            res["steps"] = ckpt["steps"] + steps
            res["train_s"] = train_s
            res["val"] = score(model, va, device)
            res["test"] = score(model, te, device)
            res["ok"] = res["val"] == res["val"]
    except Exception:
        res["error"] = traceback.format_exc()[-1500:]
    print(json.dumps(res))


if __name__ == "__main__":
    main()
