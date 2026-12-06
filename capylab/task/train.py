"""Editable research surface. The agent may rewrite anything in this file.

Contract: train(data, vocab_size, budget_s, seed, device) -> nn.Module
  - data: 1-D LongTensor of training tokens (char ids)
  - the returned model maps idx (B, T) -> logits (B, T, vocab_size)
  - the model must expose an int attribute `block_size` (max context length)
  - training must finish within budget_s seconds of wall clock
"""
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

N_LAYER, N_HEAD, N_EMBD, BLOCK, BATCH, LR = 4, 4, 128, 128, 64, 3e-4


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.attn = nn.MultiheadAttention(N_EMBD, N_HEAD, batch_first=True)
        self.ln2 = nn.LayerNorm(N_EMBD)
        self.mlp = nn.Sequential(nn.Linear(N_EMBD, 4 * N_EMBD), nn.GELU(), nn.Linear(4 * N_EMBD, N_EMBD))

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.block_size = BLOCK
        self.tok = nn.Embedding(vocab_size, N_EMBD)
        self.pos = nn.Embedding(BLOCK, N_EMBD)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), 1)
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln(x))


def train(data, vocab_size, budget_s, seed, device):
    t0 = time.time()
    torch.manual_seed(seed)
    model = GPT(vocab_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    data = data.to(device)
    while time.time() - t0 < budget_s - 1.0:
        ix = torch.randint(len(data) - BLOCK - 1, (BATCH,), device=device)
        x = torch.stack([data[i : i + BLOCK] for i in ix])
        y = torch.stack([data[i + 1 : i + BLOCK + 1] for i in ix])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model
