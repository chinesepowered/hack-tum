"""Editable research surface for MoleculeNet BBBP (Blood-Brain Barrier Penetration).

Contract: train(X_train, y_train, budget_s, seed, device) -> nn.Module
  - X_train: FloatTensor (N, 1034) — first 1024 dims are Morgan fingerprint bits (r=2),
             last 10 dims are standardized RDKit physicochemical descriptors
             (MolWt, LogP, TPSA, HBD, HBA, RotBonds, AromRings, HeavyAtoms, FracCSP3, Rings)
  - y_train: FloatTensor (N,) with binary labels {0.0, 1.0} (1 = crosses blood-brain barrier)
  - returned model maps X (B, 1034) -> logits (B,) or (B, 1)
  - training must finish within budget_s seconds of wall clock
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN, BATCH, LR, EPOCHS = 128, 64, 1e-3, 40


class BBBPNet(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train(X_train, y_train, budget_s, seed, device):
    t0 = time.time()
    torch.manual_seed(seed)
    X = X_train.to(device)
    y = y_train.to(device)
    model = BBBPNet(X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    n = X.shape[0]
    model.train()
    for _ in range(EPOCHS):
        if time.time() - t0 >= budget_s - 0.5:
            break
        perm = torch.randperm(n, device=device)
        for i in range(0, n, BATCH):
            if time.time() - t0 >= budget_s - 0.5:
                break
            idx = perm[i : i + BATCH]
            loss = F.binary_cross_entropy_with_logits(model(X[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model
