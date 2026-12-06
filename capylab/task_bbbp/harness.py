"""Fixed evaluation harness for MoleculeNet BBBP (Blood-Brain Barrier Penetration).

The agent can never edit this file.
Uses a Bemis-Murcko scaffold split (70/15/15) precomputed in /data/bbbp_features.pt
so validation and hidden test molecules have unseen chemical scaffolds.
Hands only (X_tr, y_tr) to train.train(), enforces wall-clock budget, and scores
binary cross-entropy loss (lower is better) plus ROC-AUC on val and hidden test.
"""
import argparse
import json
import time
import traceback

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


@torch.no_grad()
def score(model, X, y, device):
    model.eval()
    logits = model(X.to(device)).float().reshape(-1)
    yt = y.to(device).float().reshape(-1)
    loss = F.binary_cross_entropy_with_logits(logits, yt).item()
    probs = torch.sigmoid(logits).cpu().numpy()
    auc = float(roc_auc_score(y.cpu().numpy(), probs))
    return loss, auc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--budget", type=float, default=15)
    p.add_argument("--out", default="result.json")
    a = p.parse_args()
    res = {"seed": a.seed, "ok": False}
    try:
        blob = torch.load("/data/bbbp_features.pt", map_location="cpu", weights_only=True)
        X_tr, y_tr = blob["X_tr"], blob["y_tr"]
        X_va, y_va = blob["X_va"], blob["y_va"]
        X_te, y_te = blob["X_te"], blob["y_te"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        import train

        t0 = time.time()
        model = train.train(X_tr, y_tr, a.budget, a.seed, device)
        res["train_s"] = round(time.time() - t0, 2)
        if res["train_s"] > a.budget * 1.25:
            raise RuntimeError(f"over budget: {res['train_s']}s > {a.budget}s")
        val_loss, val_auc = score(model, X_va, y_va, device)
        test_loss, test_auc = score(model, X_te, y_te, device)
        res["val"] = val_loss
        res["val_auc"] = val_auc
        res["test"] = test_loss
        res["test_auc"] = test_auc
        res["params"] = sum(p.numel() for p in model.parameters())
        res["device"] = device
        res["ok"] = (val_loss == val_loss) and (test_loss == test_loss)
    except Exception:
        res["error"] = traceback.format_exc()[-1500:]
    json.dump(res, open(a.out, "w"))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
