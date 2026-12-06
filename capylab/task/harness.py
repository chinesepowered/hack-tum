"""Fixed evaluation harness. The agent can never edit this file.

Splits the corpus 80/10/10, hands only the train split to train.train(),
enforces the wall-clock budget, then scores val (visible to the agent) and
test (hidden from the agent, used only for the final report).
"""
import argparse
import json
import time
import traceback

import torch
import torch.nn.functional as F


@torch.no_grad()
def score(model, data, device, n_batches=40, batch=64):
    T = min(int(model.block_size), 512)
    g = torch.Generator().manual_seed(1234)  # same eval windows for every run
    model.eval()
    total = 0.0
    for _ in range(n_batches):
        ix = torch.randint(len(data) - T - 1, (batch,), generator=g)
        x = torch.stack([data[i : i + T] for i in ix]).to(device)
        y = torch.stack([data[i + 1 : i + T + 1] for i in ix]).to(device)
        logits = model(x).float()
        # score only the second half of each window so context length is comparable
        h = T // 2
        total += F.cross_entropy(logits[:, h:].flatten(0, 1), y[:, h:].flatten()).item()
    return total / n_batches


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--budget", type=float, default=45)
    p.add_argument("--out", default="result.json")
    a = p.parse_args()
    res = {"seed": a.seed, "ok": False}
    try:
        text = open("/data/input.txt").read()
        chars = sorted(set(text))
        stoi = {c: i for i, c in enumerate(chars)}
        data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        n = len(data)
        tr, va, te = data[: int(0.8 * n)], data[int(0.8 * n) : int(0.9 * n)], data[int(0.9 * n) :]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        import train

        t0 = time.time()
        model = train.train(tr, len(chars), a.budget, a.seed, device)
        res["train_s"] = round(time.time() - t0, 2)
        if res["train_s"] > a.budget * 1.15:
            raise RuntimeError(f"over budget: {res['train_s']}s > {a.budget}s")
        res["val"] = score(model, va, device)
        res["test"] = score(model, te, device)
        res["params"] = sum(p.numel() for p in model.parameters())
        res["device"] = device
        res["ok"] = res["val"] == res["val"]  # NaN check
    except Exception:
        res["error"] = traceback.format_exc()[-1500:]
    json.dump(res, open(a.out, "w"))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
