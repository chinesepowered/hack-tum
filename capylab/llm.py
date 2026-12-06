"""Hypothesis generation through a Modal Model API (OpenAI-compatible)."""
import json
import os
import random
import re
import time

import httpx

URL = os.environ.get("CAPY_LLM_URL", "").rstrip("/")
KEY = os.environ.get("CAPY_LLM_KEY", "")
MODEL = os.environ.get("CAPY_LLM_MODEL", "zai-org/GLM-5.4")

CONTRACT = """The file train.py must keep this contract:
train(data, vocab_size, budget_s, seed, device) -> nn.Module
- data is a 1-D LongTensor of char ids (the train split only)
- the returned model maps idx (B, T) -> logits (B, T, vocab_size) and has an int attribute block_size
- training must stop within budget_s seconds of wall clock (leave ~1s slack), on one small GPU
- only torch and the standard library are available; do not read files or the network
The fixed harness then scores validation cross-entropy (lower is better)."""


def chat(prompt, max_tokens=12000, temperature=0.8):
    for attempt in range(6):
        try:
            r = httpx.post(
                f"{URL}/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY}"},
                json={"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                      "max_tokens": max_tokens, "temperature": temperature},
                timeout=300,
            )
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"] or ""
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
        except httpx.HTTPError:
            pass
        time.sleep(2**attempt + random.random())
    raise RuntimeError("LLM request failed after retries")


def propose(code, history, k):
    """Ask for k distinct single-change hypotheses. history = lines describing earlier attempts."""
    prompt = f"""You are a careful ML researcher improving a tiny char-level language model trained under a fixed wall-clock budget.

{CONTRACT}

Current train.py:
```python
{code}
```

What was already tried on this line of research (val loss is mean over seeds, lower is better):
{chr(10).join(history) or "(nothing yet)"}

Propose {k} DIFFERENT hypotheses to lower validation loss. Each is ONE focused change (so its effect can be attributed), not a bundle. Do not repeat rejected ideas unless you change them materially.
Answer with only a JSON list of {k} objects with keys "title" (max 6 words), "hypothesis" (one sentence: the change and why it should help)."""
    for attempt in range(3):
        try:
            ideas = json.loads(re.search(r"\[.*\]", chat(prompt, 12000 * (attempt + 1)), re.S).group(0))  # empty answer = thinking used the tokens
            return [{"title": str(i["title"])[:60], "hypothesis": str(i["hypothesis"])[:400]} for i in ideas][:k]
        except (AttributeError, KeyError, TypeError, ValueError):  # malformed answer: ask again
            if attempt == 2:
                raise


def implement(code, idea):
    prompt = f"""{CONTRACT}

Current train.py:
```python
{code}
```

Apply exactly this one change and nothing else:
{idea['title']}: {idea['hypothesis']}

Answer with the complete new train.py in a single ```python block."""
    for _ in range(2):
        blocks = re.findall(r"```python\n(.*?)```", chat(prompt, temperature=0.2), re.S)
        if blocks:
            return max(blocks, key=len)
    raise RuntimeError("no code block in LLM answer")


def ablate(champion_code, edit_title, edit_hypothesis, parent_code, edit_code):
    """Revert a single accepted edit from champion_code while preserving all other edits."""
    prompt = f"""{CONTRACT}

You are performing a causal ablation on a final champion train.py.
Below is the champion train.py:
```python
{champion_code}
```

Earlier in the lineage, this single edit was introduced:
Title: {edit_title}
Hypothesis: {edit_hypothesis}

Before that edit:
```python
{parent_code}
```

After that edit:
```python
{edit_code}
```

Produce a modified version of the CHAMPION train.py that reverts ONLY "{edit_title}" back to its pre-edit behavior, while keeping EVERY OTHER improvement in the champion train.py intact.
Answer with the complete ablated train.py in a single ```python block."""
    for _ in range(2):
        blocks = re.findall(r"```python\n(.*?)```", chat(prompt, temperature=0.2), re.S)
        if blocks:
            return max(blocks, key=len)
    raise RuntimeError("no code block in LLM ablation answer")


def propose_regimes(pretrain_val, pretrain_steps, k=4):
    """Propose k second-half training regimes to fork from a half-trained checkpoint snapshot."""
    prompt = f"""A 0.8M-param char-level GPT on tiny Shakespeare has just trained for 15 seconds ({pretrain_steps} steps) with AdamW (lr=1e-3, constant schedule, batch_size=64, weight_decay=0.01, dropout=0.0, grad_clip=0.0), reaching val loss {pretrain_val:.4f}.
We snapshotted the live weights and optimizer state in a Modal Sandbox and will fork {k} counterfactual second-half continuations (15s each) from this exact checkpoint.

Available regime keys (all optional, defaults shown):
- "lr": float (default 0.001, range 0.0002 to 0.005)
- "schedule": one of "constant", "cosine", "linear", "late_anneal"
- "lr_min_mult": float (default 0.1, range 0.0 to 1.0)
- "batch_size": int (32, 64, or 128)
- "weight_decay": float (0.0 to 0.1)
- "dropout": float (0.0 to 0.2)
- "grad_clip": float (0.0 or 1.0)
- "reset_opt": bool (false keeps AdamW moments from snapshot, true resets them)

Propose {k} DIFFERENT second-half training regimes designed to beat continuing with constant lr=1e-3.
Answer with ONLY a JSON list of {k} objects with keys "title" (max 6 words), "hypothesis" (one sentence), and "regime" (object with keys from the list above)."""
    for attempt in range(3):
        try:
            ideas = json.loads(re.search(r"\[.*\]", chat(prompt, 8000 * (attempt + 1)), re.S).group(0))
            out = []
            for i in ideas[:k]:
                out.append({
                    "title": str(i["title"])[:60],
                    "hypothesis": str(i["hypothesis"])[:400],
                    "regime": dict(i["regime"]),
                })
            if len(out) == k:
                return out
        except (AttributeError, KeyError, TypeError, ValueError):
            if attempt == 2:
                raise
    raise RuntimeError("could not parse regimes")

