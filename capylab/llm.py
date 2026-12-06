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
