# Capy Lab

<img src="docs/herd.png" alt="The Capy Lab dashboard: a herd of capybaras, one per experiment" width="100%">

**Capy Lab is an auto-research agent that proves its improvements instead of just finding them.** An LLM proposes changes to a training script, and every experiment becomes a capybara: a Modal Sandbox snapshot that can be forked, trained on GPUs across several seeds, and rolled back. A pup only leads the herd if it beats its parent in a significance test, so the research log contains findings rather than lucky seeds. When we re-ran every accepted edit on fresh seeds, **34 of 34 Capy Lab edits replicated, against 34 of 67 for the usual keep-if-better loop.**

**[Live dashboard](https://clai74--capy-lab-dashboard-web.us-east.modal.run/?run=tree-1205-225347-a3c3)** (press Replay to watch the herd grow) · **[Pitch deck](docs/capy-lab-pitch-deck.pdf)** · built entirely on **Modal**

## The problem

Auto-research agents work in a straight line: propose an idea, train once, keep the edit if the number went down, repeat. That rule has two flaws.

1. **It cannot tell an improvement from a lucky seed.** We forked one sandbox snapshot 16 times and changed nothing but the random seed. Validation loss moved by 0.11 (sd 0.038). Under keep-if-better, **50% of edits that do nothing are accepted**.
2. **Every later step builds on the mistakes.** The agent's history says "this helped", the LLM reads that history, and the next hypotheses lean on an effect that never existed. The final model may still be fine; the research is not.

The output of research is not only a model. It is a list of claims about what works, and a linear loop gives no reason to believe them.

## Our solution

Sandbox snapshots turn the line into a tree, and the tree into a controlled experiment.

| Step | What happens | Why it matters |
| --- | --- | --- |
| **Fork** | K=4 hypotheses start from the same parent snapshot | The edit is the only difference between parent and child |
| **Screen** | Each child trains on 1 seed | Crashes and clear losers stop here, cheaply |
| **Replicate** | Survivors train on 3 more seeds, in parallel on GPUs | A mean and a variance, not one number |
| **Gate** | One-sided Welch t-test against the parent's seeds, p < 0.05 | A pup is promoted only on evidence |
| **Roll back** | Rejected pups are never built on; if nothing passes, the search returns to the best earlier snapshot | Dead ends cost nothing and poison nothing |
| **Audit** | Accepted edits and their parents are re-trained on fresh seeds; a hidden test split is scored | The agent's own claims are checked on data it never saw |

The task is deliberately small so the whole method can be run many times: a character-level transformer on tiny Shakespeare, 30 seconds of training per run. The agent may rewrite `capylab/task/train.py` freely; `capylab/task/harness.py` is fixed, splits the data 80/10/10, enforces the time budget and does the scoring. The agent only ever sees validation loss.

## Results

All numbers below come from the run records in [`runs/`](runs), and every run can be opened in the dashboard.

### 1. How noisy is one training run? (A/A study)

| Same snapshot, 16 seeds | |
| --- | --- |
| Validation loss sd / range | 0.038 / 0.107 |
| Null edits accepted by keep-if-better | **50%** |
| Null edits accepted by the 4-seed Welch gate | **4.6%** |

### 2. Do the accepted edits replicate? (the headline)

We ran the branching search and the greedy baseline four times each, with the same LLM, the same starting snapshot and a budget of 60 GPU runs. Then the audit re-trained every accepted edit and its parent on 4 fresh seeds and applied the same test.

| | Capy Lab (branching, gated) | Greedy (keep-if-better) |
| --- | --- | --- |
| Edits the agent accepted | 34 | 67 |
| **Still better than their parent on fresh seeds** | **34 (100%)** | **34 (51%)** |
| Champion's claimed vs fresh validation loss | within 0.002 in 3 of 4 runs | 0.008 to 0.012 too optimistic in 3 of 4 runs |

Half of what the greedy agent wrote into its history as "this helped" did not survive a re-run. That is the rate the A/A study predicted before a single edit had been made.

<details><summary>Per-run numbers</summary>

| Run | Mode | GPU runs | Replicated | Champion val (claimed → fresh) | Hidden test (baseline → champion) |
| --- | --- | --- | --- | --- | --- |
| `tree-1205-225347-a3c3` | tree | 60 | 12/12 | 1.463 → 1.464 | 2.123 → 1.719 |
| `tree-1205-231045-3315` | tree | 67 | 8/8 | 1.479 → 1.477 | 2.122 → 1.704 |
| `tree-1205-232314-f0b0` | tree | 61 | 8/8 | 1.444 → 1.446 | 2.127 → 1.695 |
| `tree-1205-233557-9342` | tree | 60 | 6/6 | 1.503 → 1.493 | 2.120 → 1.749 |
| `greedy-1205-225347-0a62` | greedy | 40 | 8/14 | 1.431 → 1.442 | 2.124 → 1.715 |
| `greedy-1205-232831-b999` | greedy | 60 | 8/22 | 1.401 → 1.413 | 2.120 → 1.654 |
| `greedy-1205-235031-02a8` | greedy | 46 | 7/16 | 1.467 → 1.465 | 2.126 → 1.724 |
| `greedy-1205-235031-05e6` | greedy | 54 | 11/15 | 1.399 → 1.406 | 2.128 → 1.660 |

</details>

### 3. What we are not claiming

- **Capy Lab did not reach a lower loss.** Mean hidden-test loss was 1.717 for the tree and 1.688 for greedy. Greedy spends one GPU run per idea and Capy Lab spends up to four, so greedy tries more ideas in the same budget. Both cut test loss by about 20% from the 2.12 baseline. What Capy Lab buys with that compute is a log where every accepted line is true.
- **"Did not replicate" is not "harmful".** It means the edit failed the test on 4 fresh seeds. Some of those edits may have small real effects the audit could not resolve.
- **The greedy runs are not all the same length.** The first used a 40-run budget, and two stopped early (46 and 54 runs) when the model API returned empty answers. Two tree runs overshot 60 (61 and 67 runs), a budget bug that is now fixed. The replication rate is per accepted edit, so it does not depend on run length.
- **Context length is part of the search.** The harness scores the second half of each window at the model's own context length, so an edit that changes context length is scored on a different set of positions than its parent.
- **One task, four runs per arm.** The method is general; this evidence is for one small language-modelling task.

## Architecture

```mermaid
flowchart LR
    subgraph local["Orchestrator (capylab/lab.py)"]
        S["Tree search<br/>screen → replicate → Welch gate → promote / roll back"]
    end

    subgraph modal["Modal"]
        LLM["Model API<br/>GLM 5.4"]
        subgraph sbx["Sandboxes"]
            P[("Parent snapshot<br/>/lab")]
            C1[("Pup 1 snapshot")]
            C2[("Pup 2 snapshot")]
            C3[("Pup 3 snapshot")]
            C4[("Pup 4 snapshot")]
            P -- "mount, edit train.py,<br/>snapshot" --> C1 & C2 & C3 & C4
        end
        subgraph pool["Warm pool of GPU sandboxes (T4)"]
            W1["worker"]
            W2["worker"]
            W3["worker ×6"]
        end
        D[("Dict<br/>capy-lab-runs")]
        WEB["Web function<br/>capybara dashboard"]
    end

    S -- "code + history" --> LLM
    LLM -- "4 hypotheses,<br/>4 code edits" --> S
    S -- "fork" --> P
    C1 & C2 & C3 & C4 -- "snapshot mounted<br/>per seed" --> pool
    pool -- "val loss per seed" --> S
    S -- "live tree state" --> D
    D --> WEB
    WEB --> J(["Judges"])
```

## Sponsor technology

| Sponsor | Product | How Capy Lab uses it |
| --- | --- | --- |
| **Modal** | Sandboxes + directory snapshots | Every experiment is a snapshot; forking and rollback are the search |
| **Modal** | GPU sandboxes | A warm pool of T4 workers trains every seed of every experiment |
| **Modal** | Model APIs (serverless inference, GLM 5.4) | Proposes every hypothesis and writes every code edit |
| **Modal** | Dict | Live run state shared between the lab and the dashboard |
| **Modal** | Web functions | Serves the capybara dashboard |

### Modal

Capy Lab is not a project that happens to run on Modal. The method exists because Modal Sandboxes can be snapshotted and forked in under a second.

**Sandboxes and directory snapshots: the research tree.** Each node of the tree is a directory snapshot of `/lab`, holding one version of the training code. To test a hypothesis, the lab starts a sandbox with the parent's snapshot mounted, writes the LLM's new `train.py`, and snapshots again. The parent is never modified, so four siblings start from a byte-identical state, a rejected branch is simply never mounted again, and any earlier node can be resumed at any time. Snapshot IDs are stored in the run record, which is what makes the audit possible: hours later, the exact code of any accepted edit is re-mounted and re-trained. We measured about 0.7 s to snapshot and 0.4 s to fork three sandboxes.

**GPU sandboxes: parallel replication.** Statistics need repeats, and repeats need to be cheap. The lab keeps a warm pool of six T4 sandboxes and mounts an experiment's snapshot into whichever worker is free, one seed per worker. A level of the tree (4 hypotheses, then 3 more seeds for the survivors) finishes in the wall time of a few training runs. The pool is bounded and tagged per run, and it is torn down in a `finally` block, so a crashed search never leaves GPUs running. We chose T4s on purpose: a 0.8M-parameter model trained for 30 seconds does not fill a bigger GPU, and the value is in the number of parallel runs.

**Model APIs: the researcher.** GLM 5.4, served through a Modal Model API endpoint with the OpenAI-compatible protocol, plays two roles. As a researcher it reads the current `train.py` plus the lineage's history (what was kept, what was rejected and with which p-value) and proposes four single-change hypotheses. As an engineer it rewrites `train.py` to implement each one. Because rejected edits are labelled as rejected with their statistics, the model's next proposals are conditioned on verified results.

**Dict: shared live state.** After every event the lab writes the run's full state (nodes, seeds, gate statistics, event log) to a Modal Dict. Nothing else connects the search to the dashboard.

**Web functions: the dashboard.** `capylab/dashboard.py` is a Modal ASGI function that reads the Dict and serves the herd view: brown capybaras are promoted, grey sleeping ones were rolled back, and the one with the orange is the champion. Click a capybara to see its hypothesis, per-seed losses, p-value and code. Replay rebuilds the tree from the event log, step by step.

**Cost.** Everything in this README, including 8 searches, 4 audits and the A/A study (about 900 GPU training runs and several hundred LLM calls), cost about $25 of Modal credits.

## Run it

```bash
pip install modal scipy httpx
modal endpoint create --shared --model zai-org/GLM-5.4 --name capy-glm
export CAPY_LLM_URL=<endpoint url>  CAPY_LLM_KEY=<proxy token id>.<proxy token secret>

python -m capylab.lab aa     --n 16         # noise floor and false-accept rates
python -m capylab.lab tree   --budget 60    # branching, replicated, gated search
python -m capylab.lab greedy --budget 60    # linear keep-if-better baseline
python -m capylab.lab audit  <run id> ...   # re-train accepted edits on fresh seeds + hidden test
modal deploy capylab/dashboard.py           # live herd view
```

`--budget` counts GPU training runs, so both arms can be compared at equal compute. Run records are written to `runs/`.

| Path | What it is |
| --- | --- |
| `capylab/lab.py` | Orchestrator: snapshots, GPU pool, tree search, greedy baseline, A/A study, audit |
| `capylab/llm.py` | Hypothesis and code generation through the Modal Model API |
| `capylab/task/train.py` | The editable research surface |
| `capylab/task/harness.py` | Fixed harness: data split, time budget, scoring |
| `capylab/dashboard.py`, `capylab/web/` | Dashboard served from Modal |
| `runs/` | Raw records of every run quoted above |
