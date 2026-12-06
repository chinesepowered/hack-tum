# Capy Lab

<img src="docs/herd.png" alt="The Capy Lab dashboard: a herd of capybaras, one per experiment" width="100%">

**Capy Lab is a statistically rigorous experiment engine on Modal that proves its improvements instead of just finding them.** An LLM (GLM 5.4 on Modal Model APIs) proposes changes to a training script, and every experiment becomes a capybara: a Modal Sandbox directory snapshot that can be forked, trained in parallel on a warm pool of network-blocked GPU sandboxes, and rolled back for free. A pup only leads the herd if it beats its parent in a statistical significance test, and snapshotting live mid-training checkpoints (`checkpoint.pt` + AdamW state) lets the agent fork counterfactual second-half training regimes from identical weights. Across 9 full searches on both language modeling and real blood-brain barrier drug screening (MoleculeNet BBBP), **65 of 65 Capy Lab edits replicated on fresh seeds (100%), against 40 of 86 (47%) for the usual keep-if-better loop.**

**[Demo video (2m 59s)](https://www.youtube.com/watch?v=R3sxxctARLQ)** · **[Live dashboard](https://clai74--capy-lab-dashboard-web.us-east.modal.run/?run=tree-1205-225347-a3c3)** (press **Replay** to watch the herd grow, **Samples** to read Mochi vs Champion Shakespeare) · **[Pitch deck](docs/capy-lab-pitch-deck.pdf)** · **[Judge FAQ](faq.md)** · built entirely on **Modal**

## The problem

Auto-research agents work in a straight line: propose an idea, train once, keep the edit if the number went down, repeat. That rule has two flaws.

1. **It cannot tell an improvement from a lucky seed.** We forked one sandbox snapshot 16 times and changed nothing but the random seed. Validation loss moved by 0.11 (sd 0.038). Under keep-if-better, **50% of edits that do nothing are accepted**.
2. **Every later step builds on the mistakes.** The agent's history says "this helped", the LLM reads that history, and the next hypotheses lean on an effect that never existed. The final model may still be fine; the research is not.

The output of research is not only a model. It is a list of claims about what works, and a linear loop gives no reason to believe them.

## Our solution

Modal Sandbox snapshots turn the line into a tree, and the tree into a controlled experiment.

| Step | What happens | Why it matters |
| --- | --- | --- |
| **Fork** | K=4 hypotheses start from the same parent snapshot | The edit is the only difference between parent and child |
| **Screen** | Each child trains on 1 seed in a network-blocked GPU sandbox | Crashes and clear losers stop here, cheaply |
| **Replicate** | Survivors get more seeds in parallel (fixed 4 seeds, or sequential adaptive early-stopping) | A mean and a variance, not one number |
| **Gate** | One-sided Welch t-test against the parent's seeds (`p < 0.05`; early promote at `p < 0.01`) | A pup is promoted only on evidence |
| **Roll back** | Rejected pups are never built on; if nothing passes, search returns to the best earlier snapshot | Dead ends cost nothing and poison nothing |
| **Branch mid-training** | Snapshot a live 9.7 MB `checkpoint.pt` (weights + AdamW state) halfway through training and fork 4 second-half regimes | Something `git` literally cannot do; cuts seed variance **6.6×** |
| **Audit & Ablate** | Re-train accepted edits on fresh seeds + score hidden test; knock out champion edits one by one | Proves replication and isolates which edits are load-bearing |

The task is deliberately small so the whole methodology can be tested repeatedly: a 0.8M-parameter character-level transformer on tiny Shakespeare, 30 seconds of T4 training per run. The agent may rewrite `capylab/task/train.py` freely; `capylab/task/harness.py` is fixed, splits the data 80/10/10, enforces the time budget and does the scoring. The agent only ever sees validation loss.

## Results

All numbers below come from the raw run records in [`runs/`](runs), and every run can be opened in the live dashboard.

### 1. How noisy is one training run? (From-scratch vs Mid-training A/A studies)

| Study | Seeds | Val loss sd | Range | Greedy false-accept | Welch gate false-accept |
| --- | --- | --- | --- | --- | --- |
| From-scratch snapshot (`aa-1205-225347-cee2`) | 16 | 0.0383 | 0.1070 | **50%** | **4.6%** |
| Half-trained checkpoint snapshot (`midtrain-1206-034229-edf8`) | 12 | **0.0058 (6.6× lower)** | **0.0212** | **50%** | **4.3%** |

### 2. Do the accepted edits replicate? (the headline)

We ran 4 fixed-seed tree searches, 3 sequential adaptive-seed tree searches, and 4 greedy baselines with the same LLM, starting snapshot and 60-GPU-run budget. Then `audit` re-trained every accepted edit and its parent on 4 fresh seeds and applied the same gate.

| | Capy Lab (fixed 4-seed) | Capy Lab (adaptive seeds) | Greedy (keep-if-better) |
| --- | --- | --- | --- |
| Searches | 4 | 3 | 4 |
| Avg ideas tested / run | 22.0 (2.65 seeds/idea) | **26.7 (+21% ideas, 2.10 seeds/idea)** | 49.0 (1.00 seed/idea) |
| Edits the agent accepted | 34 | 23 | 67 |
| **Still better than parent on fresh seeds** | **34 / 34 (100%)** | **23 / 23 (100%)** | **34 / 67 (51%)** |
| **Combined Capy Lab replication** | **57 / 57 (100%)** | | 34 / 67 (51%) |

Half of what the greedy agent wrote into its history as "this helped" did not survive a re-run — matching the 50% rate our A/A study predicted before a single edit was made. Adaptive sequential gating (promoting obvious wins at 2 seeds with `p < 0.01` and stopping futile candidates early) tested 21% more hypotheses in the same compute budget with **zero** loss in replication (23/23).

<details><summary>Per-run audit numbers (all 11 searches)</summary>

| Run | Mode | GPU runs | Replicated | Champion val (claimed → fresh) | Hidden test (baseline → champion) |
| --- | --- | --- | --- | --- | --- |
| `tree-1205-225347-a3c3` | tree | 60 | 12/12 | 1.463 → 1.464 | 2.123 → 1.719 |
| `tree-1205-231045-3315` | tree | 67 | 8/8 | 1.479 → 1.477 | 2.122 → 1.704 |
| `tree-1205-232314-f0b0` | tree | 61 | 8/8 | 1.444 → 1.446 | 2.127 → 1.695 |
| `tree-1205-233557-9342` | tree | 60 | 6/6 | 1.503 → 1.493 | 2.120 → 1.749 |
| `adaptive-1206-035008-8f8f` | adaptive | 59 | 10/10 | 1.445 → 1.445 | 2.130 → 1.719 |
| `adaptive-1206-035008-976b` | adaptive | 60 | 6/6 | 1.517 → 1.503 | 2.116 → 1.743 |
| `adaptive-1206-040541-65f6` | adaptive | 60 | 7/7 | 1.463 → 1.461 | 2.126 → 1.722 |
| `greedy-1205-225347-0a62` | greedy | 40 | 8/14 | 1.431 → 1.442 | 2.124 → 1.715 |
| `greedy-1205-232831-b999` | greedy | 60 | 8/22 | 1.401 → 1.413 | 2.120 → 1.654 |
| `greedy-1205-235031-02a8` | greedy | 46 | 7/16 | 1.467 → 1.465 | 2.126 → 1.724 |
| `greedy-1205-235031-05e6` | greedy | 54 | 11/15 | 1.399 → 1.406 | 2.128 → 1.660 |

</details>

### 3. Mid-training checkpoint branching (why Modal snapshots > git)

Snapshotting `train.py` alone could be done with `git`. Snapshotting **live training state** cannot. In `midtrain-1206-034229-edf8`, we trained for 15 seconds (531 steps, val 1.876), snapshotted `/lab` containing the **9.7 MB `checkpoint.pt` (weights + AdamW moments)**, and forked 4 GLM-5.4-proposed second-half regimes from that exact checkpoint:

| Pup (forked from same 9.7 MB checkpoint) | Regime | Val loss (4 seeds) | Δ vs baseline continuation | Welch p | Decision |
| --- | --- | --- | --- | --- | --- |
| **Tofu** | Boosted late-anneal finish | **1.5769 ± 0.002** | **-0.0520** | **< 0.001** | **Promoted (champion)** |
| **Yuzu** | Hotter peak, clipped cosine | 1.5953 ± 0.003 | -0.0335 | < 0.001 | Promoted |
| Pumpkin | Small batch, double steps | 1.6250 ± 0.003 | -0.0038 | 0.142 | Rejected (would fool greedy) |
| Biscuit | Cosine anneal to floor | 1.6560 ± 0.002 | +0.0272 | 1.000 | Rejected |

Because all 4 branches share the exact same mid-training weights, seed standard deviation fell **6.6×** (0.0383 → 0.0058).

### 4. Causal ablation of the champion (`ablate-1206-034651-c7c5`)

Taking our best fixed-tree champion **Taro** (`tree-1205-232314-f0b0`, depth 6, val 1.446, hidden test 1.693), we asked GLM 5.4 to knock out each promoted edit along its lineage one at a time and re-trained every knockout on 4 fresh seeds in parallel on Modal GPUs:

| Removed edit | Δ val (positive = removing hurts) | Δ hidden test | Welch p | Still load-bearing? |
| --- | --- | --- | --- | --- |
| **Final-phase LR anneal to zero** | **+0.0463** | **+0.0384** | **< 0.0001** | **Yes** |
| **Muon-style orthogonalized momentum** | **+0.0154** | **+0.0209** | **0.0004** | **Yes** |
| **Fused causal attention via SDPA** | **+0.0063** | -0.0025 | **0.0380** | **Yes (val)** |
| Vectorized batch gather sampling | +0.0015 | -0.0032 | 0.3159 | Marginal |
| Raise peak LR (1e-3) / Raise LR to 3e-3 | -0.0012 / -0.0079 | -0.0223 / -0.0151 | > 0.66 | Superseded once Muon arrived |

Sequential acceptance proves an edit helped *when it was added*; snapshot ablation shows which edits remain load-bearing in the final model vs which were superseded by later breakthroughs (like Muon-style orthogonalized momentum).

### 5. What a 20% loss drop actually looks like (same 30s T4 budget, prompt `ROMEO:`)

| Baseline (**Mochi**, val 2.11, test 2.12) | Champion (**Taro**, val 1.45, test 1.70) |
| --- | --- |
| `ROMEO:`<br>`I cundeath batish the theare dist no he but cong`<br>`And the com willelle will sold speoreselt.`<br>`COMINGLICERS:`<br>`Ke with fold conce your thy brothangeand...` | `ROMEO:`<br>`What are not this second a month`<br>`Did the precious here mock--wilt lay with call speak!`<br>`BENVOLIO:`<br>`Go, if it is it die: then, England, I'll have an end`<br>`That thou counterpress shall pluck with wundering,` |

### 6. Real-world plug-in: Blood-Brain Barrier Drug Screening (MoleculeNet BBBP)

Tiny Shakespeare is our fast "fruit fly" benchmark. To prove Capy Lab is task-agnostic in a high-stakes scientific domain where false positives waste months of wet-lab synthesis, we plugged in **MoleculeNet BBBP** (~2,039 real drug molecules, Bemis-Murcko unseen-scaffold 70/15/15 split, 1024-bit RDKit Morgan fingerprints + 10 physicochemical descriptors) with **zero changes to the search orchestrator** — only a new `capylab/task_bbbp/` harness and an RDKit Modal Image (`--task bbbp`):

| BBBP run (`audit-1206-090113-0ed4`, 48 GPU budget) | Replicated on fresh seeds | Hidden-scaffold test BCE | Unseen-scaffold val ROC-AUC |
| --- | --- | --- | --- |
| **Capy Lab tree (`tree-1206-082511-559b`)** | **5 / 5 (100%)** | **0.288 → 0.198 (-31%)** | **0.896 → 0.945** |
| **Capy Lab adaptive (`adaptive-1206-081700-1e7a`)** | **3 / 3 (100%)** | 0.288 → 0.234 (-19%) | 0.896 → 0.863 |
| Greedy baseline (`greedy-1206-081710-db5a`) | **6 / 19 (32%)** | 0.288 → 0.106 | 0.896 → 0.964 |

In `tree-1206-082511-559b`, Capy Lab rolled back from a dead-end EMA branch (`Pumpkin`) to sibling `Yuzu` (`Label smoothing`) and discovered `Bao` (`Early stopping on internal holdout`), lifting unseen-scaffold ROC-AUC from **0.896 to 0.945** with **100% replication (8/8)** — while **68% (13/19)** of the greedy loop's logged drug-screening "improvements" failed fresh-seed replication. Combined across both domains: **65 / 65 (100%)** for Capy Lab vs **40 / 86 (47%)** for greedy.

### 7. What we are not claiming

- **Capy Lab did not reach a lower final loss than greedy.** On Shakespeare, mean hidden-test loss was 1.717 (fixed) and 1.728 (adaptive) vs 1.688 for greedy; on BBBP, 0.198 vs 0.106. Greedy spends 1 GPU run per idea while Capy Lab spends 2.1–2.7, so greedy tries roughly twice as many ideas in the same budget. What Capy Lab buys is a research log where **100% of accepted edits replicate** (65/65 vs 40/86).
- **"Did not replicate" is not "harmful".** It means the edit failed the Welch test on 4 fresh seeds; some may have small real effects below 4-seed resolution.
- **Uneven early run lengths.** One greedy run used a 40-run budget, two stopped early (46, 54) on empty LLM answers, and two early tree runs overshot 60 (61, 67) before the budget fix. Replication rate is per accepted edit and does not depend on run length.
- **Context length is part of the search.** The harness scores the second half of each window at the model's own `block_size`, so an edit changing context length is scored on different positions than its parent.
- **Sandbox integrity.** All new sandboxes run with `block_network=True`, and a static scan of all 284 LLM-generated `train.py` files across the earlier 8 runs confirmed **0** file reads, network calls, or harness imports.

## Architecture

```mermaid
flowchart LR
    subgraph local["Orchestrator (capylab/lab.py)"]
        S["Tree / Adaptive / Mid-train / Ablate<br/>screen → replicate → Welch gate → promote / roll back"]
    end

    subgraph modal["Modal"]
        LLM["Model API<br/>GLM 5.4"]
        subgraph sbx["Sandboxes (block_network=True)"]
            P[("Parent snapshot<br/>/lab (code + optional checkpoint.pt)")]
            C1[("Pup 1 snapshot")]
            C2[("Pup 2 snapshot")]
            C3[("Pup 3 snapshot")]
            C4[("Pup 4 snapshot")]
            P -- "mount, edit / regime,<br/>snapshot" --> C1 & C2 & C3 & C4
        end
        subgraph pool["Warm pool of GPU sandboxes (T4)"]
            W1["worker"]
            W2["worker"]
            W3["worker ×6<br/>(hot-swap mount_image)"]
        end
        D[("Dict<br/>capy-lab-runs")]
        WEB["Web function<br/>capybara dashboard + samples"]
    end

    S -- "code + history" --> LLM
    LLM -- "4 hypotheses + edits / regimes" --> S
    S -- "fork" --> P
    C1 & C2 & C3 & C4 -- "snapshot mounted<br/>per seed" --> pool
    pool -- "val / test loss" --> S
    S -- "live tree state" --> D
    D --> WEB
    WEB --> J(["Judges"])
```

## Sponsor technology

| Sponsor | Product | How Capy Lab uses it |
| --- | --- | --- |
| **Modal** | Sandboxes + directory snapshots | Every experiment (and mid-training `checkpoint.pt` + AdamW state) is an immutable snapshot; forking and rollback are the search |
| **Modal** | GPU sandboxes (`block_network=True`) | A warm pool of T4 workers hot-swaps snapshots via `mount_image`/`unmount_image` to replicate seeds in parallel |
| **Modal** | Model APIs (serverless inference, GLM 5.4) | Proposes hypotheses, writes `train.py` edits, designs mid-training regimes, and generates single-edit knockouts for ablation |
| **Modal** | Dict | Live run state and Shakespeare text samples shared between the lab and the dashboard |
| **Modal** | Web functions | Serves the interactive capybara herd dashboard, replay mode, and sample viewer |

### Modal

Capy Lab is not a project that happens to run on Modal. The methodology exists because Modal Sandboxes can snapshot and fork full filesystem state — including multi-megabyte live model checkpoints — in under a second.

**Sandboxes and directory snapshots: the research tree (and live checkpoint branching).** Each node of the tree is a directory snapshot of `/lab`. For code-evolution runs, forking mounts the parent snapshot on a throwaway CPU sandbox, writes the LLM's new `train.py`, and snapshots again (~0.7 s to snapshot, ~0.4 s to fork three sandboxes). For mid-training branching, the sandbox snapshots `/lab` *with* a live 9.7 MB `checkpoint.pt` (weights + AdamW momentum buffers), so four counterfactual second-half regimes fork from byte-identical mid-training weights — cutting seed variance **6.6×**. Because snapshot IDs are saved in the run record, audits and causal ablations can re-mount any historical capybara hours later.

**GPU sandboxes: warm pool with snapshot hot-swapping & `block_network=True`.** Statistics need repeats, and repeats need to be fast and isolated. Instead of cold-starting a GPU per seed, the lab keeps a bounded warm pool of network-blocked T4 sandboxes and hot-swaps each experiment's snapshot via `sb.mount_image("/lab", ...)` / `sb.unmount_image("/lab")`. All workers are tagged per run and terminated in a `finally` block so crashed runs never leak GPUs.

**Model APIs: the researcher.** GLM 5.4, served through a Modal Model API endpoint (OpenAI-compatible), acts as researcher, engineer, and ablator: it reads the current `train.py` plus verified lineage history (promoted edits and rejected edits with p-values), proposes single-change hypotheses or mid-training regimes, writes the code edits, and constructs single-edit knockouts for causal ablation.

**Dict & Web functions: live herd dashboard.** After every event the lab writes run state to a Modal Dict (`capy-lab-runs`). `capylab/dashboard.py` is a Modal ASGI function serving the capybara herd view, step-by-step Replay, mid-training/ablation summaries, and the Baseline-vs-Champion Shakespeare sample modal.

**Cost.** Everything in this README — 14 full searches across Shakespeare and MoleculeNet BBBP (5 fixed tree, 4 adaptive tree, 5 greedy), 7 fresh-seed audits, 3 A/A studies, mid-training checkpoint branching, causal ablation, text sampling (**1,508 GPU runs** + hundreds of GLM 5.4 calls) and the live dashboard — cost **~$28 of Modal credits**.

## Run it

```bash
pip install modal scipy httpx
modal endpoint create --shared --model zai-org/GLM-5.4 --name capy-glm
export CAPY_LLM_URL=<endpoint url>  CAPY_LLM_KEY=<proxy token id>.<proxy token secret>

python -m capylab.lab aa       --n 16          # from-scratch noise floor & false-accept rates
python -m capylab.lab tree     --budget 60     # branching, fixed 4-seed Welch-gated search
python -m capylab.lab adaptive --budget 60     # branching with sequential adaptive seeds
python -m capylab.lab greedy   --budget 60     # linear keep-if-better baseline
python -m capylab.lab midtrain --n 12          # live checkpoint snapshot A/A + 4-way regime fork
python -m capylab.lab ablate   <run id>        # causal knockout ablation of the champion
python -m capylab.lab sample   <run id>        # baseline vs champion Shakespeare samples
python -m capylab.lab audit    <run id> ...    # fresh-seed replication audit + hidden test
python -m capylab.lab tree --task bbbp --budget 48 --budget-s 15  # plug-in: MoleculeNet BBBP drug screening
modal deploy capylab/dashboard.py              # live herd dashboard
```

| Path | What it is |
| --- | --- |
| `capylab/lab.py` | Orchestrator: snapshots, warm GPU pool, tree, adaptive, greedy, midtrain, ablate, sample, audit |
| `capylab/llm.py` | Hypothesis, code-edit, mid-training regime, and ablation generation via Modal Model API (GLM 5.4) |
| `capylab/task/train.py` | The editable research surface |
| `capylab/task/harness.py` | Fixed harness: 80/10/10 split, wall-clock budget, scoring |
| `capylab/task/midtrain_harness.py` | Mid-training checkpoint save/resume harness for counterfactual branching |
| `capylab/task_bbbp/` | Plug-in real-world task: MoleculeNet BBBP drug screening (RDKit + Bemis-Murcko scaffold split) |
| `capylab/dashboard.py`, `capylab/web/` | Live Modal dashboard with Replay and Shakespeare sample viewer |
| `runs/` | Raw JSON records of every run quoted above |
