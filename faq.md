# Capy Lab — Judge FAQ

Quick, honest answers to the toughest technical, methodology, and Modal questions judges may ask.

---

## Modal & Systems Architecture

### 1. Why use Modal Sandbox directory snapshots instead of `git`?
Snapshotting a 66-line `train.py` file *could* be done with `git`. Snapshotting **live mid-training GPU state** cannot.
- In `midtrain-1206-034229-edf8`, we trained halfway (15s / 531 steps), saved a **9.7 MB `checkpoint.pt` (model weights + AdamW momentum buffers)** into `/lab`, snapshotted `/lab`, and forked 4 GLM-5.4-proposed second-half training regimes from byte-identical weights.
- Because all 4 counterfactual branches resumed from the exact same live checkpoint snapshot, seed variance dropped **6.6×** (`sd 0.0383 → 0.0058`).
- Snapshots also give us immutable, content-addressed experiment nodes (`im-...`) that our fresh-seed `audit` and `ablate` commands mount hours later without reconstructing git state or re-installing environments.

### 2. How do you avoid cold-starting a GPU for every seed and hitting GPU limits?
Instead of spinning up a new GPU sandbox per seed, `capylab/lab.py` maintains a **bounded warm pool** of 4–6 long-lived T4 sandboxes (staying safely under our 10-GPU workspace limit).
- For each seed evaluation, a worker mounts that capybara's snapshot via `sb.mount_image("/lab", modal.Image.from_id(snap_id))`, runs `harness.py`, and unmounts via `sb.unmount_image("/lab")`.
- Workers are tagged per run (`sb.set_tags({"run": RUN_TAG})`) and terminated in a `finally` block so crashed runs never leak GPUs.

### 3. Why T4 GPUs instead of H100/H200?
Each experiment is a 15–30 second run of a ~0.8M-parameter model (Shakespeare) or small MLP (BBBP), which utilizes only a small fraction of even a T4. An H200 would sit mostly idle at ~8× the hourly price. Our bottleneck is **parallel statistical replication** (1,508 short runs), not single-run FLOPs — T4s kept the entire 1,508-run evaluation to **~$28 total** in Modal credits.

### 4. Which Modal primitives are actually doing real work?
Five of them:
1. **Model APIs (`zai-org/GLM-5.4`)**: OpenAI-compatible serverless inference proposing hypotheses, writing `train.py` edits, designing mid-training regimes, and constructing single-edit ablation knockouts.
2. **Sandboxes + directory snapshots**: sub-second immutable branching and rollback of both code and live 9.7 MB checkpoints.
3. **GPU Sandboxes**: warm, network-blocked T4 pool hot-swapping snapshots in parallel.
4. **Modal Dict (`capy-lab-runs`)**: live run state and baseline-vs-champion text samples streamed to the UI.
5. **Modal Web Function (ASGI / FastAPI)**: serves the interactive capybara herd dashboard, step-by-step Replay, and Shakespeare sample viewer.

### 5. What stops LLM-generated `train.py` code from cheating (reading validation data or calling the internet)?
- **Network isolation:** All new training and forking sandboxes run with `block_network=True`.
- **Static audit of earlier runs:** We scanned all 284 LLM-generated `train.py` scripts across the earlier 8 runs and verified **0** file reads, network calls, or harness imports.
- **Honest caveat:** `train.py` runs in the same Python process as `harness.py` (which loads `/data/input.txt`), so a deliberately adversarial script *could* inspect `/data`. In a production deployment, we would pass only the training tensor over a pipe or mount val/test data only in a separate scoring sandbox.

---

## Methodology & Statistics

### 6. Why did greedy reach a slightly lower final loss than Capy Lab?
Honest answer: **compute allocation**.
- Under the same 60-GPU-run budget, greedy spends **1.0 GPU run per idea** (trying ~49 ideas), while fixed Capy Lab spends **2.65 GPU runs per idea** (~22 ideas) and adaptive Capy Lab spends **2.10** (~27 ideas).
- Because greedy tries ~2× as many ideas, it occasionally stumbles onto a slightly lower final hidden-test loss (`1.688` vs `1.717` on Shakespeare; `0.106` vs `0.198` on BBBP).
- **What Capy Lab buys is a trustworthy research log:** across 9 Capy Lab searches vs 5 greedy loops, **65 / 65 (100%)** Capy Lab edits replicated on fresh seeds vs **40 / 86 (47%)** for greedy. Half of greedy's logged "discoveries" (and 68% on BBBP drug screening) were seed noise.

### 7. What does "did not replicate" mean? Does it mean the edit hurt?
No. "Did not replicate" means the edit failed a one-sided Welch t-test (`p < 0.05`) against its parent when both were re-trained on 4 fresh seeds. Some non-replicating edits are pure noise; others may have small real effects below 4-seed statistical power.

### 8. Why an unpaired Welch t-test instead of a paired t-test, and what about multiple testing across K=4 siblings?
- **Unpaired vs paired:** Parent and child are evaluated on seeds `0..3`, which are nominally the same seed integers, *but* architectural or dataloader edits completely change RNG consumption inside `train.py`, so seeds are not truly paired once code diverges. Welch's unpaired t-test is conservative and makes no equal-variance assumption.
- **Multiple testing / adaptive alpha-spending:** In `adaptive` mode, early promotion at 2 or 3 seeds requires stricter thresholds (`p < 0.01` at 2 seeds, `p < 0.015` at 3 seeds, `p < 0.05` at 4 seeds) to control false-positive inflation from peeking. Empirically, **23 / 23 (100%)** adaptive promotions replicated on fresh seeds.

### 9. In the Shakespeare harness, can the agent change `block_size` (context length)?
Yes, and we flag this openly in `README.md`. The harness scores cross-entropy over the second half of each `block_size` window, so an edit that doubles context length is scored on a slightly different set of token positions than its parent. We kept the harness fixed across all runs so comparisons remain apples-to-apples.

### 10. How does causal ablation work when edits are full file rewrites, not git patches?
Because GLM 5.4 rewrites `train.py` at each step, later edits depend on earlier ones. For `ablate-1206-034651-c7c5`, we gave GLM 5.4 the final champion (`Taro`) plus the parent/child diff of each accepted edit along its lineage and asked it to remove *only* that edit while preserving all later edits, then re-trained each knockout on 4 fresh seeds. This cleanly revealed which edits were still load-bearing (`Final-phase LR anneal` +0.046, `Muon momentum` +0.015, `Fused SDPA` +0.006) vs earlier AdamW LR tweaks that were superseded once Muon arrived.

---

## Real-World Use Case & Generalization

### 11. What is the real-world use case? Why Tiny Shakespeare?
**Use case: trustworthy autonomous ML / AI R&D.** When AI labs or startups run autonomous research agents overnight on training loops, fine-tunes, kernels, or RL policies, a 50% false-positive rate wastes engineer days and ships regressions.
- **Tiny Shakespeare is our "fruit fly"**: fast and cheap enough to run 1,240+ GPU experiments and *prove* the statistical methodology with repeated audits instead of showing one cherry-picked loss curve.
- **MoleculeNet BBBP proves real-world plug-in generalization:** with **zero changes to the search orchestrator** (only swapping `capylab/task_bbbp/` + an RDKit Modal Image), we ran Capy Lab on 2,039 real drug molecules (blood-brain barrier penetration, Bemis-Murcko unseen-scaffold split). Capy Lab rolled back from a dead-end EMA branch (`Pumpkin`) to sibling `Yuzu` (`Label smoothing`) and discovered `Bao` (`Early stopping`), lifting unseen-scaffold ROC-AUC from **0.896 → 0.945** (-31% hidden-scaffold test loss) with **8 / 8 (100%)** edits replicating — while greedy failed **68% (13 / 19)** of its drug-screening claims. In wet-lab drug discovery, false positives waste months of synthesis.

### 12. Why did `test_auc` show `NaN` in the raw BBBP run JSON?
In our deterministic Bemis-Murcko scaffold split (largest scaffolds → train, then val, then test), the smallest singleton scaffolds placed in the 15% test tail happened to all share label `1` (`p_np = 1`), making ROC-AUC undefined on that tail while binary cross-entropy loss (`0.288 → 0.198`) and unseen-scaffold validation ROC-AUC (`0.896 → 0.945`, which has both classes) remained well-defined. The dashboard sanitizes non-finite floats before JSON serialization.

### 13. Where does Capy Lab go next?
1. **Branch crossover ("breed two capybaras"):** merge promoted edits from two orthogonal sibling branches into one pup snapshot and test whether gains compose.
2. **RL environment branching:** snapshot mid-episode RL environment + policy state in Modal Sandboxes to fork counterfactual rollouts for credit assignment.
3. **Multi-GPU & larger fine-tuning runs:** combine adaptive early-stopping with mid-training checkpoint snapshots (6.6× lower noise) to make statistically gated auto-research practical on expensive training runs.
