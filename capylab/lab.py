"""Capy Lab: branching auto-research on Modal sandbox snapshots.

Every experiment (a "capybara") is a filesystem snapshot of a sandbox holding
its code. Children fork from their parent's snapshot, train on GPU sandboxes in
parallel across seeds, and are promoted only if they beat the parent with a
one-sided Welch t-test. Rejected branches cost nothing: search resumes from any
earlier snapshot.

  python -m capylab.lab tree    --budget 40     # branching, seed-replicated, gated
  python -m capylab.lab greedy  --budget 40     # linear keep-if-better baseline
  python -m capylab.lab aa      --n 12          # A/A noise study of both accept rules
  python -m capylab.lab final   RUN_ID [RUN_ID] # hidden-test evaluation of champions
"""
import argparse
import json
import pathlib
import queue
import signal
import sys
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import modal
from scipy import stats

from . import llm

HERE = pathlib.Path(__file__).parent
RUNS = HERE.parent / "runs"
APP_NAME = "capy-lab"
GPU = "T4"
RUN_TAG = uuid.uuid4().hex[:8]  # tags this process's GPU workers so they are always cleaned up
NAMES = ["Mochi", "Biscuit", "Yuzu", "Pumpkin", "Tofu", "Peanut", "Miso", "Clover", "Dango", "Waffle", "Pebble",
         "Kiwi", "Noodle", "Maple", "Sesame", "Truffle", "Bao", "Olive", "Pickle", "Churro", "Mango", "Udon",
         "Fig", "Latte", "Taro", "Ginger", "Plum", "Basil", "Cocoa", "Nori", "Papaya", "Sushi", "Lychee", "Hazel"]

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "numpy")
    .run_commands(
        "mkdir -p /data /lab && python -c \"import urllib.request as u;"
        "u.urlretrieve('https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt',"
        "'/data/input.txt')\""
    )
)

bbbp_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "numpy", "rdkit", "scikit-learn")
    .add_local_file(HERE / "task_bbbp" / "prep_bbbp.py", "/prep_bbbp.py", copy=True)
    .run_commands("mkdir -p /data /lab && python /prep_bbbp.py")
)


class Lab:
    def __init__(self, mode, cfg):
        self.app = modal.App.lookup(APP_NAME, create_if_missing=True)
        self.board = modal.Dict.from_name("capy-lab-runs", create_if_missing=True)
        self.pool = ThreadPoolExecutor(32)
        self.seed_pool = ThreadPoolExecutor(32)  # separate from pool: evaluate() runs inside pool and waits on seeds
        self.task = cfg.get("task", "shakespeare")
        self.image = bbbp_image if self.task == "bbbp" else base_image
        self.task_dir = HERE / ("task_bbbp" if self.task == "bbbp" else "task")
        self.state = {"run_id": f"{mode}-{time.strftime('%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}", "mode": mode,
                      "cfg": cfg, "status": "running", "gpu_runs": 0, "nodes": {}, "events": [], "t0": time.time()}
        self.cfg = cfg
        self.lock = threading.Lock()
        self.workers = queue.Queue()

    # ---- bookkeeping -------------------------------------------------
    def log(self, msg, node=None):
        print(f"[{time.time() - self.state['t0']:6.0f}s] {msg}", flush=True)
        self.state["events"].append({"t": round(time.time() - self.state["t0"]), "msg": msg, "node": node})
        self.save()

    def save(self):
        RUNS.mkdir(exist_ok=True)
        (RUNS / f"{self.state['run_id']}.json").write_text(json.dumps(self.state, indent=1))
        try:
            self.board[self.state["run_id"]] = self.state
        except Exception as e:  # dashboard is best-effort
            print("board write failed:", e)

    def new_node(self, parent, title, hypothesis, code):
        with self.lock:
            return self._new_node(parent, title, hypothesis, code)

    def _new_node(self, parent, title, hypothesis, code):
        nid = f"n{len(self.state['nodes'])}"
        n = {"id": nid, "name": NAMES[len(self.state["nodes"]) % len(NAMES)], "parent": parent, "title": title,
             "hypothesis": hypothesis, "code": code, "snapshot": None, "runs": [], "status": "new", "fails": 0,
             "depth": 0 if parent is None else self.state["nodes"][parent]["depth"] + 1, "gate": None}
        self.state["nodes"][nid] = n
        return n

    # ---- Modal primitives --------------------------------------------
    def start_workers(self, n):
        """Warm pool of long-lived GPU sandboxes (network-blocked). Experiments are mounted into them, so the
        workspace never holds more than n GPUs no matter how many branches are alive."""
        def one(_):
            sb = modal.Sandbox.create(app=self.app, image=self.image, gpu=GPU, timeout=3 * 3600,
                                      workdir="/", block_network=True)
            sb.set_tags({"run": RUN_TAG})
            sb.exec("nvidia-smi", "-L").wait()
            return sb
        for sb in self.pool.map(one, range(n)):
            self.workers.put(sb)
        self.log(f"{n} GPU workers ready (network-blocked)")

    def stop_workers(self):
        while not self.workers.empty():
            self.workers.get().terminate()

    def fork(self, parent_snapshot, files):
        """Branch: mount the parent's /lab snapshot on a throwaway CPU sandbox, edit, snapshot again."""
        sb = modal.Sandbox.create(app=self.app, image=self.image, timeout=300, workdir="/", block_network=True)
        try:
            if parent_snapshot:
                sb.mount_image("/lab", modal.Image.from_id(parent_snapshot))
            for name, text in files.items():
                sb.filesystem.write_text(text, f"/lab/{name}")
            return sb.snapshot_directory("/lab").object_id
        finally:
            sb.terminate()

    def run_seed(self, snapshot_id, seed):
        """One training run: restore the experiment's snapshot onto a free GPU worker and train."""
        res = {"seed": seed, "ok": False}
        sb = self.workers.get()
        try:
            sb.mount_image("/lab", modal.Image.from_id(snapshot_id))
            try:
                p = sb.exec("python", "harness.py", "--seed", str(seed), "--budget", str(self.cfg["budget_s"]),
                            "--out", "/tmp/result.json", workdir="/lab", timeout=int(self.cfg["budget_s"] * 3 + 60))
                p.wait()
                out = p.stdout.read().strip().splitlines()
                res = json.loads(out[-1]) if out and out[-1].startswith("{") else {**res, "error": p.stderr.read()[-800:]}
            finally:
                sb.unmount_image("/lab")
        except Exception as e:
            res["error"] = repr(e)[-800:]
        finally:
            self.workers.put(sb)
        return res

    def evaluate(self, node, seeds):
        with self.lock:
            self.state["gpu_runs"] += len(seeds)
        runs = list(self.seed_pool.map(lambda s: self.run_seed(node["snapshot"], s), seeds))
        node["runs"] += runs
        ok = [r["val"] for r in node["runs"] if r.get("ok")]
        node["val_mean"] = statistics.mean(ok) if ok else None
        node["val_sd"] = statistics.stdev(ok) if len(ok) > 1 else None
        return runs

    def make_root(self, seeds):
        files = {f: (self.task_dir / f).read_text() for f in ("train.py", "harness.py")}
        root = self.new_node(None, "Baseline", "Unmodified starting point.", files["train.py"])
        root["snapshot"] = self.fork(None, files)
        self.start_workers(self.cfg.get("gpus", 6))
        self.evaluate(root, seeds)
        root["status"] = "promoted"
        self.log(f"root {root['name']}: val {fmt(root)}", root["id"])
        return root

    def history(self, node):
        """Lineage plus the children already tried at each ancestor, as plain lines for the LLM."""
        lines, cur = [], node
        while cur:
            for c in self.state["nodes"].values():
                if c["parent"] == cur["id"] and c["status"] in ("rejected", "crashed", "screened_out"):
                    why = c["status"] if c["status"] != "rejected" else f"rejected, val {fmt(c)}, p={c['gate']['p']:.2f}"
                    lines.append(f"- [{why}] {c['title']}: {c['hypothesis']}")
            lines.append(f"- [KEPT, val {fmt(cur)}] {cur['title']}: {cur['hypothesis']}")
            cur = self.state["nodes"].get(cur["parent"])
        return lines[::-1]

    def hatch(self, parent, k):
        """LLM proposes k hypotheses for parent; each becomes a child snapshot forked from it."""
        ideas = llm.propose(parent["code"], self.history(parent), k, task=self.task)

        def build(idea):
            try:
                code = llm.implement(parent["code"], idea, task=self.task)
                child = self.new_node(parent["id"], idea["title"], idea["hypothesis"], code)
                child["snapshot"] = self.fork(parent["snapshot"], {"train.py": code})
                child["status"] = "running"
                return child
            except Exception as e:
                self.log(f"could not build '{idea['title']}': {e!r}")

        kids = []
        for idea in ideas:  # node ids are allocated serially, the slow parts run in parallel below
            kids.append(self.pool.submit(build, idea))
        return [c for c in (f.result() for f in kids) if c]


def fmt(n):
    if n.get("val_mean") is None:
        return "n/a"
    sd = f"±{n['val_sd']:.3f}" if n.get("val_sd") is not None else ""
    return f"{n['val_mean']:.4f}{sd} (n={sum(1 for r in n['runs'] if r.get('ok'))})"


def welch_gate(child_vals, parent_vals, alpha):
    """One-sided Welch t-test: is the child's mean val loss lower than the parent's?"""
    t, p = stats.ttest_ind(child_vals, parent_vals, equal_var=False, alternative="less")
    return {"p": float(p), "t": float(t), "delta": statistics.mean(child_vals) - statistics.mean(parent_vals),
            "promote": bool(p < alpha)}


# ---- search strategies ---------------------------------------------------
def run_tree(budget, k, n_seeds, alpha, budget_s, gpus, task="shakespeare"):
    lab = Lab("tree", {"budget": budget, "k": k, "n_seeds": n_seeds, "alpha": alpha, "budget_s": budget_s, "gpus": gpus, "task": task})
    seeds = list(range(n_seeds))
    lab.make_root(seeds)
    nodes = lab.state["nodes"]
    while lab.state["gpu_runs"] + k <= budget:
        open_ = [n for n in nodes.values() if n["status"] == "promoted" and n["fails"] < 2]
        if not open_:
            break
        parent = min(open_, key=lambda n: n["val_mean"])
        lab.log(f"expanding {parent['name']} (val {fmt(parent)}, depth {parent['depth']})", parent["id"])
        kids = lab.hatch(parent, k)
        pvals = [r["val"] for r in parent["runs"] if r.get("ok")]

        # Stage 1 (screen): one seed each. Crashes and clear losers stop here.
        list(lab.pool.map(lambda c: lab.evaluate(c, seeds[:1]), kids))
        survivors = []
        for c in kids:
            if c["val_mean"] is None:
                c["status"] = "crashed"
                lab.log(f"  {c['name']} crashed: {c['title']}", c["id"])
            elif c["val_mean"] > parent["val_mean"] + 2 * parent["val_sd"]:
                c["status"] = "screened_out"
                lab.log(f"  {c['name']} screened out ({c['val_mean']:.4f}): {c['title']}", c["id"])
            else:
                survivors.append(c)

        # Stage 2 (confirm): remaining seeds, then the significance gate. Never exceed the run budget.
        afford = (budget - lab.state["gpu_runs"]) // max(1, n_seeds - 1)
        survivors = sorted(survivors, key=lambda c: c["val_mean"])
        for c in survivors[afford:]:
            c["status"] = "screened_out"
            lab.log(f"  {c['name']} dropped, out of budget: {c['title']}", c["id"])
        survivors = survivors[:afford]
        list(lab.pool.map(lambda c: lab.evaluate(c, seeds[1:]), survivors))
        promoted = False
        for c in survivors:
            cv = [r["val"] for r in c["runs"] if r.get("ok")]
            if len(cv) < 2:
                c["status"] = "crashed"
                continue
            c["gate"] = welch_gate(cv, pvals, alpha)
            c["status"] = "promoted" if c["gate"]["promote"] else "rejected"
            promoted |= c["gate"]["promote"]
            lab.log(f"  {c['name']} {c['status']}: {c['title']} | val {fmt(c)} "
                    f"Δ={c['gate']['delta']:+.4f} p={c['gate']['p']:.3f}", c["id"])
        if not promoted:
            parent["fails"] += 1
            lab.log(f"  no child of {parent['name']} passed the gate ({parent['fails']}/2) -> roll back", parent["id"])
    finish(lab)


def run_adaptive(budget, k, n_seeds, alpha, budget_s, gpus, task="shakespeare"):
    """Branching tree search with sequential adaptive seeds (alpha-spending + futility stopping).
    Obvious wins promote in 2 seeds (p < 0.01); clear non-improvements stop early; only close
    calls spend all n_seeds. Saves GPU runs to explore deeper in the same compute budget."""
    lab = Lab("adaptive", {"budget": budget, "k": k, "n_seeds": n_seeds, "alpha": alpha,
                           "alpha_early": 0.01, "budget_s": budget_s, "gpus": gpus, "task": task})
    seeds = list(range(n_seeds))
    lab.make_root(seeds)
    nodes = lab.state["nodes"]
    while lab.state["gpu_runs"] + k <= budget:
        open_ = [n for n in nodes.values() if n["status"] == "promoted" and n["fails"] < 2]
        if not open_:
            break
        parent = min(open_, key=lambda n: n["val_mean"])
        lab.log(f"expanding {parent['name']} (val {fmt(parent)}, depth {parent['depth']})", parent["id"])
        kids = lab.hatch(parent, k)
        pvals = [r["val"] for r in parent["runs"] if r.get("ok")]

        # Stage 1 (screen): 1 seed each
        list(lab.pool.map(lambda c: lab.evaluate(c, seeds[:1]), kids))
        active = []
        for c in kids:
            if c["val_mean"] is None:
                c["status"] = "crashed"
                lab.log(f"  {c['name']} crashed: {c['title']}", c["id"])
            elif c["val_mean"] > parent["val_mean"] + 2 * (parent["val_sd"] or 0.02):
                c["status"] = "screened_out"
                lab.log(f"  {c['name']} screened out ({c['val_mean']:.4f}): {c['title']}", c["id"])
            else:
                active.append(c)

        # Stage 2 (adaptive sequential replication): add 1 seed at a time with alpha-spending
        promoted = False
        for step_idx in range(1, n_seeds):
            if not active:
                break
            rem = budget - lab.state["gpu_runs"]
            if rem <= 0:
                for c in active:
                    c["status"] = "screened_out"
                    lab.log(f"  {c['name']} dropped, out of budget: {c['title']}", c["id"])
                break
            active.sort(key=lambda c: c["val_mean"])
            for c in active[rem:]:
                c["status"] = "screened_out"
                lab.log(f"  {c['name']} dropped, out of budget: {c['title']}", c["id"])
            active = active[:rem]
            s = seeds[step_idx]
            list(lab.pool.map(lambda c, sd=s: lab.evaluate(c, [sd]), active))

            next_active = []
            is_last = (step_idx == n_seeds - 1)
            step_alpha = alpha if is_last else (0.01 if step_idx == 1 else 0.015)
            for c in active:
                cv = [r["val"] for r in c["runs"] if r.get("ok")]
                if len(cv) < 2:
                    c["status"] = "crashed"
                    continue
                g = welch_gate(cv, pvals, step_alpha)
                if g["promote"]:
                    c["gate"], c["status"] = g, "promoted"
                    promoted = True
                    early = "" if is_last else f" [early @{len(cv)} seeds]"
                    lab.log(f"  {c['name']} promoted{early}: {c['title']} | val {fmt(c)} "
                            f"Δ={g['delta']:+.4f} p={g['p']:.3f}", c["id"])
                elif is_last or statistics.mean(cv) >= parent["val_mean"]:
                    c["gate"], c["status"] = g, "rejected"
                    early = "" if is_last else f" [futility @{len(cv)} seeds]"
                    lab.log(f"  {c['name']} rejected{early}: {c['title']} | val {fmt(c)} "
                            f"Δ={g['delta']:+.4f} p={g['p']:.3f}", c["id"])
                else:
                    next_active.append(c)
            active = next_active

        if not promoted:
            parent["fails"] += 1
            lab.log(f"  no child of {parent['name']} passed the gate ({parent['fails']}/2) -> roll back", parent["id"])
    finish(lab)


def run_midtrain(budget_pre, budget_post, n_aa, n_seeds, alpha, gpus):
    """Mid-training checkpoint snapshot branching.
    Trains a model halfway, snapshots /lab WITH live weights + optimizer state (checkpoint.pt),
    runs a mid-training A/A noise study from that checkpoint, then forks 4 GLM-5.4-proposed
    second-half training regimes from the exact same mid-training weights."""
    lab = Lab("midtrain", {"budget_pre": budget_pre, "budget_post": budget_post, "n_aa": n_aa,
                           "n_seeds": n_seeds, "alpha": alpha, "gpus": gpus})
    lab.start_workers(gpus)

    # 1. Pretrain halfway on a GPU sandbox and snapshot /lab (including checkpoint.pt!)
    sb = lab.workers.get()
    try:
        sb.exec("mkdir", "-p", "/lab").wait()
        for f in ("harness.py", "midtrain_harness.py"):
            sb.filesystem.write_text((HERE / "task" / f).read_text(), f"/lab/{f}")
        p = sb.exec("python", "midtrain_harness.py", "--phase", "pretrain", "--seed", "0",
                    "--budget", str(budget_pre), workdir="/lab", timeout=int(budget_pre * 3 + 60))
        p.wait()
        out = p.stdout.read().strip().splitlines()
        pre = json.loads(out[-1])
        if not pre.get("ok"):
            raise RuntimeError(f"pretrain failed: {pre}")
        ckpt_snap = sb.snapshot_directory("/lab").object_id
        sb.exec("rm", "-rf", "/lab").wait()
        sb.exec("mkdir", "-p", "/lab").wait()
    finally:
        lab.workers.put(sb)

    lab.state["gpu_runs"] += 1
    root = lab.new_node(None, "Half-trained checkpoint",
                        f"15s pretrain ({pre['steps']} steps, {pre['ckpt_bytes'] // 1024} KB checkpoint.pt + AdamW state).",
                        json.dumps({"phase": "pretrain", "steps": pre["steps"], "ckpt_bytes": pre["ckpt_bytes"],
                                    "pretrain_val": round(pre["val"], 4)}, indent=2))
    root["snapshot"] = ckpt_snap
    root["status"] = "promoted"
    lab.log(f"snapshotted live checkpoint {ckpt_snap[:12]} ({pre['ckpt_bytes'] // 1024} KB, {pre['steps']} steps, val {pre['val']:.4f})", root["id"])

    def run_resume(snapshot_id, seed):
        res = {"seed": seed, "ok": False}
        w = lab.workers.get()
        try:
            w.mount_image("/lab", modal.Image.from_id(snapshot_id))
            try:
                p = w.exec("python", "midtrain_harness.py", "--phase", "resume", "--seed", str(seed),
                           "--budget", str(budget_post), workdir="/lab", timeout=int(budget_post * 3 + 60))
                p.wait()
                out = p.stdout.read().strip().splitlines()
                res = json.loads(out[-1]) if out and out[-1].startswith("{") else {**res, "error": p.stderr.read()[-800:]}
            finally:
                w.unmount_image("/lab")
        except Exception as e:
            res["error"] = repr(e)[-800:]
        finally:
            lab.workers.put(w)
        return res

    def eval_resume(node, seeds):
        with lab.lock:
            lab.state["gpu_runs"] += len(seeds)
        runs = list(lab.seed_pool.map(lambda s: run_resume(node["snapshot"], s), seeds))
        node["runs"] += runs
        ok = [r["val"] for r in node["runs"] if r.get("ok")]
        node["val_mean"] = statistics.mean(ok) if ok else None
        node["val_sd"] = statistics.stdev(ok) if len(ok) > 1 else None
        return runs

    # 2. Mid-training A/A noise study from the exact same checkpoint snapshot
    aa_seeds = list(range(n_aa))
    eval_resume(root, aa_seeds)
    v = [r["val"] for r in root["runs"] if r.get("ok")]
    greedy_fa = sum(a < b for i, a in enumerate(v) for j, b in enumerate(v) if i != j) / (len(v) * (len(v) - 1))
    g = min(4, len(v) // 2)
    import random
    rng, hits, trials = random.Random(0), 0, 2000
    for _ in range(trials):
        s = rng.sample(v, 2 * g)
        hits += welch_gate(s[:g], s[g:], alpha)["promote"]
    lab.state["midtrain_aa"] = {
        "pretrain_val": pre["val"], "pretrain_steps": pre["steps"], "ckpt_bytes": pre["ckpt_bytes"],
        "vals": v, "sd": statistics.stdev(v), "range": max(v) - min(v),
        "greedy_false_accept": greedy_fa, "gate_false_accept": hits / trials,
    }
    lab.log(f"mid-training A/A ({len(v)} seeds from same checkpoint): val {fmt(root)}, "
            f"sd={statistics.stdev(v):.4f}, range={max(v) - min(v):.4f} | "
            f"false accepts: greedy {greedy_fa:.0%}, gated {hits / trials:.1%}", root["id"])

    # 3. GLM 5.4 proposes 4 counterfactual second-half regimes; fork each from the checkpoint snapshot
    ideas = llm.propose_regimes(pre["val"], pre["steps"], k=4)
    pvals = v[:n_seeds]
    kids = []
    for idea in ideas:
        child = lab.new_node(root["id"], idea["title"], idea["hypothesis"], json.dumps(idea["regime"], indent=2))
        child["snapshot"] = lab.fork(ckpt_snap, {"regime.json": json.dumps(idea["regime"], indent=2)})
        child["status"] = "running"
        kids.append(child)
    lab.log(f"forked {len(kids)} counterfactual second-half regimes from checkpoint snapshot", root["id"])

    eval_seeds = list(range(100, 100 + n_seeds))
    list(lab.pool.map(lambda c: eval_resume(c, eval_seeds), kids))
    for c in kids:
        cv = [r["val"] for r in c["runs"] if r.get("ok")]
        if len(cv) < 2:
            c["status"] = "crashed"
            continue
        c["gate"] = welch_gate(cv, pvals, alpha)
        c["status"] = "promoted" if c["gate"]["promote"] else "rejected"
        ct = [r["test"] for r in c["runs"] if r.get("ok")]
        c["test_mean"] = statistics.mean(ct) if ct else None
        lab.log(f"  {c['name']} {c['status']}: {c['title']} | val {fmt(c)} "
                f"Δ={c['gate']['delta']:+.4f} p={c['gate']['p']:.3f}", c["id"])
    finish(lab)


def run_ablate(run_id, n, budget_s, gpus):
    """Causal ablation of a run's champion: knock out each promoted edit along the winning
    lineage one at a time, re-train on fresh seeds, and measure each edit's causal contribution."""
    st = json.loads((RUNS / f"{run_id}.json").read_text())
    src = st["nodes"]
    path = []
    cur = src[st["champion"]]
    while cur:
        path.append(cur)
        cur = src.get(cur["parent"])
    path.reverse()  # [n0, edit1, edit2, ..., champion]
    champ_src = path[-1]
    edits = path[1:]  # every promoted edit along the champion path

    lab = Lab("ablate", {"source_run": run_id, "champion": champ_src["name"], "n": n,
                         "budget_s": budget_s, "gpus": gpus})
    lab.start_workers(gpus)
    seeds = list(range(100, 100 + n))

    champ_node = lab.new_node(None, f"Full Champion ({champ_src['name']})",
                              "All promoted edits intact.", champ_src["code"])
    champ_node["snapshot"] = champ_src["snapshot"]
    champ_node["status"] = "running"

    def make_knockout(idx_edit):
        idx, ed = idx_edit
        par = path[idx]  # parent right before this edit
        try:
            code = llm.ablate(champ_src["code"], ed["title"], ed["hypothesis"], par["code"], ed["code"])
            node = lab.new_node(champ_node["id"], f"Without: {ed['title']}",
                                f"Reverts {ed['name']} ({ed['title']}) from champion.", code)
            node["snapshot"] = lab.fork(champ_src["snapshot"], {"train.py": code})
            node["status"] = "running"
            node["ablated_edit"] = {"name": ed["name"], "title": ed["title"], "hypothesis": ed["hypothesis"]}
            return node
        except Exception as e:
            lab.log(f"could not ablate '{ed['title']}': {e!r}")
            return None

    knocks = [x for x in lab.pool.map(make_knockout, enumerate(edits)) if x]
    all_nodes = [champ_node] + knocks
    list(lab.pool.map(lambda x: lab.evaluate(x, seeds), all_nodes))
    champ_node["status"] = "promoted"

    cv = [r["val"] for r in champ_node["runs"] if r.get("ok")]
    ct = [r["test"] for r in champ_node["runs"] if r.get("ok")]
    champ_val, champ_test = statistics.mean(cv), statistics.mean(ct)
    rows = []
    for k in knocks:
        kv = [r["val"] for r in k["runs"] if r.get("ok")]
        kt = [r["test"] for r in k["runs"] if r.get("ok")]
        if len(kv) < 2:
            k["status"] = "crashed"
            rows.append({**k["ablated_edit"], "crashed": True})
            continue
        # Test whether champion is significantly better than the knockout (removing edit hurts)
        g = welch_gate(cv, kv, 0.05)
        val_hurt = statistics.mean(kv) - champ_val
        test_hurt = statistics.mean(kt) - champ_test
        k["gate"] = {"delta": val_hurt, "p": g["p"], "t": g["t"], "promote": g["promote"]}
        k["status"] = "promoted" if g["promote"] else "rejected"
        rows.append({**k["ablated_edit"], "knockout_val": statistics.mean(kv), "val_hurt": val_hurt,
                     "knockout_test": statistics.mean(kt), "test_hurt": test_hurt, "p": g["p"],
                     "significant": g["promote"]})
        lab.log(f"  knockout {k['ablated_edit']['title']}: val +{val_hurt:.4f} (test +{test_hurt:.4f}, p={g['p']:.4f})", k["id"])

    lab.state["ablation"] = {"source_run": run_id, "champion": champ_src["name"],
                             "champion_val": champ_val, "champion_test": champ_test, "rows": rows}
    lab.state["champion"] = champ_node["id"]
    lab.state["status"] = "done"
    lab.save()


def run_sample(run_id, budget_s, seed):
    """Train baseline (Mochi) and champion once and generate Shakespeare text from the same prompt."""
    st = json.loads((RUNS / f"{run_id}.json").read_text())
    src = st["nodes"]
    champ = src[st["champion"]]
    base = src["n0"]
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    board = modal.Dict.from_name("capy-lab-runs", create_if_missing=True)
    prompt_text = "ROMEO:\n"

    sample_script = """
import json, sys, time, torch, torch.nn.functional as F
from harness import score
text = open("/data/input.txt").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n = len(data)
tr, va, te = data[:int(0.8*n)], data[int(0.8*n):int(0.9*n)], data[int(0.9*n):]
device = "cuda" if torch.cuda.is_available() else "cpu"
import train
model = train.train(tr, len(chars), float(sys.argv[1]), int(sys.argv[2]), device)
model.eval()
val_loss = score(model, va, device)
test_loss = score(model, te, device)
prompt = sys.argv[3]
idx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long, device=device)
g = torch.Generator(device=device).manual_seed(42)
with torch.no_grad():
    for _ in range(280):
        cond = idx[:, -model.block_size:]
        logits = model(cond)[:, -1, :] / 0.8
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=g)
        idx = torch.cat([idx, nxt], dim=1)
gen = "".join(itos[i] for i in idx[0].tolist())
print(json.dumps({"val": val_loss, "test": test_loss, "text": gen}))
"""
    sb = modal.Sandbox.create(app=app, image=base_image, gpu=GPU, timeout=600, workdir="/", block_network=True)
    sb.set_tags({"run": RUN_TAG})
    results = {"source_run": run_id, "prompt": prompt_text, "seed": seed}
    try:
        for label, node in (("baseline", base), ("champion", champ)):
            sb.mount_image("/lab", modal.Image.from_id(node["snapshot"]))
            try:
                sb.filesystem.write_text(sample_script, "/lab/_sample.py")
                p = sb.exec("python", "_sample.py", str(budget_s), str(seed), prompt_text,
                            workdir="/lab", timeout=int(budget_s * 3 + 60))
                p.wait()
                out = p.stdout.read().strip().splitlines()
                r = json.loads(out[-1])
                results[label] = {"name": node["name"], "title": node["title"], **r}
                print(f"\n=== {label.upper()} ({node['name']}, val={r['val']:.4f}, test={r['test']:.4f}) ===\n{r['text']}\n")
            finally:
                sb.unmount_image("/lab")
    finally:
        sb.terminate()
    (RUNS / "samples.json").write_text(json.dumps(results, indent=2))
    board["__samples__"] = results
    print("Saved runs/samples.json and board['__samples__']")


def run_greedy(budget, budget_s, task="shakespeare"):
    """The usual auto-research loop: one idea, one seed, keep it if the number went down."""
    lab = Lab("greedy", {"budget": budget, "k": 1, "n_seeds": 1, "budget_s": budget_s, "gpus": 1, "task": task})
    cur = lab.make_root([0])
    while lab.state["gpu_runs"] < budget:
        kids = lab.hatch(cur, 1)
        if not kids:
            continue
        c = kids[0]
        lab.evaluate(c, [0])
        if c["val_mean"] is None:
            c["status"] = "crashed"
        elif c["val_mean"] < cur["val_mean"]:
            c["status"] = "promoted"
            c["gate"] = {"delta": c["val_mean"] - cur["val_mean"], "p": None, "promote": True}
        else:
            c["status"] = "rejected"
            c["gate"] = {"delta": c["val_mean"] - cur["val_mean"], "p": 1.0, "promote": False}
        lab.log(f"{c['name']} {c['status']}: {c['title']} | val {fmt(c)}", c["id"])
        if c["status"] == "promoted":
            cur = c
    finish(lab)


def finish(lab):
    good = [n for n in lab.state["nodes"].values() if n["status"] == "promoted"]
    champ = min(good, key=lambda n: n["val_mean"])
    lab.state["champion"] = champ["id"]
    lab.state["status"] = "done"
    lab.log(f"champion {champ['name']} ({champ['title']}): val {fmt(champ)} after {lab.state['gpu_runs']} GPU runs",
            champ["id"])


def run_aa(n, budget_s, alpha, gpus, task="shakespeare"):
    """A/A study: fork the SAME snapshot n times with different seeds, so every 'child' is a null edit.
    Measures how often each accept rule would promote an edit that changes nothing."""
    lab = Lab("aa", {"n": n, "budget_s": budget_s, "alpha": alpha, "gpus": gpus, "task": task})
    root = lab.make_root(list(range(n)))
    v = [r["val"] for r in root["runs"] if r.get("ok")]
    greedy = sum(a < b for i, a in enumerate(v) for j, b in enumerate(v) if i != j) / (len(v) * (len(v) - 1))
    g = min(4, len(v) // 2)  # gate with g-vs-g seeds over disjoint random groups
    import random
    rng, hits, trials = random.Random(0), 0, 2000
    for _ in range(trials):
        s = rng.sample(v, 2 * g)
        hits += welch_gate(s[:g], s[g:], alpha)["promote"]
    lab.state["aa"] = {"vals": v, "sd": statistics.stdev(v), "range": max(v) - min(v),
                       "greedy_false_accept": greedy, "gate_false_accept": hits / trials}
    lab.state["status"] = "done"
    lab.log(f"A/A over {len(v)} seeds: sd={statistics.stdev(v):.4f} range={max(v) - min(v):.4f} | "
            f"false accepts: greedy {greedy:.0%}, gated {hits / trials:.1%}")


def run_final(run_ids, n, budget_s, gpus):
    """Re-train each run's champion on fresh seeds and report the hidden test loss."""
    lab = Lab("final", {"runs": run_ids, "budget_s": budget_s, "gpus": gpus})
    lab.start_workers(gpus)
    seeds = list(range(100, 100 + n))
    out = {}
    for rid in run_ids:
        st = json.loads((RUNS / f"{rid}.json").read_text())
        for label, nid in (("baseline", "n0"), ("champion", st["champion"])):
            src = st["nodes"][nid]
            node = lab.new_node(None, f"{st['mode']} {label}: {src['title']}", src["hypothesis"], src["code"])
            node["snapshot"] = src["snapshot"]
            lab.evaluate(node, seeds)
            t = [r["test"] for r in node["runs"] if r.get("ok")]
            out[f"{st['mode']}/{label}"] = {"title": src["title"], "claimed_val": src["val_mean"], "test": t,
                                           "test_mean": statistics.mean(t), "test_sd": statistics.stdev(t)}
            lab.log(f"{st['mode']}/{label}: claimed val {src['val_mean']:.4f} -> fresh-seed test "
                    f"{statistics.mean(t):.4f}±{statistics.stdev(t):.4f}")
    lab.state["final"] = out
    lab.state["status"] = "done"
    lab.save()


def run_audit(run_ids, n, budget_s, gpus):
    """Replication audit. Re-train every edit a run accepted, and its parent, on fresh seeds the search
    never used, then ask: does the accepted edit still beat its parent? Also reports hidden test loss."""
    first = json.loads((RUNS / f"{run_ids[0]}.json").read_text())
    task = first.get("cfg", {}).get("task", "shakespeare")
    lab = Lab("audit", {"runs": run_ids, "n": n, "budget_s": budget_s, "gpus": gpus, "task": task})
    lab.start_workers(gpus)
    seeds = list(range(100, 100 + n))
    out = {}
    for rid in run_ids:
        st = json.loads((RUNS / f"{rid}.json").read_text())
        src = st["nodes"]
        accepted = [x for x in src.values() if x["status"] == "promoted" and x["parent"]]
        need = {x["id"] for x in accepted} | {x["parent"] for x in accepted} | {"n0", st["champion"]}
        fresh = {}
        for nid in sorted(need, key=lambda i: int(i[1:])):
            node = lab.new_node(None, f"{st['mode']} {src[nid]['name']}: {src[nid]['title']}", src[nid]["hypothesis"],
                                src[nid]["code"])
            node["snapshot"], node["status"] = src[nid]["snapshot"], "running"
            fresh[nid] = node
        list(lab.pool.map(lambda x: lab.evaluate(x, seeds), fresh.values()))
        col = lambda nid, k: [r[k] for r in fresh[nid]["runs"] if r.get("ok") and k in r]
        steps = []
        for x in accepted:
            g = welch_gate(col(x["id"], "val"), col(x["parent"], "val"), 0.05)
            fresh[x["id"]]["gate"], fresh[x["id"]]["status"] = g, "promoted" if g["promote"] else "rejected"
            steps.append({"name": x["name"], "title": x["title"], "claimed_delta": x["gate"]["delta"],
                          "fresh_delta": g["delta"], "p": g["p"], "replicated": g["promote"]})
        for nid in need:
            if fresh[nid]["status"] == "running":
                fresh[nid]["status"] = "promoted"
        champ, t0, t1 = src[st["champion"]], col("n0", "test"), col(st["champion"], "test")
        vauc0 = [v for v in col("n0", "val_auc") if v == v]
        vauc1 = [v for v in col(st["champion"], "val_auc") if v == v]
        tauc0 = [v for v in col("n0", "test_auc") if v == v]
        tauc1 = [v for v in col(st["champion"], "test_auc") if v == v]
        out[rid] = {"mode": st["mode"], "task": task, "gpu_runs": st["gpu_runs"], "steps": steps,
                    "accepted": len(steps), "replicated": sum(x["replicated"] for x in steps),
                    "champion": champ["name"], "champion_title": champ["title"], "claimed_val": champ["val_mean"],
                    "fresh_val": statistics.mean(col(st["champion"], "val")),
                    "baseline_test": statistics.mean(t0), "test": statistics.mean(t1), "test_sd": statistics.stdev(t1)}
        if vauc0 and vauc1:
            out[rid]["baseline_val_auc"] = statistics.mean(vauc0)
            out[rid]["val_auc"] = statistics.mean(vauc1)
            out[rid]["val_auc_sd"] = statistics.stdev(vauc1) if len(vauc1) > 1 else 0.0
        if tauc0 and tauc1:
            out[rid]["baseline_test_auc"] = statistics.mean(tauc0)
            out[rid]["test_auc"] = statistics.mean(tauc1)
            out[rid]["test_auc_sd"] = statistics.stdev(tauc1) if len(tauc1) > 1 else 0.0
        o = out[rid]
        auc_s = f" | val AUC {o['baseline_val_auc']:.3f} -> {o['val_auc']:.3f}" if "val_auc" in o else ""
        lab.log(f"{rid}: {o['replicated']}/{o['accepted']} accepted edits replicate | champion {o['champion']} "
                f"claimed val {o['claimed_val']:.4f}, fresh val {o['fresh_val']:.4f}, hidden test "
                f"{o['baseline_test']:.4f} -> {o['test']:.4f}±{o['test_sd']:.4f}{auc_s}")
        lab.state["audit"] = out
        lab.save()
    lab.state["status"] = "done"
    lab.save()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tree", "adaptive", "greedy", "aa", "final", "audit", "midtrain", "ablate", "sample"])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--task", choices=["shakespeare", "bbbp"], default="shakespeare")
    ap.add_argument("--budget", type=int, default=40, help="total GPU training runs")
    ap.add_argument("--k", type=int, default=4, help="hypotheses per expansion")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--budget-s", type=float, default=30, help="wall-clock seconds per training run")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--gpus", type=int, default=6, help="GPU workers in the warm pool")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so the finally below frees the GPUs
    try:
        if a.mode == "tree":
            run_tree(a.budget, a.k, a.seeds, a.alpha, a.budget_s, a.gpus, a.task)
        elif a.mode == "adaptive":
            run_adaptive(a.budget, a.k, a.seeds, a.alpha, a.budget_s, a.gpus, a.task)
        elif a.mode == "greedy":
            run_greedy(a.budget, a.budget_s, a.task)
        elif a.mode == "aa":
            run_aa(a.n, a.budget_s, a.alpha, a.gpus, a.task)
        elif a.mode == "audit":
            run_audit(a.runs, a.n if a.n != 12 else 4, a.budget_s, a.gpus)
        elif a.mode == "midtrain":
            run_midtrain(a.budget_s / 2, a.budget_s / 2, a.n, a.seeds, a.alpha, a.gpus)
        elif a.mode == "ablate":
            run_ablate(a.runs[0], a.n if a.n != 12 else 4, a.budget_s, a.gpus)
        elif a.mode == "sample":
            run_sample(a.runs[0], a.budget_s, 100)
        else:
            run_final(a.runs, a.n if a.n != 12 else 5, a.budget_s, a.gpus)
    finally:
        for sb in modal.Sandbox.list(app_id=modal.App.lookup(APP_NAME).app_id, tags={"run": RUN_TAG}):
            sb.terminate()
