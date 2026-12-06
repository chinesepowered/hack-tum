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


class Lab:
    def __init__(self, mode, cfg):
        self.app = modal.App.lookup(APP_NAME, create_if_missing=True)
        self.board = modal.Dict.from_name("capy-lab-runs", create_if_missing=True)
        self.pool = ThreadPoolExecutor(32)
        self.seed_pool = ThreadPoolExecutor(32)  # separate from pool: evaluate() runs inside pool and waits on seeds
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
        """Warm pool of long-lived GPU sandboxes. Experiments are mounted into them, so the
        workspace never holds more than n GPUs no matter how many branches are alive."""
        def one(_):
            sb = modal.Sandbox.create(app=self.app, image=base_image, gpu=GPU, timeout=3 * 3600, workdir="/")
            sb.set_tags({"run": RUN_TAG})
            sb.exec("nvidia-smi", "-L").wait()
            return sb
        for sb in self.pool.map(one, range(n)):
            self.workers.put(sb)
        self.log(f"{n} GPU workers ready")

    def stop_workers(self):
        while not self.workers.empty():
            self.workers.get().terminate()

    def fork(self, parent_snapshot, files):
        """Branch: mount the parent's /lab snapshot on a throwaway CPU sandbox, edit, snapshot again."""
        sb = modal.Sandbox.create(app=self.app, image=base_image, timeout=300, workdir="/")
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
        files = {f: (HERE / "task" / f).read_text() for f in ("train.py", "harness.py")}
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
        ideas = llm.propose(parent["code"], self.history(parent), k)

        def build(idea):
            try:
                code = llm.implement(parent["code"], idea)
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
def run_tree(budget, k, n_seeds, alpha, budget_s, gpus):
    lab = Lab("tree", {"budget": budget, "k": k, "n_seeds": n_seeds, "alpha": alpha, "budget_s": budget_s, "gpus": gpus})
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


def run_greedy(budget, budget_s):
    """The usual auto-research loop: one idea, one seed, keep it if the number went down."""
    lab = Lab("greedy", {"budget": budget, "k": 1, "n_seeds": 1, "budget_s": budget_s, "gpus": 1})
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


def run_aa(n, budget_s, alpha, gpus):
    """A/A study: fork the SAME snapshot n times with different seeds, so every 'child' is a null edit.
    Measures how often each accept rule would promote an edit that changes nothing."""
    lab = Lab("aa", {"n": n, "budget_s": budget_s, "alpha": alpha, "gpus": gpus})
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
    lab = Lab("audit", {"runs": run_ids, "n": n, "budget_s": budget_s, "gpus": gpus})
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
        col = lambda nid, k: [r[k] for r in fresh[nid]["runs"] if r.get("ok")]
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
        out[rid] = {"mode": st["mode"], "gpu_runs": st["gpu_runs"], "steps": steps,
                    "accepted": len(steps), "replicated": sum(x["replicated"] for x in steps),
                    "champion": champ["name"], "champion_title": champ["title"], "claimed_val": champ["val_mean"],
                    "fresh_val": statistics.mean(col(st["champion"], "val")),
                    "baseline_test": statistics.mean(t0), "test": statistics.mean(t1), "test_sd": statistics.stdev(t1)}
        o = out[rid]
        lab.log(f"{rid}: {o['replicated']}/{o['accepted']} accepted edits replicate | champion {o['champion']} "
                f"claimed val {o['claimed_val']:.4f}, fresh val {o['fresh_val']:.4f}, hidden test "
                f"{o['baseline_test']:.4f} -> {o['test']:.4f}±{o['test_sd']:.4f}")
        lab.state["audit"] = out
        lab.save()
    lab.state["status"] = "done"
    lab.save()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tree", "greedy", "aa", "final", "audit"])
    ap.add_argument("runs", nargs="*")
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
            run_tree(a.budget, a.k, a.seeds, a.alpha, a.budget_s, a.gpus)
        elif a.mode == "greedy":
            run_greedy(a.budget, a.budget_s)
        elif a.mode == "aa":
            run_aa(a.n, a.budget_s, a.alpha, a.gpus)
        elif a.mode == "audit":
            run_audit(a.runs, a.n if a.n != 12 else 4, a.budget_s, a.gpus)
        else:
            run_final(a.runs, a.n if a.n != 12 else 5, a.budget_s, a.gpus)
    finally:
        for sb in modal.Sandbox.list(app_id=modal.App.lookup(APP_NAME).app_id, tags={"run": RUN_TAG}):
            sb.terminate()
