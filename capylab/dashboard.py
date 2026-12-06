"""Live Capy Lab dashboard, served from Modal:  modal deploy capylab/dashboard.py"""
import math
import pathlib

import modal

app = modal.App("capy-lab-dashboard")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]")
         .add_local_dir(pathlib.Path(__file__).parent / "web", "/web"))
board = modal.Dict.from_name("capy-lab-runs", create_if_missing=True)


def _clean(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


@app.function(image=image, min_containers=0, scaledown_window=600)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse

    api = FastAPI()

    @api.get("/", response_class=HTMLResponse)
    def index():
        return pathlib.Path("/web/index.html").read_text()

    @api.get("/api/runs")
    def runs():
        out = [{"run_id": k, "mode": v["mode"], "status": v["status"], "gpu_runs": v["gpu_runs"], "t0": v["t0"]}
               for k, v in board.items() if not k.startswith("__") and isinstance(v, dict) and "mode" in v]
        return sorted(out, key=lambda r: -r["t0"])

    @api.get("/api/samples")
    def samples():
        try:
            return _clean(board["__samples__"])
        except KeyError:
            return {}

    @api.get("/api/run/{run_id}")
    def run(run_id: str):
        try:
            return _clean(board[run_id])
        except KeyError:
            raise HTTPException(404)

    return api
