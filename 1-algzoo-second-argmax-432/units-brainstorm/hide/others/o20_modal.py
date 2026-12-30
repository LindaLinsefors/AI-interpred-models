"""Runner, 2026-12-30. Runs o20_modes_others.py on Modal, one container per network.   modal run o20_modal.py  -> o20_modes.json"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent; app = modal.App("runner-modes"); D = "/root/a/b/c/others"; image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy")
for f in ("nets.py", "nets.npz", "o19_cuts.json", "o20_modes_others.py"):
    image = image.add_local_file(HERE / f, f"{D}/{f}")


@app.function(image=image, cpu=2, memory=4096, timeout=900)
def one(part):
    import subprocess
    r = subprocess.run(["python", "-W", "ignore", "o20_modes_others.py", str(part), "69"], cwd=D, capture_output=True, text=True); f = Path(D) / f"o20_part{part}.json"
    return json.loads(f.read_text()) if f.exists() else [{"error": r.stderr[-400:], "part": part}]


@app.local_entrypoint()
def main():
    res = [x for r in one.map(range(69), order_outputs=False) for x in r]; (HERE / "o20_modes.json").write_text(json.dumps(res), encoding="utf-8"); print("done", len(res), "errors", [x for x in res if "error" in x][:2])
