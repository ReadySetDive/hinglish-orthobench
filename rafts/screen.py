"""python -m rafts.screen -> results/rafts/screen.html: rafts/screen.html with the evidence and Graphviz written in,
so it opens offline. @matt."""

import json
import urllib.request
from pathlib import Path

from rafts.evidence import evidence

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "rafts" / "screen.html"
GRAPHVIZ = HERE.parent / "data" / "raw" / "graphviz" / "index.js"
GRAPHVIZ_URL = "https://cdn.jsdelivr.net/npm/@hpcc-js/wasm-graphviz@1.30.0/dist/index.js"

if __name__ == "__main__":
    if not GRAPHVIZ.exists():
        GRAPHVIZ.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(GRAPHVIZ_URL, GRAPHVIZ)
    page = (HERE / "screen.html").read_text(encoding="utf-8")
    data = json.dumps(evidence(), ensure_ascii=False, separators=(",", ":"))
    page = page.replace("/*EVIDENCE*/null", data).replace("/*GRAPHVIZ*/", GRAPHVIZ.read_text(encoding="utf-8"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(f"{OUT}, {OUT.stat().st_size / 1e6:.1f} MB")
