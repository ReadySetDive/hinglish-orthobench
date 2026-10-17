"""Disk memoization for the harness. @matt.

    @cached(out="results/train/{model}/{treat}/{seed}", depends_on=["results/treat/train/{treat}/{seed}", __file__])
    def train(model: str, treat: str, seed: int, out: Path) -> None:
        ...  # write everything into out

Both strings are templates filled from the call's arguments. The key is a sha256 over the contents of every path
in depends_on (files streamed, folders walked, a missing path hashes as "missing") plus the arguments as JSON.
A call is a hit when out/.cache.json holds the same key: the function is skipped and out is returned. On a miss
the function runs with out= added, then the record is written, including what changed since the last run.
Paths are relative to the repo root. CACHE_PLAN=1 prints every miss instead of running (dry run).
"""

import hashlib
import inspect
import json
import os
import socket
import time
from functools import wraps
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ".cache.json"
SIDECAR_MIN = 64 << 20  # files this big keep a <file>.sha256 sidecar (size, mtime, digest) so they are not rehashed every call


def cached(out: str, depends_on: str | list[str] = ()):
    deps = [depends_on] if isinstance(depends_on, str) else list(depends_on)

    def deco(f):
        sig = inspect.signature(f)

        @wraps(f)
        def wrapper(*a, **kw):
            bound = sig.bind_partial(*a, **kw)
            bound.apply_defaults()
            args = json.loads(json.dumps({k: v for k, v in bound.arguments.items() if k != "out"}, default=str))
            folder = ROOT / out.format(**args)
            inputs = {d.format(**args): hash_path(ROOT / d.format(**args)) for d in deps}
            key = hashlib.sha256(json.dumps([inputs, args], sort_keys=True).encode()).hexdigest()
            old = json.loads((folder / RECORD).read_text()) if (folder / RECORD).exists() else None
            if old and old["key"] == key:
                return folder
            why = changes(old, inputs, args)
            print(f"{f.__name__}({', '.join(f'{k}={v}' for k, v in args.items())}) -> {folder.relative_to(ROOT).as_posix()}: {why}")
            if os.environ.get("CACHE_PLAN"):
                return folder
            folder.mkdir(parents=True, exist_ok=True)
            t = time.time()
            f(*a, **kw, out=folder)
            record = {"key": key, "inputs": inputs, "args": args, "because": why, "host": socket.gethostname(),
                      "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t)}
            (folder / (RECORD + ".tmp")).write_text(json.dumps(record, indent=1))
            os.replace(folder / (RECORD + ".tmp"), folder / RECORD)
            return folder

        return wrapper

    return deco


def changes(old: dict | None, inputs: dict, args: dict) -> str:
    if old is None:
        return "no record"
    diff = [f"{p} changed" for p in inputs if old["inputs"].get(p) != inputs[p]]
    diff += [f"{k}: {old['args'].get(k)} -> {v}" for k, v in args.items() if old["args"].get(k) != v]
    return "; ".join(diff) or "key changed"


def hash_path(p: Path) -> str:
    if p.is_dir():
        h = hashlib.sha256()
        for q in sorted(x for x in p.rglob("*") if x.is_file() and x.name != RECORD and x.suffix != ".sha256"):
            h.update(f"{q.relative_to(p).as_posix()}\0{hash_path(q)}\0".encode())
        return h.hexdigest()
    if not p.is_file():
        return "missing"
    st = p.stat()
    side = p.with_name(p.name + ".sha256")
    if st.st_size >= SIDECAR_MIN and side.exists():
        s = json.loads(side.read_text())
        if s["size"] == st.st_size and s["mtime_ns"] == st.st_mtime_ns:
            return s["sha256"]
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    if st.st_size >= SIDECAR_MIN:
        side.write_text(json.dumps({"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": h.hexdigest()}))
    return h.hexdigest()


if __name__ == "__main__":
    import tempfile

    ROOT = Path(tempfile.mkdtemp())
    (ROOT / "in.txt").write_text("a")
    calls = []

    @cached(out="out/{x}", depends_on="in.txt")
    def work(x: int, out: Path) -> None:
        calls.append(x)
        (out / "r").write_text(str(x))

    work(x=1); work(x=1); assert calls == [1]                 # hit
    (ROOT / "in.txt").write_text("b"); work(x=1); assert calls == [1, 1]   # input changed
    work(x=2); assert calls == [1, 1, 2]                      # new args, new folder
    (ROOT / "out/2/r").unlink(); work(x=2); assert calls == [1, 1, 2]      # output edits are not watched; only inputs
    print("ok", json.load(open(ROOT / "out/1" / RECORD))["because"])
