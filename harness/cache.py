import hashlib
import inspect
import json
from functools import wraps
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
RECORD = ".cache_key"


def cached(out: str | Callable[..., str], depends_on: str | list[str] | Callable[..., list] = []):
    deps = [depends_on] if isinstance(depends_on, str) else depends_on

    def deco(f):
        sig = inspect.signature(f)

        @wraps(f)
        def wrapper(*a, **kw):
            bound = sig.bind_partial(*a, **kw)
            bound.apply_defaults()
            args = {k: v for k, v in bound.arguments.items() if k != "out"}
            folder = ROOT / (out(**args) if callable(out) else out.format(**args))
            paths = deps(**args) if callable(deps) else [d.format(**args) for d in deps]
            inputs = {relative(p): hash_path(ROOT / p) for p in paths}
            # a parameter added with a None default must not invalidate every earlier result
            keyed = {k: v for k, v in args.items() if v is not None}
            key = hashlib.sha256(json.dumps([inputs, keyed], sort_keys=True, default=relative).encode()).hexdigest()
            record = folder / RECORD
            if record.exists() and record.read_text() == key:
                return folder
            print(f"running {f.__name__} -> {folder.relative_to(ROOT).as_posix()}")
            folder.mkdir(parents=True, exist_ok=True)
            f(*a, **kw, out=folder)
            record.write_text(key)
            return folder

        return wrapper

    return deco


def relative(p) -> str:
    """Paths go into the key relative to the repo, so results/ can move between machines."""
    return p.relative_to(ROOT).as_posix() if isinstance(p, Path) else str(p)


def hash_path(p: Path) -> str:
    if p.is_dir():
        files = sorted(
            (q for q in p.rglob("*") if q.is_file() and q.name != RECORD and "__pycache__" not in q.parts),
            key=lambda q: q.relative_to(p).as_posix(),   # Windows orders Paths case-insensitively, Linux doesn't
        )
        return hashlib.sha256("".join(f"{q.relative_to(p).as_posix()}\0{hash_path(q)}\0" for q in files).encode()).hexdigest()
    if p.is_file():
        with p.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()
    return "missing"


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
    print("ok")
