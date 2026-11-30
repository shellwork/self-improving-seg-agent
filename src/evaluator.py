"""Fixed evaluator: runs a candidate refinement program on cached backbone outputs.

A candidate program is a .py file defining

    def refine_segmentation(image, cache, spacing) -> np.ndarray
        image   : (Z,Y,X) uint16 raw intensities (XY downsampled x2)
        cache   : dict with 'cellprob' (Z,Y,X) float32, 'dP' (2,Z,Y,X) float32,
                  'masks2d' (Z,Y,X) per-plane 2D labels, 'masks_init' (Z,Y,X) Cellpose 2.5D labels
        spacing : (dz, dy, dx) in microns
        returns : (Z,Y,X) integer instance labels, 0 = background

Isolation (the program never sees annotations):
  1. static AST check (fast filter with readable errors for the agent);
  2. the parent loads image + cache only (never the annotation) and forks one worker per volume;
  3. the worker applies a Landlock sandbox (sandbox.py) BEFORE the candidate's code is compiled or run:
     no reads outside the Python installation, no writes, no TCP -- so the project / data tree (which holds
     the annotations) is unreachable even if the AST check is bypassed;
  4. the candidate is executed from its source text (no import from the run directory, no __pycache__).
"""
from __future__ import annotations

import ast
import json
import multiprocessing as mp
import os
import time
import traceback
import types
from pathlib import Path

# One thread per worker: several workers run in parallel, and multi-threaded BLAS/OpenMP inside each of them
# would oversubscribe the CPUs and make runtimes depend on machine load. Set before numpy is imported here
# (spawned / forked workers inherit it).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import metrics
import protocol
import sandbox

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_IMPORTS = {"numpy", "scipy", "skimage", "math", "collections", "itertools", "functools",
                   "heapq", "typing", "dataclasses", "warnings"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "input",
                   "breakpoint", "getattr", "setattr", "delattr", "vars", "dir", "exit", "quit", "help",
                   "memoryview"}
# attribute names that reach files, the interpreter, or other modules (e.g. warnings.sys.modules['os'])
FORBIDDEN_ATTRS = {
    "load", "loadtxt", "fromfile", "genfromtxt", "save", "savez", "savez_compressed", "savetxt", "memmap",
    "open_memmap", "imread", "imsave", "imread_collection", "ImageCollection", "MultiImage", "loadmat",
    "savemat", "mmread", "mmwrite", "tofile", "fromregex", "read_array", "write_array", "npyio", "NpzFile",
    "DataSource", "system", "popen", "open", "listdir", "scandir", "walk", "environ", "modules",
    "os", "sys", "io", "subprocess", "shutil", "pathlib", "socket", "ctypes", "importlib", "builtins",
    "pickle", "glob", "tempfile", "mmap", "multiprocessing", "threading", "signal", "inspect", "gc", "types",
    "code", "runpy", "pkgutil", "urllib", "http", "marshal", "shelve", "zipfile", "tarfile", "gzip", "bz2",
    "lzma", "sqlite3", "linecache", "tokenize", "platform", "resource", "fcntl", "pty", "select", "asyncio",
    "concurrent", "weakref", "atexit", "traceback",
    "frame", "f_globals", "f_locals", "f_back", "f_builtins", "gi_frame", "cr_frame", "ag_frame", "tb_frame",
    "tb_next", "func_globals",
}
TIMEOUT_S = 180          # CPU-time limit per volume (seconds of CPU, not wall clock)
WALL_FACTOR = 5          # hard wall-clock cap = WALL_FACTOR * TIMEOUT_S (only against hangs, e.g. sleeping)


class ProgramRejected(Exception):
    pass


def _bad_name(n: str) -> bool:
    return n in FORBIDDEN_NAMES or n in FORBIDDEN_ATTRS or n.startswith("_")


def static_check(src: str):
    """Reject programs that could read files (e.g. annotations) or escape the sandbox."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split(".")
                if parts[0] not in ALLOWED_IMPORTS:
                    raise ProgramRejected(f"import of '{a.name}' not allowed")
                if any(_bad_name(p) for p in parts[1:]):
                    raise ProgramRejected(f"import of '{a.name}' not allowed")
        elif isinstance(node, ast.ImportFrom):
            parts = (node.module or "").split(".")
            if node.level or parts[0] not in ALLOWED_IMPORTS or any(_bad_name(p) for p in parts[1:]):
                raise ProgramRejected(f"import from '{node.module}' not allowed")
            for a in node.names:
                if a.name == "*" or _bad_name(a.name):
                    raise ProgramRejected(f"'from {node.module} import {a.name}' not allowed")
        elif isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise ProgramRejected(f"use of '{node.id}' not allowed")
        elif isinstance(node, ast.Attribute) and (node.attr in FORBIDDEN_ATTRS or node.attr.startswith("_")):
            raise ProgramRejected(f"attribute '{node.attr}' not allowed")
    fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if "refine_segmentation" not in fns:
        raise ProgramRejected("no top-level function refine_segmentation(image, cache, spacing)")


def _forbidden_roots() -> list[str]:
    roots = {str(ROOT)}
    for p in (ROOT / "data").rglob("*") if (ROOT / "data").exists() else []:
        if p.is_symlink():
            roots.add(os.path.realpath(p))
        if len(roots) > 64:
            break
    return sorted(roots)


def load_program_from_source(src: str, params: dict | None = None):
    mod = types.ModuleType("candidate")
    mod.__file__ = "candidate.py"
    exec(compile(src, "candidate.py", "exec"), mod.__dict__)
    if params:
        mod.PARAMS.update(params)
    return mod.refine_segmentation


def load_program(path: str, params: dict | None = None):
    """Trusted-code helper (not used for candidate evaluation)."""
    return load_program_from_source(Path(path).read_text(), params)


def load_inputs(split: str, name: str, cache_tag: str = "cpsam"):
    """What a program may see: image, backbone cache, spacing. The annotation is never read here."""
    with np.load(ROOT / "data" / "vols" / split / f"{name}.npz") as v:
        image, spacing = v["image"], tuple(float(s) for s in v["spacing"])
    with np.load(ROOT / "data" / "cache" / cache_tag / split / f"{name}.npz") as c:
        cache = {"cellprob": c["cellprob"].astype(np.float32), "dP": c["dP"].astype(np.float32),
                 "masks2d": c["masks2d"].astype(np.int32), "masks_init": c["masks_init"].astype(np.int32)}
    return image, cache, spacing


def load_gt(split: str, name: str):
    with np.load(ROOT / "data" / "vols" / split / f"{name}.npz") as v:
        return v["gt"]


def load_volume(split: str, name: str, cache_tag: str = "cpsam"):
    image, cache, spacing = load_inputs(split, name, cache_tag)
    return image, cache, spacing, load_gt(split, name)


def _worker(src, params, image, cache, spacing, forbidden, q, cpu_limit):
    try:
        sandbox.restrict_process(forbidden_roots=forbidden)
    except Exception:
        q.put(("err", "sandbox setup failed:\n" + traceback.format_exc(limit=2)[-1500:], 0.0))
        return
    try:
        import resource
        used = int(time.process_time()) + 1
        # The kernel sends SIGXCPU (soft) and SIGKILL (hard) once the candidate has used cpu_limit seconds of CPU.
        # A CPU-time limit does not depend on how busy the machine is, unlike a wall-clock limit.
        resource.setrlimit(resource.RLIMIT_CPU, (used + cpu_limit, used + cpu_limit + 5))
        fn = load_program_from_source(src, params)
        t0 = time.process_time()
        out = fn(image, cache, spacing)
        dt = time.process_time() - t0
        out = np.asarray(out)
        if out.shape != image.shape:
            raise ValueError(f"output shape {out.shape} != image shape {image.shape}")
        if not np.issubdtype(out.dtype, np.integer):
            raise ValueError(f"output dtype {out.dtype} is not integer")
        if out.min() < 0:
            raise ValueError("negative labels")
        q.put(("ok", out.astype(np.int32), dt))
    except Exception:
        q.put(("err", traceback.format_exc(limit=4)[-2000:], 0.0))


def run_one(prog_path, params, split, name, cache_tag="cpsam", timeout=TIMEOUT_S):
    """Run a candidate on one volume. `timeout` is a CPU-time limit; runtime is reported in CPU seconds."""
    import queue
    import signal
    src = Path(prog_path).read_text()
    image, cache, spacing = load_inputs(split, name, cache_tag)
    ctx = mp.get_context("fork")  # arrays are inherited, not pickled; the annotation is not in memory
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(src, params, image, cache, spacing, _forbidden_roots(), q, timeout))
    p.start()
    del image, cache
    deadline = time.time() + WALL_FACTOR * timeout
    while True:
        try:
            status, payload, dt = q.get(timeout=5)
            break
        except queue.Empty:
            if not p.is_alive():
                p.join()
                if p.exitcode in (-signal.SIGXCPU, -signal.SIGKILL):
                    return "err", f"timeout: exceeded {timeout}s of CPU time", float(timeout)
                return "err", f"worker died (exit code {p.exitcode})", 0.0
            if time.time() > deadline:
                p.kill()
                p.join()
                return "err", f"timeout: exceeded the {WALL_FACTOR * timeout}s wall-clock cap", float(timeout)
    p.join()
    return status, payload, dt


def load_init(split: str, name: str, cache_tag: str = "cpsam"):
    with np.load(ROOT / "data" / "cache" / cache_tag / split / f"{name}.npz") as c:
        return c["masks_init"].astype(np.int32)


def _eval_one(args):
    prog_path, params, split, name, cache_tag, render_dir, timeout, fallback = args
    status, payload, dt = run_one(prog_path, params, split, name, cache_tag, timeout)
    gt = load_gt(split, name)  # only after the candidate's worker has exited
    init = load_init(split, name, cache_tag)
    rec = {"name": name, "status": status, "runtime_s": dt}
    if status != "ok":
        rec["error"] = payload
        # development: the candidate is INVALID (see protocol); final run: fall back to the initial masks
        payload = init if fallback else np.zeros_like(gt)
    rec.update(metrics.evaluate(gt, payload))
    rec.update(metrics.compare(gt, init, payload))
    if render_dir is not None and status == "ok":
        rec["_pred"] = payload
    del gt, init
    return rec


def list_split(split: str):
    return protocol.split_names(split)


def evaluate_program(prog_path: str, split: str, params: dict | None = None, cache_tag: str = "cpsam",
                     render_dir: str | None = None, n_render: int = 4, workers: int = 8,
                     timeout: int = TIMEOUT_S, names=None, fallback: bool = False) -> dict:
    """Evaluate on all volumes of a split. Returns {'summary':..., 'per_volume':[...]}.

    fallback=False (development): any failed volume makes the whole candidate INVALID (summary.valid=False);
                                  per-volume results are still returned so the agent can see what failed.
    fallback=True  (final run)  : failed volumes are scored with the initial masks and counted in n_failed.
    """
    src = Path(prog_path).read_text()
    try:
        static_check(src)
    except (ProgramRejected, SyntaxError) as e:
        return {"summary": {"valid": False, "error": f"rejected: {e}"}, "per_volume": []}
    names = names or list_split(split)
    jobs = [(str(prog_path), params, split, n, cache_tag, render_dir, timeout, fallback) for n in names]
    from concurrent.futures import ProcessPoolExecutor  # non-daemonic workers (they spawn children)
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        recs = list(ex.map(_eval_one, jobs))
    keys = ["f1@0.5", "f1@0.75", "f1@0.9", "f1@0.5:0.95", "ap@0.5", "ap@0.5:0.95", "precision", "recall",
            "mean_matched_iou", "count_abs_err", "runtime_s"]
    sums = ["err_merge_pred", "err_split_gt", "err_loose", "err_poor_iou_gt", "err_spurious", "err_fragment",
            "err_missed", "fixed", "damaged", "merge_fixed", "merge_total", "fp_removed", "fp_total", "n_gt", "n_pred"]
    n_failed = sum(r["status"] != "ok" for r in recs)
    summ = {"valid": fallback or n_failed == 0, "n_volumes": len(recs), "n_failed": n_failed}
    for k in keys:
        summ["mean_" + k] = float(np.mean([r[k] for r in recs]))
    for k in sums:
        summ["sum_" + k] = int(sum(r[k] for r in recs))
    errors = [f"{r['name']}: {r['error']}" for r in recs if r["status"] != "ok"]
    if errors:
        summ["errors"] = errors[:3]
        if not fallback:
            summ["error"] = f"INVALID: {n_failed}/{len(recs)} volumes failed; first: {errors[0][:500]}"
    if render_dir is not None:
        from render import render
        Path(render_dir).mkdir(parents=True, exist_ok=True)
        ok = sorted([r for r in recs if r["status"] == "ok"], key=lambda r: r["f1@0.5"])[:n_render]
        for r in ok:
            image, _, spacing, gt = load_volume(split, r["name"], cache_tag)
            render(image, gt, r["_pred"], spacing,
                   f"{r['name']}  F1@0.5={r['f1@0.5']:.3f}  nGT={r['n_gt']} nPred={r['n_pred']}",
                   Path(render_dir) / f"{r['name']}.png")
    for r in recs:
        r.pop("_pred", None)
    return {"summary": summ, "per_volume": recs}


def log_call(prog_path: str, split: str, tag: str, summary: dict):
    """Append every evaluation call to results/evaluations.jsonl (as in nucleus_bench)."""
    import datetime
    protocol.EVAL_LOG.parent.mkdir(exist_ok=True)
    keep = {k: v for k, v in summary.items() if not isinstance(v, list)}
    entry = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "tag": tag, "split": split,
             "sha256": protocol.sha256(Path(prog_path))[:16], "valid": summary.get("valid"),
             "error": summary.get("error"), "summary": keep}
    with open(protocol.EVAL_LOG, "a") as f:
        f.write(json.dumps(entry, default=float) + "\n")


def main():
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="python evaluator.py program.py --split train [--render DIR]")
    ap.add_argument("program")
    ap.add_argument("--split", default="train")
    ap.add_argument("--selection", action="store_true", help="required for --split val")
    ap.add_argument("--final", action="store_true", help="required for test splits (use final.py instead)")
    ap.add_argument("--render", default=None)
    ap.add_argument("--params", default=None, help="json dict overriding PARAMS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache_tag", default="cpsam")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.split in protocol.TEST_SPLITS and not a.final:
        sys.exit("test splits need --final (the final comparison is run by final.py)")
    if a.split == protocol.SELECTION_SPLIT and not a.selection:
        sys.exit("val is for selection only: pass --selection")
    res = evaluate_program(a.program, a.split, json.loads(a.params) if a.params else None,
                           cache_tag=a.cache_tag, render_dir=a.render, fallback=a.final)
    log_call(a.program, a.split, a.tag or Path(a.program).stem, res["summary"])
    print(json.dumps(res["summary"], indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
