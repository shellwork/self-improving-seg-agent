"""Self-improving coding-agent loop (method D) and one-shot generation (method C).

The coding agent is Claude Code in headless mode (`claude -p`) restricted to Read/Write/Edit tools and
sandboxed (see run_agent_sandboxed). It cannot execute code; every candidate it writes is scored by the fixed
evaluator on the train split. Selection uses the (hidden) val split with the protocol rule (protocol.select);
test is only evaluated once at the end by final.py.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import protocol
from evaluator import evaluate_program, log_call

ROOT = Path(__file__).resolve().parents[1]
CODING_MODEL = "sonnet"   # resolved by the CLI to claude-sonnet-5-5; recorded in run logs


def fmt_feedback(idx: int, res: dict) -> str:
    s = res["summary"]
    lines = [f"# Feedback for program_{idx:03d}.py (development volumes)\n"]
    if "mean_f1@0.5" not in s:  # rejected before running (static check) or file missing
        return "\n".join(lines + [f"PROGRAM REJECTED: {s.get('error')}"])
    if not s.get("valid", True):
        lines.append(f"**CANDIDATE INVALID** - it failed on {s['n_failed']} of {s['n_volumes']} volumes, so it cannot be "
                     f"selected. Failed volumes are scored below as an empty prediction.\n")
    lines.append(f"- mean F1@0.5 = **{s['mean_f1@0.5']:.4f}**, F1@0.75 = {s['mean_f1@0.75']:.4f}, "
                 f"F1@0.9 = {s['mean_f1@0.9']:.4f}, mean matched IoU = {s['mean_mean_matched_iou']:.3f}")
    lines.append(f"- total GT nuclei = {s['sum_n_gt']}, total predicted = {s['sum_n_pred']}, "
                 f"mean |count error| = {s['mean_count_abs_err']:.2f}")
    lines.append(f"- predicted-object errors: spurious={s['sum_err_spurious']:.0f}, loose={s['sum_err_loose']:.0f}, "
                 f"fragment={s['sum_err_fragment']:.0f}, merge={s['sum_err_merge_pred']:.0f}")
    lines.append(f"- GT-nucleus errors: split={s['sum_err_split_gt']:.0f}, poor_iou={s['sum_err_poor_iou_gt']:.0f}, "
                 f"missed={s['sum_err_missed']:.0f}")
    lines.append(f"- precision = {s['mean_precision']:.3f}, recall = {s['mean_recall']:.3f}, F1@0.5:0.95 = {s['mean_f1@0.5:0.95']:.4f}")
    lines.append(f"- vs. initial Cellpose masks: fixed {s['sum_fixed']} nuclei, damaged {s['sum_damaged']} nuclei")
    lines.append(f"- failed volumes = {s['n_failed']} / {s['n_volumes']}, mean runtime = {s['mean_runtime_s']:.1f}s")
    if s.get("errors"):
        lines.append("\n## Errors\n```\n" + "\n\n".join(s["errors"]) + "\n```")
    lines.append("\n## Per volume\n| volume | nGT | nPred | F1@0.5 | F1@0.75 | mIoU | spurious | loose | fragment | merge | split | poor_iou | missed |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(res["per_volume"], key=lambda r: r["f1@0.5"]):
        lines.append(f"| {r['name']} | {r['n_gt']} | {r['n_pred']} | {r['f1@0.5']:.3f} | {r['f1@0.75']:.3f} | "
                     f"{r.get('mean_matched_iou', 0):.2f} | {r['err_spurious']} | {r['err_loose']} | {r['err_fragment']} | "
                     f"{r['err_merge_pred']} | {r['err_split_gt']} | {r['err_poor_iou_gt']} | {r['err_missed']} |"
                     + (" FAILED" if r["status"] != "ok" else ""))
    return "\n".join(lines)


def history_md(log: list) -> str:
    lines = ["# History of candidates (development volumes)\n",
             "| program | valid | F1@0.5 | F1@0.75 | spurious | loose | fragment | merge | split | poor_iou | missed | failed vols |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in log:
        s = e["train"]
        if "mean_f1@0.5" not in s or not s.get("valid", True):
            lines.append(f"| program_{e['idx']:03d}.py | no | - | - | - | - | - | - | - | - | - | "
                         f"{(s.get('error') or '')[:200]} |")
            continue
        lines.append(f"| program_{e['idx']:03d}.py | yes | {s['mean_f1@0.5']:.4f} | {s['mean_f1@0.75']:.4f} | "
                     f"{s['sum_err_spurious']:.0f} | {s['sum_err_loose']:.0f} | {s['sum_err_fragment']:.0f} | "
                     f"{s['sum_err_merge_pred']:.0f} | {s['sum_err_split_gt']:.0f} | {s['sum_err_poor_iou_gt']:.0f} | "
                     f"{s['sum_err_missed']:.0f} | {s['n_failed']} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------
# Agent isolation. Each call runs in a throw-away copy of the workspace, inside a bubblewrap sandbox in which
#   * the workspace copy is the only visible project content (mounted at /tmp/work, the agent's cwd);
#   * the project tree, the data tree, /tmp and Claude Code's own transcripts / history are replaced by
#     empty tmpfs mounts, so hidden sel scores, test data, other runs and earlier sessions are unreachable;
#   * a private PID namespace + fresh /proc stops escaping through /proc/<pid>/cwd of host processes.
# Inside, Claude Code runs with --restricted (file tools confined to the cwd, user settings/hooks ignored),
# only the Read/Write/Edit tools, and no MCP servers. Every tool call is recorded (stream-json transcript)
# and audited; only program_{idx}.py is copied back.
# ---------------------------------------------------------------------------------------------------------
WS_FILES = ("TASK.md", "history.md")
WS_GLOBS = ("program_*.py", "feedback_*.md")
SANDBOX_CWD = "/tmp/work"  # inside the sandbox-private tmpfs /tmp
CLAUDE_STATE_SUBDIRS = ("projects", "file-history", "paste-cache", "sessions", "session-env", "shell-snapshots",
                        "jobs", "backups", "uploads", "todos", "plans", "daemon", "state", "telemetry", "tasks")
CLAUDE_STATE_FILES = ("history.jsonl",)


def _hidden_dirs() -> list[str]:
    hide = {str(ROOT), "/tmp"}
    for p in (ROOT / "data").iterdir():
        if p.is_symlink():
            hide.add(os.path.dirname(os.path.realpath(p)))  # e.g. /mnt/data/users/<u>/16824_blastospim
    hide.update(os.environ.get("CELLAGENT_EXTRA_HIDE", "").split(":") if os.environ.get("CELLAGENT_EXTRA_HIDE") else [])
    return sorted(h for h in hide if h and os.path.isdir(h))


def _bwrap_prefix(host_ws: Path) -> list[str]:
    cfg = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude"))
    args = ["bwrap", "--dev-bind", "/", "/", "--unshare-pid", "--proc", "/proc", "--die-with-parent"]
    dirs, files = set(_hidden_dirs()), set()
    for cdir in {cfg, Path.home() / ".claude"}:
        dirs.update(os.path.realpath(cdir / sub) for sub in CLAUDE_STATE_SUBDIRS if (cdir / sub).is_dir())
        files.update(os.path.realpath(cdir / f) for f in CLAUDE_STATE_FILES if (cdir / f).is_file())
    dirs = {os.path.realpath(d) for d in dirs}  # bwrap cannot mount onto a symlink; mask its target
    for d in sorted(dirs, key=lambda x: (x.count("/"), x)):  # parents before children
        if not any(d != o and d.startswith(o.rstrip("/") + "/") for o in dirs):  # a masked parent hides it already
            args += ["--tmpfs", d]
    for f in sorted(files):
        if not any(f.startswith(o.rstrip("/") + "/") for o in dirs):
            args += ["--ro-bind", "/dev/null", f]
    args += ["--bind", str(host_ws), SANDBOX_CWD, "--chdir", SANDBOX_CWD]
    return args


def claude_cmd(prompt: str, model: str = CODING_MODEL) -> list[str]:
    return ["claude", "-p", prompt, "--model", model, "--restricted", "--tools", "Read,Write,Edit",
            "--permission-mode", "acceptEdits", "--strict-mcp-config", "--no-session-persistence",
            "--output-format", "stream-json", "--verbose"]


def _copy_workspace(ws: Path, dst: Path):
    for f in WS_FILES:
        if (ws / f).exists():
            shutil.copy(ws / f, dst / f)
    for g in WS_GLOBS:
        for f in ws.glob(g):
            shutil.copy(f, dst / f.name)
    for d in ws.glob("overlays_*"):
        if d.is_dir():
            shutil.copytree(d, dst / d.name)


def _audit(events: list) -> dict:
    """Collect every file the agent touched and flag anything outside the sandbox workspace.

    A call the harness refused (e.g. an attempt to use a tool that is not enabled, which returns
    "No such tool available") is listed under `rejected_calls`, not under `outside_workspace`:
    it never executed. `outside_workspace` only holds calls that actually ran."""
    errors = {}
    for ev in events:
        content = (ev.get("message") or {}).get("content")
        for blk in content if isinstance(content, list) else []:
            if blk.get("type") == "tool_result" and blk.get("is_error"):
                errors[blk.get("tool_use_id")] = str(blk.get("content"))[:300]
    calls, outside, rejected = [], [], []
    for ev in events:
        if ev.get("type") != "assistant":
            continue
        for blk in (ev.get("message") or {}).get("content") or []:
            if blk.get("type") != "tool_use":
                continue
            inp = blk.get("input") or {}
            path = inp.get("file_path") or inp.get("path") or inp.get("notebook_path") or ""
            calls.append({"tool": blk.get("name"), "path": path})
            rp = os.path.normpath(os.path.join(SANDBOX_CWD, path)) if path else SANDBOX_CWD
            if blk.get("name") not in ("Read", "Write", "Edit") or not (rp == SANDBOX_CWD or rp.startswith(SANDBOX_CWD + "/")):
                err = errors.get(blk.get("id"), "")
                if "No such tool available" in err or "not allowed" in err or "denied" in err.lower():
                    rejected.append({"tool": blk.get("name"), "path": path, "input": json.dumps(inp)[:300],
                                     "error": err})
                else:
                    outside.append({"tool": blk.get("name"), "path": path, "input": json.dumps(inp)[:300]})
    denied = []
    for ev in events:
        if ev.get("type") == "result":
            denied = ev.get("permission_denials") or []
    return {"tool_calls": calls, "n_tool_calls": len(calls), "outside_workspace": outside,
            "rejected_calls": rejected, "permission_denials": denied}


def run_agent_sandboxed(ws: Path, prompt: str, transcript: Path, model: str = CODING_MODEL,
                        timeout: int = 1800, keep: tuple = ()) -> tuple[dict, Path]:
    """Run one agent call on a sandboxed copy of `ws`. Returns (info, tmp_ws); caller copies results back."""
    tmp_ws = Path(tempfile.mkdtemp(prefix="cellagent_ws_"))
    _copy_workspace(ws, tmp_ws)
    before = {p.name: p.stat().st_mtime_ns for p in tmp_ws.iterdir() if p.is_file()}
    cmd = _bwrap_prefix(tmp_ws) + claude_cmd(prompt, model)
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=tmp_ws, capture_output=True, text=True, timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = "timeout", (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), ""
    info = {"agent_time_s": time.time() - t0, "returncode": rc, "model_requested": model,
            "sandbox": "bwrap+restricted"}
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text(out)
    events = []
    for line in out.splitlines():
        try:
            events.append(json.loads(line))
        except Exception:
            pass
    res = next((e for e in reversed(events) if e.get("type") == "result"), None)
    if res:
        info.update(cost_usd=res.get("total_cost_usd"), result=(res.get("result") or "")[:1500],
                    models=list((res.get("modelUsage") or {}).keys()), num_turns=res.get("num_turns"))
    else:
        info["stdout_tail"] = out[-1500:]
        info["stderr_tail"] = err[-1500:]
    info["audit"] = _audit(events)
    after = {p.name: p.stat().st_mtime_ns for p in tmp_ws.iterdir() if p.is_file()}
    info["files_created_or_modified"] = sorted(n for n, m in after.items() if before.get(n) != m)
    if info["audit"]["outside_workspace"]:
        print(f"WARNING: agent attempted access outside its workspace: {info['audit']['outside_workspace']}",
              flush=True)
    return info, tmp_ws


def call_agent(ws: Path, idx: int, oneshot: bool, run_dir: Path) -> dict:
    if oneshot:
        prompt = (f"Read TASK.md, program_000.py, feedback_000.md and the images in overlays_000/. "
                  f"Then write an improved program to program_{idx:03d}.py. You get exactly one attempt and no "
                  f"further feedback, so write a careful, correct program. Do not modify other files.")
    else:
        prompt = (f"Read TASK.md and history.md, then inspect the most informative previous programs, their "
                  f"feedback_XXX.md files and overlay images (overlays_XXX/). Diagnose the remaining errors and "
                  f"write a new candidate to program_{idx:03d}.py (you may start from any previous program). "
                  f"Briefly state your hypothesis in a comment at the top of the file. Do not modify other files.")
    info, tmp_ws = run_agent_sandboxed(ws, prompt, run_dir / "agent" / f"transcript_{idx:03d}.jsonl")
    try:
        out = tmp_ws / f"program_{idx:03d}.py"
        if out.exists():
            shutil.copy(out, ws / out.name)  # the only file that leaves the sandbox
        unexpected = [n for n in info["files_created_or_modified"] if n != out.name]
        if unexpected:
            info["ignored_agent_files"] = unexpected
    finally:
        shutil.rmtree(tmp_ws, ignore_errors=True)
    return info


def evaluate_and_log(ws: Path, run_dir: Path, idx: int, log: list, agent_info=None):
    prog = ws / f"program_{idx:03d}.py"
    tag = f"{run_dir.name}/program_{idx:03d}"
    if not prog.exists():
        tr = {"valid": False, "error": "agent did not write the file"}
        va = tr
        res = {"summary": tr, "per_volume": []}
    else:
        res = evaluate_program(str(prog), protocol.FEEDBACK_SPLIT, render_dir=str(ws / f"overlays_{idx:03d}"))
        tr = res["summary"]
        log_call(str(prog), protocol.FEEDBACK_SPLIT, tag, tr)
        if tr.get("valid"):
            va_res = evaluate_program(str(prog), protocol.SELECTION_SPLIT)
            log_call(str(prog), protocol.SELECTION_SPLIT, tag, va_res["summary"])
        else:  # invalid candidates cannot be selected, so val is not touched
            va_res = {"summary": {"valid": False, "error": "not evaluated: invalid on train"}}
        va = va_res["summary"]
        (run_dir / "eval").mkdir(exist_ok=True)
        (run_dir / "eval" / f"train_{idx:03d}.json").write_text(json.dumps(res, indent=1, default=float))
        if "per_volume" in va_res:
            (run_dir / "eval" / f"val_{idx:03d}.json").write_text(json.dumps(va_res, indent=1, default=float))
    (ws / f"feedback_{idx:03d}.md").write_text(fmt_feedback(idx, res))
    log.append({"idx": idx, "train": tr, "val": va, "agent": agent_info})
    (ws / "history.md").write_text(history_md(log))
    (run_dir / "log.json").write_text(json.dumps(log, indent=1, default=float))
    d = tr.get("mean_f1@0.5", float("nan")); v = va.get("mean_f1@0.5", float("nan"))
    print(f"[{run_dir.name}] program_{idx:03d}: valid={tr.get('valid')} train F1={d:.4f} val F1={v:.4f} "
          f"cost=${(agent_info or {}).get('cost_usd') or 0:.3f}", flush=True)


def prepare_start(run_dir: Path, start_program: Path) -> list:
    """Create the workspace and evaluate candidate 0 (the start program). Returns the log."""
    ws = run_dir / "workspace"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    ws.mkdir(parents=True)
    shutil.copy(ROOT / "src" / "TASK_TEMPLATE.md", ws / "TASK.md")
    shutil.copy(start_program, ws / "program_000.py")
    log: list = []
    evaluate_and_log(ws, run_dir, 0, log)
    return log


def copy_start(src_run: Path, run_dir: Path) -> list:
    """Reuse an already evaluated start (candidate 0) instead of re-evaluating it (identical inputs)."""
    if run_dir.exists():
        shutil.rmtree(run_dir)
    ws = run_dir / "workspace"
    ws.mkdir(parents=True)
    for f in ("TASK.md", "program_000.py", "feedback_000.md", "history.md"):
        shutil.copy(src_run / "workspace" / f, ws / f)
    shutil.copytree(src_run / "workspace" / "overlays_000", ws / "overlays_000")
    if (src_run / "eval").exists():
        shutil.copytree(src_run / "eval", run_dir / "eval")
    log = json.loads((src_run / "log.json").read_text())[:1]
    (run_dir / "log.json").write_text(json.dumps(log, indent=1, default=float))
    return log


def run(run_dir: Path, budget: int, oneshot: bool, start_program: Path, select_start: bool = True,
        start_from: Path | None = None):
    """One run. Candidate 0 = start program (not an agent candidate, not counted in the budget).
    select_start=False excludes candidate 0 from selection (used for C, whose output must be the agent's program).
    start_from: an existing run directory whose evaluated candidate 0 is reused."""
    assert budget <= protocol.BUDGET, f"budget {budget} exceeds the protocol budget {protocol.BUDGET}"
    ws = run_dir / "workspace"
    log = copy_start(start_from, run_dir) if start_from else prepare_start(run_dir, start_program)
    n_rounds = 1 if oneshot else budget
    for idx in range(1, n_rounds + 1):
        info = call_agent(ws, idx, oneshot, run_dir)
        evaluate_and_log(ws, run_dir, idx, log, info)
    pool = log if select_start else log[1:]
    try:
        best = protocol.select(pool)
        sel = {"selected_idx": best["idx"], "selected_program": str(ws / f"program_{best['idx']:03d}.py")}
    except ValueError:
        sel = {"selected_idx": None, "selected_program": None}
    summary = {**sel, "n_candidates": len(log) - 1,
               "n_failed_candidates": sum(1 for e in log[1:] if not e["train"].get("valid")),
               "selection_rule": "val mean F1@0.5; ties: fewer damaged, lower index",
               "total_cost_usd": sum((e["agent"] or {}).get("cost_usd") or 0 for e in log)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--budget", type=int, default=protocol.BUDGET)
    ap.add_argument("--oneshot", action="store_true")
    ap.add_argument("--start", default=str(ROOT / "programs" / "A_identity.py"))
    a = ap.parse_args()
    run(ROOT / "runs" / a.name, a.budget, a.oneshot, Path(a.start))
