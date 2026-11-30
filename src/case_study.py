"""Case-study report for an agent run (read-only: it never changes a run).

  python case_study.py ../runs/D_s0                         # D run: round-by-round report
  python case_study.py ../runs/C_s0                         # C seed: the K one-shot programs side by side
  python case_study.py ../runs/D_s0 --render F48_141 --rounds 0 3 6 9
        re-runs the chosen programs (sandboxed, deterministic) on a train volume and draws before/after overlays

Output: results/case_<run>/ (not tracked by git)
  report.md          per round: train/val F1, fixed/damaged, error counts, cost, which images the agent opened,
                     the agent's stated hypothesis and its final summary; the volumes that changed most
  diffs/             unified diff of every program against its most similar earlier program (the likely base)
  overlays/          rendered before/after views (only with --render)

Held-out data: val scores are listed (they were logged during the run but never shown to the agent).
Rendering is allowed on train only, unless --allow-heldout is given; test is refused until the final run
has happened (results/final_test.lock exists).
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path

import protocol

ROOT = protocol.ROOT


def hypothesis(src: str) -> str:
    """Leading docstring or comment block of a program (where the agent states its hypothesis)."""
    m = re.match(r'\s*("""|\'\'\')(.*?)\1', src, re.S)
    if m:
        return " ".join(m.group(2).split())
    lines = []
    for ln in src.splitlines():
        if ln.startswith("#"):
            lines.append(ln.lstrip("# ").strip())
        elif lines or ln.strip():
            break
    return " ".join(lines)


def transcript_info(path: Path) -> dict:
    """Images/files the agent opened and its final summary text."""
    if not path.exists():
        return {}
    opened, final = [], ""
    for line in path.read_text().splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        content = (ev.get("message") or {}).get("content")
        if ev.get("type") == "assistant" and isinstance(content, list):
            for b in content:
                if b.get("type") == "tool_use" and b.get("name") == "Read":
                    opened.append((b.get("input") or {}).get("file_path", "").replace("/tmp/work/", ""))
        if ev.get("type") == "result":
            final = ev.get("result") or ""
    return {"opened": opened, "final": final}


def tv(e: dict):
    """(train, val) summaries of a log entry; pilot runs used the names dev / sel."""
    return e.get("train") or e.get("dev") or {}, e.get("val") or e.get("sel") or {}


def per_volume(run: Path, split: str, idx: int) -> dict:
    f = run / "eval" / f"{split}_{idx:03d}.json"
    if not f.exists() and split == "train":
        f = run / "eval" / f"dev_{idx:03d}.json"
    if not f.exists():
        return {}
    return {r["name"]: r for r in json.loads(f.read_text())["per_volume"]}


def cnt(x):
    return "-" if x is None else str(int(round(x)))


def fmt(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def report_D(run: Path, out: Path):
    log = json.loads((run / "log.json").read_text())
    summ = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    ws = run / "workspace"
    progs = {e["idx"]: (ws / f"program_{e['idx']:03d}.py").read_text() for e in log
             if (ws / f"program_{e['idx']:03d}.py").exists()}
    lines = [f"# Case study: {run.name}\n",
             f"selected candidate: {summ.get('selected_idx')}, total agent cost ${summ.get('total_cost_usd', 0):.2f}\n",
             "## Round by round\n",
             "| round | valid | train F1@0.5 | val F1@0.5 | train F1@0.75 | fixed | damaged | spurious | loose | fragment | merge | split | missed | cost $ | agent s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in log:
        (t, v), a = tv(e), e.get("agent") or {}
        g = lambda k: t.get(k)
        lines.append(f"| {e['idx']} | {'yes' if t.get('valid', True) else 'NO'} | {fmt(g('mean_f1@0.5'))} | {fmt(v.get('mean_f1@0.5'))} | "
                     f"{fmt(g('mean_f1@0.75'))} | {cnt(g('sum_fixed'))} | {cnt(g('sum_damaged'))} | {cnt(g('sum_err_spurious'))} | "
                     f"{cnt(g('sum_err_loose'))} | {cnt(g('sum_err_fragment'))} | {cnt(g('sum_err_merge_pred'))} | "
                     f"{cnt(g('sum_err_split_gt'))} | {cnt(g('sum_err_missed'))} | {fmt(a.get('cost_usd'))} | "
                     f"{fmt(a.get('agent_time_s'), 0)} |")
    (out / "diffs").mkdir(parents=True, exist_ok=True)
    lines.append("\n## What the agent saw, thought and changed\n")
    for e in log[1:]:
        k = e["idx"]
        src = progs.get(k, "")
        earlier = {j: s for j, s in progs.items() if j < k}
        base = max(earlier, key=lambda j: difflib.SequenceMatcher(None, earlier[j], src).ratio()) if earlier and src else None
        if base is not None:
            d = difflib.unified_diff(earlier[base].splitlines(), src.splitlines(),
                                     f"program_{base:03d}.py", f"program_{k:03d}.py", lineterm="")
            (out / "diffs" / f"{base:03d}_to_{k:03d}.diff").write_text("\n".join(d))
        ti = transcript_info(run / "agent" / f"transcript_{k:03d}.jsonl")
        imgs = [p for p in ti.get("opened", []) if p.endswith(".png")]
        files = [p for p in ti.get("opened", []) if not p.endswith(".png")]
        t, v = tv(e)
        lines += [f"### Round {k}  (train F1 {fmt(t.get('mean_f1@0.5'))}, val F1 {fmt(v.get('mean_f1@0.5'))})",
                  f"- likely base: program_{base:03d}.py" + (f" (diff: `diffs/{base:03d}_to_{k:03d}.diff`)" if base is not None else ""),
                  f"- files read: {', '.join(files) or '-'}",
                  f"- images opened: {', '.join(imgs) or 'none'}",
                  f"- hypothesis (from the program): {hypothesis(src)[:900] or '-'}"]
        if not t.get("valid", True):
            lines.append(f"- INVALID: {(t.get('error') or '')[:300]}")
        if ti.get("final"):
            lines.append(f"- agent's summary: {' '.join(ti['final'].split())[:900]}")
        prev = per_volume(run, "train", k - 1)
        cur = per_volume(run, "train", k)
        if prev and cur:
            delta = sorted(((cur[n]["f1@0.5"] - prev[n]["f1@0.5"], n) for n in cur if n in prev), reverse=True)
            up = [f"{n} {d:+.2f}" for d, n in delta[:3] if d > 0]
            down = [f"{n} {d:+.2f}" for d, n in delta[::-1][:3] if d < 0]
            lines.append(f"- train volumes vs round {k - 1}: improved {', '.join(up) or '-'}; worse {', '.join(down) or '-'}")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines))


def report_C(seed_dir: Path, out: Path):
    summ = json.loads((seed_dir / "summary.json").read_text()) if (seed_dir / "summary.json").exists() else {}
    lines = [f"# Case study: {seed_dir.name} (one-shot, no feedback)\n",
             f"C (single) = {summ.get('C_single', {}).get('run')}, C10 (best of K on val) = "
             f"{(summ.get('C10_bestof') or {}).get('run')}, total cost ${summ.get('total_cost_usd', 0):.2f}\n",
             "| call | valid | train F1@0.5 | val F1@0.5 | fixed | damaged | cost $ | hypothesis |", "|---|---|---|---|---|---|---|---|"]
    for k in sorted(p for p in seed_dir.glob("k*") if p.is_dir()):
        if not (k / "log.json").exists():
            continue
        e = json.loads((k / "log.json").read_text())[1:]
        if not e:
            continue
        e = e[0]
        t, v = tv(e)
        src = (k / "workspace" / "program_001.py").read_text() if (k / "workspace" / "program_001.py").exists() else ""
        lines.append(f"| {k.name} | {'yes' if t.get('valid') else 'NO'} | {fmt(t.get('mean_f1@0.5'))} | {fmt(v.get('mean_f1@0.5'))} | "
                     f"{cnt(t.get('sum_fixed'))} | {cnt(t.get('sum_damaged'))} | {fmt((e.get('agent') or {}).get('cost_usd'))} | "
                     f"{hypothesis(src)[:300].replace('|', '/')} |")
    (out / "report.md").write_text("\n".join(lines))


def render_rounds(run: Path, out: Path, volume: str, rounds: list[int], split: str, allow_heldout: bool):
    if split != protocol.FEEDBACK_SPLIT and not allow_heldout:
        raise SystemExit("rendering held-out volumes needs --allow-heldout (do it only for the report)")
    if split in protocol.TEST_SPLITS and not protocol.FINAL_LOCK.exists():
        raise SystemExit("test volumes can be inspected only after the final run")
    if volume not in protocol.split_names(split):
        raise SystemExit(f"{volume} is not in split {split}")
    from evaluator import load_volume, run_one
    from render import render
    import metrics
    image, cache, spacing, gt = load_volume(split, volume)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    for k in rounds:
        prog = run / "workspace" / f"program_{k:03d}.py"
        status, pred, _ = run_one(str(prog), None, split, volume)
        if status != "ok":
            print(f"round {k}: {pred}")
            continue
        r = metrics.evaluate(gt, pred)
        render(image, gt, pred, spacing, f"{run.name} round {k}  {volume}  F1@0.5={r['f1@0.5']:.3f}  "
               f"nGT={r['n_gt']} nPred={r['n_pred']}", out / "overlays" / f"{volume}_round{k:03d}.png")
        print(f"round {k}: F1@0.5={r['f1@0.5']:.3f} -> {out / 'overlays' / f'{volume}_round{k:03d}.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="runs/D_* (iterative) or runs/C_s* (one-shot seed directory)")
    ap.add_argument("--render", default=None, help="volume name to re-run and draw")
    ap.add_argument("--rounds", type=int, nargs="*", default=None)
    ap.add_argument("--split", default=protocol.FEEDBACK_SPLIT)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args()
    run = Path(a.run).resolve()
    out = ROOT / "results" / f"case_{run.name}"
    out.mkdir(parents=True, exist_ok=True)
    if (run / "log.json").exists():
        report_D(run, out)
    else:
        report_C(run, out)
    print("report:", out / "report.md")
    if a.render:
        rounds = a.rounds if a.rounds is not None else [0, json.loads((run / "summary.json").read_text())["selected_idx"]]
        render_rounds(run, out, a.render, rounds, a.split, a.allow_heldout)


if __name__ == "__main__":
    main()
