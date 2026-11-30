import json

import run_oneshot


def test_c_single_is_first_call_and_c10_is_best_on_val(monkeypatch, tmp_path):
    """C = k00 as is; C10 = best of the K calls on val (ties: fewer damaged, lower index); invalid ones skipped."""
    monkeypatch.setattr(run_oneshot, "ROOT", tmp_path)
    monkeypatch.setattr(run_oneshot, "prepare_start", lambda d, s: d.mkdir(parents=True))
    val = {"k00": (0.50, 0), "k01": (0.80, 2), "k02": (0.80, 1), "k03": (0.95, 0)}

    def fake_run(run_dir, budget, oneshot, start, select_start, start_from):
        assert budget == 1 and oneshot and not select_start and start_from.name == "start"
        f1, dmg = val[run_dir.name]
        ok = run_dir.name != "k03"  # k03 crashed on a train volume -> invalid, even though its val would be best
        e = {"idx": 1, "agent": {"cost_usd": 0.1},
             "train": {"valid": ok},
             "val": {"valid": ok, "mean_f1@0.5": f1, "sum_damaged": dmg} if ok else {"valid": False}}
        run_dir.mkdir(parents=True)
        (run_dir / "log.json").write_text(json.dumps([{"idx": 0}, e]))

    monkeypatch.setattr(run_oneshot, "run", fake_run)
    s = run_oneshot.run_seed(0, 4, 2, tmp_path / "A.py")
    assert s["C_single"]["run"] == "k00"
    assert s["C10_bestof"]["run"] == "k02"
    assert json.loads((tmp_path / "runs" / "C_s0" / "summary.json").read_text())["k"] == 4
