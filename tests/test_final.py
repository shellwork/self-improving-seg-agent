import json

import numpy as np
import pytest

import final
import protocol


def fake_scores(means, n_prog=None, n_vol=20, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.9, n_vol)
    out = {}
    for m, d in means.items():
        k = (n_prog or {}).get(m, 1)
        f1 = np.clip(base[None] + d + rng.normal(0, 0.01, (k, n_vol)), 0, 1)
        pv = {key: np.zeros((k, n_vol)) for key in final.REPORT_KEYS}
        pv["f1@0.5"] = f1
        out[m] = {"per_volume": pv, "failures": 0}
    return out


def test_bootstrap_detects_clear_difference(monkeypatch):
    monkeypatch.setattr(protocol, "N_BOOT", 500)
    s = fake_scores({"A": 0.0, "B": 0.0, "C": 0.05, "C10": 0.12, "D": 0.15}, n_prog={"C": 3, "C10": 3, "D": 3})
    b = final.bootstrap(s)
    assert b["D-C"]["ci95"][0] > 0
    assert b["C10-C"]["ci95"][0] > 0 and "D-C10" in b
    assert b["B-A"]["ci95"][0] < 0 < b["B-A"]["ci95"][1]
    assert "D-C (primary)" in final.report("test", s, b)


def test_final_requires_all_methods_and_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(protocol, "MANIFEST_FILE", tmp_path / "final_methods.json")
    monkeypatch.setattr(protocol, "FROZEN_FILE", tmp_path / "frozen.json")
    monkeypatch.setattr(protocol, "FINAL_LOCK", tmp_path / "final_test.lock")
    monkeypatch.setattr(final, "protocol_state", lambda: {"splits_sha256": "x"})
    (tmp_path / "final_methods.json").write_text(json.dumps({"A": []}))
    (tmp_path / "frozen.json").write_text(json.dumps({"protocol": {"splits_sha256": "x"}}))
    with pytest.raises(SystemExit, match="not frozen"):
        final.run(["test"], final=True)
    (tmp_path / "final_test.lock").write_text("{}")
    with pytest.raises(SystemExit, match="already happened"):
        final.freeze("A", [])
