import multiprocessing as mp

import pytest

import evaluator
import protocol
from conftest import ROOT, has_data

GOOD = "import numpy as np\nPARAMS = {}\ndef refine_segmentation(image, cache, spacing):\n    return cache['masks_init']\n"


@pytest.mark.parametrize("src", [
    "import os\ndef refine_segmentation(image, cache, spacing):\n    return 0\n",
    "import numpy as np\ndef refine_segmentation(image, cache, spacing):\n    return np.load('x.npz')\n",
    "def refine_segmentation(image, cache, spacing):\n    return open('x').read()\n",
    "import numpy as np\ndef refine_segmentation(image, cache, spacing):\n    return np.__dict__\n",
    "import warnings\ndef refine_segmentation(image, cache, spacing):\n    return warnings.sys\n",
    "def f():\n    return 0\n",
])
def test_static_check_rejects(src):
    with pytest.raises(evaluator.ProgramRejected):
        evaluator.static_check(src)


def test_static_check_accepts_baselines():
    for p in ["A_identity.py", "B_human.py"]:
        evaluator.static_check((ROOT / "programs" / p).read_text())
    evaluator.static_check(GOOD)


def _try_read(q):
    import sandbox
    sandbox.restrict_process(forbidden_roots=[str(ROOT)])
    try:
        (ROOT / "splits.json").read_text()
        q.put("read")
    except PermissionError:
        q.put("denied")


def test_sandbox_blocks_project_files():
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_try_read, args=(q,))
    p.start()
    p.join(30)
    assert q.get(timeout=5) == "denied"


@pytest.mark.skipif(not has_data(), reason="needs data/vols/smoke and its cache")
def test_invalid_candidate_and_fallback(tmp_path):
    crash = tmp_path / "crash.py"
    crash.write_text("PARAMS = {}\ndef refine_segmentation(image, cache, spacing):\n    raise RuntimeError('boom')\n")
    dev = evaluator.evaluate_program(str(crash), "smoke")
    assert dev["summary"]["valid"] is False and dev["summary"]["n_failed"] == 1
    fin = evaluator.evaluate_program(str(crash), "smoke", fallback=True)
    ident = evaluator.evaluate_program(str(ROOT / "programs" / "A_identity.py"), "smoke")
    assert fin["summary"]["valid"] is True and fin["summary"]["n_failed"] == 1
    assert fin["summary"]["mean_f1@0.5"] == ident["summary"]["mean_f1@0.5"]  # fell back to the initial masks
    assert ident["summary"]["sum_damaged"] == 0 and ident["summary"]["sum_fixed"] == 0


def test_split_guards(monkeypatch):
    import sys
    for argv in (["evaluator.py", "x.py", "--split", "val"], ["evaluator.py", "x.py", "--split", "test"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            evaluator.main()
    assert protocol.SELECTION_SPLIT == "val" and protocol.PRIMARY_SPLIT == "test"


@pytest.mark.skipif(not has_data(), reason="needs data/vols/smoke and its cache")
def test_cpu_time_limit(tmp_path):
    """The limit is on CPU time (load-independent): a busy loop is stopped and reported as a timeout."""
    busy = tmp_path / "busy.py"
    busy.write_text("PARAMS = {}\ndef refine_segmentation(image, cache, spacing):\n    x = 0\n"
                    "    while True:\n        x += 1\n")
    status, msg, dt = evaluator.run_one(str(busy), None, "smoke", "T2_016", timeout=3)
    assert status == "err" and "CPU time" in msg
    ok = tmp_path / "ok.py"
    ok.write_text(GOOD)
    status, out, dt = evaluator.run_one(str(ok), None, "smoke", "T2_016", timeout=3)
    assert status == "ok" and dt < 3


def test_workers_single_threaded():
    import os
    assert os.environ.get("OMP_NUM_THREADS") == "1"
