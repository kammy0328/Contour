"""12/07 (지시서 §1 렌더 설정 격리): a queue item is rendered in a process of its own (warp/renderworker.py). Opening, editing and
looking at another cut while it renders (its constants applied in the app: engine.use_consts) changes nothing of the file, and the
render's end leaves the app's constants as the viewer's cut has them.

Before (in the app's own process, b5670e2): cut A with SKIN_CHROMA 0 rendered while the viewer switched between cut B's 0.9 and
none read 0.3 and 0.9 by turns (2 of 6 frames of the fixture different, tools: /tmp/repro_iso.py in the report)."""
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import baseline_util as BU
from contour.core.project import OutputSettings, Project
from contour.retouch import engine as E
from contour.warp import renderworker as RW

HERE = Path(__file__).resolve().parent
A_CONSTS = {"SKIN_CHROMA": 0.0, "GRAIN_SIGMA": 3.0}
B_CONSTS = {"SKIN_CHROMA": 0.9, "GRAIN_SIGMA": 0.3}


@pytest.fixture
def proj(tmp_path, monkeypatch):
    pdir, src = BU.copy_fixture(HERE / "data" / "baseline_1222", tmp_path)
    prj = Project.load(str(pdir))
    prj.cuts[0].engine_const = dict(A_CONSTS)
    prj.save()
    monkeypatch.setenv("PYTHONPATH", str(HERE))       # (the child finds baseline_util for its setup)
    return prj


def _spec(prj, out_dir, **kw):
    out = OutputSettings(format="prores_4444", out_dir=str(out_dir), include_audio=False)
    d = dict(kind="cut", project=prj.path, cut=prj.cuts[0].id, output=out.to_dict() if hasattr(out, "to_dict") else vars(out),
             qa=False, setup="baseline_util:worker_setup")
    d.update(kw)
    return d


def _md5s(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "framemd5", "-"], capture_output=True, text=True)
    return [l.split(",")[-1].strip() for l in r.stdout.splitlines() if l and not l.startswith("#")]


def test_render_in_its_own_process_ignores_the_viewer(proj, tmp_path):
    E.use_consts({})
    try:
        with BU.NoModels():
            BU.steady_rng()
            solo = RW.run_job(_spec(proj, tmp_path / "solo"), lambda *a: None, lambda: False)    # the app's own process, nobody else
        stop = [False]

        def viewer():                       # cut B opened, edited and looked at again and again while A renders
            k = 0
            while not stop[0]:
                E.use_consts(B_CONSTS if k % 2 == 0 else {})
                k += 1
                time.sleep(0.003)
        th = threading.Thread(target=viewer)
        th.start()
        seen, shown = [], []
        try:
            busy = RW.run(_spec(proj, tmp_path / "busy"), lambda f, m="": seen.append(f), lambda: False, lambda t, rgb: shown.append(t))
        finally:
            stop[0] = True
            th.join()
        E.use_consts(B_CONSTS)
        again = RW.run(_spec(proj, tmp_path / "again"), lambda *a: None, lambda: False)
        assert E.APPLIED == B_CONSTS, "the render's end leaves the viewer's cut's constants"
        a, b, c = _md5s(solo.out_path), _md5s(busy.out_path), _md5s(again.out_path)
        assert len(a) == 6 and a == b == c
        assert seen and max(seen) <= 1.0 and type(busy).__name__ == "RenderReport" and busy.frames == 6
    finally:
        E.use_consts({})


def test_constants_of_the_viewer_do_not_reach_the_child(proj, tmp_path, monkeypatch):
    E.use_consts(B_CONSTS)                  # (CONTOUR_ENGINE_CONST now holds B's: a child started with it would take them as its own)
    try:
        env = RW._child_env()
        assert "SKIN_CHROMA" not in env.get("CONTOUR_ENGINE_CONST", "")
    finally:
        E.use_consts({})


def test_cancel_and_failure(proj, tmp_path):
    rep = RW.run(_spec(proj, tmp_path / "c"), lambda *a: None, lambda: True)
    assert rep.cancelled, "reported as cancelled (the queue's 취소됨), as in the app's own process"
    assert not list((tmp_path / "c").glob("*.mov")), "a cancelled render leaves no file"
    with pytest.raises(RuntimeError, match="컷을 찾을 수 없습니다"):
        RW.run(_spec(proj, tmp_path / "f", cut="nope"), lambda *a: None, lambda: False)


def test_timeline_job_and_report(monkeypatch):
    from contour.warp import tlrender as TL
    got = {}
    monkeypatch.setattr(Project, "load", staticmethod(lambda p: "prj"))
    monkeypatch.setattr(TL, "render_timeline", lambda prj, exp, progress, cancel: got.update(prj=prj, exp=exp) or TL.TimelineReport(paths=["a.mov"], frames=9))
    rep = RW.run_job(dict(kind="timeline", project="x", export={"mode": "each"}), lambda *a: None, lambda: False)
    assert got["prj"] == "prj" and got["exp"].mode == "each"
    back = RW.report_from(json.loads(json.dumps(RW._report_dict(rep))))
    assert isinstance(back, TL.TimelineReport) and back.paths == ["a.mov"] and back.frames == 9


def test_in_process_switch(monkeypatch):
    monkeypatch.setenv(RW.IN_PROCESS_ENV, "1")
    assert not RW.wanted()
    monkeypatch.delenv(RW.IN_PROCESS_ENV)
    assert RW.wanted()


def test_the_report_has_its_stages_1207(proj, tmp_path):
    """(지시서 §4-4) the render's report: seconds in decode, prepare, apply, warp, encode (and steady when on), the child's start and memory"""
    rep = RW.run(_spec(proj, tmp_path / "st"), lambda *a: None, lambda: False)
    st = rep.stages
    for k in ("decode", "prepare", "apply", "warp", "encode", "start"):
        assert k in st and st[k]["seconds"] >= 0, (k, st)
    assert st["decode"]["count"] == 6 and st["encode"]["count"] == 6
    assert rep.memory.get("peak_mb", 0) > 0
