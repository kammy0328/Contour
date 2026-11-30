"""(11/30) What a delivery was rendered with is saved with the project, so the app renders it again the same:
  - the engine's constants of a project and of a cut (Project.engine_const, Cut.engine_const): they were only ever in the renders' environment
    (CONTOUR_ENGINE_CONST, LNGSHOT BEEP BEEP); engine.use_consts puts them on for the cut rendered or looked at and gives back the rest;
  - the people out of focus of a cut analysed before track/focus.py (2611 IWALY c057): focus.late_check protects them once, saved
    (Cut.focus_checked)."""
import json
import os
from types import SimpleNamespace

import numpy as np

from contour.core.project import Cut, Person, Project
from contour.core.media import MediaInfo
from contour.retouch import engine as EN
from contour.retouch import prepcache as PCH
from contour.retouch import skin as SK
from contour.track import focus as FC


def _cut(name="c1"):
    info = MediaInfo(path="x.mov", width=64, height=48, fps_num=24, fps_den=1, frames=10)
    c = Cut(id="id_" + name, name=name, source="x.mov", info=info)
    c.persons = [Person(id=i, name=n, color="#fff", role="target") for i, n in enumerate("ABC")]
    return c


def test_saved_and_loaded(tmp_path):
    prj = Project(name="p", path=str(tmp_path / "p.dpprj"))
    c = _cut()
    prj.cuts.append(c)
    prj.save()
    d = json.loads((tmp_path / "p.dpprj" / "project.json").read_text(encoding="utf-8"))
    assert "engine_const" not in d and "engine_const" not in d["cuts"][0] and "focus_checked" not in d["cuts"][0]   # old files stay as they were
    prj.engine_const = {"MOLE_KEEP": 0.0, "SK.NOSTRIL_RX": 0.5}
    c.engine_const = {"NOSE_SHADE": [0.5, 0.14, 0.02, 0.07]}
    c.focus_checked = True
    prj.save()
    p2 = Project.load(str(tmp_path / "p.dpprj"))
    assert p2.engine_const == {"MOLE_KEEP": 0.0, "SK.NOSTRIL_RX": 0.5}
    assert p2.cuts[0].engine_const == {"NOSE_SHADE": [0.5, 0.14, 0.02, 0.07]} and p2.cuts[0].focus_checked
    assert p2.engine_consts(p2.cuts[0]) == {"MOLE_KEEP": 0.0, "SK.NOSTRIL_RX": 0.5, "NOSE_SHADE": [0.5, 0.14, 0.02, 0.07]}
    c.engine_const = {"MOLE_KEEP": 1.0}
    assert prj.engine_consts(c)["MOLE_KEEP"] == 1.0                      # the cut's over the project's


def test_use_consts_sets_and_gives_back():
    mole, nose, rx = EN.MOLE_KEEP, EN.NOSE_SHADE, SK.NOSTRIL_RX
    env = os.environ.get("CONTOUR_ENGINE_CONST")
    try:
        EN.use_consts({"MOLE_KEEP": 0.25, "NOSE_SHADE": [0.5, 0.14, 0.02, 0.07], "SK.NOSTRIL_RX": 0.31, "NOT_A_CONST": 1, "lower": 2, "use_consts": 3})
        assert EN.MOLE_KEEP == 0.25 and EN.NOSE_SHADE == (0.5, 0.14, 0.02, 0.07) and SK.NOSTRIL_RX == 0.31
        assert set(EN.APPLIED) == {"MOLE_KEEP", "NOSE_SHADE", "SK.NOSTRIL_RX"}
        assert json.loads(os.environ["CONTOUR_ENGINE_CONST"])["MOLE_KEEP"] == 0.25     # for the processes a render starts
        EN.use_consts({"MOLE_KEEP": 0.5})                                # another cut: the rest goes back
        assert EN.MOLE_KEEP == 0.5 and EN.NOSE_SHADE == nose and SK.NOSTRIL_RX == rx
        EN.use_consts({})
        assert EN.MOLE_KEEP == mole and EN.APPLIED == {}
        assert os.environ.get("CONTOUR_ENGINE_CONST") == (json.dumps(EN.ENV_CONSTS) if EN.ENV_CONSTS else None)
    finally:
        EN.use_consts({})
        if env is None:
            os.environ.pop("CONTOUR_ENGINE_CONST", None)
        else:
            os.environ["CONTOUR_ENGINE_CONST"] = env


def test_saved_analysis_keyed_by_consts():
    c = _cut()
    try:
        s0 = PCH.values_sig(c)
        EN.use_consts({"MOLE_KEEP": 0.25})
        s1 = PCH.values_sig(c)
        EN.use_consts({})
        assert s1 != s0 and PCH.values_sig(c) == s0      # (no constants: the same as before, so saved analyses stay good)
    finally:
        EN.use_consts({})


def test_render_uses_the_project_consts_and_gives_them_back(tmp_path, monkeypatch):
    from contour.warp import render as RD
    prj = Project(name="p", path=str(tmp_path / "p.dpprj"))
    c = _cut()
    prj.cuts.append(c)
    prj.engine_const = {"MOLE_KEEP": 0.125}
    c.engine_const = {"NOSE_SHADE": [0.5, 0.14, 0.02, 0.07]}
    seen = {}

    def fake(project, cut, tracker, out, progress, cancel, ext_writer, preview):
        seen.update(EN.APPLIED)
        return SimpleNamespace(accel="")
    monkeypatch.setattr(RD, "_render_cut", fake)
    EN.use_consts({"MOLE_KEEP": 0.75})           # what the viewer's cut has
    try:
        RD.render_cut(prj, c, None, c.output)
        assert seen == {"MOLE_KEEP": 0.125, "NOSE_SHADE": [0.5, 0.14, 0.02, 0.07]}
        assert EN.APPLIED == {"MOLE_KEEP": 0.75} and EN.MOLE_KEEP == 0.75
    finally:
        EN.use_consts({})


def _tracker(c):
    st = SimpleNamespace(pids=[0, 1, 2])
    px = SimpleNamespace(gray=lambda t: np.zeros((48, 64), np.uint8), sx=1.0, sy=1.0)
    return SimpleNamespace(store=st, proxy=px)


def test_late_check(monkeypatch):
    c = _cut()
    c.analyzed = True
    c.persons[2].role = "protect"              # the user's own choice
    monkeypatch.setattr(FC, "scores", lambda st, gray, sx, sy, rng: {0: [], 1: [], 2: []})
    monkeypatch.setattr(FC, "defocused", lambda sc: ({1, 2}, {}))
    assert FC.late_check(c, _tracker(c)) == [1]
    assert c.persons[1].role == "protect" and c.persons[1].hold == "defocus" and c.focus_checked
    assert c.persons[0].role == "target" and c.persons[2].hold == ""
    assert FC.late_check(c, _tracker(c)) is None                         # once
    c2 = _cut("c2")
    assert FC.late_check(c2, _tracker(c2)) is None and not c2.focus_checked   # not analysed: nothing to look at
    c3 = _cut("c3")
    c3.analyzed = True
    c3.persons[0].hold = "defocus"                                       # the analysis looked already
    assert FC.late_check(c3, _tracker(c3)) == [] and c3.focus_checked
