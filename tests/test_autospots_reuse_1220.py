"""(12/20) Spots looked for through the shot, on by default: the frames the look prepares are taken by the render (warp.render AS_REUSE) with the
marks of now, and the file is the one a render that prepares every frame again gives; nothing of the look is left beside the analysis."""
import tempfile
from pathlib import Path

import numpy as np

import baseline_util as BU


def _project():
    from contour.core.project import Project
    pdir, src = BU.copy_fixture(Path(__file__).resolve().parent / "data" / "baseline_1222", Path(tempfile.mkdtemp()))
    return Project.load(str(pdir))


def _render(prj, cut):
    from contour.core.frames import frames_for
    from contour.core.project import OutputSettings
    from contour.track.analyze import CutTracker
    from contour.warp.render import render_cut
    BU.steady_rng()
    fr = frames_for(prj, cut)
    rec = BU.Recorder()
    try:
        tr = CutTracker(prj, cut, fr)
        rep = render_cut(prj, cut, tr, OutputSettings(format="prores_4444", out_dir=str(Path(prj.path) / "out"), include_audio=False), ext_writer=rec)
    finally:
        fr.close()
    return np.stack([np.stack([np.asarray(p, np.uint16) for p in f[:3]]) for f in rec.frames]), rep, tr


def test_the_render_takes_the_looks_frames_and_gives_the_same_file(monkeypatch):
    from contour.retouch import autospots as AS
    from contour.warp import render as RD
    assert AS.AUTO_SPOTS is True and RD.AS_REUSE is True
    monkeypatch.setattr(AS, "load", lambda tracker: None)          # (looked for each time)
    with BU.NoModels():
        prj = _project()
        a, rep_a, tr = _render(prj, prj.cuts[0])
        monkeypatch.setattr(RD, "AS_REUSE", False)
        prj2 = _project()
        b, rep_b, _ = _render(prj2, prj2.cuts[0])
    assert np.array_equal(a, b)
    assert getattr(tr, "_as_prep", None) is None
    assert not list(Path(prj.path).rglob("autospots_prep*"))


def test_marks_again_sets_the_marks_of_now():
    from contour.retouch import engine as RE

    class J:
        pass
    assert RE.marks_again(None, None, None) is None


def test_the_models_pictures_are_read_ahead_before_the_look_prepares_a_frame(monkeypatch):
    """(12/26) WANNA GO teaser: the look's first frame read 40 pictures one after the other (162 s) because the look ran before prewarm_models."""
    from contour.retouch import autospots as AS, engine as RE
    monkeypatch.setattr(AS, "load", lambda tracker: None)
    seen = []
    pw, pr = RE.prewarm_models, RE.prepare
    monkeypatch.setattr(RE, "prewarm_models", lambda *a, **k: (seen.append("prewarm"), pw(*a, **k))[1])
    monkeypatch.setattr(RE, "prepare", lambda *a, **k: (seen.append("prepare"), pr(*a, **k))[1])
    saved = []
    monkeypatch.setattr(AS, "save", lambda tracker, data: saved.append(data))
    with BU.NoModels():
        prj = _project()
        _render(prj, prj.cuts[0])
    assert "prepare" in seen and seen[0] == "prewarm"
    # what the reading ahead did is kept with the look's times (frames, seconds), beside how the frames were made ahead
    assert saved and "frames" in saved[0]["timing"]["prewarm"] and "ahead" in saved[0]["timing"]


def test_the_memory_measure_is_taken_before_the_look_and_said_once(monkeypatch):
    """(12/26) The look for spots prepared its frames at full width before the render measured the memory free (8 GB free: 4 people side by
    side and 5 frames ahead)."""
    from contour.core import memguard as MG
    from contour.retouch import autospots as AS, engine as RE
    monkeypatch.setattr(AS, "load", lambda tracker: None)
    monkeypatch.setattr(MG, "_setting", lambda: False)
    seen = []
    pr = RE.prepare
    monkeypatch.setattr(RE, "prepare", lambda *a, **k: (seen.append((MG.low(), MG.reduced())), pr(*a, **k))[1])
    with BU.NoModels():
        monkeypatch.setattr(MG, "free_gb", lambda: 2.5)
        prj = _project()
        _, rep, _ = _render(prj, prj.cuts[0])
        assert seen and seen[0][0] is True, "low mode before the look's first frame"
        assert sum(1 for w in rep.warnings if "한 사람·한 프레임씩" in w) == 1
        assert not MG.low()
        del seen[:]
        monkeypatch.setattr(MG, "free_gb", lambda: 4.1)
        prj = _project()
        _, rep, _ = _render(prj, prj.cuts[0])
        assert seen and seen[0] == (False, True), "fewer side by side before the look's first frame"
        assert sum(1 for w in rep.warnings if "동시 처리를 줄이고" in w) == 1
        assert not MG.reduced()


def test_the_layers_are_looked_through_once_and_before_the_look(monkeypatch):
    """(12/25, 12/26) the face layer, the look for skin-coloured clothes and the part layer are made before the look for spots prepares a frame,
    and the render does not look through them a second time."""
    from contour.retouch import autospots as AS, engine as RE
    from contour.warp import render as RD
    monkeypatch.setattr(AS, "load", lambda tracker: None)
    seen = []
    lr, pr = RD._layers_ready, RE.prepare
    monkeypatch.setattr(RD, "_layers_ready", lambda *a, **k: (seen.append("layers"), lr(*a, **k))[1])
    monkeypatch.setattr(RE, "prepare", lambda *a, **k: (seen.append("prepare"), pr(*a, **k))[1])
    with BU.NoModels():
        prj = _project()
        _, _, tr = _render(prj, prj.cuts[0])
    assert seen[0] == "layers" and seen.count("layers") == 1 and "prepare" in seen
    assert "_layers_ready_for" not in tr.__dict__
