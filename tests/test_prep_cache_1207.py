"""12/07 (지시서 §2 준비 캐시): a damaged saved frame is prepared again instead of stopping the render; a folder is published whole (a failed or
cancelled save leaves the one before readable); the key follows every file the prepared frames come from (the part layer among them), the
settings and models, the source and the engine's code, not the app's version; the same source skips the picture comparison, black frames of a
replaced source are not 'another shot'."""
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

import baseline_util as BU
from contour.core import perf
from contour.retouch import prepcache as PC


def _project():
    from contour.core.project import Project
    pdir, src = BU.copy_fixture(Path(__file__).resolve().parent / "data" / "baseline_1222", Path(tempfile.mkdtemp()))
    return Project.load(str(pdir))


@pytest.fixture
def keep(monkeypatch):
    from contour.core.settings import settings
    monkeypatch.setattr(perf, "free_gb", lambda *a, **k: 64.0)
    monkeypatch.setattr(PC, "MIN_FREE_GB", 0.0)
    monkeypatch.delenv("CONTOUR_PREP_CACHE", raising=False)
    monkeypatch.setattr(settings(), "keep_analysis", True)


def _render(prj, cut):
    from contour.core.frames import frames_for
    from contour.core.project import OutputSettings
    from contour.track.analyze import CutTracker
    from contour.warp.render import render_cut
    BU.steady_rng()
    fr = frames_for(prj, cut)
    rec = BU.Recorder()
    try:
        rep = render_cut(prj, cut, CutTracker(prj, cut, fr), OutputSettings(format="prores_4444", out_dir=str(Path(prj.path) / "out"),
                                                                              include_audio=False), ext_writer=rec)
    finally:
        fr.close()
    return np.stack([np.stack([np.asarray(p, np.uint16) for p in f[:3]]) for f in rec.frames]), rep


def test_a_damaged_frame_is_prepared_again(keep):
    prj = _project()
    cut = prj.cuts[0]
    a, b = cut.work_range
    with BU.NoModels():
        base, _ = _render(prj, cut)                               # (saves the analysis)
        r, _ = PC.for_project_render(prj, cut, a, b)
        assert r is not None
        f = Path(PC._fpath(r.d, a + 2))
        f.write_bytes(f.read_bytes()[:len(f.read_bytes()) // 3])    # cut short
        Path(PC._fpath(r.d, a + 4)).write_bytes(b"not zlib at all")
        again, rep = _render(prj, cut)
    assert np.array_equal(base, again)
    assert any("손상" in w_ and str(a + 2) in w_ and str(a + 4) in w_ for w_ in rep.warnings), rep.warnings
    assert "저장된 분석 %d/%d" % (b - a - 2, b - a) in rep.accel


def test_a_failed_save_leaves_the_folder_before(keep):
    prj = _project()
    cut = prj.cuts[0]
    a, b = cut.work_range
    with BU.NoModels():
        _render(prj, cut)
    r, _ = PC.for_project_render(prj, cut, a, b)
    d = r.d
    w = PC.Writer(d, dict(r.meta))
    w.put(a, None)
    assert w.close(ok=False)["published"] is False                 # cancelled half way
    assert not os.path.exists(d + PC.STAGE) and PC.for_project_render(prj, cut, a, b)[0] is not None
    w = PC.Writer(d, dict(r.meta))
    for t in range(a, b):
        w.put(t, None)
    assert w.close(ok=True)["published"] is True and PC.Reader.open(os.path.dirname(d), cut, a, b)[0].get(a) == (True, None)


def test_the_part_layer_and_settings_are_in_the_key(keep, monkeypatch):
    prj = _project()
    cut = prj.cuts[0]
    s0 = PC.analysis_sig(prj, cut)
    parts = prj.cache_dir(cut) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    (parts / "state.json").write_text('{"model": "sam31"}', encoding="utf-8")
    s1 = PC.analysis_sig(prj, cut)
    assert s1 != s0, "a part layer made"
    (parts / "state.json").write_text('{"model": "student"}', encoding="utf-8")
    assert PC.analysis_sig(prj, cut) != s1, "the part layer made again by another model"
    np.savez(str(parts / "000003.npz"), m0=np.zeros(3, np.uint8))
    s2 = PC.analysis_sig(prj, cut)
    from contour.core.settings import settings
    monkeypatch.setattr(settings(), "part_model", "student" if settings().part_model != "student" else "auto")
    assert PC.analysis_sig(prj, cut) != s2, "the part model setting"
    monkeypatch.undo()
    (prj.cut_dir(cut) / "prep_cache").mkdir(exist_ok=True)
    (prj.cut_dir(cut) / "prep_cache" / "x.json").write_text("{}")
    (prj.cut_dir(cut) / "prescan.json").write_text("{}")
    assert PC.analysis_sig(prj, cut) == s2, "what the frames are not made from"
    old = cut.info.offset
    cut.info.offset = int(old or 0) + 5
    assert PC.analysis_sig(prj, cut) != s2, "where the cut starts in the source"
    cut.info.offset = old


def test_the_engine_not_the_app_version_and_the_same_source_skips_the_look(keep, monkeypatch):
    prj = _project()
    cut = prj.cuts[0]
    a, b = cut.work_range
    with BU.NoModels():
        _render(prj, cut)
    looked = []
    real = PC.look
    monkeypatch.setattr(PC, "look", lambda *a_: looked.append(1) or real(*a_))
    monkeypatch.setattr(PC, "_app_version", lambda: "9.9.9")
    assert PC.for_project_render(prj, cut, a, b)[0] is not None and looked == []
    monkeypatch.setattr(PC, "source_sig", lambda c: "replaced")       # a graded copy put in the source's place: compared as before
    assert PC.for_project_render(prj, cut, a, b)[0] is not None and looked == [1]


def test_black_frames_of_the_same_shot_are_the_same_picture():
    rng = np.random.default_rng(0)
    out = rng.standard_normal((3, 160 * 90)).astype(np.float32)
    pic = rng.integers(40, 200, (3, 180, 320, 3)).astype(np.uint8)
    blk_o = out.copy()
    blk_o[1] = rng.standard_normal(160 * 90).astype(np.float32)        # the black frame's outline: its noise, normalised
    blk_p = pic.copy()
    blk_p[1] = 2
    other_o = blk_o.copy()
    other_o[1] = rng.standard_normal(160 * 90).astype(np.float32)
    assert PC.same_picture((blk_o, blk_p), (other_o, blk_p))[0]
    lit = blk_p.copy()
    lit[1] = 120                                                       # not black on the new one: another picture there
    assert not PC.same_picture((blk_o, blk_p), (other_o, lit))[0]


def test_the_models_pictures_are_read_after_the_saved_analysis_is_looked_for(keep, monkeypatch):
    """(지시서 §4-3) the skin colour models' pictures are read ahead after the saved analysis is looked for, and not at all when it is complete;
    the file is the same either way."""
    from contour.retouch import engine as RE
    from contour.retouch import autospots as AS
    monkeypatch.setattr(AS, "AUTO_SPOTS", False)     # (12/20: with it on, the frames its look prepared are taken and nothing is read ahead)
    prj = _project()
    cut = prj.cuts[0]
    order = []
    real_pw, real_for = RE.prewarm_models, PC.for_project_render
    monkeypatch.setattr(RE, "prewarm_models", lambda *a, **k: order.append("prewarm") or real_pw(*a, **k))
    monkeypatch.setattr(PC, "for_project_render", lambda *a, **k: order.append("cache") or real_for(*a, **k))
    with BU.NoModels():
        first, rep1 = _render(prj, cut)
        assert order == ["cache", "prewarm"]
        order.clear()
        again, rep2 = _render(prj, cut)
    assert order == ["cache"] and rep2.prewarm.get("skipped") == "saved analysis"
    assert np.array_equal(first, again)
