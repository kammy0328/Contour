"""12/07 (APPLY_ROI_BODY): a person with 몸 피부 매끈하게 / 몸 잡티 is worked on their own piece of the picture (the piece
holds their whole body area and the reach of its stages), not on the whole frame: the file is the same, number for
number. Also a person seen without a face (the drawn close-up of tests/body_util.py)."""
import numpy as np
import pytest

import body_util as B
from contour.retouch import engine as E


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    d = tmp_path_factory.mktemp("bodypieces")
    mp = pytest.MonkeyPatch()
    (d / "home").mkdir()
    mp.setenv("HOME", str(d / "home"))
    mp.setenv("USERPROFILE", str(d / "home"))
    import contour.core.settings as S
    S._settings = None
    try:
        prj, cut = B.make_project(d)
    finally:
        mp.undo()
        S._settings = None
    return prj, cut


@pytest.fixture
def body(scene, monkeypatch):
    from contour.core import frames as FR
    prj, cut = scene
    FR.pool().clear()
    B.truth_parser(monkeypatch)
    for p in cut.persons:
        pp = B.body_on(cut, p.id)
        pp.body_marks = []
        pp.amounts["skin"].base = 0.0
    fr, tr = B.open_cut(prj, cut)
    yield cut, tr
    fr.close()


def _planes(t, sub):
    f = B.frame(t).astype(np.float32) / 255.0
    Y, Cb, Cr = E.rgb_to_ycc(f)
    q = lambda a, o: np.clip(np.rint(a * 876 + o), 0, 1023).astype(np.uint16)
    Cb_, Cr_ = Cb, Cr
    if sub:
        h, w = Y.shape
        Cb_ = Cb.reshape(h // 2, 2, w // 2, 2).mean((1, 3))
        Cr_ = Cr.reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    return [q(Y, 64), np.clip(np.rint(Cb_ * 896 + 512), 0, 1023).astype(np.uint16), np.clip(np.rint(Cr_ * 896 + 512), 0, 1023).astype(np.uint16)]


@pytest.mark.parametrize("sub", [False, True])
def test_body_person_on_their_piece_renders_as_the_whole_frame(body, monkeypatch, sub):
    cut, tr = body
    B.body_on(cut, 0, skin=80.0, blemish=90.0, size=B.SPOT_SIZE)
    monkeypatch.setattr(E, "APPLY_ROI_COVER", 100.0)        # the drawn close-up's body is most of its small picture
    for t in (1, 2):
        rf = E.prepare(cut, tr, t, {})
        assert rf is not None and rf.jobs
        planes = _planes(t, sub)
        boxes = E.roi_pieces(planes, rf, 1.0)
        assert boxes is not None, [E.roi_job_ok(j, why=True) for j in rf.jobs]
        H, W = planes[0].shape
        assert all((b[2] - b[0]) * (b[3] - b[1]) < W * H for b in boxes)
        pf = "yuv420p10le" if sub else "yuv444p10le"
        whole = E.apply_planes([p.copy() for p in planes], (2, 2) if sub else (1, 1), 1023, pf, rf, 1.0, _roi=False)
        piece = E.apply_planes([p.copy() for p in planes], (2, 2) if sub else (1, 1), 1023, pf, rf, 1.0)
        assert any(not np.array_equal(a, b) for a, b in zip(whole, planes)), "the body retouch changes the frame"
        for a, b in zip(whole, piece):
            assert np.array_equal(a, b), int(np.abs(a.astype(np.int32) - b).max())


def test_off_switch(body, monkeypatch):
    cut, tr = body
    B.body_on(cut, 0, skin=80.0, blemish=90.0, size=B.SPOT_SIZE)
    monkeypatch.setattr(E, "APPLY_ROI_COVER", 100.0)
    monkeypatch.setattr(E, "APPLY_ROI_BODY", False)
    rf = E.prepare(cut, tr, 1, {})
    assert E.roi_pieces(_planes(1, False), rf, 1.0) is None
