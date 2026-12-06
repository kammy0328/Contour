"""(12/06) A dark face is parsed on its crop brightened (CLAHE) as well, mixed by how dark it is (faceparse.DARK_CLAHE); a face of normal brightness
is parsed as before, to the bit."""
import numpy as np

from contour.track import faceparse as FP


def _crop(level):
    rng = np.random.default_rng(0)
    c = np.clip(rng.normal(level, 8, (512, 512, 3)), 0, 255).astype(np.uint8)
    return c


def test_weight_by_brightness():
    assert FP.dark_weight(_crop(150)) == 0.0
    assert FP.dark_weight(_crop(0.35 * 255)) == np.float32(0.5) or 0.4 < FP.dark_weight(_crop(0.35 * 255)) < 0.6
    assert FP.dark_weight(_crop(40)) == 1.0


def test_brighten_lifts_a_dark_crop():
    c = _crop(40)
    b = FP.brighten(c)
    assert b.shape == c.shape and b.dtype == np.uint8 and b.mean() > c.mean() + 10


class _Fake(FP.MPFaceParser):
    def __init__(self):
        self.seen = []

    def probs(self, crop):
        self.seen.append(float(crop.mean()))
        p = np.zeros((6, FP.MP_SIZE, FP.MP_SIZE), np.float32)
        p[FP.MP_FACE] = crop.mean() / 255.0
        p[FP.MP_BG] = 1 - p[FP.MP_FACE]
        return p


def _lm(cx=640.0, cy=360.0, wf=300.0):
    from baseline_util import face68
    return face68(cx, cy, wf)


def test_parse_of_a_normal_face_asks_once(monkeypatch):
    f = _Fake()
    img = np.full((720, 1280, 3), 160, np.uint8)
    f.parse(img, _lm())
    assert len(f.seen) == 1                       # no second look: the answer is the same as before


def test_parse_of_a_dark_face_mixes_the_brightened(monkeypatch):
    f = _Fake()
    img = _crop(40)
    img = np.ascontiguousarray(np.pad(img, ((104, 104), (384, 384), (0, 0)), mode="edge"))
    f.parse(img, _lm())
    assert len(f.seen) == 2 and f.seen[1] > f.seen[0]
    monkeypatch.setattr(FP, "DARK_CLAHE", None)
    f2 = _Fake()
    f2.parse(img, _lm())
    assert len(f2.seen) == 1


def test_a_backlit_face_is_not_brightened():
    c = _crop(40)
    c[:64] = 250
    c[-64:] = 250
    c[:, :64] = 250
    c[:, -64:] = 250
    assert FP.dark_weight(c) == 0.0
    c2 = _crop(40)
    c2[:64] = 70                                   # a rim a little brighter: still a dark face
    assert FP.dark_weight(c2) == 1.0


class _Worse(_Fake):
    def probs(self, crop):
        p = super().probs(crop)
        if len(self.seen) == 2:                  # the brightened crop: less face skin than the plain one
            p[FP.MP_FACE] = 0.0
            p[FP.MP_BG] = 1.0
        return p


def test_a_brightened_answer_that_sees_less_skin_is_not_taken():
    img = np.ascontiguousarray(np.pad(_crop(40), ((104, 104), (384, 384), (0, 0)), mode="edge"))
    a = _Worse().parse(img, _lm())
    FP_off = FP.DARK_CLAHE
    try:
        FP.DARK_CLAHE = None
        b = _Fake().parse(img, _lm())
    finally:
        FP.DARK_CLAHE = FP_off
    assert np.array_equal(a["skin"], b["skin"])
