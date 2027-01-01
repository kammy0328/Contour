"""(12/30, 1.39.3, BEEP c024 p1) Where the face's parser is not trusted (a face half under hands, a small face with no parser at all) the
colour alone said what is neck under the jaw, and a pink hoodie of the skin's colour was neck: the neck's stages flattened its folds, up to
20 levels. There what the body's parser is sure is clothes is left out of the neck's mask (engine.NECK_CLOTH_OUT). A trusted face parser
says it alone, as before; a body parser that is only half sure, or that calls the middle of the face itself clothes, takes nothing away
(R63: a real neck in hard sun, BEEP c087, and the same picture with another matte, prep 068)."""
import numpy as np
import pytest

from contour.retouch import bodyskin as BS
from contour.retouch import engine as RE


def _face(shape=(640, 520)):
    lm = np.zeros((68, 3), np.float32)
    for i in range(17):                                   # jaw from (160,150) round the chin (260,290) to (360,150): 200 px wide
        a = np.pi * i / 16
        lm[i, :2] = (260 - 100 * np.cos(a), 150 + 140 * np.sin(a))
    lm[17:27, :2] = [(180 + 18 * k, 120) for k in range(10)]
    lm[27:, 0] = 260
    lm[27:, 1] = np.linspace(140, 260, 41)
    lm[36:42, :2] = [(205 + 6 * k, 150) for k in range(6)]
    lm[42:48, :2] = [(285 + 6 * k, 150) for k in range(6)]
    return lm, shape


def _parse(shape, trust):
    """a face parser that calls everything under the jaw neck (so that its own say takes nothing away), trusted this far"""
    one = np.ones(shape, np.float32)
    return dict(tex=one * 0, skin=one * 0, neck=one, cover=one, trust=float(trust))


def _cloth(shape):
    c = np.zeros(shape, np.float32)
    c[340:, :260] = 1.0                                   # the left half under the chin (y 290), from a quarter of a face width down: a hoodie
    return c


def _mask(cloth=None, parse=None, shape=(640, 520)):
    lm, shape = _face(shape)
    return RE.neck_mask(lm, None, None, shape, 1.0, 1.0, np.ones(shape, np.float32), None, 1.5, None, None, parse, cloth=cloth)


@pytest.mark.parametrize("parse_trust", [None, 0.0, 0.146, 0.5])
def test_clothes_are_left_out_where_the_faces_parser_is_not_trusted(parse_trust):
    shape = (640, 520)
    parse = None if parse_trust is None else _parse(shape, parse_trust)
    a, b = _mask(None, parse), _mask(_cloth(shape), parse)
    hood = np.s_[350:, :250]
    assert a[hood].max() > 0.5                            # the band lay on it
    assert b[hood].max() < 0.01                           # none of it is neck now
    rest = np.ones(shape, bool)
    rest[340:, :260] = False
    assert np.array_equal(a[rest], b[rest])               # and nothing else changed
    assert b[300:330, 200:320].max() > 0.5                # the skin right under the jaw is neck as it was


@pytest.mark.parametrize("trust", [0.9, 0.922, 1.0])
def test_a_trusted_face_parser_says_it_alone(trust):
    shape = (640, 520)
    parse = _parse(shape, trust)
    assert np.array_equal(_mask(None, parse), _mask(_cloth(shape), parse))


def test_between_the_two_the_clothes_go_by_half():
    shape = (640, 520)
    parse = _parse(shape, 0.7)
    a, b = _mask(None, parse), _mask(_cloth(shape), parse)
    q = np.s_[360:400, 200:250]
    assert a[q].min() > 0.5
    assert np.allclose(b[q], 0.5 * a[q], atol=1e-5)


def test_off_is_as_before(monkeypatch):
    shape = (640, 520)
    monkeypatch.setattr(RE, "NECK_CLOTH_OUT", None)
    assert np.array_equal(_mask(None), _mask(_cloth(shape)))
    assert RE.neck_cloth_share(None) == 0.0
    assert RE.neck_cloth(object(), 0, 0, np.zeros(shape + (3,), np.uint8), shape, None, _face()[0]) is None
    assert RE.neck_cloth_weight(np.ones(shape, np.float32), _face()[0], shape) is None


def test_on_the_region_as_on_the_whole_picture(monkeypatch):
    shape = (1300, 1500)                                  # (large enough for the mask to be made on its region: _neck_roi)
    cl = np.zeros(shape, np.float32)
    cl[340:, :260] = 1.0
    on = _mask(cl, None, shape)
    assert RE._neck_roi(_face(shape)[0], None, None, shape, 1.0, 1.0, np.ones(shape, np.float32), None, 1.5, None, None, None, None, cl) is not None
    monkeypatch.setattr(RE, "MASK_ROI", 0.0)
    whole = _mask(cl, None, shape)
    assert np.abs(on - whole).max() < 1e-5
    assert whole[350:, :250].max() < 0.01 and whole[300:330, 200:320].max() > 0.5


def test_the_share():
    assert RE.neck_cloth_share(None) == 1.0
    assert RE.neck_cloth_share({}) == 1.0
    assert RE.neck_cloth_share({"trust": 0.146}) == 1.0
    assert RE.neck_cloth_share({"trust": 0.5}) == 1.0
    assert abs(RE.neck_cloth_share({"trust": 0.7}) - 0.5) < 1e-9
    assert RE.neck_cloth_share({"trust": 0.9}) == 0.0
    assert RE.neck_cloth_share({"trust": 1.0}) == 0.0


def test_only_what_the_body_parser_is_sure_of():
    lm, shape = _face()
    raw = np.zeros(shape, np.float32)
    raw[340:, :100] = 0.6                                 # under bodyskin.NOT_SKIN's top (0.65) and over its foot: not sure enough here
    raw[340:, 100:200] = 0.8
    raw[340:, 200:300] = 0.95
    w = RE.neck_cloth_weight(raw, lm, shape)
    assert w.dtype == np.float32 and w.shape == shape
    assert w[400, 50] == 0.0 and abs(w[400, 150] - 0.5) < 1e-6 and w[400, 250] == 1.0 and w[:330].max() == 0.0
    lo, hi = RE.NECK_CLOTH_OUT[2:4]
    assert lo >= 0.65 and hi > lo                         # (the neck's own bar, above the one the body's skin goes by)


def test_a_body_parser_that_calls_the_face_clothes_is_not_believed():
    lm, shape = _face()
    L = np.round(lm[27:68, :2]).astype(np.int32)
    import cv2
    mid = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mid, cv2.convexHull(L), 1)
    ys, xs = np.nonzero(mid)
    raw = np.zeros(shape, np.float32)
    raw[340:, :] = 1.0                                    # clothes under the chin, the face left alone: believed
    assert RE.neck_cloth_weight(raw, lm, shape)[400, 250] == 1.0
    y_cut = int(np.quantile(ys, 0.8))                     # the lowest fifth of the face's middle called clothes: believed by half
    raw2 = raw.copy()
    raw2[y_cut:340, :] = 1.0
    share = float((raw2[mid > 0] > 0.5).mean())
    w = RE.neck_cloth_weight(raw2, lm, shape)
    assert 0.1 < share < 0.3 and 0.0 < w[400, 250] < 1.0
    raw3 = raw.copy()
    raw3[int(np.quantile(ys, 0.5)):340, :] = 1.0          # half of it: not at all (prep 068 t33: 0.79, and the real neck's mask was gone)
    assert RE.neck_cloth_weight(raw3, lm, shape) is None
    bad = lm.copy()
    bad[30] = np.nan
    assert RE.neck_cloth_weight(raw, bad, shape) is None


class _Tracker:
    pass


def test_the_body_parsers_clothes_for_the_neck(monkeypatch):
    shape = (200, 300)
    rgb = np.zeros(shape + (3,), np.uint8)
    own = np.zeros(shape, np.float32)
    own[20:180, 50:250] = 1.0
    lm = _face()[0].copy()
    lm[:, :2] = lm[:, :2] * 0.3 + (50, 0)                 # a face in the upper half of the person's box (its middle: y 42..78)
    seen = []

    def ownership(tracker, t, p, size, others=True):
        seen.append(("own", t, p, size, others))
        return own, None

    cloth = np.zeros((64, 64), np.uint8)
    cloth[32:, :] = 255                                   # the lower half of the person's box: clothes
    cloth[:32, :] = 60                                    # the upper half: skin to the parser

    def parsed(tracker, p, t, rgb_u8, own_):
        seen.append(("parse", p, t, rgb_u8.shape[:2]))
        return dict(box=(50, 20, 250, 180), cloth=cloth, skin=255 - cloth, hair=cloth * 0, face=cloth * 0)

    monkeypatch.setattr(BS, "ownership", ownership)
    monkeypatch.setattr(BS, "_parse_cached", parsed)
    tr = _Tracker()
    m = RE.neck_cloth(tr, 7, 2, rgb, shape, None, lm)
    assert seen == [("own", 7, 2, (300, 200), False), ("parse", 2, 7, shape)]
    assert m.shape == shape and m.dtype == np.float32
    assert m[130:170, 60:240].min() > 0.99 and m[30:80, 60:240].max() == 0.0 and m[:, :40].max() == 0.0
    # a trusted face parser: not asked for at all
    del seen[:]
    assert RE.neck_cloth(tr, 7, 2, rgb, shape, {"trust": 1.0}, lm) is None and seen == []
    # the parser calls the face itself clothes: not believed
    cloth[:] = 255
    assert RE.neck_cloth(tr, 7, 2, rgb, shape, None, lm) is None
    cloth[:32, :] = 60
    # no matte, no parser, no tracker, no face: none
    monkeypatch.setattr(BS, "ownership", lambda *a, **k: (None, None))
    assert RE.neck_cloth(tr, 7, 2, rgb, shape, None, lm) is None
    monkeypatch.setattr(BS, "ownership", ownership)
    monkeypatch.setattr(BS, "_parse_cached", lambda *a, **k: None)
    assert RE.neck_cloth(tr, 7, 2, rgb, shape, None, lm) is None
    assert RE.neck_cloth(None, 7, 2, rgb, shape, None, lm) is None
    monkeypatch.setattr(BS, "_parse_cached", parsed)
    assert RE.neck_cloth(tr, 7, 2, rgb, shape, None, None) is None
