"""(12/13, LNGSHOT BEEP c038, the user: "f58에서 흉터 하나가 나오는") a mole is one through the shot: the frame's own moles are kept as far as
the steadied "mole" map of the detection agrees; a spot the frames beside do not take for a mole is not given back on one frame alone."""
import types

import numpy as np

from contour.retouch import engine as E


def _job(mole):
    maps = {"dark": np.zeros((100, 100), np.uint8)}
    if mole is not None:
        maps["mole"] = mole
    return types.SimpleNamespace(det=dict(box=(0.0, 0.0, 200.0, 200.0), maps=maps))


def _rf():
    return types.SimpleNamespace(proxy_wh=(200, 200))


def test_no_mole_map_no_say():
    assert E._mole_agree(_job(None), _rf(), (400, 400), 200.0) is None
    assert E._mole_agree(types.SimpleNamespace(det=None), _rf(), (400, 400), 200.0) is None


def test_the_map_says_where_a_mole_is_one():
    m = np.zeros((100, 100), np.uint8)
    m[48:53, 48:53] = 255
    a = E._mole_agree(_job(m), _rf(), (400, 400), 200.0)
    assert a.shape == (400, 400)
    assert a[200, 200] > 0.99                 # the frames agree here: kept
    assert a[200, 300] == 0.0 and a[80, 200] == 0.0     # nobody takes these for moles: a frame's lone "mole" there is not given back


def test_the_rule_off_is_as_before(monkeypatch):
    monkeypatch.setattr(E, "FINAL_MOLE_AGREE", 0.0)
    m = np.full((100, 100), 255, np.uint8)
    assert E._mole_agree(_job(m), _rf(), (400, 400), 200.0) is None


def test_the_vote_finds_a_dark_round_spot_and_not_a_flat_cheek():
    rng = np.random.default_rng(2)
    Y = (0.55 + 0.003 * rng.standard_normal((300, 300))).astype(np.float32)
    yy, xx = np.mgrid[0:300, 0:300]
    Y[np.hypot(xx - 150, yy - 150) < 3.5] -= 0.12
    Cr = np.full((300, 300), 0.03, np.float32)
    skin = np.ones((300, 300), np.float32)
    v = E._mole_vote(Y, Cr, skin, None, 260.0, None)
    assert v.shape == Y.shape and v[150, 150] > 0.5
    assert v[60, 60] == 0.0 and v[240, 200] == 0.0
