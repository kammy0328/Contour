"""STEADY_WIN = 5: every frame comes back once, in order, and a retouch that differs on two frames running is taken to the others'."""
import numpy as np
from contour.retouch import temporal as TM


def _frames(n, blink=()):
    rng = np.random.default_rng(1)
    base = (rng.random((64, 64)) * 200 + 300).astype(np.uint16)
    src, out = [], []
    for t in range(n):
        s = base.copy()
        o = s.copy()
        o[20:40, 20:40] += 30 if t not in blink else 45
        src.append([s])
        out.append([o])
    return src, out


def test_all_frames_back_in_order():
    src, out = _frames(9)
    st = TM.Steadier([(1, 1)], 1023.0, win=5)
    got = []
    for t in range(9):
        got += [x[0] for x in st.push(t, src[t], out[t])]
    got += [x[0] for x in st.flush()]
    assert got == list(range(9))


def test_two_frame_blink_taken_out():
    src, out = _frames(9, blink=(4, 5))
    st = TM.Steadier([(1, 1)], 1023.0, win=5)
    res = {}
    for t in range(9):
        for tt, pl in st.push(t, src[t], out[t]):
            res[tt] = pl
    for tt, pl in st.flush():
        res[tt] = pl
    for t in (4, 5):
        d = np.asarray(res[t][0], np.float32)[25:35, 25:35] - np.asarray(src[t][0], np.float32)[25:35, 25:35]
        assert abs(float(d.mean()) - 30.0) < 2.0
    st3 = TM.Steadier([(1, 1)], 1023.0, win=3)
    res3 = {}
    for t in range(9):
        for tt, pl in st3.push(t, src[t], out[t]):
            res3[tt] = pl
    for tt, pl in st3.flush():
        res3[tt] = pl
    d3 = np.asarray(res3[4][0], np.float32)[25:35, 25:35] - np.asarray(src[4][0], np.float32)[25:35, 25:35]
    assert float(d3.mean()) > 40.0           # three frames cannot see a two-frame blink


def _run(src, out, win):
    st = TM.Steadier([(1, 1)], 1023.0, win=win)
    res = {}
    for t in range(len(src)):
        for tt, pl in st.push(t, src[t], out[t]):
            res[tt] = pl
    for tt, pl in st.flush():
        res[tt] = pl
    return res


def test_a_scattered_retouch_is_kept_and_a_blink_still_goes():
    # (12/23, LNGSHOT BEEP c034 f10: where the neighbours' retouch was scattered, the median took one frame's here and another's there: blotches)
    rng = np.random.default_rng(1)
    base = (rng.random((64, 64)) * 200 + 300).astype(np.uint16)
    lifts = [10, 60, 70, 25, 55, 5, 65]                       # f2 the highest, its neighbours scattered: no common retouch to take
    src = [[base.copy()] for _ in lifts]
    out = []
    for v in lifts:
        o = base.copy()
        o[20:40, 20:40] += v
        out.append([o])
    for win in (3, 5):
        res = _run(src, out, win)
        d = np.asarray(res[2][0], np.float32)[25:35, 25:35] - base[25:35, 25:35].astype(np.float32)
        assert abs(float(d.mean()) - lifts[2]) < 2.0, win
    src2, out2 = _frames(7, blink=(3,))                      # one frame off against neighbours that agree
    res = _run(src2, out2, 5)
    d = np.asarray(res[3][0], np.float32)[25:35, 25:35] - np.asarray(src2[3][0], np.float32)[25:35, 25:35]
    assert abs(float(d.mean()) - 30.0) < 2.0
