"""(1.27.1, LNGSHOT BEEP BEEP 11/27: c056 f21 the chin's stage on for one frame; c087 f32 a shadow's edge taken for pebbles on one frame) the retouch
held steady through time (retouch.temporal): a frame's retouch is the median of its own and its neighbours' carried by the flow."""
import numpy as np

from contour.retouch import temporal as TM


def _scene(n=5, H=120, W=160, shift=2):
    """a textured picture moving right by `shift` px a frame; the retouch: a soft spot that moves with it"""
    rng = np.random.default_rng(1)
    base = rng.uniform(200, 800, (H, W + n * shift + 20)).astype(np.float32)
    import cv2
    base = cv2.GaussianBlur(base, (0, 0), 2.0)
    src, out = [], []
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for t in range(n):
        y = base[:, t * shift:t * shift + W]
        y = np.ascontiguousarray(base[:, 20 - t * shift:20 - t * shift + W])
        spot = 30.0 * np.exp(-((xx - (60 + t * shift)) ** 2 + (yy - 60) ** 2) / (2 * 8.0 ** 2))
        s_ = [np.round(y).astype(np.uint16), np.full((H, W), 512, np.uint16), np.full((H, W), 512, np.uint16)]
        o_ = [np.round(y + spot).astype(np.uint16), s_[1].copy(), s_[2].copy()]
        src.append(s_)
        out.append(o_)
    return src, out


SUBS = [(1, 1), (1, 1), (1, 1)]


def test_a_retouch_all_three_frames_share_stays():
    src, out = _scene()
    got = TM.steady(src[1:4], out[1:4], SUBS, 1023.0)
    d_eng = out[2][0].astype(np.int32) - src[2][0].astype(np.int32)
    d_got = got[0].astype(np.int32) - src[2][0].astype(np.int32)
    assert np.abs(d_got - d_eng).max() <= 3, "what the neighbours do too is kept"


def test_a_one_frame_change_goes():
    src, out = _scene()
    out = [[p.copy() for p in o] for o in out]
    out[2][0][20:30, 100:140] += 40                       # a streak on the middle frame only
    got = TM.steady(src[1:4], out[1:4], SUBS, 1023.0)
    d = got[0].astype(np.int32) - src[2][0].astype(np.int32)
    assert np.abs(d[20:30, 104:136]).max() <= 4, "a change of one frame only is taken back"
    assert d[50:70, 55:70].max() > 20, "the retouch the three frames share is there"


def test_off_and_untouched_frames():
    src, out = _scene()
    keep = TM.STEADY
    try:
        TM.STEADY = False
        got = TM.steady(src[1:4], out[1:4], SUBS, 1023.0)
        assert all(np.array_equal(a, b) for a, b in zip(got, out[2]))
    finally:
        TM.STEADY = keep
    same = TM.steady(src[1:4], src[1:4], SUBS, 1023.0)
    assert all(np.array_equal(a, b) for a, b in zip(same, src[2])), "a frame no one retouched is written as it came"


def test_the_steadier_keeps_every_frame_in_order():
    src, out = _scene(6)
    st = TM.Steadier(SUBS, 1023.0)
    got = []
    for t in range(6):
        got += st.push(t, src[t], out[t])
    got += st.flush()
    assert [t for t, _ in got] == list(range(6))
    assert all(np.array_equal(a, b) for a, b in zip(got[0][1], out[0])) and all(np.array_equal(a, b) for a, b in zip(got[-1][1], out[-1]))


def test_a_flow_that_carries_from_nowhere_over_a_smooth_shade_leaves_no_patches(monkeypatch):
    """(11/29 night, LNGSHOT c034 f10 "컬러 깨지는 오류") a smooth shade the engine lifts on all three frames (by a little more or less each frame), the
    flow wrong but consistent both ways (it carries the neighbours' retouch from where they have none): before, the median took the frame's own
    lift away there (patches, and each colour plane its own median: another colour); now the frame keeps its own retouch."""
    H, W = 120, 200
    src, out = [], []
    for t, lift in enumerate((20.0, 24.0, 28.0)):
        y = np.full((H, W), 260.0, np.float32)
        s_ = [np.round(y).astype(np.uint16), np.full((H, W), 512, np.uint16), np.full((H, W), 512, np.uint16)]
        dy = np.zeros((H, W), np.float32)
        dy[:, 80:] = lift
        dc = np.zeros((H, W), np.float32)
        dc[:, 80:] = lift / 4
        o_ = [np.round(y + dy).astype(np.uint16), np.round(512 + dc).astype(np.uint16), np.round(512 - dc).astype(np.uint16)]
        src.append(s_)
        out.append(o_)
    calls = {"n": 0}

    def fake_flow(a, b):
        f = np.zeros(a.shape[:2] + (2,), np.float32)
        f[..., 0] = -50.0 if calls["n"] % 2 == 0 else 50.0             # forward 50 px left, backward 50 px right: consistent, trusted
        calls["n"] += 1
        return f
    monkeypatch.setattr(TM, "_flow", fake_flow)
    old = TM.STEADY_NEAR
    monkeypatch.setattr(TM, "STEADY_FLAT", None)
    try:
        TM.STEADY_NEAR = False
        calls["n"] = 0
        g0 = TM.steady(src, out, SUBS, 1023.0)
        TM.STEADY_NEAR = True
        calls["n"] = 0
        g1 = TM.steady(src, out, SUBS, 1023.0)
        # (12/23, STEADY_FLAT) without STEADY_NEAR too: the shade has no texture and the flow is long, so the neighbours are not trusted there
        TM.STEADY_NEAR = False
        monkeypatch.setattr(TM, "STEADY_FLAT", (3.0, 8.0, 6.0, 18.0))
        calls["n"] = 0
        g2 = TM.steady(src, out, SUBS, 1023.0)
    finally:
        TM.STEADY_NEAR = old
    d2 = g2[0].astype(np.int32) - src[1][0].astype(np.int32)
    own = out[1][0].astype(np.int32) - src[1][0].astype(np.int32)
    d0 = g0[0].astype(np.int32) - src[1][0].astype(np.int32)
    d1 = g1[0].astype(np.int32) - src[1][0].astype(np.int32)
    assert int(np.abs(d0[:, 90:120] - own[:, 90:120]).max()) >= 20, "before: the lift was taken away where the flow carried nothing"
    assert int(np.abs(d1[:, 85:195] - own[:, 85:195]).max()) <= 2, "now the frame keeps its own lift"
    assert int(np.abs(g1[1].astype(np.int32) - out[1][1].astype(np.int32))[:, 85:195].max()) <= 2, "and its own colour"
    assert int(np.abs(d2[:, 85:195] - own[:, 85:195]).max()) <= 2, "a flat shade with a long flow: the frame keeps its own lift"
