"""(12/03, LNGSHOT WANNA GO main 021) "TM.<NAME>" in the engine's constants: the steadying through time's own (retouch.temporal)."""
import numpy as np

from contour.retouch import engine as EN
from contour.retouch import temporal as TM


def test_tm_prefix_sets_the_steadying_s_constants_and_gives_them_back():
    before = dict(EN.APPLIED)
    try:
        EN.use_consts({})
        assert TM.STEADY is True and tuple(TM.STEADY_MIN) == (3.0, 7.0)
        EN.use_consts({"TM.STEADY": False, "TM.STEADY_MIN": [30.0, 40.0]})
        assert TM.STEADY is False
        assert TM.STEADY_MIN == (30.0, 40.0)
        # (a shot's own constants gone: as before)
        EN.use_consts({})
        assert TM.STEADY is True and tuple(TM.STEADY_MIN) == (3.0, 7.0)
    finally:
        EN.use_consts(before)


def test_steady_off_writes_a_frame_as_it_was_retouched():
    rng = np.random.default_rng(3)
    src = [[(rng.random((64, 96)) * 600 + 100).astype(np.uint16) for _ in range(3)] for _ in range(3)]
    out = [[p.copy() for p in f] for f in src]
    # a lift this frame has alone: the median of the three frames takes it away
    out[1][0][20:30, 40:52] += 60
    subs = [(1, 1), (1, 1), (1, 1)]
    before = dict(EN.APPLIED)
    try:
        EN.use_consts({})
        on = TM.steady(src, out, subs, 1023.0)
        assert int(on[0][24, 46]) - int(src[1][0][24, 46]) < 30          # (taken towards its neighbours, which have none)
        EN.use_consts({"TM.STEADY": False})
        off = TM.steady(src, out, subs, 1023.0)
        assert all(np.array_equal(a, b) for a, b in zip(off, out[1]))
    finally:
        EN.use_consts(before)
