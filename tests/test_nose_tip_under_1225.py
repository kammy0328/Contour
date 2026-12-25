"""ILLIT c016 f8 (12/25): bowed heads, the nose's base landmarks up on the bridge: the shade under the tip lifted 21 levels as dark spots."""
import numpy as np

from contour.retouch import skin as SK
from tests.test_face_torn_1225 import _face


def test_only_a_tip_below_the_base_gets_the_ellipse():
    L = _face() + [300.0, 300.0]
    assert SK.tip_under(L) is None                                  # (the base's points below the tip, as on any face)
    B = L.copy()
    B[27:31, 1] += 45                                               # the bridge's points run down to the tip ...
    B[31:36, 1] -= 60                                               # ... and the base's lie up between the eyes
    tu = SK.tip_under(B)
    assert tu is not None and abs(tu[0][0] - B[30, 0]) < 1 and abs(tu[0][1] - B[30, 1]) < 1 and abs(tu[1]) < 5
    wf = float(np.hypot(*(B[16] - B[0])))
    assert abs(tu[2] - SK.NOSE_TIP_UNDER[1] * wf) < 1e-6 and tu[3] < tu[2]
    keep = SK.NOSE_TIP_UNDER
    try:
        SK.NOSE_TIP_UNDER = None
        assert SK.tip_under(B) is None
    finally:
        SK.NOSE_TIP_UNDER = keep
    assert (SK._features_mask(B, (600, 600)) == SK._features_mask(B.copy(), (600, 600))).all()
