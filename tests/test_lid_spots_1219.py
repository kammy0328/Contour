"""(12/19, ILLIT POP HOLIDAY c008, c023, c034) pimples between the brow and the upper lashes: the zone, and that the pass is on by default."""
import numpy as np
from contour.retouch import engine as E


def _lm(wf=500.0):
    L = np.zeros((68, 2), np.float32)
    L[0], L[16] = (1000, 1000), (1000 + wf, 1000)
    L[17:22] = [(1060 + i * 40, 880 - i * 5) for i in range(5)]
    L[22:27] = [(1290 + i * 40, 860 + i * 5) for i in range(5)]
    L[36:42] = [(1080, 960), (1110, 945), (1150, 945), (1180, 960), (1150, 970), (1110, 970)]
    L[42:48] = [(1320, 960), (1350, 945), (1390, 945), (1420, 960), (1390, 970), (1350, 970)]
    L[27:36] = [(1250, 960), (1250, 1000), (1250, 1040), (1250, 1080), (1220, 1100), (1235, 1105), (1250, 1110), (1265, 1105), (1280, 1100)]
    return L


def test_lids_zone_lies_between_brow_and_lid():
    L = _lm()
    z = E._skin_zone(None, ("lids",), L, 500.0, None, 2000, 2600, (800, 1100, 1000, 1500), 0.06)
    assert z is not None
    assert z[915 - 800, 1130 - 1000] > 0.5          # between the brow and the eye
    assert z[958 - 800, 1130 - 1000] < 0.2          # the eye itself
    assert z[1050 - 800, 1130 - 1000] < 0.05        # under the eye


def test_lid_spots_off_by_default_and_guarded_when_on():
    assert E.LID_SPOTS is None
    c = E._person_cfg({"*": {}}, E.LID_SPOTS_ON, 0)
    assert "lids" in c["zone"] and c["scab_zone"] and c["off_brows"] and c["brow_dark"] and len(c["blob"]) >= 7
