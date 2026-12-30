"""(12/24, ILLIT c025 f324) a dark line along the lower lid is no strand of hair; a strand falling across the lid still is."""
import cv2
import numpy as np

from contour.retouch import engine as E

WF = 600.0


def _face():
    L = np.zeros((68, 2), np.float32)
    L[8], L[27] = (400, 700), (400, 300)
    for o, cx in ((36, 250), (42, 550)):
        L[o:o + 6] = [(cx - 60, 300), (cx - 25, 280), (cx + 25, 280), (cx + 60, 300), (cx + 25, 318), (cx - 25, 318)]
    return L


def test_along_the_lid_yes_across_no():
    Y = np.full((800, 800), 0.6, np.float32)
    cv2.line(Y, (200, 350), (300, 350), 0.35, 9)          # the line under the left eye
    cv2.line(Y, (550, 240), (552, 480), 0.2, 7)           # a strand hanging over the right eye
    w = E._lid_lines(cv2.GaussianBlur(Y, (0, 0), 1.5), _face(), 1.0, WF, (0, 800, 0, 800))
    assert float(w[350, 230:270].min()) > 0.8
    assert float(w[345:365, 548:555].max()) < 0.1
    assert float(w[:300].max()) < 0.05                    # nothing on the eyes and above


def test_no_face_none():
    L = _face()
    L[36:48] = np.nan
    assert E._lid_lines(np.full((800, 800), 0.6, np.float32), L, 1.0, WF, (0, 800, 0, 800)) is None


def test_a_deep_shade_is_lifted_by_the_cap_only():
    """(12/25, R55, BEEP c023) 38 levels lifted under the eye made a flat patch; a faint line (ILLIT c025, 13) is taken whole"""
    ll, z = np.ones((200, 200), np.float32), np.zeros((200, 200), np.float32)
    cap = E.HAIR_GATE_LID_LINES[3]
    deep = E._lid_limits(ll, z + 38 / 255.0, z, z, WF)
    assert abs(float(deep[100, 100]) * 38 - cap) < 0.5
    assert float(E._lid_limits(ll, z + 13 / 255.0, z, z, WF).min()) > 0.99


def test_another_colours_edge_is_no_lid_line():
    """(WANNA GO 030) a green bar before the face: its colour smeared into the skin is given back"""
    ll, z = np.ones((300, 300), np.float32), np.zeros((300, 300), np.float32)
    cb = z.copy()
    cb[140:160] = 20 / 255.0
    w = E._lid_limits(ll, z, cb, z, WF)
    assert float(w[150].max()) < 0.05 and float(w[40].min()) > 0.95
    assert float(E._lid_limits(ll, z, z + 3 / 255.0, z, WF).min()) > 0.99       # what a lid's own line changes by


def test_a_strand_from_the_hair_along_the_lid_is_kept():
    """(12/25, BEEP c084) a dark strand joined to the hair beside the face, along the lid: no lid line. The same line joined to nothing is one"""
    L = _face()
    H, W = 700, 700
    Y = np.full((H, W), 0.5, np.float32)
    skin = np.ones((H, W), np.float32)
    eye = L[36:42]
    y = int(eye[:, 1].max() + 0.08 * WF)
    x1 = int(eye[:, 0].mean())
    ll = np.zeros((H, W), np.float32)
    ll[y - 25:y + 25, int(eye[:, 0].min()) - 20:int(eye[:, 0].max()) + 20] = 1.0
    line = Y.copy()
    line[y - 4:y + 5, 60:x1] = 0.22
    hair = line.copy()
    hair[:, :62] = 0.05
    skin[:, :62] = 0.0
    r = (0, H, 0, W)
    a = E._lid_hair(hair, skin, L, 1.0, WF, r, ll)
    assert a is not None and float(a[y, x1 - 20]) > 0.9 and float(a[y + 60, x1 - 20]) < 0.05
    line[:, :62] = 0.5
    assert E._lid_hair(line, np.ones_like(skin), L, 1.0, WF, r, ll) is None


def test_a_strands_faint_end_is_the_strand():
    """(12/25, IWALY JM_#4) CREASE_HAIR_TAIL: what goes on from a strand, fainter and as thin, is its end; a line apart from it or a patch is not"""
    hj = np.zeros((300, 400), bool)
    hj[100:106, 20:120] = True
    bn, z = np.zeros((300, 400), np.float32), np.zeros((300, 400), np.uint8)
    bn[101:104, 120:260] = 0.01                     # its end
    bn[200:203, 50:300] = 0.01                      # a line apart
    t = E._strand_tail(hj, bn, z, None, 0.6, 6.0)
    assert t is not None and t[102, 200] == 1 and t[201, 100] == 0
    bn[:] = 0
    bn[90:200, 119:260] = 0.01                      # a patch
    assert E._strand_tail(hj, bn, z, None, 0.6, 6.0) is None


def test_a_line_that_only_touches_a_strand_is_not_its_end():
    """(12/29, R57: BEEP c046 f5, a neck's line under hair hanging there was kept as that hair's end; 29 cases of the regression set differed
    from the approved) the end goes on from where the strand stops, the strand's way: a line across it, one that branches off its end, one that
    meets it in its middle and one that runs back along it are no end."""
    def strand():
        hj = np.zeros((400, 500), bool)
        hj[200:206, 60:200] = True                  # a strand, left to right, ending at x = 200
        return hj, np.zeros((400, 500), np.float32), np.zeros((400, 500), np.uint8)

    hj, bn, z = strand()
    bn[201:204, 200:340] = 0.01                     # goes on from its end, its way
    t = E._strand_tail(hj, bn, z, None, 0.6, 6.0)
    assert t is not None and t[202, 300] == 1

    hj, bn, z = strand()
    bn[206:330, 197:200] = 0.01                     # from its end, straight down: a branch
    assert E._strand_tail(hj, bn, z, None, 0.6, 6.0) is None

    hj, bn, z = strand()
    bn[60:200, 128:131] = 0.01                      # meets it in its middle, from above
    assert E._strand_tail(hj, bn, z, None, 0.6, 6.0) is None

    hj, bn, z = strand()
    cv2.line(bn, (200, 206), (330, 290), 0.01, 3)   # from its end, 33 degrees off
    assert E._strand_tail(hj, bn, z, None, 0.6, 6.0) is None

    hj, bn, z = strand()
    cv2.line(bn, (200, 203), (340, 228), 0.01, 3)   # from its end, 10 degrees off: a strand bends
    t = E._strand_tail(hj, bn, z, None, 0.6, 6.0)
    assert t is not None and t[215, 270] == 1

    hj, bn, z = strand()
    bn[206:209, 60:200] = 0.01                      # beside it, all along it
    assert E._strand_tail(hj, bn, z, None, 0.6, 6.0) is None


def test_a_shade_joined_to_something_dark_is_no_strand():
    """(12/29, R57: BEEP c023 f9, c046 f13, c087 f35: the deep shade at the eye's outer corner, joined to the shaded temple and a cap's shade,
    was given back as a strand, 14 levels over 1,836 px) the dark mass the line comes from is hair: black, not merely dark."""
    L = _face()
    H, W = 700, 700
    eye = L[36:42]
    y = int(eye[:, 1].max() + 0.08 * WF)
    x1 = int(eye[:, 0].mean())
    ll = np.zeros((H, W), np.float32)
    ll[y - 25:y + 25, int(eye[:, 0].min()) - 20:int(eye[:, 0].max()) + 20] = 1.0
    r = (0, H, 0, W)

    def picture(mass):
        Y = np.full((H, W), 0.5, np.float32)
        Y[y - 4:y + 5, 60:x1] = 0.22
        Y[:, :62] = mass
        skin = np.ones((H, W), np.float32)
        skin[:, :62] = 0.0
        return Y, skin
    Yh, skin = picture(0.05)                        # black hair: 0.10 of the band's skin
    assert E._lid_hair(Yh, skin, L, 1.0, WF, r, ll) is not None
    Ys, skin = picture(0.17)                        # a shaded wall or cap: 0.34 of it (0.28 to 0.37 on the three cuts)
    assert E._lid_hair(Ys, skin, L, 1.0, WF, r, ll) is None


def _small_face(k: float):
    return _face() * k


def test_the_band_begins_under_the_lash_line_on_a_small_face(monkeypatch):
    """(12/30, 1.39.2, ILLIT c016 f8: closed eyes on a face 207 px wide) the lash line's lower flank, 3 to 5 px under the lid, was in the band and
    lifted 7 to 8 levels: the band begins no nearer than [6] px, and a line a little further down is a lid's line as before"""
    k = 200.0 / WF
    L = _small_face(k)
    lid = float(L[40, 1])                                  # the lower lid's row under the left eye
    cx = int(L[36:42, 0].mean())
    for dy, want in ((4, False), (14, True)):
        Y = np.full((300, 300), 0.6, np.float32)
        cv2.line(Y, (cx - 18, int(lid) + dy), (cx + 18, int(lid) + dy), 0.3, 2)
        Yb = cv2.GaussianBlur(Y, (0, 0), 1.0)
        w = E._lid_lines(Yb, L, 1.0, 200.0, (0, 300, 0, 300))
        v = 0.0 if w is None else float(w[int(lid) + dy - 1:int(lid) + dy + 2, cx - 8:cx + 8].max())
        assert (v > 0.5) == want, (dy, v)
    # without the floor (1.39.1) the flank 4 px under the lid was a line of the lid
    monkeypatch.setattr(E, "HAIR_GATE_LID_LINES", tuple(E.HAIR_GATE_LID_LINES[:6]))
    Y = np.full((300, 300), 0.6, np.float32)
    cv2.line(Y, (cx - 18, int(lid) + 4), (cx + 18, int(lid) + 4), 0.3, 2)
    w = E._lid_lines(cv2.GaussianBlur(Y, (0, 0), 1.0), L, 1.0, 200.0, (0, 300, 0, 300))
    assert w is not None and float(w[int(lid) + 3:int(lid) + 6, cx - 8:cx + 8].max()) > 0.5


def test_a_large_face_is_as_before(monkeypatch):
    """the floor is in pixels: from [6] / [1] of a face's width on (583 px) the band is where it was"""
    Y = np.full((800, 800), 0.6, np.float32)
    cv2.line(Y, (200, 350), (300, 350), 0.35, 9)
    Yb = cv2.GaussianBlur(Y, (0, 0), 1.5)
    new = E._lid_lines(Yb, _face(), 1.0, WF, (0, 800, 0, 800))
    monkeypatch.setattr(E, "HAIR_GATE_LID_LINES", tuple(E.HAIR_GATE_LID_LINES[:6]))
    old = E._lid_lines(Yb, _face(), 1.0, WF, (0, 800, 0, 800))
    assert np.array_equal(new, old)
