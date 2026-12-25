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
