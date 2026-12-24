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
