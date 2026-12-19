"""(12/18, ILLIT POP HOLIDAY review) the line stages leave a hair strand that runs into the hair, and still fill a crease on its own."""
import numpy as np
import cv2
from contour.retouch import engine as E


def scene(strand=True, crease=True):
    rng = np.random.default_rng(3)
    Y = np.full((300, 300), 0.55, np.float32) + rng.normal(0, 0.004, (300, 300)).astype(np.float32)
    # a mass of hair at the top, with strands in it
    Y[:70, :] = 0.18
    for x in range(10, 300, 9):
        Y[:70, x:x + 2] = 0.30
    if strand:
        cv2.line(Y, (150, 60), (170, 200), 0.36, 2)      # a strand from the hair down onto the skin
    if crease:
        cv2.line(Y, (60, 250), (120, 255), 0.47, 2)       # a crease on its own, low on the skin
    Y = cv2.GaussianBlur(Y, (0, 0), 0.7)
    m = np.zeros_like(Y)
    m[80:, :] = 1.0
    m = cv2.GaussianBlur(m, (0, 0), 3)
    return Y, m


def lifted(Y, m, at, hair_check):
    Yo = E._crease_lift(Y, None, None, m, 1.0, 5.0, None, None, hair_check=hair_check)[0]
    (x0, y0), (x1, y1) = at
    return float((Yo - Y)[y0:y1, x0:x1].max())


def test_a_strand_running_into_the_hair_is_not_lifted():
    Y, m = scene(crease=False)
    assert lifted(Y, m, ((150, 120), (175, 190)), False) > 0.03
    assert lifted(Y, m, ((150, 120), (175, 190)), True) < 0.01


def test_a_crease_on_its_own_is_still_lifted():
    Y, m = scene(strand=False)
    a = lifted(Y, m, ((60, 240), (120, 262)), False)
    b = lifted(Y, m, ((60, 240), (120, 262)), True)
    assert a > 0.02 and b > 0.9 * a, (a, b)
