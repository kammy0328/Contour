"""A face mark followed on the picture (12/13, LNGSHOT BEEP c038: a mark anchored to three landmarks slid tens of pixels off its spot as the face
turned to profile, and was gone where the landmarks were).

The spot is followed from the frame the mark was made on, forwards and backwards: the face's own move between two frames (its landmarks, when both
frames have them) says where to look, and the skin's fine pattern round the spot (band-passed: its marks and pores, not the light on it) is matched
there. Where the match is poor the following stops on that side: a mark is off on a frame it was not found on (engine._face_marks_on), never guessed.
"""
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

TEMPLATE = 0.11        # of the face width: half the patch that is matched
SEARCH = 0.75          # of the face width: how far from where the landmarks say the spot is looked for
MIN_SCORE = 0.6        # the match's normalised correlation under this: lost
PRIOR = 0.3            # how much a place a whole search radius from where the landmarks say the spot is loses of its score
MAX_SECOND = 0.92      # the second best place this near the best (ratio): not told apart, lost


def _similarity(A, B):
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    if int(ok.sum()) < 6:
        return None
    M, _ = cv2.estimateAffinePartial2D(A[ok].astype(np.float32), B[ok].astype(np.float32), method=cv2.LMEDS)
    return M


def _band(Y, x0, y0, x1, y1, wf):
    p = np.ascontiguousarray(Y[y0:y1, x0:x1], np.float32)
    return cv2.GaussianBlur(p, (0, 0), 0.006 * wf + 0.8) - cv2.GaussianBlur(p, (0, 0), 0.03 * wf + 2.0)


def step(Ya, Yb, La, Lb, p, wf: float) -> Tuple[np.ndarray, float, float]:
    """The point p (x, y) of frame a on frame b: (xy, score 0..1, second best / best). Ya, Yb: the frames' brightness (float, any one scale);
    La, Lb: their landmarks ((68, 2) in the frames' pixels) or None."""
    H, W = Ya.shape[:2]
    M = _similarity(np.asarray(La, np.float64)[:, :2], np.asarray(Lb, np.float64)[:, :2]) if (La is not None and Lb is not None) else None
    g = (np.array([M[0, 0] * p[0] + M[0, 1] * p[1] + M[0, 2], M[1, 0] * p[0] + M[1, 1] * p[1] + M[1, 2]], np.float64) if M is not None
         else np.array(p, np.float64))
    T = int(max(16, TEMPLATE * wf))
    S = int(max(60, SEARCH * wf))
    px, py = int(round(p[0])), int(round(p[1]))
    gx, gy = int(round(g[0])), int(round(g[1]))
    pad = 16
    if not (T + pad <= px < W - T - pad and T + pad <= py < H - T - pad):
        return g, 0.0, 1.0
    A = _band(Ya, px - T - pad, py - T - pad, px + T + pad + 1, py + T + pad + 1, wf)[pad:-pad, pad:-pad]
    x0, y0, x1, y1 = max(0, gx - S - T), max(0, gy - S - T), min(W, gx + S + T + 1), min(H, gy + S + T + 1)
    if y1 - y0 <= A.shape[0] or x1 - x0 <= A.shape[1]:
        return g, 0.0, 1.0
    r = cv2.matchTemplate(_band(Yb, x0, y0, x1, y1, wf), A, cv2.TM_CCOEFF_NORMED)
    if M is not None and PRIOR > 0:
        # where the landmarks say the spot is counts a little: of two places that match alike (a blurred frame: BEEP c038 f39, 0.63 at 160 px
        # from there against 0.62 at 16 px) the nearer one is it; a clear match far from there still wins (the same cut's profile: 0.97 at 110 px)
        yy, xx = np.mgrid[0:r.shape[0], 0:r.shape[1]].astype(np.float32)
        rp = r - float(PRIOR) * ((xx + x0 + T - g[0]) ** 2 + (yy + y0 + T - g[1]) ** 2) / float(S * S)
    else:
        rp = r
    _, best, _, loc = cv2.minMaxLoc(rp)
    r2 = rp.copy()
    cv2.circle(r2, loc, T, -1.0, -1)
    second = float(r2.max())
    return np.array([x0 + loc[0] + T, y0 + loc[1] + T], np.float64), float(r[loc[1], loc[0]]), second / max(float(best), 1e-6)


def follow(frame_y: Callable[[int], Optional[np.ndarray]], landmarks: Callable[[int], Optional[np.ndarray]], t0: int, p0, a: int, b: int,
           report: Optional[Callable[[int, float, float], None]] = None) -> Dict[str, list]:
    """The spot made at p0 (x, y in source px) on frame t0, on the frames a..b (inclusive): {str(frame): [x, y]} for the frames it was found on
    (t0 among them). frame_y(t): the frame's brightness as float (None: no such frame); landmarks(t): (68, 2+) source px or None."""
    path = {str(int(t0)): [float(p0[0]), float(p0[1])]}
    Y0 = frame_y(int(t0))
    if Y0 is None:
        return path
    for rng in (range(int(t0) + 1, int(b) + 1), range(int(t0) - 1, int(a) - 1, -1)):
        prev_t, prev_y, prev_p = int(t0), Y0, np.array(p0, np.float64)
        for t in rng:
            Y = frame_y(int(t))
            if Y is None:
                break
            La, Lb = landmarks(prev_t), landmarks(int(t))
            wf = 300.0
            for L_ in (La, Lb):
                if L_ is not None and np.isfinite(np.asarray(L_, np.float64)[[0, 16], :2]).all():
                    wf = float(np.hypot(*(np.asarray(L_, np.float64)[16, :2] - np.asarray(L_, np.float64)[0, :2])))
                    break
            q, score, second = step(prev_y, Y, La, Lb, prev_p, wf)
            if report is not None:
                report(int(t), score, second)
            if score < MIN_SCORE or second > MAX_SECOND:
                break
            path[str(int(t))] = [float(q[0]), float(q[1])]
            prev_t, prev_y, prev_p = int(t), Y, q
    return path
