"""Face landmarks (68) and hands (2 x 21) tracked through the shot.

Same idea as the body: per-frame model landmarks fused with optical flow in a forward-backward filter, then
camera-stabilised smoothing, so face shaping and skin masks stay locked to the face without shimmer.

Faces: RTMW (whole body model) + a dedicated 106-point face model on a face crop, fused by score.
Hands: RTMW hand points + a dedicated 21-point hand model on hand crops.
"""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np

from . import solver as SV
from .store import NF, NH, TrackStore

# 106-point face model (LaPa layout) -> iBUG 68
MAP106_68 = np.array(list(range(0, 33, 2)) + [33, 34, 35, 36, 37, 42, 43, 44, 45, 46] + [51, 52, 53, 54]
                     + [58, 59, 60, 61, 62] + [66, 67, 69, 70, 71, 73] + [75, 76, 78, 79, 80, 82]
                     + list(range(84, 96)) + list(range(96, 104)))

L_EYE_IDX = list(range(42, 48))     # subject's left eye (image right when facing camera)
R_EYE_IDX = list(range(36, 42))
JAW_IDX = list(range(0, 17))
BROW_L = list(range(22, 27))
BROW_R = list(range(17, 22))
NOSE_IDX = list(range(27, 36))
MOUTH_IDX = list(range(48, 60))
INNER_MOUTH_IDX = list(range(60, 68))


def face_size(lm: np.ndarray) -> float:
    """Jaw width in px (or a fallback from the eyes)."""
    a, b = lm[0, :2], lm[16, :2]
    if np.isfinite(a).all() and np.isfinite(b).all():
        return float(np.hypot(*(b - a)))
    e1, e2 = lm[36, :2], lm[45, :2]
    if np.isfinite(e1).all() and np.isfinite(e2).all():
        return float(np.hypot(*(e2 - e1)) * 2.1)
    return float("nan")


REGIONS = {"jaw": JAW_IDX, "eye_r": R_EYE_IDX, "eye_l": L_EYE_IDX, "mouth": MOUTH_IDX + INNER_MOUTH_IDX}


def _axes(a, b, toward=None):
    u = b - a
    w = float(np.hypot(*u))
    if not np.isfinite(w) or w < 1e-6:
        return None
    u = u / w
    n = np.array([-u[1], u[0]])
    if toward is not None and n @ (toward - (a + b) / 2) < 0:
        n = -n
    return u, n, w


def bad_regions(lm: np.ndarray) -> set:
    """Which parts of one face's 68 landmarks cannot be a face: on hard frames (motion blur, a crop it does not
    like) a landmark model can return a tangle, every point on some facial feature but not its own, so that the
    mouth outline crosses itself or the jaw runs back and forth. Such a part is no measurement at all."""
    P = lm[:, :2]
    out = set()
    if not np.isfinite(P).all():
        return out
    fs = face_size(lm)
    ax = _axes(P[0], P[16])
    if ax is None or (np.diff(P[JAW_IDX] @ ax[0]) < -0.02 * fs).sum() > 2:
        out.add("jaw")
    down = P[8]
    ax = _axes(P[48], P[54], down)
    if ax is None:
        out.add("mouth")
    else:
        u, n, w = ax
        # in units of the mouth width, but never of less than a quarter face: a mouth seen from the side is
        # narrow, and small slips would look huge
        m = max(w, 0.25 * fs)
        pu = (P[48:60] - P[48]) @ u / m
        gap = (P[[59, 58, 57, 56, 55]] - P[[49, 50, 51, 52, 53]]) @ n / m
        # along the mouth the lips run from corner to corner (an open "O" mouth bulges past its corners, so the
        # corners themselves are left out of this)
        su = np.diff(pu[1:6])
        sl = np.diff(pu[7:12])
        if (w > 0.85 * fs or pu.min() < -0.4 * w / m - 0.1 or pu.max() > 1.4 * w / m + 0.1 or gap.min() < -0.03
                or gap.mean() < 0.05 or su.min() < -0.1 or sl.max() > 0.1):
            out.add("mouth")
    for name, idx in (("eye_r", R_EYE_IDX), ("eye_l", L_EYE_IDX)):
        E = P[idx]
        ax = _axes(E[0], E[3], down)
        if ax is None:
            continue
        u, n, w = ax
        if w < 0.04 * fs:
            continue            # the far eye of a face in profile: hidden, nothing to judge
        m = max(w, 0.12 * fs)
        pu = (E - E[0]) @ u / m
        gap = (E[[5, 4]] - E[[1, 2]]) @ n / m
        if w > 0.45 * fs or pu.min() < -0.15 or pu.max() > w / m + 0.15 or gap.min() < -0.06:
            out.add(name)
    return out


# (11/30, LNGSHOT WANNA GO teaser p3, the face at the back: frames 0..19) the 106-point model's crop held another face (its points a whole face
# width, 0.8..1.07, from the whole-body model's, scored a third of what it scores this face elsewhere) while the whole-body model was sure of
# this face (0.9 of its usual): fused, the points sat between two faces, the eyes came out a third too close for a frontal face and the face
# was dropped as turned away (f0..4) or kept at a sixth of its strength (f5..19); the client's note was a forehead pimple left on f0. Where the
# two sources lie this far apart (SRC_APART face sizes, the eyes, nose and mouth) and one is this much less sure of itself than usual than
# the other (SRC_UNSURE, SRC_SURE: the median score of the eyes, nose and mouth over the source's 90th percentile), the unsure one is left out
# on that frame.
SRC_APART = 0.35
SRC_UNSURE = 0.6
SRC_SURE = 0.8


def clean_sources(a: Optional[np.ndarray], b: Optional[np.ndarray]):
    """Two landmark sources (P,T,68,3): where a part of one is a tangle (bad_regions) and the same part of the
    other is a face, the good one stands in for it, so the fused landmarks follow it alone; where one lies on
    another face altogether and is unsure of itself while the other is sure (SRC_APART), it is left out. Copies."""
    if a is None or b is None:
        return a, b
    a = a.copy()
    b = b.copy()
    P, T = a.shape[:2]

    def q90(x):
        sc = x[..., 2]
        fin = np.isfinite(sc) & (sc > 0)
        return float(np.percentile(sc[fin], 90)) if fin.sum() > 50 else 1.0
    # the two models score on different scales: a stand-in point carries its score in the other's scale
    qa, qb = q90(a), q90(b)
    ab = qa / max(qb, 1e-6)
    for p in range(P):
        for t in range(T):
            fa, fb = np.isfinite(a[p, t, :, :2]).all(), np.isfinite(b[p, t, :, :2]).all()
            if not (fa and fb):
                continue
            if SRC_APART > 0:
                fsz = face_size(a[p, t])
                if np.isfinite(fsz) and fsz > 0:
                    apart = float(np.median(np.hypot(*(a[p, t, 27:68, :2] - b[p, t, 27:68, :2]).T))) / fsz
                    if apart > SRC_APART:
                        ra = float(np.median(np.nan_to_num(a[p, t, 27:68, 2]))) / max(qa, 1e-6)
                        rb = float(np.median(np.nan_to_num(b[p, t, 27:68, 2]))) / max(qb, 1e-6)
                        if rb < SRC_UNSURE and ra >= SRC_SURE:
                            b[p, t] = np.nan
                            continue
                        if ra < SRC_UNSURE and rb >= SRC_SURE:
                            a[p, t] = np.nan
                            continue
            ba, bb = bad_regions(a[p, t]), bad_regions(b[p, t])
            if not ba and not bb:
                continue
            for name, idx in REGIONS.items():
                if name in ba and name not in bb:
                    a[p, t, idx] = b[p, t, idx]
                    a[p, t, idx, 2] *= ab
                elif name in bb and name not in ba:
                    b[p, t, idx] = a[p, t, idx]
                    b[p, t, idx, 2] /= ab
    return a, b


def fuse_sources(sources) -> np.ndarray:
    """sources: [(raw (P,N,K,3), weight)]. Each source's scores are normalised by its own 90th
    percentile; positions are averaged by weight x score. Returns (P,N,K,3) with scores ~0..1."""
    acc = None
    for raw, w in sources:
        if raw is None or not np.isfinite(raw[..., :2]).any():
            continue
        sc = raw[..., 2]
        fin = np.isfinite(sc) & (sc > 0)
        q90 = float(np.percentile(sc[fin], 90)) if fin.sum() > 50 else (float(sc[fin].max()) if fin.any() else 1.0)
        s = np.where(np.isfinite(raw[..., :2]).all(-1), np.nan_to_num(sc / max(q90, 1e-6)), 0.0)
        s = np.clip(s, 0, 1.2)
        ww = s * w
        if acc is None:
            acc = [np.nan_to_num(raw[..., :2]) * ww[..., None], ww.copy(), s * w,
                   np.where(np.isfinite(raw[..., :2]).all(-1), w, 0.0)]
        else:
            acc[0] += np.nan_to_num(raw[..., :2]) * ww[..., None]
            acc[1] += ww
            acc[2] += s * w
            # a source that has nothing at this point (the whole-body model's face points dropped on a close-up)
            # does not count against the one that has
            acc[3] += np.where(np.isfinite(raw[..., :2]).all(-1), w, 0.0)
    if acc is None:
        return None
    pos = np.where((acc[1] > 1e-6)[..., None], acc[0] / np.maximum(acc[1], 1e-9)[..., None], np.nan)
    score = acc[2] / np.maximum(acc[3], 1e-9)
    return np.concatenate([pos, score[..., None]], -1).astype(np.float32)


def _track_points(store: TrackStore, fs, frames: np.ndarray, z, R, ok, size, smoothing: float, progress, max_coast=3):
    """Forward-backward Kalman + optical flow + stabilised smoothing for K points per person.
    z (P,T,K,2), R (P,T,K) variances (inf = no measurement), ok (P,T), size (P,T). Returns (P,T,K,2)."""
    P, T, K = R.shape
    Q = P * K
    zq = z.transpose(0, 2, 1, 3).reshape(Q, T, 2)
    Rq = R.transpose(0, 2, 1).reshape(Q, T)
    pq = np.repeat(ok[:, None, :], K, axis=1).reshape(Q, T)
    sq = np.repeat((np.nan_to_num(size, nan=100.0) * 3.0)[:, None, :], K, axis=1).reshape(Q, T)
    use_flow = fs is not None
    brk = store.breaks()
    xf, Pf, _, _ = SV._pass(fs, zq, Rq, pq, sq, frames, use_flow, progress, 0.0, 0.5, max_coast=max_coast, breaks=brk)
    xb, Pb, xbp, Pbp = SV._pass(fs, zq[:, ::-1], Rq[:, ::-1], pq[:, ::-1], sq[:, ::-1], frames[::-1], use_flow,
                                progress, 0.5, 0.5, max_coast=max_coast, breaks=brk)
    xbp, Pbp = xbp[:, ::-1], Pbp[:, ::-1]
    xb, Pb = xb[:, ::-1], Pb[:, ::-1]
    wf = np.where(np.isfinite(Pf), 1 / np.where(np.isfinite(Pf), Pf, 1), 0)
    wb = np.where(np.isfinite(Pbp), 1 / np.where(np.isfinite(Pbp), Pbp, 1), 0)
    ws = wf + wb
    x = np.where((ws > 0)[..., None], (np.nan_to_num(xf) * wf[..., None] + np.nan_to_num(xbp) * wb[..., None])
                 / np.maximum(ws, 1e-12)[..., None], np.nan)
    only_b = (ws == 0) & np.isfinite(Pb)
    x[only_b] = xb[only_b]
    if smoothing > 0.01:
        rel = SV.relative_homographies(store.homog if store.homog_ok.any() else None, frames, 6, brk)
        x = SV.stabilized_smooth(x, np.isfinite(x).all(-1), sq, rel, smoothing)
    return x.reshape(P, K, T, 2).transpose(0, 2, 1, 3)


SEEN_SCORE = 0.6     # landmark score (eyes, nose, mouth) of both models over which a detected face counts as seen
# off (j2681, 100 cuts): it brings back the faces turned down over a table (2611 cut 007) but also takes the side of a
# head (lngshot 014, 066) and printed faces on a poster (049), and the mean share of usable faces barely moved
# (0.435 -> 0.438). Needs a stricter test before it is used.
FACE_SEEN_OVERRIDE = False


def face_seen(store: TrackStore, f106: Optional[np.ndarray], med: np.ndarray, a: int, b: int) -> np.ndarray:
    """(P, b - a): the head shows a face of its own accord: YuNet found a face for this person in this frame or the
    one before or after, and the RTMW landmarks (med, the median score of eyes, nose and mouth) and the dedicated
    106-point model are both sure of it."""
    P, T = med.shape
    yn = getattr(store, "raw", {}).get("face_yunet")
    if yn is None or f106 is None:
        return np.zeros((P, T), bool)
    det = np.nan_to_num(yn[:, a:b, 0, 2]) > 0
    near = det.copy()
    near[:, 1:] |= det[:, :-1]
    near[:, :-1] |= det[:, 1:]
    sc = f106[:, a:b, 27:68, 2]
    n = np.isfinite(sc).sum(2)
    s106 = np.where(n > 0, np.nansum(np.nan_to_num(sc, nan=0.0), 2) / np.maximum(n, 1), 0.0)
    return near & (med >= SEEN_SCORE) & (s106 >= SEEN_SCORE)


GATE = True               # landmarks that jump away from their neighbours without the head moving are dropped
GATE_JUMP = 0.25          # share of the face size: how far a frame's landmarks may sit from what its neighbours say
GATE_SHAPE = 0.12         # share of the face size: how far the landmark shape may differ from its neighbours'
GATE_R = 2                # neighbours each side
GATE_MODE = "soft"        # "soft": the measurement's noise raised GATE_SOFT times; "drop": no measurement
GATE_SOFT = 10.0


def gate_outliers(z: np.ndarray, ok: np.ndarray, size: np.ndarray, nose: Optional[np.ndarray] = None) -> np.ndarray:
    """ok with the frames whose landmarks are a wild measurement taken out (j2751, LNGSHOT Bananas: on defocused dark
    faces and extreme close-ups both landmark models jumped a whole face width between frames, 45 % of it without the
    head moving, and the smoothed track followed a third of it). A frame goes when its landmarks sit far from where
    its neighbours put them (moved with the body's nose, so a fast real move stays), or when their shape differs from
    the neighbours' (a tangle). z: (P,T,68,2); ok, size: (P,T); nose: (P,T,2) or None. The track coasts over them."""
    P, T = ok.shape
    out = ok.copy()
    for p in range(P):
        idx = np.where(ok[p])[0]
        if len(idx) < 3:
            continue
        for i in idx:
            nb = [j for j in range(i - GATE_R, i + GATE_R + 1) if j != i and 0 <= j < T and ok[p, j]]
            if len(nb) < 2:
                continue
            sz = float(size[p, i]) if np.isfinite(size[p, i]) and size[p, i] > 0 else None
            if sz is None:
                continue
            ci = z[p, i].mean(0)
            preds = []
            shapes = []
            for j in nb:
                cj = z[p, j].mean(0)
                mv = np.zeros(2)
                if nose is not None and np.isfinite(nose[p, i]).all() and np.isfinite(nose[p, j]).all():
                    mv = nose[p, i] - nose[p, j]
                preds.append(cj + mv)
                shapes.append((z[p, j] - cj) / max(1e-6, float(size[p, j]) if np.isfinite(size[p, j]) else sz))
            pred = np.median(np.array(preds), 0)
            far = float(np.hypot(*(ci - pred))) / sz
            shp = (z[p, i] - ci) / sz
            ref = np.median(np.array(shapes), 0)
            dev = float(np.median(np.hypot(*(shp - ref).T)))
            if far > GATE_JUMP or dev > GATE_SHAPE:
                out[p, i] = False
    return out


# (11/30, LNGSHOT WANNA GO teaser p3: f20..28, f189..214, f280..298) a face in plain view behind someone, its body hidden: the whole-body
# model gave no face points and the 106-point model was given no crop, while the face detector (YuNet, its eyes and nose kept per person in
# raw["face_yunet"]) saw the face on every one of those frames; the face edits left it bare for up to 26 frames. Such a frame takes the
# landmarks of the nearest frame (within YUNET_BRIDGE frames) that has them, moved, turned and scaled onto the detector's eyes and nose, at
# YUNET_BRIDGE_SCORE of that frame's scores (the tracker leans on its neighbours more). Not across a cut break, not when the eyes' spacing
# differs from the donor's by more than YUNET_BRIDGE_SCALE (another face, a head turned far round).
YUNET_BRIDGE = 30
YUNET_BRIDGE_SCORE = 0.8
YUNET_BRIDGE_SCALE = (0.7, 1.4)
YUNET_BRIDGE_MIN = 0.6     # the detector's score
YUNET_BRIDGE_FLOOR = 0.6   # the drawn face's scores at least this (fused scale, 0..1)
YUNET_BRIDGE_REDRAW = 0.12  # a tangled frame is redrawn when its eyes and nose are this far (face sizes) from where the detector puts them
YUNET_BRIDGE_ANY = 0.2    # no donor in reach: a clean frame anywhere in the shot whose eyes-and-nose shape is within this (0: none)


# (11/30, the same face, f0..19, as the analysis left it) neither landmark model was on the face: the whole-body model drew it, sure of itself,
# on the collar a face height below (eyes 190 px under the detector's), the 106-point model on nothing. The face detector (YuNet) had it right.
# A landmark source whose eyes and nose lie further than YUNET_CHECK face sizes from the detector's on a frame is left out there (the bridge
# below then draws the face from a frame where they agree).
YUNET_CHECK = 0.35

# (12/12, the user's test001: a close-up, the face 2,850 px wide and partly out of the frame; the face lost on 8 of 86 frames and drawn a
# third to a half of its size on 14 more, both landmark models right on every frame) raw["face_yunet"] is kept in the body's order of left
# and right: orient.fix_left_right swaps the detector's eyes with the body models' (a back view, or as here a shot with no body to tell,
# where the body models guess: swapped on 39 of the 86 frames). The landmark models never swap theirs. With its eyes swapped the detector
# "put the face somewhere else" (0.35 face sizes off: left out by the check on 21 frames) and the bridge drew the donor's face turned over
# onto the swapped eyes, 575 to 980 px wide. Read here the detector's eyes are put in the face's own order, the one the landmark models
# use: seen from the person's right eye to the left, the nose lies to the right hand (image y down; a turn of the picture keeps it).
# False: as before.
YUNET_EYE_ORDER = True


def yunet_face(y: np.ndarray) -> np.ndarray:
    """The detector's points of one frame (raw["face_yunet"][p, t]: nose, left eye, right eye first) as (left eye, right eye, nose) x, y in
    the face's own order of left and right (YUNET_EYE_ORDER)."""
    le, re, n = (np.asarray(y[i, :2], np.float64) for i in (1, 2, 0))
    if YUNET_EYE_ORDER and np.isfinite(le).all() and np.isfinite(re).all() and np.isfinite(n).all():
        v, w = le - re, n - re
        if float(v[0] * w[1] - v[1] * w[0]) < 0.0:
            le, re = re, le
    return np.array([le, re, n])


def yunet_check(store: TrackStore, src: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """src (P,N,68,3) with the frames left out where its eyes and nose are far from the face detector's (YUNET_CHECK). A copy when anything
    was left out."""
    yn = getattr(store, "raw", {}).get("face_yunet")
    if yn is None or src is None:
        return src
    out = None
    P, N = src.shape[:2]
    for p in range(min(P, yn.shape[0])):
        for t in range(min(N, yn.shape[1])):
            y = yn[p, t]
            if not (np.isfinite(y[:3, :2]).all() and float(np.nanmin(y[:3, 2])) >= YUNET_BRIDGE_MIN):
                continue
            L = src[p, t, :, :2]
            if not np.isfinite(L).all():
                continue
            ey = float(np.hypot(*(y[1, :2] - y[2, :2])))
            if ey < 4:
                continue
            fsz = face_size(src[p, t])
            ref = max(ey * 2.2, fsz if np.isfinite(fsz) else 0.0)      # (the face's size: eye spacing x 2.2 when turned, the landmarks' own)
            got = np.array([L[42:48].mean(0), L[36:42].mean(0), L[30]])
            want = yunet_face(y)
            off = float(np.median(np.hypot(*(got - want).T))) / max(ref, 1e-6)
            if off > YUNET_CHECK:
                if out is None:
                    out = src.copy()
                out[p, t] = np.nan
    return src if out is None else out


def yunet_bridge(store: TrackStore, raw: np.ndarray, frame_range: Tuple[int, int]) -> np.ndarray:
    """raw (P,N,68,3) fused landmarks with the frames that have none but a detected face (raw["face_yunet"]) filled from their nearest
    neighbour with landmarks (YUNET_BRIDGE). A copy when anything was filled."""
    yn = getattr(store, "raw", {}).get("face_yunet")
    if yn is None or raw is None:
        return raw
    a, b = frame_range
    out = None
    brk = set()
    try:
        brk = set(int(x) for x in store.breaks())
    except Exception:
        pass
    P = raw.shape[0]
    for p in range(P):
        have = np.isfinite(raw[p, :, :, :2]).all((1, 2))
        if not have[a:b].any():
            continue
        # donors: frames whose landmarks are a clean face (no tangled part: a donor whose mouth and jaw were a tangle drew them so everywhere)
        idx = np.array([t for t in np.where(have)[0] if not bad_regions(raw[p, t, :, :2])], int)
        if not len(idx):
            continue
        # where the landmarks' eye centres and nose tip sit against the detector's points on this face (its eyes 15..25 px higher here),
        # in the eye line's own frame (along it, below it; eye spacings), the median over the clean frames with both
        offs = []
        for d in idx:
            yd = yn[p, d]
            if not (np.isfinite(yd[:3, :2]).all() and float(np.nanmin(yd[:3, 2])) >= YUNET_BRIDGE_MIN):
                continue
            Ld = raw[p, d, :, :2].astype(np.float64)
            got = np.array([Ld[42:48].mean(0), Ld[36:42].mean(0), Ld[30]])
            ref = yunet_face(yd)
            u = ref[1] - ref[0]
            sp = float(np.hypot(*u))
            if sp < 4:
                continue
            u = u / sp
            nrm = np.array([-u[1], u[0]])
            dlt = got - ref
            offs.append(np.stack([dlt @ u, dlt @ nrm], 1) / sp)
        off = np.median(np.array(offs), 0) if len(offs) >= 5 else np.zeros((3, 2))
        clean = set(int(x) for x in idx)
        for t in range(a, b):
            # a frame with no landmarks, or with a tangle (the models lost on this face: f16 of the same face had its eyes and mouth in a knot)
            if t in clean or not bool(store.present[p, t]):
                continue
            y = yn[p, t]
            if not (np.isfinite(y[:3, :2]).all() and float(np.nanmin(y[:3, 2])) >= YUNET_BRIDGE_MIN):
                continue
            dst = yunet_face(y)                                                       # (left eye, right eye, nose, the face's own order)
            dd = float(np.hypot(*(dst[0] - dst[1])))
            if dd < 4:
                continue
            u_ = (dst[1] - dst[0]) / dd
            dst = dst + dd * (off[:, :1] * u_[None] + off[:, 1:] * np.array([-u_[1], u_[0]])[None])     # where the landmarks would be
            if have[t]:
                # a tangled frame is redrawn only where its eyes and nose lie off where the detector puts them by YUNET_BRIDGE_REDRAW of the
                # face's size (a tangle of the mouth or the jaw on a turned face whose eyes and nose are right stays as the models left it)
                Lt = raw[p, t, :, :2].astype(np.float64)
                gt = np.array([Lt[42:48].mean(0), Lt[36:42].mean(0), Lt[30]])
                fsz_t = face_size(raw[p, t])
                ref_t = max(2.2 * dd, fsz_t if np.isfinite(fsz_t) else 0.0)
                if float(np.median(np.hypot(*(gt - dst).T))) < YUNET_BRIDGE_REDRAW * ref_t:
                    continue
            # the donor: of the frames with landmarks within reach (no cut break between), the one whose eye spacing and eyes-to-nose shape
            # are nearest the detector's (the face turned the same way: a frontal smile is not drawn from a three-quarter view), then the
            # nearest; when none in reach fits, the best fitting clean frame of the shot (YUNET_BRIDGE_ANY: a face looking up for 20 frames
            # before its first clean frame, which is turned away)
            def _shape(e1, e2, n):
                v = e2 - e1
                vv = max(float(np.dot(v, v)), 1e-9)
                w = n - e1
                return float(np.dot(w, v) / vv), float((v[0] * w[1] - v[1] * w[0]) / vv)     # along the eye line, below it

            sd = _shape(dst[0], dst[1], dst[2])
            best, bkey = None, None
            for near in (True, False):
                if not near and (best is not None or not YUNET_BRIDGE_ANY):
                    break
                for d in (idx[np.abs(idx - t) <= YUNET_BRIDGE] if near else idx):
                    d = int(d)
                    lo, hi = min(d, t), max(d, t)
                    if any(lo < k <= hi for k in brk):
                        continue
                    L_ = raw[p, d, :, :2].astype(np.float64)
                    src_ = np.array([L_[42:48].mean(0), L_[36:42].mean(0), L_[30]])     # the person's left eye, right eye, nose tip
                    ds_ = float(np.hypot(*(src_[0] - src_[1])))
                    if ds_ < 1e-3 or (near and not (YUNET_BRIDGE_SCALE[0] <= dd / ds_ <= YUNET_BRIDGE_SCALE[1])):
                        continue
                    sh = _shape(src_[0], src_[1], src_[2])
                    key = abs(sh[0] - sd[0]) + abs(sh[1] - sd[1]) + (0.004 * abs(d - t) if near else 0.0005 * abs(d - t))
                    if not near and key > YUNET_BRIDGE_ANY:
                        continue
                    if bkey is None or key < bkey:
                        best, bkey = (d, src_), key
            if best is None:
                continue
            d, src = best
            L = raw[p, d, :, :2].astype(np.float64)
            # similarity transform (least squares) of the three points
            ms, md = src.mean(0), dst.mean(0)
            S0, D0 = src - ms, dst - md
            den = float((S0 ** 2).sum())
            aa = float((S0[:, 0] * D0[:, 0] + S0[:, 1] * D0[:, 1]).sum()) / den
            bb = float((S0[:, 0] * D0[:, 1] - S0[:, 1] * D0[:, 0]).sum()) / den
            R = np.array([[aa, -bb], [bb, aa]])
            Ln = (L - ms) @ R.T + md
            if out is None:
                out = raw.copy()
            out[p, t, :, :2] = Ln
            # (the detector is sure of this face: a donor its models were unsure of does not make it a face to drop)
            out[p, t, :, 2] = np.maximum(np.nan_to_num(raw[p, d, :, 2]) * YUNET_BRIDGE_SCORE, YUNET_BRIDGE_FLOOR)
    return raw if out is None else out


def solve_face(store: TrackStore, fs: Optional[SV.FrameSource], frame_range: Tuple[int, int],
               smoothing: float = 0.35, progress: Optional[Callable[[float, str], None]] = None) -> None:
    a, b = frame_range
    fr, f106 = store.face_raw, getattr(store, "face106_raw", None)
    if YUNET_CHECK > 0:
        try:
            fr = yunet_check(store, fr)
            f106 = yunet_check(store, f106)
        except Exception:
            import traceback
            traceback.print_exc()
    fr, f106 = clean_sources(fr, f106)
    fused = fuse_sources([(fr, 1.0), (f106, 2.0)])
    if fused is None or not np.isfinite(fused[..., :2]).any():
        store.has_face = False
        return
    raw = fused
    if YUNET_BRIDGE > 0:
        try:
            raw = yunet_bridge(store, raw, (a, b))
        except Exception:
            import traceback
            traceback.print_exc()
    P = raw.shape[0]
    frames = np.arange(a, b)
    T = len(frames)
    z = raw[:, a:b, :, :2].astype(np.float64)                 # (P,T,68,2)
    s = np.nan_to_num(raw[:, a:b, :, 2], nan=0.0)             # (P,T,68)
    size = np.full((P, T), np.nan)
    frontal = np.zeros((P, T))
    med = np.zeros((P, T))
    for p in range(P):
        for i in range(T):
            lm = raw[p, a + i]
            if not np.isfinite(lm[:, :2]).any():
                continue
            fsz = face_size(lm)
            size[p, i] = fsz
            # judged on the eyes, nose and mouth: under hard side light half the jaw line is in black shadow
            # (or under hair) with low scores, while the features that the edits need are clear
            med[p, i] = float(np.median(s[p, i, 27:68]))
            e1, e2 = lm[36, :2], lm[45, :2]
            if np.isfinite(fsz) and fsz > 0 and np.isfinite(e1).all() and np.isfinite(e2).all():
                frontal[p, i] = np.hypot(*(e2 - e1)) / fsz
        size[p] = SV._smooth_series(size[p], 5)
    present = store.present[:, a:b]
    ok = present & np.isfinite(size) & (size > 10) & (med > 0.4)
    # landmarks of a tiny face are not precise enough for eye-level edits: fade in from 16 to 40 px wide
    size_w = np.clip((np.nan_to_num(size, nan=0.0) - 16.0) / 24.0, 0, 1)
    vis_raw = np.clip((med - 0.4) / 0.3, 0, 1) * np.clip((frontal - 0.18) / 0.15, 0, 1) * size_w * ok
    # a person with her back to the camera has no face to edit, whatever the models make of the back of the head.
    # Unless the head itself shows a face: the face detector finds one there and both landmark models are sure of
    # the eyes, nose and mouth. A face turned down or three quarters away while the body shows its back (leaning
    # over a table, 2611 cut 007) is a face to edit, whatever the body says.
    fd = getattr(store, "facing", None)
    if fd is not None:
        fdir = fd[:, a:b]
        seen = face_seen(store, f106, med, a, b) if FACE_SEEN_OVERRIDE else np.zeros(med.shape, bool)
        fac = np.where(np.isfinite(fdir), np.clip((fdir + 0.25) / 0.6, 0, 1), 1.0)
        vis_raw = vis_raw * np.where(seen, 1.0, fac)
        ok = ok & ~(np.isfinite(fdir) & (fdir < -0.3) & ~seen)
    if GATE:
        try:
            nose = store.final[:, a:b, 0, :2].astype(np.float64)
        except Exception:
            nose = None
        okg = gate_outliers(z, ok, size, nose)
        gated = ok & ~okg
        store.face_gated = int(gated.sum())
        if GATE_MODE == "drop":
            ok = okg
    else:
        gated = np.zeros(ok.shape, bool)
    # landmarks of a face that is turned away carry no information
    R = np.where(ok[..., None] & (s > 0.15),
                 (0.010 * np.nan_to_num(size, nan=100.0)[..., None] / np.maximum(s, 0.05)) ** 2, np.inf)
    # a wild measurement is all but ignored (the track follows its neighbours) but the face stays: dropped outright,
    # a run of them broke the track (j2753: 8 % fewer face frames)
    R = np.where(gated[..., None], R * GATE_SOFT ** 2, R)
    x = _track_points(store, fs, frames, z, R, ok, size, smoothing, progress)
    # where even the tracked landmarks are a tangle (both models lost on a dark, blurred or turned face in the
    # crowd), face edits and skin masks fade out rather than follow them
    for p in range(P):
        for i in range(T):
            if vis_raw[p, i] > 0 and np.isfinite(x[p, i]).all():
                nb = len(bad_regions(x[p, i]))
                if nb:
                    vis_raw[p, i] *= 0.6 if nb == 1 else 0.0
    # visibility: smoothed, and landmarks dropped where the face is not usable
    k = 3
    vis = np.zeros((P, T), np.float32)
    for p in range(P):
        v = np.pad(vis_raw[p], k, mode="edge")
        vis[p] = np.lib.stride_tricks.sliding_window_view(v, 2 * k + 1).mean(1)
    vis = np.where(present, vis, 0.0)
    out = np.concatenate([x, np.clip(s, 0, 1)[..., None]], -1).astype(np.float32)
    out[vis < 0.08] = np.nan
    store.face[:, a:b] = out
    store.face_vis[:, a:b] = vis
    store.has_face = True


def hand_size(h: np.ndarray) -> float:
    """Wrist to middle finger knuckle (21-point hand), px."""
    w, m = h[0, :2], h[9, :2]
    if np.isfinite(w).all() and np.isfinite(m).all():
        return float(np.hypot(*(m - w)))
    pts = h[np.isfinite(h[:, :2]).all(1), :2]
    if len(pts) >= 4:
        return float(np.hypot(*(pts.max(0) - pts.min(0)))) * 0.45
    return float("nan")


def solve_hands(store: TrackStore, fs: Optional[SV.FrameSource], frame_range: Tuple[int, int],
                smoothing: float = 0.25, progress: Optional[Callable[[float, str], None]] = None) -> None:
    a, b = frame_range
    fused = fuse_sources([(store.hand_raw, 1.0), (store.hand21_raw, 2.0)])
    if fused is None:
        store.has_hands = False
        return
    P = fused.shape[0]
    frames = np.arange(a, b)
    T = len(frames)
    out = np.full((P, T, NH, 3), np.nan, np.float32)
    for h in range(2):
        sl = slice(h * 21, (h + 1) * 21)
        raw = fused[:, a:b, sl]
        z = raw[..., :2].astype(np.float64)
        s = np.nan_to_num(raw[..., 2], nan=0.0)
        size = np.full((P, T), np.nan)
        med = np.zeros((P, T))
        for p in range(P):
            for i in range(T):
                hs = hand_size(raw[p, i])
                size[p, i] = hs
                # judged on the eyes, nose and mouth: under hard side light half the jaw line is in black shadow
            # (or under hair) with low scores, while the features that the edits need are clear
            med[p, i] = float(np.median(s[p, i, 27:68]))
            size[p] = SV._smooth_series(size[p], 5)
        ok = store.present[:, a:b] & np.isfinite(size) & (size > 4) & (med > 0.35)
        R = np.where(ok[..., None] & (s > 0.2), (0.04 * np.nan_to_num(size, nan=40.0)[..., None] / np.maximum(s, 0.05)) ** 2,
                     np.inf)
        x = _track_points(store, fs, frames, z, R, ok, size, smoothing, None, max_coast=2)
        sc = np.where(ok[..., None], np.clip(s, 0, 1), 0.0)
        res = np.concatenate([x, sc[..., None]], -1).astype(np.float32)
        res[~ok] = np.nan
        out[:, :, sl] = res
        if progress:
            progress(0.5 * (h + 1), "손 추적")
    store.hand[:, a:b] = out
    store.has_hands = bool(np.isfinite(out[..., :2]).any())


def occlusion_fade(store: TrackStore, frame_range: Tuple[int, int], min_size: float, r: int = 3) -> None:
    """Fade a face out in the frames something passes in front of it (a hand, a leg in a high kick, a light
    stick, another dancer). The landmark models then still draw a face, on whatever covers it, and its skin
    colour (a leg, an arm) passes the skin model: the retouch would sit on the cover. The separate face
    detector (YuNet) does not see a face there while it sees one in the frames around (it keeps seeing heavily
    motion-blurred faces, so blur alone does not fade), and the 106-point model is much less sure of itself
    than it is on this face elsewhere.

    min_size: face width (source px) below which the face detector is not expected to find the face."""
    yn = getattr(store, "raw", {}).get("face_yunet")
    f106 = getattr(store, "face106_raw", None)
    if yn is None or f106 is None:
        return
    a, b = frame_range
    P = store.face.shape[0]
    for p in range(P):
        det = np.nan_to_num(yn[p, :, 0, 2]) > 0
        # the mean score of the frames whose landmarks are all there (only those are averaged: a frame without any
        # made numpy warn "Mean of empty slice" into the log at every analysis; the values are the same)
        okf = np.isfinite(f106[p, :, :, 2]).all(1)
        sc = np.full(len(okf), np.nan, f106.dtype)
        if okf.any():
            sc[okf] = np.nanmean(f106[p][okf][:, 27:68, 2], 1)
        typ = sc[det & np.isfinite(sc)]
        if len(typ) < 3:
            continue
        typ = float(np.median(typ))
        if typ <= 0:
            continue
        for t in range(a, b):
            if det[t] or store.face_vis[p, t] <= 0 or not np.isfinite(store.face[p, t, :, :2]).all():
                continue
            F = store.face[p, t, :, :2]
            if float(np.hypot(*(F[16] - F[0]))) < min_size:
                continue
            nb = [s for s in range(max(0, t - r), min(store.n, t + r + 1))
                  if s != t and det[s] and store.connected(min(s, t), max(s, t))]
            if not nb:
                continue                      # never seen by the detector around here: nothing to compare with
            ratio = float(sc[t] / typ) if np.isfinite(sc[t]) else 0.0
            occ = float(np.clip((0.7 - ratio) / 0.4, 0.0, 1.0))
            if occ > 0:
                store.face_vis[p, t] *= (1.0 - occ)
                if store.face_vis[p, t] < 0.08:
                    store.face[p, t] = np.nan
