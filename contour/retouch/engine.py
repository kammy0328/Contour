"""Retouch engine: skin, blemishes, wrinkles, dark circles, shine, tone, grain, lips, teeth, eye whites, knees.

Everything happens before the warp, in Y/Cb/Cr, with masks built from the tracked face landmarks and
skeleton on the proxy frame. The same code serves the preview (8-bit RGB proxy) and the render (native
planes: 4:2:2 / 4:4:4 YUV, or float RGB), so what you see is what renders.
"""
from __future__ import annotations

import os
import threading
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from . import gpuops as _GPU   # (11/24) cv2 with its GaussianBlur on the GPU when engine.GPU_MASKS is on (see gpuops)
cv2 = _GPU.proxy()

from . import bodyskin as BS
from . import bodyspots as BP
from . import bodytone as BTN
from . import detect as DT
from . import skin as SK
from ..core.params import RETOUCH_KEYS
from ..track import skeleton as S


# Where the time of preparing and retouching goes, for a measurement (tools, the PC test jobs): TIMING = {} switches
# it on, and every stage adds its seconds and its count under its name. None (always, in the app): nothing is kept.
TIMING: Optional[dict] = None


_TM_OPEN = threading.local()


class _tm:
    """with _tm("stage"): ...  adds the block's seconds to TIMING["stage"] = [seconds, calls, its own seconds] when
    TIMING is on. Its own seconds: without the stages measured inside it on the same thread (a frame's masks made
    while a neighbour's are steadied count for the frame's masks, not for the steadying)."""
    __slots__ = ("name", "t0", "inner")

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        if TIMING is not None:
            import time
            self.inner = 0.0
            st_ = _TM_OPEN.__dict__.setdefault("stack", [])
            st_.append(self)
            self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        d = TIMING
        if d is not None and getattr(self, "t0", None) is not None:
            import time
            dt = time.perf_counter() - self.t0
            st_ = _TM_OPEN.__dict__.get("stack") or []
            if st_ and st_[-1] is self:
                st_.pop()
                if st_:
                    st_[-1].inner += dt
            e = d.setdefault(self.name, [0.0, 0, 0.0])
            e[0] += dt
            e[1] += 1
            if len(e) > 2:
                e[2] += dt - self.inner
        return False


@dataclass
class Job:
    p: int
    pid: int
    v: Dict[str, float]                    # values as fractions (0.4 = 40 %)
    keep: float
    scope: str
    grain_size: float
    face: Optional[np.ndarray]             # (68,3) source px
    face_w: float
    scale: float
    skin: Optional[SK.SkinJob] = None
    masks: Dict[str, np.ndarray] = field(default_factory=dict)   # proxy resolution, float32 0..1
    wf_src: float = 0.0                    # face width, source px
    wf_arm: float = 0.0                    # the armpit stage's own size reference (a face width, source px: ARMPIT_FACE_PER_RADIUS times its zone's radius) for a person whose face is not in the picture
    blemish_size: float = 0.5              # 0..1 largest spot taken by the blemish removal
    sharp_q: float = 1.0                   # this frame's skin sharpness over that of the frames round it
    # where the skin's flaws are (detect.py), found once per frame and held steady through time (1.19):
    # {"box": (x0, y0, x1, y1) in proxy px, "maps": {kind: uint8 (h, w)}, "thumb": uint8 luma (for the alignment check)}
    det: Optional[dict] = None
    # body skin (1.23, retouch.bodyskin): {"ref": the face width a body of this size has (source px), "model": the
    # body skin's colour model of this frame, "parsed": the body parser was used, "box": the person's piece,
    # "mask": where the body skin effects go (bodyskin.pack_mask: the piece of the analysis picture that is not empty)}
    body: Optional[dict] = None
    body_keep: float = 0.6                 # 결 보존: share of the fine texture the body smoothing gives back
    body_size: float = 0.4                 # 0..1 largest spot taken by the body blemish removal
    bdet: Optional[dict] = None            # the body's spot candidates of this frame (retouch.bodyspots)
    bmarks: Optional[list] = None          # the operator's body spot marks as they lie on this frame
    fmarks: Optional[list] = None          # the operator's face spot marks on this frame (FACE_MARKS: norm_face_marks entries)
    fkeeps: Optional[list] = None          # (12/08) the operator's face keep marks on this frame (kind "keep"): left as the picture has them
    fhands: Optional[tuple] = None         # (FACE_MARK_HANDS) the hands' area on this frame where the job has face marks: ((h, w) of the analysis picture, (y0, y1, x0, x1), 0..1 there)
    forehead_hold: Optional[float] = None  # the forehead's hold from the skin stage of this frame (SKIN_FOREHEAD_HOLD / SKIN_FOREHEAD_AUTO); None = SKIN_FOREHEAD_HOLD
    forehead_cover: Optional[float] = None # how much of the lower forehead hair covers on this frame (SKIN_FOREHEAD_AUTO), for the record
    tone: Optional[dict] = None            # where the knees and the belly are (retouch.bodytone.person_geometry), source px
    focus_w: float = 1.0                   # the share of the retouch this person gets by the focus of its face (FOCUS_GATE), kept so prepare() can apply it again after it reads the slider values
    naso_pres: Optional[float] = None      # how far a nasolabial crease is there on this frame (FOLD_PRESENT), measured once
    turn: Optional[float] = None           # the face's turn (face_turn) held steady over the frames round this one (TURN_STEADY); None: this frame's own
    arm_axes: Optional[list] = None        # the armpit stage's hanging arms (ARMPIT_LINE_HOLD): [(the upper arm's angle from the vertical in degrees, weight 0..1, zone centre x, y, zone radius)] in proxy px
    chinrim: bool = False                  # (CHIN_RIM_MASK) the chin level's rim was made with this frame's masks (masks["chinrim"]; none there: no rim)
    slip: Optional[float] = None           # (CHIN_PEBBLE_SLIP) how far the face's landmarks lie off the path the frames before and after give them, in face widths (_face_slip); None: not known


@dataclass
class RetouchFrame:
    t: int
    jobs: List[Job]
    proxy_wh: Tuple[int, int]
    src_wh: Tuple[int, int]

    def empty(self) -> bool:
        return not self.jobs

    def union(self, names=None) -> Optional[np.ndarray]:
        out = None
        for j in self.jobs:
            for k, m in j.masks.items():
                if k in ("excl", "face_hold", "knee_visible") or (names is not None and k not in names):
                    continue
                out = m.copy() if out is None else np.maximum(out, m)
            if names is None or "body" in names:
                reviewed = (j.tone or {}).get("reviewed_skin")
                if reviewed is not None:
                    m = BS.unpack_mask(reviewed, self.proxy_wh[::-1])
                    out = m if out is None else np.maximum(out, m)
                b = self.body_area(j)
                if b is not None:
                    out = b if out is None else np.maximum(out, b)
        return out

    def body_area(self, j) -> Optional[np.ndarray]:
        """A job's body skin area at the analysis picture's size (float32), or None."""
        pm = (j.body or {}).get("mask") if getattr(j, "body", None) else None
        return BS.unpack_mask(pm) if pm is not None else None


# --------------------------------------------------------------------------- masks

def _poly(m: np.ndarray, pts: np.ndarray) -> None:
    cv2.fillPoly(m, [np.round(pts * 4).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=2)


def _curve(m: np.ndarray, pts: np.ndarray, thick: float) -> None:
    from ..warp.face import catmull
    c = catmull(np.asarray(pts, np.float64), 6)
    cv2.polylines(m, [np.round(c * 4).astype(np.int32)], False, 255, max(1, int(round(thick))), cv2.LINE_AA, 2)


def _sat(rgb_f: np.ndarray) -> np.ndarray:
    mx = rgb_f.max(-1)
    mn = rgb_f.min(-1)
    return (mx - mn) / np.maximum(mx, 1e-3)


def _luma(rgb_f: np.ndarray) -> np.ndarray:
    return rgb_f[..., 0] * 0.2126 + rgb_f[..., 1] * 0.7152 + rgb_f[..., 2] * 0.0722


def _feather(m: np.ndarray, sig: float) -> np.ndarray:
    f = m.astype(np.float32) / 255.0 if m.dtype == np.uint8 else m.astype(np.float32)
    if sig > 0.3:
        f = cv2.GaussianBlur(f, (0, 0), sig)
    return np.clip(f, 0, 1)


FOLD_COVER_GUARD = float(__import__('os').environ.get('IWALY_FOLD_COVER_GUARD', '1'))    # 0..1: the fold bands stay off a hand or arm in front of the face and a margin round it (c057 f152: fingers over the mouth, the gaps between them were "folds"); 0 = as before
FOLD_COVER_SHARE = (0.03, 0.25)   # of the band on the limb: no turning down below the first, none of the band's work left at the second
FOLD_COVER_MARGIN = 0.035  # of the face width: how far round the limb's cover the bands stay off


FOLD_FEATHER = 0.0         # of the face width: the fold bands' edge feathered by this (Gaussian), so the fill fades out instead of stopping at a rim (c048, 11/24). 0 = as before
FOLD_PARSE_GUARD = 1.0     # 0..1: the fold bands stay off what the face parser sees as hair, a hand or clothes in front of the face (2611 IWALY feedback 11/23: c043 f161 hair across the nose and cheek, c045 f0 the fist at the mouth);
                           # the parser's own skin gate (skin.parse_gate: 1 on skin, down to 0.03 on what lies over it). 0 = as before
NASO_BULGE = 0.16          # how far out (share of the nose-wing-to-mouth-corner distance) the nasolabial band bulges: a smile pushes the fold out over the raised cheek (c048 f47, c051 f0, c033 f48: the fold was not in the band). 0.10 = as before
NASO_WIDE_MUL = 1.25        # factor on the width of the nasolabial band of the stages (1 = as before)


def _face_hair_hold(parse, cloth, lm, shape):
    """Current occluder evidence over the face, feathered outside its measured core."""
    h, w = shape
    hull = np.zeros(shape, np.uint8)
    points = np.rint(lm[:27, :2]).astype(np.int32)
    cv2.fillConvexPoly(hull, cv2.convexHull(points), 1)
    width = float(np.linalg.norm(lm[16, :2] - lm[0, :2]))
    sigma = max(1.0, 0.014 * width)
    region = cv2.GaussianBlur(hull.astype(np.float32), (0, 0), sigma)
    blocked = np.zeros(shape, np.float32)
    if parse is not None:
        # Eyes and lips are intentionally outside parsed skin. Preserve their own effects.
        features = np.zeros(shape, np.uint8)
        for start, end in ((17, 22), (22, 27), (36, 42), (42, 48), (48, 60)):
            pts = np.rint(lm[start:end, :2]).astype(np.int32)
            cv2.fillConvexPoly(features, cv2.convexHull(pts), 1)
        radius = max(1, int(round(sigma * 2)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        features = cv2.dilate(features, kernel)
        blocked = ((1 - _ss(0.12, 0.75, parse["skin"])) * parse["cover"]
                   * float(parse.get("trust", 1)) * (1 - features))
    if cloth is not None:
        from ..track.skincloth import HAIR
        hair = cv2.resize((cloth == HAIR + 1).astype(np.float32), (w, h),
                          interpolation=cv2.INTER_NEAREST)
        blocked = np.maximum(blocked, hair)
    core = np.clip(blocked * region, 0, 1).astype(np.float32)
    return np.maximum(core, cv2.GaussianBlur(core, (0, 0), sigma))


def _forehead_cover(parse, alpha, lm):
    """How much of the lower forehead (FOREHEAD_BAND above the brows) is not face skin to the face parser: bangs over it. 0..1, or None
    (no parser, no brows, or too little of the band inside the person's matte and the picture)."""
    if parse is None or parse.get("skin") is None or lm is None:
        return None
    L = np.asarray(lm[:, :2], np.float64)
    if not np.isfinite(L[[0, 8, 16, 17, 21, 22, 26, 27]]).all():
        return None
    sk = parse["skin"]
    h, w = sk.shape[:2]
    wf = float(np.hypot(*(L[16] - L[0])))
    if wf < 8:
        return None
    up = L[27] - L[8]
    up = up / max(1e-6, float(np.hypot(*up)))
    a_, b_ = FOREHEAD_BAND
    br = L[17:27]
    poly = np.vstack([br + up * (a_ * wf), (br + up * (b_ * wf))[::-1]])
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int) + 1
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    band = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(band, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
    wgt = band.astype(np.float32)
    if alpha is not None and alpha.shape[:2] == (h, w):
        wgt = wgt * np.clip(alpha[y0:y1, x0:x1], 0, 1)
    full = float(band.sum())
    if full < 9 or float(wgt.sum()) < 0.4 * full:
        return None
    skin = _ss(0.3, 0.7, sk[y0:y1, x0:x1].astype(np.float32))
    return float(1.0 - (skin * wgt).sum() / max(1e-6, float(wgt.sum())))


def _fold_fade(mask, lm):
    """FOLD_EDGE_FADE (Mac IWALY): the fold band's mask fades in from its own edge (_feather_fold); off: the mask as it is (1.25.0)."""
    return _feather_fold(mask, lm) if FOLD_EDGE_FADE > 1e-4 else mask


def _feather_fold(mask, lm):
    # Feather towards the interior so a fold cannot expand into hair or the mouth.
    width = float(np.linalg.norm(lm[16, :2] - lm[0, :2]))
    support = (mask > 0.01).astype(np.uint8)
    distance = cv2.distanceTransform(support, cv2.DIST_L2, 5)
    return mask * _ss(0, max(2.0, 0.028 * width), distance)


def _parse_off(m: np.ndarray, parse, lm) -> np.ndarray:
    """The fold band without the ground the face parser sees as hair / hand / clothes (FOLD_PARSE_GUARD)."""
    if FOLD_PARSE_GUARD <= 1e-4 or parse is None or lm is None:
        return m
    try:
        Wf = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
        g = SK.parse_gate(parse, Wf, True)
        if g is None or g.shape != m.shape:
            return m
        return (m * (1.0 - float(min(FOLD_PARSE_GUARD, 1.0)) * (1.0 - np.clip(g, 0, 1)))).astype(m.dtype)
    except Exception:
        return m


HAND_GUARD = 1.0          # 0..1 (2611 IWALY INT_c003 f48, 11/24: a fist at the chin; the limb cover missed it, the fold bands and the neck lines lifted the shadows round it into bright
                          # patches that jump from frame to frame): the fold bands (nasolabial, mouth lines) and the neck-line mask stay off every hand's area in the picture, taken
                          # from the hands' own keypoints (tracked, else the whole-body model's sure points), grown by HAND_GUARD_MARGIN of the face width
HAND_GUARD_MARGIN = 0.07
HAND_GUARD_REACH = 0.45     # of the forearm (elbow -> wrist): how far past the wrist the hand reaches
HAND_GUARD_RADIUS = 0.32    # of the forearm: the hand's half width
HAND_GUARD_MAXWF = (0.45, 0.22)  # (v2 review) of the face width: the most a hand reaches past the wrist and its half width
DARK_CHROMA = 0.3           # how far the under-eye's colour is taken to the cheek's (11/24, INT_c006: "눈 아래 색 빠짐" at 0.8); 0.8 = as before
NASO_SHADE_GUARD = (0.55, 0.72, 0.05)   # (11/28) the nasolabial band is left where it lies in a broad shadow: luma at this share of the face width's blur below [0] (to [1]) of the face's lit skin (None = off)
NASO_NOSTRIL_HOLD = 0.03     # of the face width: the nostrils and the nose's base grown by this are out of the nasolabial band (0 = off)
GPU_MASKS = None            # (11/24) 1: the Gaussian blurs of the mask making and the apply on the GPU (gpuops; same result as OpenCV); 0: OpenCV; None: env IWALY_GPU_MASKS
SKIN_FS_G = (0.95, 0.45, 0.18, 0.12, 0.14, 0.4)            # (2611 IWALY INT, 11/24: the pebbled skin of INT_c001 / c006 / c007 / c010 stayed) the gains of the skin stage's texture bands (skin.FS_G, finest
                            # to widest), set from here so a batch's settings can carry them; None = skin.FS_G as it is. INT_c006 f90 / INT_c001 f119: (1.35, 0.70, 0.30, 0.20, 0.20, 0.45)
SKIN_FS_NORM = None          # the skin stage's bands from blurs of the skin alone (skin.FS_NORM, set from here like SKIN_FS_G; None = skin.FS_NORM as it is)
SKIN_FOREHEAD_HOLD = 0.0    # 0..1: the forehead above the brows kept out of the skin stage (bangs over it: the strands flickered, INT_c005 11/24). 0 = as before
SKIN_FOREHEAD_AUTO = None   # (lo, hi): the forehead hold follows how much of the forehead hair covers on each frame (the face parser's skin over the lower
                            # forehead, inside the person's matte): none held under lo, all over hi (11/24 user: "앞머리가 이마 면적을 많이 차지하면 보정 의미가
                            # 없다", INT_c005). The hold is then the larger of this and SKIN_FOREHEAD_HOLD. None = off, as before
FOREHEAD_BAND = (0.03, 0.25)  # of the face width above the brows: the part of the forehead whose cover is measured
SKIN_BROW_HOLD = 0.02        # of the face width: the brows grown by this are kept out of the skin stage (0 = off, as before)
HAND_GUARD_SKIN_IN = 0.04   # of the face width: the skin stage is held off a hand only outside the face's outline moved in by this
HAND_GUARD_FEATHER = 0.03


def _hand_area(hands, shape, sx: float, sy: float, wf: float, arms=None) -> Optional[np.ndarray]:
    """0..1 at `shape`: the hull of each hand's keypoints (source px; sx, sy to the mask), and for each forearm (elbow, wrist; source px) a capsule from the wrist on past it by
    HAND_GUARD_REACH of the forearm (where the hand is, also a fist whose own points were not found), grown by HAND_GUARD_MARGIN * wf (wf in mask px) and soft."""
    if not hands and not arms:
        return None
    h, w = shape
    out = np.zeros((h, w), np.uint8)
    for el, wr in (arms or []):
        el = np.asarray(el, np.float64)[:2] * [sx, sy]
        wr = np.asarray(wr, np.float64)[:2] * [sx, sy]
        d = wr - el
        L = float(np.hypot(*d))
        if not np.isfinite(L) or L < 3:
            continue
        reach_ = HAND_GUARD_REACH * L
        rad_ = HAND_GUARD_RADIUS * L
        if HAND_GUARD_MAXWF is not None and wf > 0:
            # (v2 review, c034 f54: a forearm seen end-on, or the joints of a person behind, made the hand a disk wider than the face over the neck: the
            # neck's lines and the chin were left) a hand is no bigger than a face
            reach_ = min(reach_, HAND_GUARD_MAXWF[0] * wf)
            rad_ = min(rad_, HAND_GUARD_MAXWF[1] * wf)
        tip = wr + d / L * reach_
        rad = max(2, int(round(rad_)))
        cv2.line(out, tuple(int(round(v)) for v in wr), tuple(int(round(v)) for v in tip), 255, 2 * rad)
        cv2.circle(out, tuple(int(round(v)) for v in tip), rad, 255, -1)
        cv2.circle(out, tuple(int(round(v)) for v in wr), int(rad * 0.8), 255, -1)
    for hp in (hands or []):
        if hp is None:
            continue
        q = np.asarray(hp, np.float64)
        q = q[np.isfinite(q[:, :2]).all(1)][:, :2] if q.ndim == 2 else None
        if q is None or len(q) < 3:
            continue
        q = q * [sx, sy]
        cv2.fillConvexPoly(out, cv2.convexHull(np.round(q).astype(np.int32)), 255)
    if not out.any():
        return None
    r = max(1, int(round(HAND_GUARD_MARGIN * wf)))
    out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return np.clip(cv2.GaussianBlur(out.astype(np.float32) / 255.0, (0, 0), max(1.0, HAND_GUARD_FEATHER * wf)) * 1.2, 0, 1)


def _hand_area_local(hands, shape, sx: float, sy: float, wf: float, arms=None):
    """_hand_area as ((y0, y1, x0, x1), 0..1 there): the same values, worked only round what is drawn (0 outside the box). None: nothing."""
    if not hands and not arms:
        return None
    h, w = shape
    out = np.zeros((h, w), np.uint8)
    for el, wr in (arms or []):
        el = np.asarray(el, np.float64)[:2] * [sx, sy]
        wr = np.asarray(wr, np.float64)[:2] * [sx, sy]
        d = wr - el
        L = float(np.hypot(*d))
        if not np.isfinite(L) or L < 3:
            continue
        reach_ = HAND_GUARD_REACH * L
        rad_ = HAND_GUARD_RADIUS * L
        if HAND_GUARD_MAXWF is not None and wf > 0:
            # (v2 review, c034 f54: a forearm seen end-on, or the joints of a person behind, made the hand a disk wider than the face over the neck: the
            # neck's lines and the chin were left) a hand is no bigger than a face
            reach_ = min(reach_, HAND_GUARD_MAXWF[0] * wf)
            rad_ = min(rad_, HAND_GUARD_MAXWF[1] * wf)
        tip = wr + d / L * reach_
        rad = max(2, int(round(rad_)))
        cv2.line(out, tuple(int(round(v)) for v in wr), tuple(int(round(v)) for v in tip), 255, 2 * rad)
        cv2.circle(out, tuple(int(round(v)) for v in tip), rad, 255, -1)
        cv2.circle(out, tuple(int(round(v)) for v in wr), int(rad * 0.8), 255, -1)
    for hp in (hands or []):
        if hp is None:
            continue
        q = np.asarray(hp, np.float64)
        q = q[np.isfinite(q[:, :2]).all(1)][:, :2] if q.ndim == 2 else None
        if q is None or len(q) < 3:
            continue
        q = q * [sx, sy]
        cv2.fillConvexPoly(out, cv2.convexHull(np.round(q).astype(np.int32)), 255)
    bx, by, bw, bh = cv2.boundingRect(out)
    if bw <= 0 or bh <= 0:
        return None
    r = max(1, int(round(HAND_GUARD_MARGIN * wf)))
    sg = max(1.0, HAND_GUARD_FEATHER * wf)
    R = r + ((int(round(sg * 8.0 + 1.0)) | 1) // 2) + 3
    x0, x1, y0, y1 = max(0, bx - R), min(w, bx + bw + R), max(0, by - R), min(h, by + bh + R)
    c = cv2.dilate(out[y0:y1, x0:x1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return (y0, y1, x0, x1), np.clip(cv2.GaussianBlur(c.astype(np.float32) / 255.0, (0, 0), sg) * 1.2, 0, 1)


def _cover_off(m: np.ndarray, cover: Optional[np.ndarray], lm: np.ndarray) -> np.ndarray:
    """The fold band without the part on or next to a limb in front of the face (FOLD_COVER_GUARD)."""
    _dc = __import__('os').environ.get('IWALY_DUMP_COVER_MASKS')
    if _dc:
        try:
            _n = "%s_%d" % ("cov" if cover is not None else "nocov", int(round(float(m.sum()))))
            np.save(__import__('os').path.join(_dc, "fcov_%s_%d.npy" % (_n, id(m) % 100000)), np.stack([m.astype(np.float32), (np.zeros_like(m, np.float32) if cover is None else np.asarray(cover, np.float32))]))
        except Exception:
            pass
    if FOLD_COVER_GUARD <= 1e-4 or cover is None or lm is None:
        return m
    try:
        Wf = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
        c = (np.asarray(cover, np.float32) > 0.15).astype(np.uint8)
        if not c.any():
            return m
        r = max(1, int(round(FOLD_COVER_MARGIN * Wf)))
        c = cv2.dilate(c, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        g = cv2.GaussianBlur(c.astype(np.float32), (0, 0), max(1.0, 0.4 * r))
        tot = float(m.sum())
        # the share of the band that lies on or next to the limb: the cover's outline is coarse (a capsule round the hand's points: the fingertips
        # and the gaps between fingers stick out of it), so the band as a whole is turned down by that share as well
        fr = float((m * np.clip(g * 1.25, 0, 1)).sum()) / tot if tot > 1e-3 else 0.0
        fs = float(np.clip((fr - FOLD_COVER_SHARE[0]) / max(FOLD_COVER_SHARE[1] - FOLD_COVER_SHARE[0], 1e-3), 0.0, 1.0))
        return (m * (1.0 - np.clip(g * 1.25, 0, 1) * float(FOLD_COVER_GUARD)) * (1.0 - fs * float(FOLD_COVER_GUARD))).astype(m.dtype)
    except Exception:
        return m


ROI_MAX_SHARE = 0.85   # (12/05) a mask is made on its region while that is below this share of the picture (was 0.6; the same result either way)
MASK_ROI_BODY = 1.0    # (12/04) 1: the tone mask with body regions (a neck retouched) made on the face's and the regions' box too (MASK_ROI); 0: the whole picture
MASK_ROI = 1.0    # (11/24) 1: the fold bands, the under-eye crescents and the features' exclusion are made on the face's own region of the picture (the same result;
                 # a full-frame picture per person was most of their time: c034, 7 people, 20 s a frame)


def _roi_face(lm, shape, reach: float, margin: float, extra=None):
    """(inner (y0, y1, x0, x1), outer (Y0, Y1, X0, X1)) round the face's landmarks: inner holds every non-zero value of the mask (the landmarks' box grown by
    reach x the face width), outer what the mask reads round that (grown again by margin x the face width); None where it does not pay or cannot be."""
    h, w = shape
    if MASK_ROI <= 0.5 or lm is None or h * w <= 250000:
        return None
    L = np.asarray(lm, np.float64)[:, :2]
    if not np.isfinite(L).all():
        return None
    Wf = float(np.hypot(*(L[16] - L[0])))
    if Wf <= 4:
        return None
    r = reach * Wf + 6
    x0 = int(max(0, np.floor(L[:, 0].min() - r))); x1 = int(min(w, np.ceil(L[:, 0].max() + r)))
    y0 = int(max(0, np.floor(L[:, 1].min() - r))); y1 = int(min(h, np.ceil(L[:, 1].max() + r)))
    mg = int(np.ceil(margin * Wf)) + 10
    if extra is not None:
        # the non-zero part of `extra` held too (the region grown to its box); the margin no less than what the masks blur by (psoft: 3 px,
        # 25 taps)
        nz = np.asarray(extra) != 0
        if nz.shape != (h, w):
            return None
        ry, rx = np.flatnonzero(nz.any(1)), np.flatnonzero(nz.any(0))
        if len(ry):
            y0, y1 = min(y0, int(ry[0])), max(y1, int(ry[-1]) + 1)
            x0, x1 = min(x0, int(rx[0])), max(x1, int(rx[-1]) + 1)
        mg = max(mg, 16)
    X0, X1, Y0, Y1 = max(0, x0 - mg), min(w, x1 + mg), max(0, y0 - mg), min(h, y1 + mg)
    if not (x1 > x0 and y1 > y0) or (X1 - X0) * (Y1 - Y0) >= ROI_MAX_SHARE * h * w:
        return None
    return (y0, y1, x0, x1), (Y0, Y1, X0, X1)


def _roi_call(fn, lm, shape, reach: float, margin: float, crops, *rest, _with=None):
    """fn(lm, shape, *crops, *rest) made on the face's region (_roi_face) and set into a zero picture of `shape`; None where the region does not apply.
    _with: a mask whose non-zero part the result may hold too (body regions): the region grown to its box; its crop is the last of `crops`,
    given to fn after `rest` (fn(lm, shape, *crops[:-1], *rest, crops[-1]))."""
    rr = _roi_face(lm, shape, reach, margin, _with)
    if rr is None:
        return None
    (y0, y1, x0, x1), (Y0, Y1, X0, X1) = rr
    lmc = np.asarray(lm, np.float64).copy()
    lmc[:, 0] -= X0
    lmc[:, 1] -= Y0
    cr = [None if a is None else a[Y0:Y1, X0:X1] for a in crops]
    if _with is not None:
        loc = fn(lmc.astype(np.asarray(lm).dtype), (Y1 - Y0, X1 - X0), *cr[:-1], *rest, cr[-1])
    else:
        loc = fn(lmc.astype(np.asarray(lm).dtype), (Y1 - Y0, X1 - X0), *cr, *rest)
    out = np.zeros(tuple(shape) + loc.shape[2:], loc.dtype)
    out[y0:y1, x0:x1] = loc[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    return out



def _soft_local(shape, draw, pts, grow: int, sigma: float, gain: float = 1.0):
    """((y0, y1, x0, x1), soft 0..1 there) of shapes drawn by draw(canvas, (x0, y0)) round the points `pts` (mask px), grown by an ellipse `grow` px wide (0: not)
    and blurred by sigma: what the same drawn on the whole picture gives, inside a box that holds all of it (0 outside); None where nothing is drawn."""
    h, w = shape
    P = np.asarray(pts, np.float64).reshape(-1, 2)
    P = P[np.isfinite(P).all(1)]
    if len(P) == 0:
        return None
    k_ = (int(round(sigma * 8.0 + 1.0)) | 1) if sigma > 0 else 1
    R = (grow // 2 if grow > 1 else 0) + k_ // 2 + 3
    x0 = int(max(0, np.floor(P[:, 0].min()) - R)); x1 = int(min(w, np.ceil(P[:, 0].max()) + R + 1))
    y0 = int(max(0, np.floor(P[:, 1].min()) - R)); y1 = int(min(h, np.ceil(P[:, 1].max()) + R + 1))
    if x1 <= x0 or y1 <= y0:
        return None
    c = np.zeros((y1 - y0, x1 - x0), np.uint8)
    draw(c, (x0, y0))
    if not c.any():
        return None
    if grow > 1:
        c = cv2.dilate(c, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    f = c.astype(np.float32) / 255.0
    if sigma > 0:
        f = cv2.GaussianBlur(f, (0, 0), sigma)
    if gain != 1.0:
        f = np.clip(f * gain, 0, 1)
    return (y0, y1, x0, x1), f


def _times_local(m: np.ndarray, sl, fac: np.ndarray) -> np.ndarray:
    """m with m[box] *= fac (fac at the box), a new array of m's type; m itself is left as it is (it can be a kept mask)."""
    (y0, y1, x0, x1) = sl
    o = m.copy()
    o[y0:y1, x0:x1] = (o[y0:y1, x0:x1] * fac).astype(m.dtype)
    return o


def _hold_yc(mY: np.ndarray, mC: np.ndarray, loc, shY, shC):
    """mY, mC with (1 - the hold) over the hold's box (loc: _soft_local's (box, soft) on the luma's grid). mC is the hold at the chroma's grid: the
    same as resizing the whole hold picture where the chroma has the luma's size; otherwise the full hold picture is made and resized (as before)."""
    (y0, y1, x0, x1), f = loc
    mY = _times_local(mY, (y0, y1, x0, x1), 1.0 - f)
    if tuple(shC) == tuple(shY):
        mC = _times_local(mC, (y0, y1, x0, x1), 1.0 - f)
    else:
        full = np.zeros(tuple(shY), np.float32)
        full[y0:y1, x0:x1] = f
        mC = mC * cv2.resize(1.0 - full, (shC[1], shC[0]), interpolation=cv2.INTER_LINEAR)       # (as M() does)
    return mY, mC


def wrinkle_masks(lm: np.ndarray, shape, prob: np.ndarray, which: str, fth: float = 1.5,
                  wide: float = 1.0, paint: Optional[np.ndarray] = None) -> np.ndarray:
    """Nasolabial folds ('naso') or the lines down from the mouth corners ('mouth'). lm in mask px.
    wide > 1: a wider band where the fold is looked for (where it really is differs from face to face).
    MASK_ROI: made on the region round the bands (their extent, the feather's reach) with what it reads round that (lips, wings, the skin map, paint) taken
    from a wider region still, so every value inside is what the whole picture gives; 0 outside, as it is."""
    h, w = shape
    if MASK_ROI > 0.5 and lm is not None and h * w > 250000:
        try:
            L = np.asarray(lm, np.float64)[:, :2]
            Wf = float(np.hypot(*(L[16] - L[0])))
            if np.isfinite(L).all() and Wf > 4:
                pts = []
                for ala, corner in ((L[31], L[48]), (L[35], L[54])):
                    pts += [ala, corner]
                pts = np.asarray(pts + [L[8], L[48:60].mean(0)])
                reach = (0.085 * max(wide, 1.0) + 0.40 + 0.028 * 4.2 * max(fth, 0.5)) * Wf + 6      # the curves' bulge / end / width, the feather
                x0 = int(max(0, np.floor(pts[:, 0].min() - reach))); x1 = int(min(w, np.ceil(pts[:, 0].max() + reach)))
                y0 = int(max(0, np.floor(pts[:, 1].min() - reach))); y1 = int(min(h, np.ceil(pts[:, 1].max() + reach)))
                mg = int(np.ceil(0.20 * Wf)) + 10                                                    # what the terms round the band read (lips, wings, corners, skin map, paint)
                X0, X1, Y0, Y1 = max(0, x0 - mg), min(w, x1 + mg), max(0, y0 - mg), min(h, y1 + mg)
                if (X1 - X0) * (Y1 - Y0) < 0.6 * h * w and x1 > x0 and y1 > y0:
                    lmc = np.asarray(lm, np.float64).copy()
                    lmc[:, 0] -= X0
                    lmc[:, 1] -= Y0
                    pr_ = None if prob is None else prob[Y0:Y1, X0:X1]
                    pa_ = None if paint is None else paint[Y0:Y1, X0:X1]
                    loc = _wrinkle_masks_full(lmc.astype(np.asarray(lm).dtype), (Y1 - Y0, X1 - X0), pr_, which, fth, wide, pa_)
                    out = np.zeros((h, w), loc.dtype)
                    out[y0:y1, x0:x1] = loc[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
                    return out
        except Exception:
            import traceback
            traceback.print_exc()
    return _wrinkle_masks_full(lm, shape, prob, which, fth, wide, paint)


def _wrinkle_masks_full(lm: np.ndarray, shape, prob: np.ndarray, which: str, fth: float = 1.5,
                        wide: float = 1.0, paint: Optional[np.ndarray] = None) -> np.ndarray:
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    L = lm[:, :2]
    Wf = float(np.hypot(*(L[16] - L[0])))
    mc = L[48:60].mean(0)
    down = L[8] - L[27]
    down = down / max(np.hypot(*down), 1e-6)
    for ala, corner, sign in ((L[31], L[48], -1), (L[35], L[54], 1)):
        out = ala - L[33]
        out = out / max(np.hypot(*out), 1e-6)
        if which == "naso":
            a0 = ala + out * 0.06 * Wf - down * 0.03 * Wf
            c0 = corner + (corner - mc) * 0.22
            d = float(np.hypot(*(c0 - a0)))
            mid = (a0 + c0) / 2 + out * NASO_BULGE * d
            end = c0 + down * 0.20 * d + out * 0.04 * d
            _curve(m, np.array([a0, mid, c0, end]), 0.085 * Wf * wide)
        else:
            c0 = corner + (corner - mc) * 0.12
            ch = L[8] + (corner - L[8]) * 0.35
            end = c0 + (ch - c0) * 0.75 + out * 0.03 * Wf
            mid = (c0 + end) / 2 + out * 0.02 * Wf
            _curve(m, np.array([c0, mid, end]), 0.06 * Wf * wide)
    f = _feather(m, 0.028 * Wf * fth)
    # keep it on skin (never on the lips, in the nostrils or in the groove of the nose wings)
    lip = np.zeros((h, w), np.uint8)
    _poly(lip, L[48:60])
    # a soft ramp off the lips: a fill that stops hard at the lip outline leaves the shadow in the mouth corner
    # standing as a dark notch next to the lifted skin
    d = max(1, int(0.012 * Wf))
    lipf = np.clip(_feather(cv2.dilate(lip, np.ones((2 * d + 1, 2 * d + 1), np.uint8)), 0.03 * Wf) * 1.6, 0, 1)
    ala = _feather(_ala_mask(lm, (h, w)), 0.02 * Wf)
    # the mouth corners: the crease of the corner itself belongs to the mouth's shape. Lifting the skin around it
    # while the lips are left alone leaves the corner's shadow as a dark notch
    cz = np.zeros((h, w), np.uint8)
    for c in (L[48], L[54]):
        cv2.circle(cz, (int(round(c[0] * 4)), int(round(c[1] * 4))), max(4, int(0.045 * Wf * 4)), 255, -1,
                   cv2.LINE_AA, 2)
    cz = np.clip(_feather(cz, 0.035 * Wf) * 1.5, 0, 1)
    soft = np.clip(cv2.GaussianBlur(prob, (0, 0), max(1.0, 0.02 * Wf)) * 1.5, 0, 1)
    out = np.clip(f * 1.3, 0, 1) * soft * (1 - lipf) * (1 - cz) * (1 - ALA_KEEP * np.clip(ala * 1.2, 0, 1))
    if paint is not None:
        # face paint, drawn lines and hair strands across the cheek are dark lines too: never "folds" to fill.
        # But a deep smile line is a thin dark line too, and lies along the band: those are the fold itself
        pk = _paint_off_fold((paint > 0.2).astype(np.uint8), f, Wf)
        if pk is not None:
            k = max(3, int(0.012 * Wf) | 1)
            pk = cv2.dilate(pk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            out = out * (1 - np.clip(cv2.GaussianBlur(pk.astype(np.float32), (0, 0), max(0.8, 0.006 * Wf)) * 1.3, 0, 1))
    if which == "naso" and NASO_WING_TOP > 1e-4:
        # 2611 IWALY feedback 11/23 (c036 f14, c033 f48, c057: "코까지 보정"): the wide band reaches above the nose wings' level and lifts the wing's side and the cheek beside the bridge
        # (bright patches next to the nostrils). It fades out from NASO_WING_TOP_FROM (share of the face width) above the wings' level to NASO_WING_TOP_TO.
        try:
            ref = (L[31] + L[35]) / 2.0
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            u = (ref[0] - xx) * down[0] + (ref[1] - yy) * down[1]          # > 0: above the wings' level (towards the eyes)
            t0, t1 = NASO_WING_TOP_FROM * Wf, NASO_WING_TOP_TO * Wf
            sm = np.clip((u - t0) / max(t1 - t0, 1e-3), 0.0, 1.0)
            wgt = 1.0 - float(min(NASO_WING_TOP, 1.0)) * sm * sm * (3.0 - 2.0 * sm)
            out = (out * wgt).astype(out.dtype)
        except Exception:
            pass
    return out


def _paint_off_fold(pm: np.ndarray, band: np.ndarray, Wf: float) -> Optional[np.ndarray]:
    """The painted lines that are not the fold: inside the band, a line running along it (within 25 degrees of
    the band's own direction there) and long enough is the crease itself, not paint or a hair strand."""
    sel = pm & (band > 0.05).astype(np.uint8)
    if not sel.any():
        return None
    n, lab, stt, cen = cv2.connectedComponentsWithStats(sel, 8)
    if n <= 1:
        return None
    # the band's direction: across it the band's edge gradient, along it the curve
    bb = cv2.GaussianBlur(band.astype(np.float32), (0, 0), max(1.0, 0.03 * Wf))
    gx = cv2.Sobel(bb, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(bb, cv2.CV_32F, 0, 1, ksize=3)
    sw = max(1.0, 0.05 * Wf)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sw)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sw)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sw)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        ys, xs = _comp_yx(lab, stt, i)
        if len(xs) < 3:
            continue
        ln = float(np.hypot(stt[i, 2], stt[i, 3]))
        cx, cy = int(round(cen[i, 0])), int(round(cen[i, 1]))
        # the component's own direction
        P = np.stack([xs - xs.mean(), ys - ys.mean()]).astype(np.float64)
        ev, evec = np.linalg.eigh(P @ P.T)
        d_line = evec[:, 1]
        # the band's: perpendicular to its gradient
        a, b_, c_ = float(jxx[cy, cx]), float(jxy[cy, cx]), float(jyy[cy, cx])
        th = 0.5 * np.arctan2(2 * b_, a - c_)              # gradient direction
        d_band = np.array([-np.sin(th), np.cos(th)])
        along = abs(float(d_line @ d_band)) > np.cos(np.radians(25))
        if not (along and ln > 0.05 * Wf):
            keep[i] = True                                  # paint (or a strand): not to be filled
    out = keep[lab].astype(np.uint8) | (pm & (band <= 0.05).astype(np.uint8))
    return out if out.any() else None


def _ala_mask(lm: np.ndarray, shape) -> np.ndarray:
    """The wings of the nose with the groove where they meet the cheek (255). Not a crease to fill: it is
    the shape of the nose, and lifting it leaves a pale smudge beside the nostril."""
    L = lm[:, :2]
    Wf = float(np.hypot(*(L[16] - L[0])))
    m = np.zeros(shape, np.uint8)
    up = L[27] - L[33]
    up = up / max(np.hypot(*up), 1e-6)
    for ala, sign in ((L[31], -1.0), (L[35], 1.0)):
        side = L[31] - L[35] if sign < 0 else L[35] - L[31]
        side = side / max(np.hypot(*side), 1e-6)
        c = ala + side * 0.035 * Wf + up * 0.035 * Wf
        ang = float(np.degrees(np.arctan2(up[1], up[0])))
        cv2.ellipse(m, (int(round(c[0] * 4)), int(round(c[1] * 4))),
                    (max(4, int(0.085 * Wf * 4)), max(4, int(0.06 * Wf * 4))), ang, 0, 360, 255, -1,
                    cv2.LINE_AA, 2)
    return m


def feature_exclusion(lm: np.ndarray, shape) -> np.ndarray:
    """Eyes, brows, lips, mouth, nostrils and nose wings (soft), for things that must stay out of skin
    averages and fills (MASK_ROI: on the face's region, the same result)."""
    try:
        o_ = _roi_call(_feature_exclusion_full, lm, shape, 0.25, 0.02, [])
        if o_ is not None:
            return o_
    except Exception:
        import traceback
        traceback.print_exc()
    return _feature_exclusion_full(lm, shape)


def _feature_exclusion_full(lm: np.ndarray, shape) -> np.ndarray:
    L = lm[:, :2]
    Wf = float(np.hypot(*(L[16] - L[0])))
    m = SK._features_mask(lm, shape)
    inner = np.zeros(shape, np.uint8)
    _poly(inner, L[60:68])
    m = np.maximum(m, inner)
    m = np.maximum(m, _ala_mask(lm, shape))
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    return _feather(m, 0.012 * Wf)


def tone_mask(lm: Optional[np.ndarray], shape, prob: np.ndarray, alpha: Optional[np.ndarray], scope: str,
              face_w: float, fth: float = 1.5, body: Optional[np.ndarray] = None) -> np.ndarray:
    """Where skin brightness, tone, saturation and grain apply: the whole face (around the eyes too),
    softly; only the eyeballs and lips are left out. body: the chosen body regions (body_regions).
    MASK_ROI: made on the face's region (with body regions: the face's and theirs together), the same result."""
    if body is not None and lm is not None and MASK_ROI_BODY > 0.5:
        # (12/04, WANNA GO 074: a third of a render's time was this mask made over the whole 2560 x 1440 picture for every person
        # whose neck is retouched; a neck's region and the face's are a small part of it) the face's region and the body regions'
        # box together, when that is still small
        try:
            from ..core.project import scope_set as _ss
            if "face" in _ss(scope):
                o_ = _roi_call(_tone_mask_full, lm, shape, 1.0 + 0.04 * 4.2 * max(fth, 0.5), 0.06, [prob, alpha, body], scope, face_w, fth,
                               _with=body)
                if o_ is not None:
                    return o_
        except Exception:
            import traceback
            traceback.print_exc()
    if body is None and lm is not None:
        try:
            from ..core.project import scope_set as _ss
            if "face" in _ss(scope):
                o_ = _roi_call(_tone_mask_full, lm, shape, 1.0 + 0.04 * 4.2 * max(fth, 0.5), 0.06, [prob, alpha], scope, face_w, fth, None)
                if o_ is not None:
                    return o_
        except Exception:
            import traceback
            traceback.print_exc()
    return _tone_mask_full(lm, shape, prob, alpha, scope, face_w, fth, body)


def _tone_mask_full(lm: Optional[np.ndarray], shape, prob: np.ndarray, alpha: Optional[np.ndarray], scope: str,
                    face_w: float, fth: float = 1.5, body: Optional[np.ndarray] = None) -> np.ndarray:
    from ..core.project import scope_set
    if "face" not in scope_set(scope):
        lm = None
    h, w = shape
    region = np.zeros(shape, np.float32)
    psoft = np.clip(cv2.GaussianBlur(prob, (0, 0), 3.0) * 1.6, 0, 1)
    Wf = 0.0
    if lm is not None:
        L = lm[:, :2]
        Wf = float(np.hypot(*(L[16] - L[0])))
        poly = SK.face_polygon(lm)
        if poly is not None:
            fm = np.zeros(shape, np.uint8)
            _poly(fm, poly)
            region = _feather(fm, 0.04 * Wf * fth) * float(np.clip(face_w * 1.5, 0, 1))
    if body is not None:
        region = np.maximum(region, (psoft * body * (alpha if alpha is not None else 1.0)).astype(np.float32))
    if alpha is not None:
        region = region * np.clip(alpha * 1.3, 0, 1)
    if lm is not None and Wf > 0:
        L = lm[:, :2]
        ex = np.zeros(shape, np.uint8)
        for idx in (slice(36, 42), slice(42, 48)):
            e = L[idx]
            c = e.mean(0)
            _poly(ex, c + (e - c) * 1.12)
        c = L[48:60].mean(0)
        _poly(ex, c + (L[48:60] - c) * 1.05)
        region = region * (1 - _feather(ex, 0.018 * Wf * fth))
        # hair falling over the face gets only a little of it
        region = region * (0.35 + 0.65 * psoft)
    return np.clip(region, 0, 1)


DARK_INNER_TAPER = 0.35   # the dark circle fades in over this share of the eye's width from the inner corner
DARK_VALLEY = 0.06        # the under-eye is lifted by at most its own depth against the skin within this share of the face
DARK_CAP = 0.07           # and never by more than this (luma 0..1)


def under_eye_mask(lm: np.ndarray, shape, prob: np.ndarray, fth: float = 1.5) -> np.ndarray:
    """Crescents under the eyes, from just below the lashes down towards the cheek (MASK_ROI: on the face's region, the same result)."""
    try:
        o_ = _roi_call(_under_eye_mask_full, lm, shape, 0.15 + 0.022 * 4.2 * max(fth, 0.5), 0.12, [prob], fth)
        if o_ is not None:
            return o_
    except Exception:
        import traceback
        traceback.print_exc()
    return _under_eye_mask_full(lm, shape, prob, fth)


def _under_eye_mask_full(lm: np.ndarray, shape, prob: np.ndarray, fth: float = 1.5) -> np.ndarray:
    h, w = shape
    L = lm[:, :2]
    Wf = float(np.hypot(*(L[16] - L[0])))
    ex = L[45] - L[36]
    ex = ex / max(np.hypot(*ex), 1e-6)
    down = np.array([-ex[1], ex[0]])
    if (L[8] - L[27]) @ down < 0:
        down = -down
    m = np.zeros((h, w), np.uint8)
    for lower, outer_first in ((L[[36, 41, 40, 39]], True), (L[[42, 47, 46, 45]], False)):
        top = lower + down * 0.018 * Wf
        prof = np.array([0.045, 0.11, 0.115, 0.06]) * Wf
        bot = lower + down[None] * prof[:, None]
        # the outer corner reaches a little further out, the inner one stays clear of the nose side
        outer = 0 if outer_first else 3
        sgn = -1.0 if outer_first else 1.0
        bot[outer] = bot[outer] + ex * sgn * 0.03 * Wf
        poly = np.vstack([top, bot[::-1]])
        from ..warp.face import catmull
        _poly(m, catmull(np.vstack([poly, poly[:1]]), 4))
    f = _feather(m, 0.022 * Wf * fth)
    # never on the eye itself
    eye = np.zeros((h, w), np.uint8)
    for idx in (slice(36, 42), slice(42, 48)):
        e = L[idx]
        c = e.mean(0)
        _poly(eye, c + (e - c) * 1.15)
    f = f * (1 - _feather(cv2.dilate(eye, np.ones((3, 3), np.uint8)), 0.008 * Wf))
    if DARK_INNER_TAPER > 0:
        # cut 009 (user 16:46): at the inner corner the crescent ran into the deep shadow beside the nose bridge and lifted
        # it to the cheek's level, a pale patch by the eye. The crescent now fades out towards the inner corner.
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        mid = (L[39] + L[42]) / 2
        side = (xx - mid[0]) * ex[0] + (yy - mid[1]) * ex[1]          # < 0: the first eye (36..41), > 0: the second
        tap = np.ones((h, w), np.float32)
        for inner, outer, sel in ((L[39], L[36], side < 0), (L[42], L[45], side >= 0)):
            o = outer - inner
            ew = max(1e-3, float(np.hypot(*o)))
            o = o / ew
            along = (xx - inner[0]) * o[0] + (yy - inner[1]) * o[1]
            ramp = np.clip(along / (DARK_INNER_TAPER * ew), 0, 1)
            ramp = ramp * ramp * (3 - 2 * ramp)
            tap = np.where(sel, ramp, tap)
        f = f * tap
    soft = np.clip(cv2.GaussianBlur(prob, (0, 0), max(1.0, 0.02 * Wf)) * 1.5, 0, 1)
    return np.clip(f * 1.2, 0, 1) * soft


def hot_zone_mask(lm: np.ndarray, shape, prob: np.ndarray, fth: float = 1.5) -> np.ndarray:
    """Where a key light makes hotspots a retoucher presses down: forehead centre, the cheek tops under the
    eyes, the nose bridge, the chin. Soft zones (a brush, not a cut-out)."""
    h, w = shape
    L = lm[:, :2]
    Wf = float(np.hypot(*(L[16] - L[0])))
    up = L[27] - L[8]
    up = up / max(1e-6, np.linalg.norm(up))
    m = np.zeros((h, w), np.float32)

    def ell(c, ax, ay, val=1.0):
        ang = float(np.degrees(np.arctan2(up[0], -up[1])))
        cv2.ellipse(m, (int(c[0]), int(c[1])), (max(1, int(ax)), max(1, int(ay))), ang, 0, 360, val, -1)

    brow_c = (L[21] + L[22]) / 2
    span = float(abs((L[8] - L[17:27].mean(0)) @ up)) / max(Wf, 1e-6)
    fh = float(np.clip((span - 0.45) / 0.35, 0.0, 1.0))           # how much forehead a tilted head still shows
    if fh > 0.2:
        ell(brow_c + up * 0.17 * Wf * fh, 0.24 * Wf, 0.15 * Wf * fh)         # forehead centre
    for e, o in ((L[36:42], L[31]), (L[42:48], L[35])):
        lo = e[[4, 5]].mean(0)
        c = lo - up * 0.14 * Wf
        ell(c, 0.13 * Wf, 0.11 * Wf)                                         # cheek top under the eye
    ell((L[27] + L[30]) / 2, 0.05 * Wf, 0.14 * Wf)                           # nose bridge
    ell(L[8] + up * 0.06 * Wf, 0.09 * Wf, 0.05 * Wf)                         # chin
    f = cv2.GaussianBlur(m, (0, 0), 0.05 * Wf * fth / 1.5)
    soft = np.clip(cv2.GaussianBlur(prob, (0, 0), max(1.0, 0.02 * Wf)) * 1.5, 0, 1)
    return np.clip(f * 1.3, 0, 1) * soft


def _steady_body(st, p: int, t: int, r: int = 4):
    """Shoulders and segment widths for the neck, median over a few frames of the same shot: taken frame by
    frame, a shoulder joint that wobbles by a few pixels moved the neck's lower edge with it."""
    kp = st.final[p, t].copy()
    wd = st.widths[p, t].copy() if st.widths is not None else None
    N = st.final.shape[1]
    seg = [s for s in range(max(0, t - r), min(N, t + r + 1)) if st.present[p, s] and st.connected(s, t)]
    if len(seg) >= 3:
        for j in (S.L_SH, S.R_SH):
            pts = st.final[p, seg, j, :2]
            ok = np.isfinite(pts).all(1)
            if ok.sum() >= 3 and np.isfinite(kp[j, :2]).all():
                kp[j, :2] = np.median(pts[ok], 0)
        if wd is not None:
            W = st.widths[p, seg]
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m = np.nanmedian(W, 0)
            wd = np.where(np.isfinite(m), m, wd)
    return kp, wd


def _capsule(m: np.ndarray, a, b, r: float):
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or r < 1:
        return
    cv2.line(m, (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1]))), 255,
             max(1, int(round(2 * r))), cv2.LINE_AA)
    for q in (a, b):
        cv2.circle(m, (int(round(q[0])), int(round(q[1]))), int(round(r)), 255, -1, cv2.LINE_AA)


def _limb(m: np.ndarray, a, b, r: float, end: Optional[float] = None):
    """a limb from a to b, r wide (radius): a capsule, or (end: the share of r at b) round at a, narrowing to b and flat there (a forearm at the wrist)"""
    if end is None:
        _capsule(m, a, b, r)
        return
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or r < 1:
        return
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    v = b - a
    L = float(np.hypot(*v))
    if L < 1:
        cv2.circle(m, (int(round(a[0])), int(round(a[1]))), int(round(r)), 255, -1, cv2.LINE_AA)
        return
    n = np.array([-v[1], v[0]]) / L
    rb = float(end) * r
    quad = np.array([a + n * r, b + n * rb, b - n * rb, a - n * r])
    cv2.fillConvexPoly(m, np.round(quad).astype(np.int32), 255, cv2.LINE_AA)
    cv2.circle(m, (int(round(a[0])), int(round(a[1]))), int(round(r)), 255, -1, cv2.LINE_AA)


def _thumb_held(conf, xy) -> bool:
    """HAND_THUMB_HELD: the 21 points' thumb (1..4) less sure than the share of the four fingers' (5..20), running along the middle finger and along the palm"""
    if HAND_THUMB_HELD is None:
        return False
    c = np.nan_to_num(np.asarray(conf, np.float64))
    fi = float(c[5:21].mean())
    if not fi > 0 or float(c[1:5].mean()) >= float(HAND_THUMB_HELD[0]) * fi:
        return False
    xy = np.asarray(xy, np.float64)

    def _deg(a, b):
        n = float(np.hypot(*a) * np.hypot(*b))
        return None if not n > 1e-6 else float(np.degrees(np.arccos(np.clip(float(np.dot(a, b)) / n, -1.0, 1.0))))
    th = xy[4] - xy[1]
    a_mid = _deg(th, xy[12] - xy[9])
    if a_mid is None or a_mid >= float(HAND_THUMB_HELD[1]):
        return False
    if len(HAND_THUMB_HELD) > 2 and HAND_THUMB_HELD[2] is not None:
        a_palm = _deg(th, xy[9] - xy[0])
        if a_palm is None or a_palm >= float(HAND_THUMB_HELD[2]):
            return False
    return True


def face_owned(st, t: int, p: int, lm: np.ndarray, alpha: np.ndarray, shape, sx: float, sy: float) -> np.ndarray:
    """The person matte, with this person's clearly visible face always theirs.

    In a tight group the segmentation sometimes hands a whole face to the person behind (a track that slid onto
    the head in front) or splits it into stripes between two people; the retouch of that face then dropped out
    for that frame. A face whose own landmarks are sure is in front of whatever the matte says, except where
    another person's visible face lies over it."""
    poly = SK.face_polygon(lm)
    if poly is None or float(st.face_vis[p, t]) < 0.8:
        return alpha
    # the face detector (independent of the landmark models) must see this face here too: landmarks that slid
    # onto a neighbour's head are not a face to hand pixels to
    yn = getattr(st, "raw", {}).get("face_yunet")
    Wf = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
    if yn is None or not np.nan_to_num(yn[p, t, 0, 2]) > 0:
        return alpha
    if float(np.hypot(*(yn[p, t, 0, :2] * [sx, sy] - lm[30, :2]))) > 0.3 * Wf:
        return alpha
    h, w = shape
    face = np.zeros(shape, np.uint8)
    cv2.fillPoly(face, [np.round(poly).astype(np.int32)], 255)
    inside = face > 0
    if not inside.any() or float(alpha[inside].mean()) > 0.9:
        return alpha                                  # the matte already has it
    for q in np.nonzero(st.present[:, t])[0]:
        if q == p or st.face_vis[q, t] < 0.5 or not np.isfinite(st.face[q, t, :, :2]).all():
            continue
        oq = st.face[q, t].copy()
        oq[:, 0] *= sx
        oq[:, 1] *= sy
        op = SK.face_polygon(oq)
        if op is not None:
            cv2.fillPoly(face, [np.round(op).astype(np.int32)], 0)
    soft = cv2.GaussianBlur(face.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.02 * Wf))
    return np.maximum(alpha, soft).astype(np.float32)


COVER_SEGS = ("upper_arm_l", "upper_arm_r", "forearm_l", "forearm_r", "thigh_l", "thigh_r", "calf_l", "calf_r")


# (12/08, IZNA IWALY 1207 SEBI_#2 f28 / JM_#4 f22, the user: "코옆 음영 보정 삭제", "팔자주름은 보정하되 그림자는 안 뭉개지게": the nasolabial stage lifted
# the shade right beside the nose wings by up to 8.7 levels, a light crescent; holding the wings out of its band only shrank it) beside each nose wing
# (landmark 31 / 35 moved out from the nose's tip 33 by [0] of the face width), in a disk of [1] of the face width (soft over a third of it), the change
# the stages made to the luma between the fine texture's scale (max 1 px, [2] of the face width) and the face's broad light ([3] of the face width) is taken
# back: the shade's shape stays as it came in, the skin's texture work and the broad tone stay. A cut's switch; None = off (default, as before).
NOSE_SHADE_KEEP = None        # e.g. (0.035, 0.075, 0.003, 0.06)


def _nose_shade_zone(job, shape, y_per_src):
    """0..1 at shape: the soft disks beside the nose wings (NOSE_SHADE_KEEP), or None."""
    L = np.asarray(job.face, np.float32)[:, :2] * y_per_src
    if not np.isfinite(L[[31, 33, 35, 0, 16]]).all():
        return None
    wf = float(np.hypot(*(L[16] - L[0])))
    if wf < 20:
        return None
    out_, rad_ = float(NOSE_SHADE_KEEP[0]) * wf, float(NOSE_SHADE_KEEP[1]) * wf
    h, w = shape
    m = np.zeros(shape, np.uint8)
    for i in (31, 35):
        v = L[i] - L[33]
        n = float(np.hypot(*v))
        c = L[i] + (v / n * out_ if n > 1e-3 else 0.0)
        cv2.circle(m, (int(round(c[0])), int(round(c[1]))), max(1, int(round(rad_))), 255, -1)
    r = _roi(m.astype(np.float32), int(rad_) + 8)
    if r is None:
        return None
    return cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), max(1.0, rad_ / 3.0))


def _shade_band(d, w, wf):
    """d's part between the texture's scale and the broad light's (NOSE_SHADE_KEEP [2], [3]), on w's region (the rest 0)."""
    r = _roi(w, int(3 * float(NOSE_SHADE_KEEP[3]) * wf) + 8)
    out = np.zeros_like(d, dtype=np.float32)
    if r is None:
        return out
    y0, y1, x0, x1 = r
    dc = d[y0:y1, x0:x1].astype(np.float32)
    lo = cv2.GaussianBlur(dc, (0, 0), max(1.0, float(NOSE_SHADE_KEEP[2]) * wf))
    hi = cv2.GaussianBlur(dc, (0, 0), max(2.0, float(NOSE_SHADE_KEEP[3]) * wf))
    out[y0:y1, x0:x1] = lo - hi
    return out


FACE_KEEP_SPOT = None   # (12/08) (lo, hi, grow): a keep mark keeps only the dark spot in it (darker than its surroundings by lo..hi, grown by grow x the blur's size); None = the whole disk


LIMB_FALSE = 0.65     # share of the parser's face skin a limb may hide before it is taken for a wrong limb
# (12/08, IZNA IWALY 1207 KOKO_#2 f18..f26: the raised arm stands behind the head in profile; its capsule lay over the face's front (nose, lips,
# front cheek), a third of the face's sure skin, under LIMB_FALSE, and the skin mask lost the front of the face: the retouch came off there)
# (lo, hi): where the parser is sure of this face's skin (lo .. hi, times its trust) the limb cover is given back to the face, also when less than
# LIMB_FALSE of the face is hidden. The arm beside the face (no face skin to the parser) stays covered. A forearm the parser takes for the face
# (cuts 032, 033, 035) would be given back too, so it is a cut's switch. None = off (default, as before).
LIMB_PARSE_TRIM = None
HAND_RAW_MIN = 2.2    # confidence of the whole-body model's hand points to count as a hand in front of a face (1.5 took
                      # hands that are not in the picture for real: in the close-up of cut 069 both "hands" sat on the
                      # lower face (1.4 and 1.7), and mouth, chin and jaw lost their retouch; real ones are 2.6 and up)


HAND_TRUST_CONF = float(__import__('os').environ.get('IWALY_HAND_TRUST', '3.0'))   # 0 = off. Mean confidence of the whole-body model's 21 hand points from which they are the hand whatever the forearm says
                             # (11/28: on by default, 3.0; c026's hands held together at the mouth, foreshortened forearms: the points (3.4 and 4.7) were thrown out and a
                             # blob the forearm's length wide round the wrist took the cheeks beside the fingers; cut 069's false hands were 1.4 to 1.7)
HAND_TRUST_SPAN = 2.0        # of the face width: a hand points' span beyond this is no hand
HAND_SHAPE = (0.18, 0.04)      # (11/28) a hand with all its points: fingers drawn this thick (of the palm's width, radius), the whole widened by this share of its span (None: the points' hull)
LIMB_OTHER_SKIN = 0.6         # (11/28) somebody else's limb or hand over more than this share of the face's skin the parser is sure of lies behind the head (None = off)
# (11/28, the check of the d18 tone files: c002 f56..105, 률 looking down, the upper arm of p3 standing behind him reached over his lower jaw; with the parser's
# trust low there LIMB_OTHER_SKIN did not see it behind and the jaw was left out (the d13 file had it only because the sure_ bug took every cover away))
# somebody else whose size (the tracker's person scale) is under LIMB_OTHER_FAR of this person's stands farther from the camera: their limbs and hands are
# behind this face. None = off.
LIMB_OTHER_FAR = 0.75
# (11/28, the second check: c024's hands laid on both cheeks and c026's held at the mouth; the client's marks there are the lines under the eyes and the spots beside the
# fingers, and that skin was left as it was) the hand points of a hand pressed to the face are a little off (c024 f20: the ring and little fingers' points 30..40 px
# beside the fingers, over the cheek under the eye and the mouth's corner), and the drawn hand took a band of the face with it
HAND_CORE = 0.10              # of the palm's width: the finger's own middle line this thick (radius) and the palm are the hand whatever the parser says (None: the drawn hand as it is)
HAND_THUMB_HELD = (0.85, 25.0, 35.0)  # (11/28, the third check: c024 f0..11, the right hand on the cheek: the model laid its thumb from the jaw up beside the mouth to the nose,
                                # where the client circled the cheek to be smoothed, and that cheek kept its lines; the thumb is under the jaw) a thumb the model is
                                # less sure of than this share of the four fingers' confidence that runs along the fingers (under this angle to the middle finger,
                                # degrees) is drawn only as far as a finger's width beyond the rest of the hand: a thumb laid against the index finger stays, one
                                # out on the face alone goes (c024's were 0.62 .. 0.72 and 2 .. 4 degrees; real ones out on the face, c021's at the chin, c022's under
                                # the lip, c023's heart, at an angle of 27 degrees and more or 0.85 and more sure); None = off
                                # ... and (the third value) under this angle to the palm's own line, wrist to the middle finger's knuckle: the fingers of c023's
                                # heart bend in, so their last bones run as the thumb does at the heart's foot (8 degrees at f10, the model 0.82 sure of it), but the
                                # thumb leaves the palm at 46 .. 61 degrees there; c024's lay along the palm (6 .. 27)
HAND_PARSE_TRIM = 0.5         # the rest of the drawn hand goes back to the face where the face parser is sure of this face's skin, fully from this trust of the parser on (None = off)
HAND_SOFT_TRIM = (0.5, 0.85)  # the parser's skin from which .. to which the rest of the drawn hand goes back to the face
HAND_CORE_TRIM = (0.8, 0.95)  # ... and the core itself, where the parser is all but certain (c023's heart: the palm's points 40..60 px inside the hands, on the cheeks;
                              # the parser saw the cheeks as the face's own to their edges), None: the core is the hand whatever the parser says
LIMB_R_ANATOMY = 1.0          # a limb's capsule at most this times its anatomical half-width (body.SEGMENTS: a share of its length): the person matte gives an arm in front of
                              # the body or the face the body's width (c024: a forearm drawn half as wide again as it is, over the jaw and the chin), None = off
LIMB_WRIST = 0.65             # a forearm ends flat at the wrist, this narrow there (of its width at the elbow), not with a round cap as wide as the forearm that lay over the
                              # cheek past the wrist (c021 f16); the hand from the wrist on is the hand's own (None: a capsule as before)
LIMB_SOFT = 0.02              # of the face width: the cover's soft edge (0.03 before 11/28)


def limb_cover(st, t: int, lm: np.ndarray, shape, sx: float, sy: float, p_self: Optional[int] = None,
               parse: Optional[dict] = None) -> Optional[np.ndarray]:
    """0..1 over the face and neck where an arm, a leg or a hand (this person's or anyone's) passes in front.

    A leg in a high kick, a forearm across the face, a hand at the cheek: skin coloured, so the colour model
    takes it for skin, and a half-covered face still has its landmarks, so the face outline holds the retouch
    there too. The limb's own joints say where it is; a limb that crosses the middle of the face is in front of
    it (one behind the head is hidden by it and has no visible joints over the face)."""
    from ..warp.body import SEGMENTS, SEG_INDEX
    poly = SK.face_polygon(lm)
    if poly is None:
        return None
    h, w = shape
    Wf = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
    if Wf < 12:
        return None
    # the face and the neck under it
    face = np.zeros(shape, np.uint8)
    down = np.array([0.0, 0.7 * Wf])
    if np.isfinite(lm[[27, 8], :2]).all():
        d = lm[8, :2] - lm[27, :2]
        n_ = float(np.hypot(*d))
        if n_ > 1e-3:
            down = d / n_ * 0.7 * Wf
    zone = cv2.convexHull(np.round(np.vstack([poly, poly + down])).astype(np.int32))
    cv2.fillConvexPoly(face, zone, 255)
    x0, y0 = zone[:, 0].min(0) - 0.2 * Wf
    x1, y1 = zone[:, 0].max(0) + 0.2 * Wf
    m = np.zeros(shape, np.uint8)            # limbs, the hands' cores: the cover whatever the parser says
    m_core = np.zeros(shape, np.uint8)       # the hands' cores (HAND_CORE): given back only where the parser is all but certain of this face's skin
    m_soft = np.zeros(shape, np.uint8)       # the drawn hands round their cores: given back where the parser is sure of this face's skin
    hit = False
    # (the check of the 1128 files, c002 f74 / f76: the shoulder and upper arm of somebody standing behind lay over the face's cheek in the picture,
    # their joints called seen, and the cheek lost its retouch for twenty frames) somebody else's limb is in front of this face only where the parser
    # does not see this face's skin under it (it leaves anything in front of the face out of its skin)
    psure_ = None                            # the parser's sure skin of this face, its trust laid on (0..1)
    pskin_ = None
    ptrust_ = 0.0
    fzm_ = None
    if p_self is not None and parse is not None and float(parse.get("trust", 0)) > 0 and "skin" in parse:
        try:
            fzm_ = np.zeros(shape, np.uint8)
            cv2.fillPoly(fzm_, [np.round(poly).astype(np.int32)], 1)
            pskin_ = np.asarray(parse["skin"], np.float32)
            ptrust_ = float(parse["trust"])
            psure_ = np.clip((pskin_ - 0.5) / 0.35, 0.0, 1.0) * ptrust_
        except Exception:
            psure_, pskin_ = None, None

    def _behind(q_, draw) -> bool:
        """somebody else's limb or hand (draw(mask) puts it on a mask) that lies over this face's sure skin, or belongs to somebody clearly farther
        from the camera (LIMB_OTHER_FAR): it is behind the head"""
        if p_self is None or int(q_) == int(p_self):
            return False
        if LIMB_OTHER_FAR is not None:
            try:
                sq_, sp_ = float(st.scale[q_, t]), float(st.scale[p_self, t])
                if np.isfinite(sq_) and np.isfinite(sp_) and sp_ > 0 and sq_ < float(LIMB_OTHER_FAR) * sp_:
                    return True
            except Exception:
                pass
        if LIMB_OTHER_SKIN is None or psure_ is None:
            return False
        tm_ = np.zeros(shape, np.uint8)
        draw(tm_)
        on_ = (tm_ > 0) & (fzm_ > 0)
        n_ = float(on_.sum())
        return n_ > 20 and float((psure_[on_] > 0.5).sum()) / n_ > float(LIMB_OTHER_SKIN)

    for q in np.nonzero(st.present[:, t])[0]:
        kp = st.final[q, t]
        for name in COVER_SEGS:
            i = SEG_INDEX[name]
            s = SEGMENTS[i]
            ja, jb = int(s.a), int(s.b)
            if not (np.isfinite(kp[[ja, jb], :2]).all()):
                continue
            conf = float(min(np.nan_to_num(kp[ja, 2]), np.nan_to_num(kp[jb, 2])))
            if conf < 0.15 or not (st.vis[q, t, ja] == 1 and st.vis[q, t, jb] == 1):
                continue
            a = kp[ja, :2] * [sx, sy]
            b = kp[jb, :2] * [sx, sy]
            a = a + (b - a) * float(s.t0)          # upper arm and thigh: not the shoulder or the hip itself
            # only a limb that reaches over the face box matters
            if max(a[0], b[0]) < x0 or min(a[0], b[0]) > x1 or max(a[1], b[1]) < y0 or min(a[1], b[1]) > y1:
                continue
            wd = st.widths[q, t, i]
            r = float(np.nanmax(wd)) * sx if np.isfinite(wd).any() else 0.0
            if not r > 0:
                sc = float(st.scale[q, t]) if np.isfinite(st.scale[q, t]) else 0.0
                r = 0.06 * sc * sx
            r = min(r, 0.6 * Wf)
            if LIMB_R_ANATOMY is not None:
                ra_ = float(LIMB_R_ANATOMY) * float(s.fallback) * float(np.hypot(*((kp[jb, :2] - kp[ja, :2]) * [sx, sy])))
                if ra_ > 2:
                    r = min(r, ra_)
            if r < 2:
                continue
            wr_ = LIMB_WRIST if name.startswith("forearm") else None
            draw_ = (lambda mm_, a=a, b=b, r=r, wr_=wr_: _limb(mm_, a, b, 0.9 * r, wr_))
            if _behind(q, draw_):
                continue
            draw_(m)
            hit = True
        # hands: tracked hand points, else the whole-body model's hand points where it is sure of them
        tracked = getattr(st, "has_hands", False) and np.isfinite(st.hand[q, t, :, :2]).any()
        H = st.hand[q, t] if tracked else st.hand_raw[q, t]
        thr = 0.4 if tracked else HAND_RAW_MIN
        for i0, (el, wr) in ((0, (S.L_EL, S.L_WR)), (21, (S.R_EL, S.R_WR))):
            hh = H[i0:i0 + 21]
            okh = np.isfinite(hh[:, :2]).all(1) & (np.nan_to_num(hh[:, 2]) >= thr)
            _dc = __import__('os').environ.get('IWALY_DUMP_COVER')
            if _dc:
                try:
                    np.save(__import__('os').path.join(_dc, "hand_t%d_q%d_%d_%s_thr%.1f.npy" % (t, q, i0, "trk" if tracked else "raw", thr)), np.concatenate([hh[:, :3] * [sx, sy, 1.0], np.array([[sx, sy, thr]])]))
                except Exception:
                    pass
            pts = None
            fore = None
            if np.isfinite(kp[[el, wr], :2]).all():
                fore = float(np.hypot(*(kp[wr, :2] - kp[el, :2]))) * sx
            if okh.sum() >= 10:
                pts = hh[okh, :2] * [sx, sy]
                # a hand is about as long as the forearm's half and starts at the wrist: points scattered over
                # half the picture (the model lost the hand) are no hand
                span = float(np.ptp(pts, 0).max())
                ref_ = fore if fore and fore > 4 else 0.25 * float(np.nan_to_num(st.scale[q, t])) * sx
                # ... unless the model is sure of all 21 points of this hand (a hand held close to the camera in front of the face is longer than the forearm
                # that foreshortening makes short, c057: confidences 3.7 and up; the false hands of cut 069 had 1.4 to 1.7): then the points are the hand
                # (the name was sure_, the parser's map's own name since 11/28: once a hand had been looked at, a limb of somebody else over this face
                # failed the cover of this face as a whole)
                all_sure_ = HAND_TRUST_CONF > 0 and int(okh.sum()) >= 20 and float(np.nanmean(hh[okh, 2])) >= HAND_TRUST_CONF and span <= HAND_TRUST_SPAN * Wf
                if all_sure_:
                    pass
                elif ref_ <= 0 or span > 1.1 * ref_:
                    pts = None
                elif np.isfinite(kp[wr, :2]).all():
                    w_ = kp[wr, :2] * [sx, sy]
                    if float(np.min(np.hypot(*(pts - w_).T))) > 0.5 * ref_:
                        pts = None
            if pts is None and np.isfinite(kp[[el, wr], :2]).all() and min(np.nan_to_num(kp[el, 2]), np.nan_to_num(kp[wr, 2])) >= 0.3 \
                    and st.vis[q, t, wr] == 1:
                # no hand points: the hand as the forearm's continuation
                e_, w_ = kp[el, :2] * [sx, sy], kp[wr, :2] * [sx, sy]
                L = float(np.hypot(*(w_ - e_)))
                if L > 2:
                    pts = np.array([w_, w_ + (w_ - e_) / L * 0.45 * L])
            if pts is None:
                continue
            if pts[:, 0].max() < x0 or pts[:, 0].min() > x1 or pts[:, 1].max() < y0 or pts[:, 1].min() > y1:
                continue
            if len(pts) == 2:
                if _behind(q, lambda mm_, pts=pts: _capsule(mm_, pts[0], pts[1], 0.5 * float(np.hypot(*(pts[1] - pts[0]))))):
                    continue
                _capsule(m, pts[0], pts[1], 0.5 * float(np.hypot(*(pts[1] - pts[0]))))
            else:
                hm = np.zeros(shape, np.uint8)
                hc_ = None                   # the hand's core (with HAND_CORE): the cover whatever the parser says; hm is then its soft part
                span = float(np.ptp(pts, 0).max())
                if HAND_SHAPE is not None and len(pts) == 21 and okh.all():
                    # (the check of the 1128 files: c023's hands making a heart round the face, c024's on both cheeks, c026's held together at the mouth:
                    # the hull of the hand's points took in the face between the fingers and beside the thumb, and that skin lost its retouch) a hand
                    # whose 21 points are all there is its palm and its fingers, as thick as a finger and a little more, not their hull
                    hp_ = hh[:, :2] * [sx, sy]
                    pw_ = max(2.0, float(np.hypot(*(hp_[5] - hp_[17]))), 0.25 * span)
                    rf_ = HAND_SHAPE[0] * pw_
                    fingers_ = [(a_i, b_i) for ch_ in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20), (0, 5), (0, 17))
                                for a_i, b_i in zip(ch_[:-1], ch_[1:])]
                    thumb_ = [(0, 1), (1, 2), (2, 3), (3, 4)]
                    held_ = _thumb_held(hh[:, 2], hp_)

                    def _draw(mm_, r_):
                        # the palm and the bones, this thick; a held thumb only a finger's width beyond the rest of the hand
                        if not held_:
                            cv2.fillPoly(mm_, [np.round(hp_[[0, 1, 2, 5, 9, 13, 17]]).astype(np.int32)], 255, cv2.LINE_AA)
                            for a_i, b_i in fingers_ + thumb_:
                                _capsule(mm_, hp_[a_i], hp_[b_i], r_)
                            return
                        rest_ = np.zeros(shape, np.uint8)
                        cv2.fillPoly(rest_, [np.round(hp_[[0, 5, 9, 13, 17]]).astype(np.int32)], 255, cv2.LINE_AA)
                        for a_i, b_i in fingers_:
                            _capsule(rest_, hp_[a_i], hp_[b_i], r_)
                        th_ = np.zeros(shape, np.uint8)
                        cv2.fillPoly(th_, [np.round(hp_[[0, 1, 2, 5]]).astype(np.int32)], 255, cv2.LINE_AA)
                        for a_i, b_i in thumb_:
                            _capsule(th_, hp_[a_i], hp_[b_i], r_)
                        kr_ = max(3, int(2 * rf_) | 1)
                        reach_ = cv2.dilate(rest_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kr_, kr_)))
                        np.maximum(mm_, np.maximum(rest_, cv2.bitwise_and(th_, reach_)), out=mm_)

                    _draw(hm, rf_)
                    k = max(3, int(HAND_SHAPE[1] * span) | 1)
                    if HAND_CORE is not None:
                        # the core: the palm and each bone along its middle line
                        hc_ = np.zeros(shape, np.uint8)
                        _draw(hc_, float(HAND_CORE) * pw_)
                else:
                    cv2.fillConvexPoly(hm, cv2.convexHull(np.round(pts).astype(np.int32)), 255, cv2.LINE_AA)
                    k = max(3, int(0.15 * span) | 1)
                hm = cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
                if _behind(q, lambda mm_, hm=hm: np.copyto(mm_, hm)):
                    continue
                if hc_ is not None:
                    m_core = np.maximum(m_core, hc_)
                    m_soft = np.maximum(m_soft, hm)
                else:
                    m = np.maximum(m, hm)
            hit = True
    if not hit:
        return None
    zone_ = cv2.dilate(face, np.ones((max(3, int(0.1 * Wf) | 1),) * 2, np.uint8))
    mf = cv2.bitwise_and(m, zone_).astype(np.float32) / 255.0
    tr_ = min(1.0, ptrust_ / max(1e-3, float(HAND_PARSE_TRIM))) if (HAND_PARSE_TRIM is not None and pskin_ is not None) else 0.0
    def _given(x_, lohi):
        # a hand's part (0..1) with the face the parser is sure of given back
        if lohi is None or tr_ <= 0:
            return x_
        lo_, hi_ = float(lohi[0]), float(lohi[1])
        return x_ * (1.0 - np.clip((pskin_ - lo_) / max(1e-3, hi_ - lo_), 0.0, 1.0) * tr_)

    if m_core.any():
        mf = np.maximum(mf, _given(cv2.bitwise_and(m_core, zone_).astype(np.float32) / 255.0, HAND_CORE_TRIM))
    if m_soft.any():
        mf = np.maximum(mf, _given(cv2.bitwise_and(m_soft, zone_).astype(np.float32) / 255.0, HAND_SOFT_TRIM))
    if not (mf > 0.004).any():
        return None
    return cv2.GaussianBlur(mf.astype(np.float32), (0, 0), max(1.0, float(LIMB_SOFT) * Wf))


ARMPIT = 0.0          # 0 = off. Skin retouch on the armpits too (cut 055: raised arms, user 2026-11-14); the render script
ARMPIT_PIDS = None    # switches it on per cut, for every person or only for these ids
ARMPIT_R = 0.30       # (the first version's zone) reach round the shoulder joint, in shoulder widths
ARMPIT_ALONG = 0.06   # (the first version's zone) centre moved this far from the joint along the upper arm
ARMPIT_RAISE = None   # None = the zone of both sides always. A number: only the side whose arm is raised (the elbow's height below the
                      # shoulder over the upper arm's length is under it: 1 = hanging down, 0 = out to the side, < 0 = up)
ARMPIT_FOLD = 0.0     # 0 = off. The armpit's own creases (2611 IWALY c010, 2026-11-22, user: 겨드랑이 주름 제거): the thin fold where the arm
                      # meets the chest is taken out like a neck line, inside the armpit's skin, at this share (0..1)
ARMPIT_W = 0.018      # of the face width: the width of the crease looked for
ARMPIT_SMALL_WF = (90.0, 150.0)   # 2611 IWALY c003 (2026-11-22, own review of a one-frame test): a wide shot's people (faces 67..110 px wide) have no creases to find: the line finder takes the grain, the strands of long
                                  # hair lying over the arm and the garment's seams for creases, and the armpit stage lifted hair strands there by up to 11 % of the brightness. Face width (px) below the first value: this
                                  # stage is off; above the second: in full (None = in full everywhere)
NECK_SMALL_WF = (75.0, 130.0)     # the same for the neck lines and the goose bumps (c003: a strand of hair lying at the neck's edge on a face 67 px wide was lifted; the user's green mark at the jaw, 00:00:39:17)
ARMPIT_HAIR_REACH = 0.012         # 2611 IWALY c029 f96 / c010 f0 (2026-11-22, own review of the armpit stage on large faces): long hair lying over the shoulder is skin to the armpit's colour test (blond hair has
                                  # the skin's hue and its brightness), so the thin-line filler lifted dark strand gaps in it by up to 6 % of the brightness and the fold flattener evened out its light and
                                  # dark clumps by up to 4 %. The armpit's creases are looked for on skin only: what the body parser calls hair (and the garment masks call clothes or hair) is left out of the
                                  # stage's mask, this share of the person's size round it as well (0 = off)
ARMPIT_LINES_MAX = 0.005          # a safety net for what the parser misses (a seam, strands over bare skin, a parser that cannot run): the armpit's own creases are a handful of short lines (c010: 130 px of
                                  # lift at a face 260 px wide), so when more than this share of the face width squared is lifted the finder is looking at texture, not at creases, and the stage
                                  # (the lifts and the fold flattening) is taken back, fully at 2.5 times that. 0 = off
ARMPIT_LINES_MAX_BIG = None        # None = ARMPIT_LINES_MAX at every face size. A number: the share a close-up's armpit gets (the share grows from ARMPIT_LINES_MAX to this one as the face goes from the first to the second width in ARMPIT_LINES_BIG_WF)
ARMPIT_LINES_BIG_WF = (150.0, 250.0)
ARMPIT_THIN = None                # 2611 IWALY c010 f0 (2026-11-22, user: 겨드랑이 주름 제거): the line filler takes a valley for a crease when it is thin against its own surroundings (THIN_LO, THIN_HI = 0.4, 0.7). The armpit's creases run
                                  # on into the shade under the arm, where the valley lies in a broad dark band: it is thin to a lesser degree there and the filler left the lower half of the crease as it was.
                                  # (lo, hi) for the armpit in place of that pair (None = THIN_LO, THIN_HI)
ARMPIT_CLOTH_OUT = True           # 2611 IWALY c010 f0 (2026-11-22, own check of the front-left person: the armpit zone lay on a black dress, and the stage's line finder lifted and flattened the dress's folds by up to 2 %
                                  # of the brightness): the body parser's clothes / accessories class is left out of the armpit stage's mask like its hair class (False: hair only)
ARMPIT_FACE_REF = 0.85            # ... and the cloth gate (NECK_CLOTH_GATE) of the stage goes by at least this share of the person's own face skin's brightness, not by the mask's own pixels alone: a
                                  # zone that is all dark cloth was its own reference and let itself through (0 = the mask's own pixels only)
ARMPIT_BAND = 0.0                 # 2611 IWALY c010 f0 (user: 겨드랑이 주름 제거): after the valley is filled, the crease's flanks (the light lip beside the dark valley) are brought down to the skin's own level
                                  # too: inside the lines the finder found (CREASE_BAND_THR) and CREASE_BAND_HW of the line width on either side, the picture's soft level is replaced by what the skin
                                  # round the band holds (CREASE_BAND_SIG of the line width wide), at this share (the fine grain stays). 0 = off
CREASE_BAND_THR, CREASE_BAND_HW, CREASE_BAND_SIG = 0.3, 1.6, 2.2
ARMPIT_FOLD_INSET = 0.0           # 2611 IWALY c029 f86 (2026-11-22, own review of the second render): the fold flattener of the armpit stage (_fold_flat: an edge-keeping filter 0.08 of the face width wide, whose edge threshold is the neck's)
                                  # took the arm's outline for a soft fold where the skin (0.40 of the brightness) meets the wall behind it (0.52..0.57): the skin along the outline came out up to 5 % lighter and the wall just outside it up to
                                  # 5 % darker, and a dark stripe of the wall ended 26 px short of the arm (the armpit's mask reaches beyond the skin by the width of the person's matte). The flattener now works only inside the body's
                                  # skin area (the one the body smoothing uses), kept this share of the face width away from its edge, fading in over the same distance. 0 = as before
ARMPIT_FLAT = 1.0                 # the share of the flattener's own change that is kept in the armpit stage (1 = in full, 0 = the thin-line lifts and the crease's flanks only)
ARMPIT_FLAT_EPS = 1.0             # 2611 IWALY c029 f117 / f8 (2026-11-22, user's checked stills): the armpit's hollow is a soft fold (a lens-shaped shade, an oval's outline), fainter and wider than a neck's ring: the flattener's edge threshold (FOLD_EPS)
ARMPIT_FLAT_R = 1.0               # times this, and the width of its edge-keeping filter (FOLD_R) times this, in the armpit stage only (1 = as the neck's rings)
ARMPIT_LIFT_INSET = 0.0           # of the face width: the thin-line lifts and the crease's flanks of the armpit stage work only inside the body's skin area, this far from its outline (c029 f86: the end of a dark stripe of the wall
                                  # next to the arm was lifted over 26 px and the arm's own dark rim by up to 4 %). 0 = as before (the stage's mask only)
ARMPIT_EDGE_CLOSE = 0.02          # of the face width: a crack or a hole in the body's skin area narrower than twice this (a crease, a strand over the skin) is closed before the outline is looked for
ARMPIT_CORE = None                # (lo, hi) or None: the armpit's mask is cut at its soft margin, mask * smoothstep(lo, hi, mask): the margin of the person's matte is where the wall's colour passes the stage's colour test at a third of
                                  # the weight (c029 f86..f90: the wall beside the arm lifted by 2..4 %, a stripe of it bitten), and a weight below the lower edge is no armpit. Unlike the body-skin inset it does not
                                  # keep away from shadow (a crease between the arm and the chest lies at the edge of the body skin's colour model). None = the mask as it is
ARMPIT_LIFT_GAIN = 1.0            # 2611 IWALY c010 f0 (2026-11-22, user: 겨드랑이 주름 제거; own check of the one-frame test: about a quarter of the crease's contrast was still there). The line filler
                                  # fills a thin valley from a copy of the picture blurred over a pixel or two, which is shallower than the valley itself, and the score at the valley's flanks is under 1. This
                                  # many times the fill, held to the valley's own depth (it never fills more than the skin beside it: no light line is made). 1 = as the neck lines
# 2611 IWALY c029 / c010 (2026-11-22, user, on the stills he checked): the armpit stage is for the OPEN armpits only (the arm held away from the body, the fold where it meets the chest), nowhere else:
# at c029 f86 / f96 (the arm hanging along the body, its edge against the wall) there is nothing to retouch, and at c010 f23 the arm's own line above the fold (green) has to stay while the fold (red) goes.
ARMPIT_OPEN = None                # (lo, hi) degrees or None (= every arm): the upper arm's angle from the torso's axis (shoulder to hip), median over ARMPIT_OPEN_SPAN frames each side. Weight 0 at lo and under, 1 at hi and over.
                                  # A hanging arm is 0..20 deg (c029 f86 / f96: 16..7), the open ones the user checked 33..58 (c010 f23 33, c029 f79 58, f117 56)
ARMPIT_OPEN_SPAN = 2
ARMPIT_RADIAL = None              # (lo, hi) or None: the zone's own weight falls from 1 at lo to 0 at hi times its radius (the fold lies near the zone's centre, 0.3..0.6 of the radius in the stills the user checked; c010 f23's arm line
                                  # he wants kept lies at 0.76). None = the whole disc as before
ARMPIT_NEAR_CLOTH = None          # (near, far) of the face width or None: the fold stage works near the garment's edge (the armhole: the folds the user checked lie 0..0.30 face widths from it, the arm line he wants kept 0.6 and more):
                                  # weight 1 within near of the nearest hair / clothes / garment pixel, 0 beyond far. None = anywhere in the zone
ARMPIT_CLOSE = 0.0                # of the face width: the fold is a dark valley, and the armpit's mask (the skin's brightness split, the clothes gate) leaves it out as if it were cloth, so the lifts never saw it. A hole or a
                                  # bay in the stage's mask narrower than twice this is closed before the lifts and the flattener (0 = as before)
ARMPIT_PIT_W = None               # of the face width or None: a second pass of the thin-line filler at this width (the fold is wider than a crease line: 0.04 of the face = 13 px at 330)
ARMPIT_LEARNED = None             # 2611 IWALY c006 (2026-11-25, user: "겨드랑이 주름을 수동으로 보정했는데 겨드랑이 주름 보정 학습해"): the fold retouch learned from a
                                  # hand-retouched shot (contour.learn.armpitfit: a blur of sigma_rel face widths at an opacity, its change low-passed by the
                                  # grain's width so the plate's grain stays). None = off; a dict (the model) or the path of its JSON. Laid on inside the armpit
                                  # stage's mask at the stage's strength
ARMPIT_LEARNED_ONLY = True        # with a learned model: the learned retouch in place of the crease lifts and the fold flattener (False: after them)
ARMPIT_LEARNED_EDGE = (0.025, 0.05)   # the learned blur is held off sharp edges (a finger's outline, the arm's edge): the luma's contrast over 0.01 face widths,
                                  # off from the first value, fully off at the second (c006 f85 / f126: the folds the hand evened stay under 0.023, a finger's rim
                                  # in front of the armpit runs to 0.1). None: no edge gate
ARMPIT_HAND_GUARD = 0.0           # 0..1: the hands (tracked hand points, else the forearm's line past the wrist: _hand_area_local) out of the armpit stage's mask
                                  # (c006 f85, 596: the zone of the lowered arm lay on her hand across the chest and the learned blur ran over the fingers)
ARMPIT_FINE = True                # False: the armpit's thin-line filler does without the long-line (strand) finder (the one that also finds hair strands). 2611 IWALY c010 f23 (2026-11-22, user: the arm's own line, green, stays; the fold, red, goes): a
                                  # long soft line along the arm is a long faint dark line to that finder, and the filler took it out with the folds. The valley finder alone looks only at what is short, deep and curved
                                  # across (a crease). True = as the neck lines
ARMPIT_LINE_HOLD = 0.0            # 0 = off. 2611 IWALY c010 f23 (2026-11-22, user: the arm's own line, green, stays; the fold, red, goes): where the upper arm hangs (ARMPIT_LINE_HANG) the armpit stage leaves the arm's
                                  # own line, a long thin dark line lying along the upper arm, as it was. The stage's fillers and its flattener cannot tell it from a crease (both are a thin dark valley); what
                                  # tells it is its direction and its length: a valley within ARMPIT_LINE_TOL degrees of the upper arm's direction that goes on for ARMPIT_LINE_LEN of the face width. Found on the picture
                                  # before the stage, and given back after it: inside the line (and where it goes on faintly, ARMPIT_LINE_EXT) the picture's detail finer than ARMPIT_LINE_SIG line widths is the source's again,
                                  # the soft light and shade under it is the retouched one. This share (0..1) of it is given back
ARMPIT_LINE_HANG = (24.0, 30.0)   # degrees: the upper arm's angle from the picture's vertical (median over ARMPIT_OPEN_SPAN frames each side); the hold is in full at the first value and under, 0 at the second and over.
                                  # An arm held away from the body (c010 f0 33, c029 f79 62, f117 52, f8 60) has creases in its armpit, a hanging one (c010 f23 21) has the arm's line
ARMPIT_LINE_TOL = 20.0            # degrees: a valley whose direction differs from the upper arm's by this much or less is the arm's line, 0 at 15 degrees more
ARMPIT_LINE_LEN = 0.20            # of the face width: the length along the arm over which a line is judged (the mean of the finder's score along it)
ARMPIT_LINE_THR = (0.03, 0.08)    # that mean's (lo, hi): 0 under lo, 1 over hi
ARMPIT_LINE_EXT = 0.25            # of the face width: a held line is followed this far along the arm where it gets too faint for the finder (valley, direction as above)
ARMPIT_LINE_SIG = 3.0             # of the crease width (ARMPIT_W of the face width): the detail finer than this is given back, the broader light and shade stays the stage's
ARMPIT_LINE_GSPAN = 2             # frames each side: the hold's weight (how far the arm hangs, ARMPIT_LINE_HANG) of a frame is the largest of those of the frames t - GSPAN .. t + GSPAN of the same shot, so that a short lift
                                  # of a hanging arm (c010 f26-28: the pose reads 28 degrees for three frames between 21 and 24) does not take the arm's line out for those frames and give it back after them. 0 = the frame's own
ARMPIT_ONE_SHOULDER = False      # a person cut by the frame's edge (one shoulder in the picture): the zone from that shoulder and its elbow, the shoulder width taken as ARMPIT_ONE_SHOULDER_SW times the upper arm, the axis straight down
ARMPIT_ONE_SHOULDER_SW = 1.4
ARMPIT_FACE_PER_RADIUS = 2.07     # the face width a zone of this radius goes with (measured on c029 / c010: 2.0..2.2), for a person whose face is not in the picture (Job.wf_arm)


def _small_face_gate(wf: float, rng) -> float:
    """0..1: how much of a stage that needs a face of some size is worked: 0 below rng[0], 1 above rng[1]."""
    if rng is None:
        return 1.0
    return float(_ss(float(rng[0]), float(rng[1]), np.array(float(wf))))


def _skin_inner(m: np.ndarray, close_px: float, inset_px: float) -> np.ndarray:
    """The body's skin area m (0..1) as a weight that is 0 outside it and keeps inset_px away from its outline (the arm's edge against the wall, cloth or hair), fading in over about the same distance.
    A crack or a hole in the area narrower than 2 * close_px (a crease, a strand lying over the skin) is no outline: it is closed first. A frame's own border is no outline either."""
    r_ = _roi(m, 2)
    if r_ is None:
        return np.zeros(m.shape, np.float32)
    c_ = max(0, int(round(close_px)))
    e_ = max(2, int(round(inset_px)))
    pad = c_ + e_ + 3
    y0, y1, x0, x1 = r_
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1, x1 = min(m.shape[0], y1 + pad), min(m.shape[1], x1 + pad)
    core = (m[y0:y1, x0:x1] > 0.5).astype(np.uint8)
    if c_ >= 1:
        core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * c_ + 1, 2 * c_ + 1)))
    core = cv2.erode(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e_ + 1, 2 * e_ + 1)))
    soft = np.clip(cv2.GaussianBlur(core.astype(np.float32), (0, 0), max(1.0, 0.5 * e_)) * 1.25, 0, 1)
    out = np.zeros(m.shape, np.float32)
    out[y0:y1, x0:x1] = soft
    return out


def _close_soft(m: np.ndarray, r: int) -> np.ndarray:
    """The mask m (0..1) with its holes and bays narrower than 2 r + 1 px closed (a grey-scale closing: the valleys of a soft mask are filled, nothing grows outward). m where r < 1."""
    if r < 1:
        return m
    rr = _roi(m, r + 3)
    if rr is None:
        return m
    y0, y1, x0, x1 = rr
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    sub = np.ascontiguousarray(m[y0:y1, x0:x1], dtype=np.float32)
    c = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, k)
    out = np.array(m, dtype=np.float32, copy=True)
    out[y0:y1, x0:x1] = np.maximum(sub, c)
    return out


def _armpit_without_hair(ap: np.ndarray, tracker, t: int, p: int, rgb_u8: np.ndarray, shape, wf_p: float = 0.0) -> np.ndarray:
    """The armpit skin ap (0..1) with this person's hair and garments taken out of it (ARMPIT_HAIR_REACH): hair is what the body parser calls hair, and clothes what it calls clothes or accessories
    (ARMPIT_CLOTH_OUT; the same NOT_SKIN thresholds the body skin mask goes by), a garment is what the clothing / hair masks of the analysis call so. A share of the person's size round them goes too (the parser's edge is a few pixels
    off at the picture's own size). ap itself where neither is known.
    wf_p (the face width, proxy px) with ARMPIT_NEAR_CLOTH: the weight also falls with the distance from that hair / clothes / garment (1 within the first share of the face width, 0 beyond the second)."""
    if ap is None:
        return ap
    reach_on = bool(ARMPIT_HAIR_REACH and ARMPIT_HAIR_REACH > 0)
    prox_on = ARMPIT_NEAR_CLOTH is not None and float(wf_p) > 1.0
    if not reach_on and not prox_on:
        return ap
    h, w = int(shape[0]), int(shape[1])
    ns = None
    size = None
    try:
        own, _o = BS.ownership(tracker, t, p, (w, h), others=False)
        if own is not None and float(own.max()) > 0.3:
            size = float(np.sqrt(max(1.0, float((own > 0.3).sum()))))
            pr = BS._parse_cached(tracker, p, t, rgb_u8, own)
            if pr is not None and "hair" in pr:
                no_ = BS._place(pr, "hair", (h, w))
                if ARMPIT_CLOTH_OUT and "cloth" in pr:
                    no_ = np.maximum(no_, BS._place(pr, "cloth", (h, w)))
                ns = BS._ss(BS.NOT_SKIN[0], BS.NOT_SKIN[1], no_)
    except Exception:
        ns = None
    try:
        g = BS.garments(tracker, t, p, (w, h))
        if g is not None:
            g = np.asarray(g, np.float32)
            ns = g if ns is None else np.maximum(ns, g)
    except Exception:
        pass
    if ns is None:
        return ap
    if size is None:
        size = float(np.sqrt(max(1.0, float((ap > 0.3).sum())))) * 3.0
    reach = max(2, int(round(ARMPIT_HAIR_REACH * size))) if reach_on else 0
    pad = 3 * reach + 4
    if prox_on:
        pad = max(pad, int(float(ARMPIT_NEAR_CLOTH[1]) * float(wf_p)) + 8)
    r = _roi(ap, pad)
    if r is None:
        return ap
    y0, y1, x0, x1 = r
    nz = np.ascontiguousarray(ns[y0:y1, x0:x1], dtype=np.float32)
    if reach_on:
        nz = cv2.dilate(nz, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1)))
        nz = np.clip(cv2.GaussianBlur(nz, (0, 0), max(1.0, 0.5 * reach)) * 1.25, 0, 1)
    else:
        nz = np.zeros_like(nz)
    keep = 1.0 - nz
    if prox_on:
        nsr = ns[y0:y1, x0:x1] > 0.5
        if bool(nsr.any()):                              # (nothing to measure from where no hair or clothes were found: no distance weight)
            dist = cv2.distanceTransform((~nsr).astype(np.uint8), cv2.DIST_L2, 3)
            keep = keep * (1.0 - _ss(float(ARMPIT_NEAR_CLOTH[0]) * float(wf_p), float(ARMPIT_NEAR_CLOTH[1]) * float(wf_p), dist)).astype(np.float32)
    out = np.zeros_like(ap)
    out[y0:y1, x0:x1] = ap[y0:y1, x0:x1] * keep
    return out


def _lines_budget(dY: np.ndarray, m: np.ndarray, wf: float):
    """(map, log): how much of the armpit stage is kept (1 .. 0, at m's size) after its thin-line filler lifted dY, piece by piece of the mask m (ARMPIT_LINES_MAX): the creases of an armpit
    are a handful of short lines; more lifted pixels in one armpit than that share of the face width squared is the finder reading texture (hair, seams, grain) and not creases.
    Each armpit (each separate piece of the mask) is judged on its own: hair over one shoulder takes nothing from the crease of the other. map is None where every piece is kept
    in full; log: [(lifted px, budget px, kept)] of the pieces that are not."""
    if not ARMPIT_LINES_MAX or ARMPIT_LINES_MAX <= 0 or not wf > 1:
        return None, []
    r = _roi(m, 4)
    if r is None:
        return None, []
    y0, y1, x0, x1 = r
    n, lab = cv2.connectedComponents((m[y0:y1, x0:x1] > 0.05).astype(np.uint8), connectivity=8)
    if n < 2:
        return None, []
    cnt = np.bincount(lab.ravel(), weights=(dY[y0:y1, x0:x1] > 0.01).ravel().astype(np.float64), minlength=n)
    lm_ = float(ARMPIT_LINES_MAX)
    if ARMPIT_LINES_MAX_BIG is not None and float(ARMPIT_LINES_MAX_BIG) > lm_:
        # a close-up's armpit has real, long creases (c029, a face 390 px wide: 1700..2100 px lifted at f85..f90, 0.011..0.014 of the face width squared, the budget of a wide shot's 0.005 took the whole stage back
        # for those frames and gave it again after them): the share grows with the face from the wide shot's to this one
        lm_ = lm_ + (float(ARMPIT_LINES_MAX_BIG) - lm_) * float(_ss(float(ARMPIT_LINES_BIG_WF[0]), float(ARMPIT_LINES_BIG_WF[1]), np.array(float(wf))))
    B = lm_ * float(wf) * float(wf)
    keep = (1.0 - _ss(B, 2.5 * B, cnt.astype(np.float32))).astype(np.float32)
    keep[0] = 1.0
    if float(keep.min()) > 0.999:
        return None, []
    out = np.ones(m.shape, np.float32)
    out[y0:y1, x0:x1] = keep[lab]
    return out, [(int(cnt[i]), B, float(keep[i])) for i in range(1, n) if keep[i] <= 0.999]
# 2611 IWALY c010 f0 (2026-11-22, user): the first version put the zone round the shoulder JOINT, and let it in only for a raised arm; the crease the
# user marked lies 200 px under the joint, where the arm meets the chest (the elbow of that arm was 0.83 of the upper arm's length below the
# shoulder: "hanging"). The armpit is under the joint, on the way down to the hip: ARMPIT_DOWN of the way from the shoulder joint to the hip of its
# side, the zone's radius that share of that length. Whether there is an armpit to see is for the picture to say (armpit_skin: no skin in the zone, no
# armpit), not the pose.
ARMPIT_DOWN = 0.20    # the zone's centre: this share of the way from the shoulder joint to the hip (1.7 shoulder widths where the hip is not known)
ARMPIT_REACH = 0.14   # its radius, of the shoulder-to-hip length


def _armpit_points(kp: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """The joints that are believed (confidence > 0.2) in the proxy's px, the others NaN."""
    P = np.full((kp.shape[0], 2), np.nan)
    ok = np.isfinite(kp[:, :2]).all(1)
    if kp.shape[1] > 2:
        ok &= np.nan_to_num(kp[:, 2]) > 0.2
    P[ok] = kp[ok, :2] * [sx, sy]
    return P


def _armpit_axis(P: np.ndarray, side: int):
    """(shoulder, axis, shoulder width, tip) of one side (0 = left, 1 = right): the shoulder joint; the axis from it to the hip (where the hip is not under it, 1.7 shoulder widths straight down the body); the shoulder width
    the zone goes by (the distance of the two shoulders; with only one of them in the picture ARMPIT_ONE_SHOULDER_SW times its upper arm); the elbow (else the wrist). None where the side has no zone."""
    sh, el, wr, hp_i = ((S.L_SH, S.L_EL, S.L_WR, S.L_HIP), (S.R_SH, S.R_EL, S.R_WR, S.R_HIP))[side]
    ls, rs = P[S.L_SH], P[S.R_SH]
    s_ = P[sh]
    if not np.isfinite(s_).all():
        return None
    tip = P[el] if np.isfinite(P[el]).all() else (P[wr] if np.isfinite(P[wr]).all() else None)
    both = bool(np.isfinite(ls).all() and np.isfinite(rs).all())
    if both:
        sw = float(np.hypot(*(ls - rs)))
    else:
        if not ARMPIT_ONE_SHOULDER or tip is None:
            return None
        sw = float(ARMPIT_ONE_SHOULDER_SW) * float(np.hypot(*(tip - s_)))
    if sw < 8:
        return None
    d = None
    if np.isfinite(P[hp_i]).all():
        d = P[hp_i] - s_
        if float(np.hypot(*d)) < 0.8 * sw:
            d = None                                    # a hip that is not under its shoulder: not believed
    if d is None:
        if both:
            nv = np.array([-(ls - rs)[1], (ls - rs)[0]], np.float64)
            nv = nv / max(float(np.hypot(*nv)), 1e-6)
            if nv[1] < 0:
                nv = -nv
        else:
            nv = np.array([0.0, 1.0])
        d = nv * 1.7 * sw
    return s_, d, sw, tip


def armpit_open_weights(st, p: int, t: int, sx: float, sy: float, rng, span: int = 2):
    """[left, right]: how open each armpit is (0..1, ARMPIT_OPEN): the angle between the upper arm (shoulder to elbow, else to wrist) and the torso's axis (shoulder to hip), the median over the frames
    t - span .. t + span of the same shot, 0 at rng[0] and under, 1 at rng[1] and over. An arm whose angle is not known (no elbow, no shoulder) is 0."""
    N = st.final.shape[1]
    seg = [s for s in range(max(0, t - span), min(N, t + span + 1)) if bool(st.present[p, s]) and (s == t or st.connected(s, t))]
    if t not in seg:
        seg.append(t)
    angs = ([], [])
    for s in seg:
        P = _armpit_points(st.final[p, s], sx, sy)
        for side in (0, 1):
            a_ = _armpit_axis(P, side)
            if a_ is None or a_[3] is None:
                continue
            s_, d, _sw, tip = a_
            dd = tip - s_
            nn, nd = float(np.hypot(*dd)), float(np.hypot(*d))
            if nn < 1e-3 or nd < 1e-3:
                continue
            angs[side].append(float(np.degrees(np.arccos(np.clip(float(dd @ d) / (nn * nd), -1.0, 1.0)))))
    out = []
    for side in (0, 1):
        if not angs[side]:
            out.append(0.0)
        else:
            out.append(float(_ss(float(rng[0]), float(rng[1]), np.array(float(np.median(angs[side]))))))
    return out


def armpit_hold_axes(st, p: int, t: int, sx: float, sy: float, info, wts, span: int = 2):
    """The armpit zones whose arm hangs (ARMPIT_LINE_HANG): [(the upper arm's angle from the picture's vertical in degrees (+ = the elbow on the picture's right), weight 0..1, zone centre x, y, zone radius)] in proxy px,
    one per zone of info (side, centre, radius, shoulder width) that is open (wts, ARMPIT_OPEN) and whose arm hangs. The arm's direction is the median over the frames t - span .. t + span of the same shot.
    The weight is the largest of the frames t - ARMPIT_LINE_GSPAN .. t + ARMPIT_LINE_GSPAN (each with the median of its own span), see ARMPIT_LINE_GSPAN."""
    N = st.final.shape[1]
    gsp = int(max(0, int(ARMPIT_LINE_GSPAN)))
    frames = [s for s in range(max(0, t - span - gsp), min(N, t + span + gsp + 1)) if bool(st.present[p, s]) and (s == t or st.connected(s, t))]
    if t not in frames:
        frames.append(t)
        frames.sort()
    dirs_at = {}
    for s in frames:
        P = _armpit_points(st.final[p, s], sx, sy)
        one = [None, None]
        for side in (0, 1):
            a_ = _armpit_axis(P, side)
            if a_ is None or a_[3] is None:
                continue
            dd = a_[3] - a_[0]
            nn = float(np.hypot(*dd))
            if not np.isfinite(nn) or nn < 1e-3:
                continue
            one[side] = dd / nn
        dirs_at[s] = one

    def med_dir(c: int, side: int):
        ds = [dirs_at[s][side] for s in frames if abs(s - c) <= span and dirs_at[s][side] is not None]
        if not ds:
            return None
        v_ = np.median(np.array(ds), axis=0)
        nv_ = float(np.hypot(*v_))
        return None if (not np.isfinite(nv_) or nv_ < 1e-3) else v_ / nv_

    def hang(v_) -> float:
        return 1.0 - float(_ss(float(ARMPIT_LINE_HANG[0]), float(ARMPIT_LINE_HANG[1]), np.array(float(np.degrees(np.arccos(np.clip(float(v_[1]), -1.0, 1.0)))))))

    out = []
    for (side, c, rad, _sw) in info:
        if wts is not None and (side >= len(wts) or wts[side] <= 1e-3):
            continue
        v = med_dir(t, side)
        if v is None:
            continue
        g = hang(v)
        for c2 in frames:
            if c2 == t or abs(c2 - t) > gsp:
                continue
            v2 = med_dir(c2, side)
            if v2 is not None:
                g = max(g, hang(v2))
        if g <= 1e-3:
            continue
        out.append((float(np.degrees(np.arctan2(float(v[0]), float(v[1])))), g, float(c[0]), float(c[1]), float(rad)))
    return out


ARMPIT_WEDGE = False        # 2611 IWALY c029 f4/f5/f6/f69/f136/f159 (2026-11-22, user's deck: the arm, a palm, a shoulder, the back and an arm's outline retouched "for no reason", the
                            # arm blurred, its line gone): the zone was a disc round a point under the shoulder joint, and took the shoulder's top, the outer arm, the back and a hand
                            # held in front of the body with it. True = only the wedge between the upper arm and the torso: on the torso's side of the upper arm's axis (shoulder to
                            # elbow), on the arm's side of the torso's axis (shoulder to hip) and below the shoulder joint, each with a soft margin of ARMPIT_WEDGE_M shoulder widths
ARMPIT_WEDGE_M = (0.04, 0.10)   # (outside .. inside) of the shoulder width: the margin over which each side of the wedge fades from 0 to 1
ARMPIT_WEDGE_T = (0.45, 0.25)   # (0 at .. 1 at) shoulder widths INTO the torso past its axis (the shoulder joint lies inside the body: the fold shows on the torso's side of that axis, c010 f23 0.15 sw)


def _armpit_wedge(shape, s_, d, tip, sw):
    """0..1 at shape: the wedge between the upper arm (s_ -> tip) and the torso (s_ -> s_ + d), soft by ARMPIT_WEDGE_M * sw."""
    h, w = shape[:2]
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    ux, uy = gx - float(s_[0]), gy - float(s_[1])
    a = np.asarray(tip, np.float64) - np.asarray(s_, np.float64)
    na = float(np.hypot(*a))
    nd = float(np.hypot(*d))
    if na < 1e-3 or nd < 1e-3:
        return np.ones(shape[:2], np.float32)
    a = a / na
    dn = np.asarray(d, np.float64) / nd
    lo, hi = float(ARMPIT_WEDGE_M[0]) * sw, float(ARMPIT_WEDGE_M[1]) * sw
    # signed distance from the arm's axis, positive on the torso's side
    sa = float(np.sign(a[0] * dn[1] - a[1] * dn[0]) or 1.0)
    da = sa * (a[0] * uy - a[1] * ux)
    # signed distance from the torso's axis, positive on the arm's side
    st_ = float(np.sign(dn[0] * a[1] - dn[1] * a[0]) or 1.0)
    dt = st_ * (dn[0] * uy - dn[1] * ux)
    # below the shoulder joint along the torso
    dd = ux * dn[0] + uy * dn[1]
    g = _ss(-lo, hi, da) * _ss(-float(ARMPIT_WEDGE_T[0]) * sw, -float(ARMPIT_WEDGE_T[1]) * sw, dt) * _ss(-lo, lo, dd)
    return g.astype(np.float32)


def armpit_region(kp: np.ndarray, shape, sx: float, sy: float, parts: bool = False, info: Optional[list] = None):
    """The skin under the arms (0..1): a zone under each shoulder joint, on the way to the hip. parts: the two sides as a list (a side without a zone is zeros).
    info: a list that gets (side, centre, radius, shoulder width) of every zone made (proxy px)."""
    if kp is None:
        return None
    P = _armpit_points(kp, sx, sy)
    out = []
    n_ok = 0
    for side in (0, 1):
        a_ = _armpit_axis(P, side)
        if a_ is None:
            if parts:
                out.append(np.zeros(shape, np.float32))
            continue
        s_, d, sw, tip = a_
        if ARMPIT_RAISE is not None:
            el = S.L_EL if side == 0 else S.R_EL
            if tip is None:
                if parts:
                    out.append(np.zeros(shape, np.float32))
                continue
            dd = tip - s_
            nn = float(np.hypot(*dd))
            if nn < 1e-3 or float(dd[1]) / nn >= (ARMPIT_RAISE if np.isfinite(P[el]).all() else ARMPIT_RAISE - 0.25):
                if parts:
                    out.append(np.zeros(shape, np.float32))
                continue
        n = float(np.hypot(*d))
        c = s_ + ARMPIT_DOWN * d
        m = np.zeros(shape, np.uint8)
        rad = max(2, int(round(ARMPIT_REACH * n)))
        if ARMPIT_RADIAL is not None:
            # the weight falls from 1 at lo to 0 at hi times the radius: a disc of the middle radius, feathered over the width between them
            lo_, hi_ = float(ARMPIT_RADIAL[0]), float(ARMPIT_RADIAL[1])
            cv2.circle(m, (int(round(c[0])), int(round(c[1]))), max(2, int(round(0.5 * (lo_ + hi_) * rad))), 255, -1, cv2.LINE_AA)
            sig = max(1.0, (hi_ - lo_) * rad / 3.0)
        else:
            cv2.circle(m, (int(round(c[0])), int(round(c[1]))), rad, 255, -1, cv2.LINE_AA)
            sig = max(0.06 * sw, 0.10 * rad)
        zf = _feather(m, sig)
        if ARMPIT_WEDGE and tip is not None:
            try:
                zf = zf * _armpit_wedge(shape, s_, d, tip, sw)
            except Exception:
                pass
        out.append(zf)
        n_ok += 1
        if info is not None:
            info.append((side, (float(c[0]), float(c[1])), float(rad), float(sw)))
    if not n_ok or not out:
        return [] if parts else None
    return out if parts else np.maximum.reduce(out)


def armpit_skin(rgb_u8: np.ndarray, zone: np.ndarray, alpha: Optional[np.ndarray], prob: np.ndarray) -> Optional[np.ndarray]:
    """The skin inside one armpit zone (0..1). The face's colour model loses it (it lies in shadow, cut 055), so it
    is found from the zone itself: the person's own pixels there fall into a dark group (clothes, hair) and a
    lighter one (skin); the lighter one, with one colour, is the skin. Meant for dark clothes (it is switched on
    per cut and person): light clothes in the zone would be taken along."""
    a = alpha if alpha is not None else np.ones(zone.shape, np.float32)
    f = rgb_u8.astype(np.float32)
    Y = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    Cb = 0.564 * (f[..., 2] - Y)
    Cr = 0.713 * (f[..., 0] - Y)
    sel = (zone > 0.3) & (a > 0.6)
    if int(sel.sum()) < 120:
        return None
    lg = np.log(np.maximum(Y, 1.0))
    v = lg[sel]
    # two groups by brightness (Otsu on the log): black cloth and hair against skin, lit or in shadow
    hist, edges = np.histogram(v, bins=64, range=(0.0, 5.55))
    pr = hist.astype(np.float64) / max(1, hist.sum())
    mid = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(pr); w1 = 1.0 - w0
    m0 = np.cumsum(pr * mid)
    mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mt * w0 - m0) ** 2 / (w0 * w1)
    sb[~np.isfinite(sb)] = 0
    i = int(np.argmax(sb))
    thr = float(edges[i + 1])
    lo, hi = v[v <= thr], v[v > thr]
    if len(hi) < 60:
        return None
    if len(lo) >= 0.03 * len(v) and float(hi.mean() - lo.mean()) > 0.6:
        hsel = sel & (lg > thr)
        sy_ = np.clip((lg - (thr - 0.05)) / 0.35, 0.0, 1.0)
    else:
        # one group only: skin if the face's colour model takes it for skin, else nothing can be said
        if float(prob[sel].mean()) < 0.3:
            return None
        hsel = sel
        sy_ = np.ones(zone.shape, np.float32)
    # one colour, measured against the brightness (skin in shadow keeps its hue, not its chroma)
    Yn = np.maximum(Y, 8.0)
    cbn, crn = Cb / Yn, Cr / Yn
    b0, r0 = float(np.median(cbn[hsel])), float(np.median(crn[hsel]))
    dc = np.sqrt((cbn - b0) ** 2 + (crn - r0) ** 2)
    sc = np.clip(1.0 - (dc - 0.07) / 0.09, 0.0, 1.0)
    m = sc * sy_ * zone * a
    sg = max(0.8, 0.002 * zone.shape[0])
    return np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), sg), 0, 1)


def body_regions(regions: set, kp: np.ndarray, hand: Optional[np.ndarray], shape, sx: float, sy: float,
                 neck: Optional[np.ndarray] = None, fth: float = 1.5) -> Optional[np.ndarray]:
    """Where on the body the skin retouch may go (0..1), from the joints: neck, shoulders and collarbone,
    arms, hands, legs. Sizes follow the shoulder width, so a zoom changes nothing. The skin colour model and
    the person matte decide inside these regions what really is skin."""
    want = regions - {"face"}
    if not want or kp is None:
        return None
    h, w = shape
    P = np.full((kp.shape[0], 2), np.nan)
    ok = np.isfinite(kp[:, :2]).all(1)
    if kp.shape[1] > 2:
        ok &= np.nan_to_num(kp[:, 2]) > 0.2
    P[ok] = kp[ok, :2] * [sx, sy]
    ls, rs = P[S.L_SH], P[S.R_SH]
    if not (np.isfinite(ls).all() and np.isfinite(rs).all()):
        return neck if "neck" in want else None
    sw = float(np.hypot(*(ls - rs)))
    if sw < 8:
        return None
    m = np.zeros(shape, np.uint8)
    mid = (ls + rs) / 2
    hips = [P[S.L_HIP], P[S.R_HIP]]
    hp = [q for q in hips if np.isfinite(q).all()]
    down = (np.mean(hp, 0) - mid) if hp else np.array([0.0, sw])
    down = down / max(1e-6, float(np.hypot(*down)))
    side = (ls - rs) / sw
    if "shoulder" in want:
        # shoulders and collarbone: from just above the shoulder line down about a third of the way to the hips
        top = 0.12 * sw
        bot = 0.45 * sw
        pts = [ls + side * 0.18 * sw - down * top, rs - side * 0.18 * sw - down * top,
               rs - side * 0.10 * sw + down * bot, ls + side * 0.10 * sw + down * bot]
        cv2.fillPoly(m, [np.round(np.array(pts)).astype(np.int32)], 255, cv2.LINE_AA)
    if "arm" in want:
        for a_, b_, c_ in ((S.L_SH, S.L_EL, S.L_WR), (S.R_SH, S.R_EL, S.R_WR)):
            _capsule(m, P[a_], P[b_], 0.14 * sw)
            _capsule(m, P[b_], P[c_], 0.11 * sw)
    if "hand" in want:
        for el, wr in ((S.L_EL, S.L_WR), (S.R_EL, S.R_WR)):
            if np.isfinite(P[wr]).all():
                d = (P[wr] - P[el]) if np.isfinite(P[el]).all() else np.array([0.0, 1.0])
                d = d / max(1e-6, float(np.hypot(*d)))
                _capsule(m, P[wr], P[wr] + d * 0.30 * sw, 0.16 * sw)
        if hand is not None:
            H = hand[:, :2] * [sx, sy]
            okh = np.isfinite(H).all(1)
            for i0 in range(0, len(H) - 20, 21):
                pts = H[i0:i0 + 21][okh[i0:i0 + 21]]
                if len(pts) >= 5:
                    cv2.fillConvexPoly(m, cv2.convexHull(np.round(pts).astype(np.int32)), 255, cv2.LINE_AA)
    if "leg" in want:
        for a_, b_, c_ in ((S.L_HIP, S.L_KN, S.L_AN), (S.R_HIP, S.R_KN, S.R_AN)):
            _capsule(m, P[a_], P[b_], 0.17 * sw)
            _capsule(m, P[b_], P[c_], 0.12 * sw)
    out = _feather(m, 0.05 * sw * fth) if m.any() else np.zeros(shape, np.float32)
    if "neck" in want and neck is not None:
        out = np.maximum(out, neck)
    return out if out.max() > 0 else None


NECK_SHADE = True          # the parser's neck counts where the colour model misses a broad stretch of it (shade)
NECK_DARK = (0.40, 0.58)    # (12/18: 0.55 .. 0.75 for ILLIT took sunrise c017's chin line back, 1.7 -> 9.5; the hanging strands are NECK_STRAND's now) of the face's own skin brightness: the neck mask fades out between these (hair, a black top)
NECK_PARSE_WIDE = 0.25   # (v2 review) of the face width: beside the neck's band, the parser's sure neck counts this far
NECK_PROB_FLOOR = (0.35, 0.60)          # the skin colour's likeness from which (to which wholly) the neck's band takes a pixel by its colour alone
NECK_PARSE_EAR = 0.30                    # on a turned face the jaw line (below which the parser's neck counts) runs on past its ends by this (face widths)
NECK_BRIGHT_REF = 85      # (v2 review) percentile of the lower face's skin the neck's brightness is measured against (None: the median)
NECK_DARK_PARSED = True     # (1.27.1) where the parser is sure of neck, NECK_DARK does not take it out
NECK_TURN = (0.25, 0.6)     # (1.27.1) face turn from .. to which the neck band moves under the jaw's middle and widens to it (None = off)
NECK_SHADE_MIN = 0.045     # of the face width: narrower stretches the colour model leaves out stay out (hair, a chain)
NECK_UP_PARSED = True      # (11/28) a face short from the brows to the chin (bowed, or thrown back): the parser's sure neck stays neck (False: none)


NECK_PROTECT = 1.0         # how far the hair strands and paint the skin mask leaves out are kept out of the neck's mask (0 = as before:
                           # the mask blurs the skin probability, a strand a few pixels wide is blurred away, and the neck-line filler
                           # lifted hairs lying over the neck as if they were creases: cut IWALY_c050)


MASK_ROI_NECK = 1.0    # (12/04) 1: the neck's mask made on the region round the face and the neck's band (the same result); 0: the whole picture


def _neck_roi(lm, kp, widths, shape, sx, sy, prob, alpha, fth, rgb, hands, parse, protect):
    """neck_mask made on the region that holds the band the neck can be (and what it is grown by), set into a zero picture; None where that
    does not pay or cannot be. (12/04, WANNA GO 074: a fifth of a render was this mask over the whole 2560 x 1440 picture for every person.)
    inner: the landmarks' box and the band's farthest reach from the chin (0.75 face widths down, the band's shift and half width at their
    largest), grown by the parser's widening and the feather's blur; outer: what the blurs read round that."""
    h, w = shape
    if MASK_ROI <= 0.5 or MASK_ROI_NECK <= 0.5 or lm is None or h * w <= 250000:
        return None
    L = np.asarray(lm, np.float64)[:, :2]
    if not np.isfinite(L).all():
        return None
    Wf = float(np.hypot(*(L[16] - L[0])))
    if Wf <= 4:
        return None
    ex = (L[16] - L[0]) / Wf
    down = np.array([-ex[1], ex[0]])
    if (L[8] - L[27]) @ down < 0:
        down = -down
    # the band's foot: at most 0.75 face widths below the chin, across it (along ex, from the chin) as neck_mask puts it at most
    g_, sh_, hw_ = 0.0, 0.0, 0.6 * Wf
    if NECK_TURN is not None:
        g_ = float(np.clip((face_turn(lm) - NECK_TURN[0]) / max(1e-3, NECK_TURN[1] - NECK_TURN[0]), 0.0, 1.0))
        if g_ > 0:
            uj_ = (L[3:14] - L[8]) @ ex
            sh_ = g_ * 0.5 * float(uj_.min() + uj_.max())
            hw_ = max(hw_, 0.45 * float(uj_.max() - uj_.min()))
    span_ = g_ * (Wf + abs(sh_)) + 1.1 * hw_ * 1.25 + 0.05 * Wf
    pts_ = [L[8] + down * dn + ex * (sh_ + sg * span_) for dn in (0.0, 0.8 * Wf) for sg in (-1.0, 1.0)]
    P_ = np.vstack([L, np.array(pts_)])
    grow = (max(NECK_PARSE_WIDE or 0.0, 0.0) + 4.0 * 0.035 * max(fth, 0.0)) * Wf + 8
    x0 = int(max(0, np.floor(P_[:, 0].min() - grow))); x1 = int(min(w, np.ceil(P_[:, 0].max() + grow)))
    y0 = int(max(0, np.floor(P_[:, 1].min() - grow))); y1 = int(min(h, np.ceil(P_[:, 1].max() + grow)))
    mg = int(np.ceil(0.5 * Wf)) + 16
    X0, X1, Y0, Y1 = max(0, x0 - mg), min(w, x1 + mg), max(0, y0 - mg), min(h, y1 + mg)
    if not (x1 > x0 and y1 > y0) or (X1 - X0) * (Y1 - Y0) >= ROI_MAX_SHARE * h * w:
        return None
    lmc = np.asarray(lm, np.float64).copy()
    lmc[:, 0] -= X0
    lmc[:, 1] -= Y0
    cut = lambda a: None if a is None else a[Y0:Y1, X0:X1]
    pc_ = None
    if parse is not None:
        pc_ = {k: (v[Y0:Y1, X0:X1] if isinstance(v, np.ndarray) and v.shape[:2] == (h, w) else v) for k, v in parse.items()}
    loc = neck_mask(lmc.astype(np.asarray(lm).dtype), kp, widths, (Y1 - Y0, X1 - X0), sx, sy, cut(prob),
                    None if alpha is None or np.ndim(alpha) == 0 else cut(alpha), fth, cut(rgb), hands, pc_,
                    None if protect is None or np.shape(protect)[:2] != (h, w) else cut(protect), _off=(X0, Y0, (h, w)))
    out = np.zeros(tuple(shape) + loc.shape[2:], loc.dtype)
    out[y0:y1, x0:x1] = loc[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    return out


def neck_mask(lm: np.ndarray, kp: np.ndarray, widths, shape, sx: float, sy: float, prob: np.ndarray,
              alpha, fth: float = 1.5, rgb: Optional[np.ndarray] = None, hands: Optional[np.ndarray] = None,
              parse: Optional[dict] = None, protect: Optional[np.ndarray] = None, _off=None) -> np.ndarray:
    """The neck: from the underside of the jaw down to the neck base, as wide as the neck.

    Built from the face first (the jaw line and which way is down), because the shoulders are often the least
    reliable joints exactly when the neck matters: a close-up crops them, a raised hand or hair covers them,
    and a dark costume under a coloured light swallows them. The shoulders only decide where the neck ends
    when they are where a neck would end. The skin colour model (re-centred on this frame's face) then keeps
    only skin: collar, necklace, hair falling beside the neck and the shirt stay out."""
    from ..warp import body as B
    if _off is None:
        try:
            o_ = _neck_roi(lm, kp, widths, shape, sx, sy, prob, alpha, fth, rgb, hands, parse, protect)
            if o_ is not None:
                return o_
        except Exception:
            import traceback
            traceback.print_exc()
    ox_, oy_, _full = _off if _off is not None else (0, 0, None)      # (the region's corner and the whole picture's size: the body's points are in its pixels)
    h, w = shape
    L = lm[:, :2]
    if not np.isfinite(L[[0, 8, 16, 27]]).all():
        return np.zeros(shape, np.float32)
    Wf = float(np.hypot(*(L[16] - L[0])))
    ex = L[16] - L[0]
    ex = ex / max(np.hypot(*ex), 1e-6)
    down = np.array([-ex[1], ex[0]])
    if (L[8] - L[27]) @ down < 0:
        down = -down
    # half width of the neck: measured when the body model has it, else from the face
    hw = 0.30 * Wf
    if widths is not None:
        nw = widths[B.SEG_INDEX["neck"]]
        if np.isfinite(nw).any():
            m_ = float(np.nanmax(nw)) * sx
            if 0.18 * Wf < m_ < 0.6 * Wf:
                hw = m_
    # how far down: about three quarters of a face width, less where the shoulders really are higher up
    length = 0.75 * Wf
    uN_ = None                                   # where the neck's base is across (along ex, from the chin), when the shoulders say so
    if kp is not None:
        ls, rs = kp[S.L_SH, :2], kp[S.R_SH, :2]
        if np.isfinite(ls).all() and np.isfinite(rs).all():
            N = np.array([(ls[0] + rs[0]) / 2 * sx - ox_, (ls[1] + rs[1]) / 2 * sy - oy_])
            sw = float(np.hypot((ls[0] - rs[0]) * sx, (ls[1] - rs[1]) * sy))
            d = float((N - L[8]) @ down)
            if 1.2 * Wf < sw < 4.0 * Wf and 0.25 * Wf < d < 1.4 * Wf:
                length = min(length, d + 0.05 * Wf)
                uN_ = float((N - L[8]) @ ex)
    # the top follows the jaw (the skin right under it is neck), kept to the neck's width
    jaw = L[3:14]
    top = jaw + down * 0.02 * Wf
    c = L[8] + down * 0.3 * Wf
    shift_ = 0.0
    if NECK_TURN is not None:
        # (1.27.1, LNGSHOT BEEP BEEP BTv1 c025, c024 p2, c034: a face turned to a side has its neck behind the chin, towards the ear: the neck's band
        # centred under the chin missed most of it) on a turned face the band is centred between the jaw's ends and as wide as the jaw seen
        tu_ = face_turn(lm)
        g_ = float(np.clip((tu_ - NECK_TURN[0]) / max(1e-3, NECK_TURN[1] - NECK_TURN[0]), 0.0, 1.0))
        if g_ > 0:
            uj_ = (jaw - L[8]) @ ex
            shift_ = g_ * 0.5 * float(uj_.min() + uj_.max())
            hw = max(hw, (1.0 - g_) * hw + g_ * 0.45 * float(uj_.max() - uj_.min()))
            c = c + ex * shift_
    u = (top - c) @ ex
    keep = np.abs(u) <= hw * 1.25
    top = top[keep] if keep.sum() >= 3 else top
    bshift_ = shift_
    if NECK_TURN is not None and uN_ is not None and shift_ != 0.0:
        # (1.27.1, c025 f5 p0, a face in profile: the neck runs from under the ear down to between the shoulders, past the jaw's middle) on a turned
        # face the band's foot is where the shoulders put the neck's base
        bshift_ = shift_ + g_ * (float(np.clip(uN_, -1.0 * Wf, 1.0 * Wf)) - shift_)
    base = L[8] + down * length + ex * bshift_
    bot = [base + ex * hw * 1.1, base - ex * hw * 1.1]
    m = np.zeros(shape, np.uint8)
    _poly(m, np.vstack([top, bot]))
    f = _feather(m, 0.035 * Wf * fth)
    if NECK_PARSE_WIDE is not None and parse is not None and parse.get("trust", 0) > 0:
        # (v2 review, c046 f13: a neck seen from the front is wider than the band, its side in the sun with its lines was outside it) beside the
        # band, as far as NECK_PARSE_WIDE of the face width, the neck the parser is sure of counts too
        try:
            kd_ = max(3, int(2 * NECK_PARSE_WIDE * Wf) | 1)
            near_ = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd_, kd_)))
            below_ = np.zeros(shape, np.uint8)                       # only below the jaw's line (not the face, not a hand held up by it)
            jl_ = L[0:17]
            if NECK_TURN is not None and g_ > 0:
                # (BTv3 QC, c024 f32 p2: a face turned away and looking down shows the neck's side beside the far jaw, under the ear, past the jaw
                # line's end) on a turned face the line runs on past its ends, along the jaw, by NECK_PARSE_EAR of the face width
                t0_ = L[0] - L[1]; t1_ = L[16] - L[15]
                t0_ = t0_ / max(np.hypot(*t0_), 1e-6); t1_ = t1_ / max(np.hypot(*t1_), 1e-6)
                jl_ = np.vstack([L[0] + t0_ * NECK_PARSE_EAR * g_ * Wf, jl_, L[16] + t1_ * NECK_PARSE_EAR * g_ * Wf])
            _poly(below_, np.vstack([jl_ + down * 0.02 * Wf, (jl_ + down * 2.0 * Wf)[::-1]]))
            near_ = np.minimum(near_, below_)
            nk_ = parse["neck"].astype(np.float32)
            if NECK_TURN is not None and g_ > 0 and NECK_PARSE_EAR:
                # (c024 f32 p2) beside the far jaw the parser calls the neck's side under the ear face skin: below the jaw's line it is neck
                nk_ = np.maximum(nk_, g_ * parse["skin"].astype(np.float32))
            sw_ = _ss(0.55, 0.85, cv2.GaussianBlur(nk_, (0, 0), max(1.0, 0.015 * Wf))
                      * cv2.GaussianBlur(parse["cover"].astype(np.float32), (0, 0), max(1.0, 0.04 * Wf))) * float(parse["trust"])
            f = np.maximum(f, _feather(near_, 0.035 * Wf * fth) * sw_)
        except Exception:
            pass
    pb_ = cv2.GaussianBlur(prob, (0, 0), max(1.0, 0.012 * Wf))
    pc = np.clip(pb_ * 1.6, 0, 1)
    if NECK_PROB_FLOOR is not None:
        # (BTv3 QC, c030 f42: a pink hood pulled up under a turned chin was skin colour enough by half, 0.3..0.5, and doubled into the neck) a colour
        # only half like the skin is not the neck's skin by itself (the neck in shade comes in from the parser, below)
        pc = pc * _ss(NECK_PROB_FLOOR[0], NECK_PROB_FLOOR[1], pb_)
    if NECK_SHADE and parse is not None and parse.get("trust", 0) > 0:
        # 1.19 (2611 cuts 009, 024): the side of the neck in shade, and the skin under the chin, are not the
        # skin colour model's skin (darker, less colour), so half the neck was no neck and its lines were never
        # looked at. Where the face parser is sure of neck, a broad stretch the colour model leaves out counts;
        # thin things it leaves out (a strand of hair, a chain, a painted line) stay out
        try:
            sure = _ss(0.55, 0.85, cv2.GaussianBlur(parse["neck"].astype(np.float32), (0, 0), max(1.0, 0.015 * Wf))
                       * cv2.GaussianBlur(parse["cover"].astype(np.float32), (0, 0), max(1.0, 0.04 * Wf)))
            hole = (sure * (1.0 - pc)).astype(np.float32)
            kb = max(3, int(NECK_SHADE_MIN * Wf) | 1)
            seb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb))
            broad = cv2.dilate(cv2.erode(hole, seb), seb)
            pc = np.maximum(pc, float(parse["trust"]) * cv2.GaussianBlur(broad, (0, 0), max(1.0, 0.008 * Wf)))
        except Exception:
            pass
    f = f * pc
    if protect is not None and NECK_PROTECT > 0 and protect.shape == f.shape:
        # what the skin mask cut out of the face (a hair strand lying over the neck, paint) stays out of the neck too: the blur above
        # closes a hole a few pixels wide
        f = f * (1.0 - NECK_PROTECT * np.clip(protect, 0.0, 1.0))
    if alpha is not None:
        a_ = np.asarray(alpha, np.float32)
        if NECK_DARK_PARSED and parse is not None and parse.get("trust", 0) > 0:
            # (v3 trial, c025 f0: the person's matte had a hole over the sunlit neck, as over the face, and the neck's lines were left) where the parser is
            # sure of neck, the matte's hole does not count
            try:
                a_ = np.maximum(a_, _ss(0.55, 0.85, cv2.GaussianBlur(parse["neck"].astype(np.float32), (0, 0), max(1.0, 0.015 * Wf))) * float(parse["trust"]))
            except Exception:
                pass
        f = f * a_
    if rgb is not None and f.max() > 0.01:
        # clearly brighter than the skin of the lower face: a white fur collar or a white shirt under the same
        # light, which the skin colour alone lets through (necks measured 0.6 to 1.0 times the face, fur and
        # a white shirt 1.6 to 1.8 times)
        Yl = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        lf = np.zeros(shape, np.uint8)
        _poly(lf, np.vstack([L[2:15], L[[35, 33, 31]]]))
        sel = (lf > 0) & (prob > 0.5)
        if sel.sum() > 30:
            yref = float(np.median(Yl[sel]))
            # (v2 review, c046 f13, c034 f54: the neck's side in the sun was brighter than 1.3 times the lower face's middle, half of which lay in
            # the beanie's or the jaw's shade, and fell out: its lines were left) measured against the face's lit skin (NECK_BRIGHT_REF percentile)
            ylit = float(np.percentile(Yl[sel], NECK_BRIGHT_REF)) if NECK_BRIGHT_REF is not None else yref
            over = (Yl - (1.3 * ylit + 4.0)) / max(0.3 * ylit, 4.0)
            g = 1.0 - np.clip(cv2.GaussianBlur(over, (0, 0), max(1.0, 0.01 * Wf)), 0, 1)
            if NECK_DARK_PARSED and parse is not None and parse.get("trust", 0) > 0:
                try:
                    snb_ = _ss(0.55, 0.85, cv2.GaussianBlur(parse["neck"].astype(np.float32), (0, 0), max(1.0, 0.015 * Wf))) * float(parse["trust"])
                    g = np.maximum(g, snb_)
                except Exception:
                    pass
            f = f * g
            if NECK_DARK is not None:
                # far darker than the face's own skin: hair falling beside or over the neck, a black top under it.
                # A neck in shade is darker than the face too, but not by this much (measured on a log clip seen
                # in Rec.709: shaded necks 0.6 to 0.9 times the face, hair and black cloth under 0.45)
                Ys = cv2.GaussianBlur(Yl, (0, 0), max(1.0, 0.012 * Wf))
                dg_ = _ss(NECK_DARK[0] * yref, NECK_DARK[1] * yref, Ys)
                if NECK_DARK_PARSED and parse is not None and parse.get("trust", 0) > 0:
                    # (1.27.1, c034 f10, c087 f30: the neck's side in the sun's shade is darker than this, and was no neck) where the parser is sure
                    # of neck the darkness does not count (hair and a black top are not neck to the parser)
                    try:
                        sn_ = _ss(0.55, 0.85, cv2.GaussianBlur(parse["neck"].astype(np.float32), (0, 0), max(1.0, 0.015 * Wf))
                                  * cv2.GaussianBlur(parse["cover"].astype(np.float32), (0, 0), max(1.0, 0.04 * Wf))) * float(parse["trust"])
                        dg_ = np.maximum(dg_, sn_)
                    except Exception:
                        pass
                f = f * dg_
    if parse is not None and parse.get("trust", 0) > 0 and f.max() > 0.01:
        # the face parser tells the neck from the collar, the shirt, a necklace, hair and a hand in front of it,
        # which the skin colour cannot when they share the skin's colour. Below its crop it sees nothing: there
        # the neck only goes on as far as the parser was unsure.
        tr = float(parse["trust"])
        gn = np.clip(cv2.GaussianBlur((parse["neck"] + 0.5 * parse["skin"]).astype(np.float32), (0, 0),
                                      max(1.0, 0.015 * Wf)) * 1.8, 0, 1)
        cov = cv2.GaussianBlur(parse["cover"], (0, 0), max(1.0, 0.04 * Wf))
        f = f * (1.0 - tr * (1.0 - cov * gn) * 0.95)
    if hands is not None:
        # a hand or forearm in front of the neck is skin too, and the same person: carved out by its joints
        hm = np.zeros(shape, np.uint8)
        polys_, lines_ = [], []
        for i0 in range(0, len(hands) - 20, 21):
            hpts = hands[i0:i0 + 21]
            q = hpts[np.isfinite(hpts[:, :2]).all(1), :2] * [sx, sy]
            if len(q) >= 5:
                polys_.append(cv2.convexHull(np.round(q).astype(np.int32)))
        lt_ = max(2, int(0.16 * Wf))
        if kp is not None:
            for wr, el in ((S.L_WR, S.L_EL), (S.R_WR, S.R_EL)):
                a_, b_ = kp[wr, :2], kp[el, :2]
                if np.isfinite(a_).all() and np.isfinite(b_).all():
                    lines_.append(((int(a_[0] * sx), int(a_[1] * sy)), (int(b_[0] * sx), int(b_[1] * sy))))
        if _off is None:
            for q_ in polys_:
                cv2.fillConvexPoly(hm, q_, 255)
            for a_, b_ in lines_:
                cv2.line(hm, a_, b_, 255, lt_)
        elif polys_ or lines_:
            # (on the region: drawn on a canvas of the whole picture, as without the region, and its part on the region laid in; a thick line cut
            # at the region's edge is drawn a little differently by OpenCV)
            cv_ = np.zeros(_full, np.uint8)
            for q_ in polys_:
                cv2.fillConvexPoly(cv_, q_, 255)
            for a_, b_ in lines_:
                cv2.line(cv_, a_, b_, 255, lt_)
            hm[:] = cv_[oy_:oy_ + h, ox_:ox_ + w]
        if hm.any():
            d_ = max(3, int(0.05 * Wf) | 1)
            hm = cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_, d_)))
            f = f * (1.0 - _feather(hm, 0.02 * Wf))
    # a head tilted down hides the throat behind the chin: what lies under the jaw is then the chest, a
    # collar or the hands, never neck
    up_ = L[27] - L[8]
    up_ = up_ / max(1e-6, float(np.linalg.norm(up_)))
    span = float(abs((L[8] - L[17:27].mean(0)) @ up_)) / max(Wf, 1e-6)
    gs_ = float(np.clip((span - 0.55) / 0.2, 0, 1))
    if gs_ < 1.0 and NECK_UP_PARSED and parse is not None and parse.get("trust", 0) > 0:
        # (client's 1st PV feedback 11/28, the check of the 1128 files, c034 f40: the head thrown back, seen from below, is as short from the brows to
        # the chin as a head bowed, and the whole neck under the jaw, which the PDF marks for 목 닭살 / 목 결, was taken out) where the parser is sure
        # of the neck it is the neck, whichever way the head is tilted
        try:
            sn_ = _ss(0.55, 0.85, cv2.GaussianBlur(parse["neck"].astype(np.float32), (0, 0), max(1.0, 0.015 * Wf))
                      * cv2.GaussianBlur(parse["cover"].astype(np.float32), (0, 0), max(1.0, 0.04 * Wf))) * float(parse["trust"])
            return f * np.maximum(gs_, sn_)
        except Exception:
            pass
    return f * gs_


def makeup_masks(lm: np.ndarray, shape, prob: np.ndarray, excl: np.ndarray, which, fth: float = 1.5):
    """Blush (cheek apples), shading (nose sides, under the cheekbones, inside the jaw line) and highlight
    (nose bridge, top of the cheekbones, forehead centre, chin) from the face landmarks."""
    h, w = shape
    L = lm[:, :2]
    Wf = float(np.hypot(*(L[16] - L[0])))
    e1, e2 = L[36:42].mean(0), L[42:48].mean(0)
    iod = float(np.hypot(*(e2 - e1)))
    ex = (e2 - e1) / max(iod, 1e-6)
    down = np.array([-ex[1], ex[0]])
    if (L[8] - L[27]) @ down < 0:
        down = -down
    soft = np.clip(cv2.GaussianBlur(prob, (0, 0), max(1.0, 0.02 * Wf)) * 1.5, 0, 1) * (1 - excl)
    out = {}

    def ell(m, c, ax, ay, ang):
        cv2.ellipse(m, (int(round(c[0] * 4)), int(round(c[1] * 4))), (max(1, int(ax * 4)), max(1, int(ay * 4))),
                    ang, 0, 360, 255, -1, cv2.LINE_AA, 2)

    base_ang = float(np.degrees(np.arctan2(ex[1], ex[0])))
    if "blush" in which:
        m = np.zeros(shape, np.uint8)
        for eye, nose_side, jaw, sgn in ((e1, L[31], L[2], -1.0), (e2, L[35], L[14], 1.0)):
            c = 0.42 * nose_side + 0.33 * jaw + 0.25 * eye + ex * sgn * 0.06 * iod - down * 0.04 * iod
            ell(m, c, 0.30 * iod, 0.19 * iod, base_ang - sgn * 18)
        out["blush"] = _feather(m, 0.12 * iod * (0.7 + 0.3 * fth)) * soft
    if "shade" in which:
        m = np.zeros(shape, np.uint8)
        for inner, ala in ((L[39], L[31]), (L[42], L[35])):
            top = 0.55 * L[27] + 0.45 * inner
            _curve(m, np.array([top, 0.5 * top + 0.5 * ala - ex * 0.0, ala - down * 0.08 * iod]), 0.07 * iod)
        for side, corner, sgn in ((L[1], L[48], -1.0), (L[15], L[54], 1.0)):
            a_ = side + ex * (-sgn) * 0.04 * Wf
            b_ = a_ + (corner - a_) * 0.55 + down * 0.02 * Wf
            _curve(m, np.array([a_, 0.5 * (a_ + b_) + down * 0.03 * Wf, b_]), 0.11 * iod)
        jaw = L[3:14].astype(np.float64)
        cj = jaw.mean(0)
        inner_jaw = jaw + (L[30] - jaw) * 0.06
        _curve(m, inner_jaw, 0.05 * Wf)
        out["shade"] = _feather(m, 0.06 * iod * (0.7 + 0.3 * fth)) * soft
    if "hilite" in which:
        m = np.zeros(shape, np.uint8)
        _curve(m, np.array([L[27] + down * 0.15 * iod, L[28], L[29], L[30] - down * 0.05 * iod]), 0.06 * iod)
        for eye_o, sgn in ((L[36], -1.0), (L[45], 1.0)):
            c = eye_o + down * 0.30 * iod + ex * sgn * 0.02 * iod
            ell(m, c, 0.20 * iod, 0.07 * iod, base_ang - sgn * 20)
        brow_c = 0.5 * (L[21] + L[22])
        ell(m, brow_c - down * 0.40 * iod, 0.16 * iod, 0.22 * iod, base_ang)
        ell(m, L[8] - down * 0.13 * Wf, 0.11 * iod, 0.07 * iod, base_ang)
        ell(m, L[51] - down * 0.07 * iod, 0.08 * iod, 0.03 * iod, base_ang)
        out["hilite"] = _feather(m, 0.05 * iod * (0.7 + 0.3 * fth)) * soft
    return out


def lip_mask(lm: np.ndarray, shape) -> np.ndarray:
    h, w = shape
    L = lm[:, :2]
    Wf = float(np.hypot(*(L[16] - L[0])))
    m = np.zeros((h, w), np.uint8)
    _poly(m, L[48:60])
    inner = np.zeros((h, w), np.uint8)
    _poly(inner, L[60:68])
    m = cv2.subtract(m, inner)
    return _feather(m, 0.008 * Wf)


def teeth_mask(lm: np.ndarray, rgb_f: np.ndarray) -> np.ndarray:
    h, w = rgb_f.shape[:2]
    L = lm[:, :2]
    Wf = float(np.hypot(*(L[16] - L[0])))
    m = np.zeros((h, w), np.uint8)
    _poly(m, L[60:68])
    reg = _feather(m, 0.004 * Wf)
    if reg.max() < 0.05:
        return reg * 0
    Y = _luma(rgb_f)
    sat = _sat(rgb_f)
    ys = Y[reg > 0.5]
    lo = float(np.percentile(ys, 35)) if ys.size > 10 else 0.4
    wy = np.clip((Y - lo) / 0.15, 0, 1)
    ws = 1 - np.clip((sat - 0.22) / 0.18, 0, 1)
    return _feather(reg * wy * ws, 0.004 * Wf)


EYE_WHITE_V2 = 0.0   # 0/1 (2611 IWALY INT, user 2026-11-24: "핏줄만 제거, 눈썹이나 다른 곳으로 번지면 안 되고, 흔적 없이 깨끗한 흰자"): the sclera found by its red channel (the veins
                     # are red and stay in the mask; the v1 mask weighted by brightness and low saturation left the veins themselves out), inside the eye's own landmarks only, and the
                     # veins filled from the white round them (dark -> up to the local white, red -> down to the white's own chroma) instead of lifting / bleaching the whole white
EYE_WHITE_CLEAN = 1.0         # 0..1 (2026-11-25, IU NES BASE_CL_29; the user: "점, 얼룩, 실핏줄, 멍이 있으면 지워져야 해"): the eye-white slider runs the white's
                              # cleanup of retouch.eyeclean (spots, stains, veins and the shade beside the iris off, the white's tone, shading and grain kept)
                              # instead of the vein filling (EYE_WHITE_V2) or the v1 lift; 0 = those as before
EYE_WHITE_MIN_WF = None       # face width in SOURCE px under which the eye-white stage is not run at all (a wide shot: the whites are a few pixels, nothing to see,
                               # only time spent); None = every face (2611 IWALY, user 11/24: "눈이 디테일하게 보이는 샷에서만")
EYE_WHITE_V2_SHRINK = 0.88     # the eye's landmark polygon shrunk towards its middle by this (the lid's edge and the lash line stay out)
EYE_WHITE_V2_LIFT = 0.0        # an overall lift of the white (share of the way to 1); 0: the user wants only the veins gone, no brighter white


def eye_white_mask(lm: np.ndarray, rgb_f: np.ndarray) -> np.ndarray:
    if EYE_WHITE_V2 > 1e-4:
        return _eye_white_mask_v2(lm, rgb_f)
    h, w = rgb_f.shape[:2]
    L = lm[:, :2]
    Wf = float(np.hypot(*(L[16] - L[0])))
    Y = _luma(rgb_f)
    sat = _sat(rgb_f)
    out = np.zeros((h, w), np.float32)
    for idx in (slice(36, 42), slice(42, 48)):
        e = L[idx]
        c = e.mean(0)
        m = np.zeros((h, w), np.uint8)
        _poly(m, c + (e - c) * 0.92)
        reg = _feather(m, 0.004 * Wf)
        if reg.max() < 0.05:
            continue
        ys = Y[reg > 0.5]
        if ys.size < 6:
            continue
        lo, hi = float(np.percentile(ys, 45)), float(np.percentile(ys, 85))
        wy = np.clip((Y - lo) / max(hi - lo, 0.03), 0, 1)
        ws = 1 - np.clip((sat - 0.25) / 0.2, 0, 1)
        out = np.maximum(out, reg * wy * ws)
    return _feather(out, 0.003 * Wf)


def _eye_white_mask_v2(lm: np.ndarray, rgb_f: np.ndarray, shrink=None) -> np.ndarray:
    """The sclera of both eyes (EYE_WHITE_V2): inside each eye's landmark polygon (shrunk), the pixels that are light once thin dark lines are closed over (the white and its
    veins; the iris, the pupil and the lashes stay dark after the closing) and high in red; 0..1, soft by a pixel or two (nothing outside the eye)."""
    h, w = rgb_f.shape[:2]
    L = lm[:, :2]
    if not np.isfinite(L[36:48]).all():
        return np.zeros((h, w), np.float32)
    Wf = float(np.hypot(*(L[16] - L[0])))
    R = rgb_f[..., 0].astype(np.float32)
    Yl = _luma(rgb_f).astype(np.float32)
    kc = max(1, int(round(0.004 * Wf)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kc + 1, 2 * kc + 1))
    Yc = cv2.morphologyEx(Yl, cv2.MORPH_CLOSE, se)
    Rc = cv2.morphologyEx(R, cv2.MORPH_CLOSE, se)
    out = np.zeros((h, w), np.float32)
    for idx in (slice(36, 42), slice(42, 48)):
        e = L[idx]
        c = e.mean(0)
        m = np.zeros((h, w), np.uint8)
        _poly(m, c + (e - c) * (EYE_WHITE_V2_SHRINK if shrink is None else float(shrink)))
        inside = m > 0
        if inside.sum() < 12:
            continue
        ys, rs = Yc[inside], Rc[inside]
        ylo, yhi = float(np.percentile(ys, 40)), float(np.percentile(ys, 75))
        rlo, rhi = float(np.percentile(rs, 35)), float(np.percentile(rs, 75))
        wy = np.clip((Yc - ylo) / max(yhi - ylo, 0.02), 0, 1)
        wr = np.clip((Rc - rlo) / max(rhi - rlo, 0.02), 0, 1)
        wm = (wy * wr * inside).astype(np.float32)
        wm = cv2.morphologyEx(wm, cv2.MORPH_OPEN, se)
        if EYE_WHITE_V2_IRIS_OUT > 0:
            # (12/08, JE_#2): the iris taken out whole: its dark part (under the white's 40th luma percentile x 0.8), closed over its catchlights at
            # EYE_WHITE_V2_IRIS_OUT x the face width, the largest piece's convex hull, grown by 0.6 x the closing's size
            core_ = np.zeros((h, w), np.uint8)
            _poly(core_, c + (e - c) * 0.75)                  # off the lids' lashes
            dk_ = ((Yl < 0.8 * ylo) & (core_ > 0)).astype(np.uint8)
            kr_ = max(1, int(round(float(EYE_WHITE_V2_IRIS_OUT) * Wf)))
            dk_ = cv2.morphologyEx(dk_, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kr_ + 1, 2 * kr_ + 1)))
            n_, lab_, stt_, _ = cv2.connectedComponentsWithStats(dk_, connectivity=8)
            if n_ > 1:
                big_ = 1 + int(np.argmax(stt_[1:, cv2.CC_STAT_AREA]))
                ir_ = (lab_ == big_).astype(np.uint8)
                cs_, _ = cv2.findContours(ir_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cs_:
                    cv2.fillConvexPoly(ir_, cv2.convexHull(np.vstack(cs_)), 1)   # a catchlight on the iris' rim leaves a notch: the hull fills it
                gr_ = max(1, int(round(0.6 * kr_)))
                ir_ = cv2.dilate(ir_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gr_ + 1, 2 * gr_ + 1)))
                wm = wm * (1 - ir_.astype(np.float32))
        if EYE_WHITE_V2_CORNER_ONLY:
            # (12/08, JE_#2 "동그라미가 눈동자 안까지"): the iris' catchlight is light and red-free like the white and was taken as white; the white
            # always reaches an eye corner, a catchlight never: only the parts within EYE_WHITE_V2_CORNER_ONLY x the eye's width of a corner stay
            n_, lab_ = cv2.connectedComponents((wm > 0.25).astype(np.uint8), connectivity=8)
            if n_ > 1:
                ew_ = float(np.hypot(*(e[3] - e[0])))
                keep_ = np.zeros(n_, bool)
                yy_, xx_ = np.nonzero(lab_)
                ll_ = lab_[yy_, xx_]
                dc_ = np.minimum(np.hypot(xx_ - e[0, 0], yy_ - e[0, 1]), np.hypot(xx_ - e[3, 0], yy_ - e[3, 1]))
                near_ = dc_ < float(EYE_WHITE_V2_CORNER_ONLY) * ew_
                keep_[np.unique(ll_[near_])] = True
                keep_[0] = False
                grow_ = cv2.dilate(keep_[lab_].astype(np.uint8), se)
                wm = wm * grow_
        out = np.maximum(out, wm * inside)
    return np.clip(cv2.GaussianBlur(out, (0, 0), max(0.6, 0.0015 * Wf)), 0, 1)


EYE_WHITE_V2_CORNER_ONLY = 0.0   # (12/08) > 0: the white mask keeps only its parts within this x the eye's width of an eye corner (a catchlight in the iris is no white); 0 = off (a cut's switch)
EYE_WHITE_V2_YSMOOTH = 0.0      # (12/09) 0..1: the white's luma (and red) detail evened to its local level, the dotted veins in a shadowed white; 0 = off (a cut's switch)
EYE_WHITE_V2_RIM_ALL = False     # (12/09, JE_#2 / JE_#3 "눈 아래 회색"): the band along the lower lid is left alone by every part of the white's work (the veins' luma
                                 # fill lifted the white's dark lower edge, the colour work took its pink), into the corners too; False = only DERED keeps it, freed at the corners
EYE_WHITE_V2_IRIS_OUT = 0.0     # (12/08) > 0: the iris (with its catchlights, closed at this x the face width) taken out of the white mask; 0 = off (a cut's switch)
EYE_WHITE_V2_WIDE_FILL = False   # (12/08, JE_#2 "핏줄 아직도"): the veins' luma fill uses DERED's wider white too (the vein fill's own 0.88 left the outer corners' dark lines); False = off
EYE_WHITE_V2_VEIN = 0.006      # of the face width: the widest vein (the closing / opening size)
EYE_WHITE_V2_GUARD = 2.0       # (11/24) how far from the iris nothing is filled, in veins' sizes (2: as on 11/24 g; INT_c001 f119: the white beside the iris is narrow
                               # and its veins stayed); 0 = no guard
EYE_WHITE_V2_FLAT = 0.0        # (11/24) 0..1: the white's colour evened to its own local level after the vein filling (faint red lines left); 0 = as before
EYE_WHITE_V2_CAP = (0.10, 0.05)  # most a vein's luma is lifted / its red (Cr) taken down
EYE_WHITE_V2_DERED = 0.0       # (12/08) 0..1: the white's red taken to its cleanest quarter (soft wide red lines), the lower-lid band kept; 0 = as before (a cut's switch)
EYE_WHITE_V2_DERED_SHRINK = 0.98  # (12/08) DERED's white from the landmark polygon shrunk this little (the vein fill's 0.88 left the corners out); None = the vein fill's
EYE_WHITE_V2_DERED_YGATE = None   # (12/08, JE_#2 "동그라미가 눈동자 안까지") (lo, hi): DERED only where the luma is at least lo..hi of the white's own (70th percentile),
                                  # pulled a vein's size away from what is darker (the iris' rim, whose brown went grey); None = no gate (a cut's switch)
EYE_WHITE_V2_CARUNCLE = 0.025   # (12/08) DERED leaves a disk of this x the face width round the inner corner (39 / 42) alone (the caruncle)
EYE_WHITE_V2_RIM = (0.012, 0.022, 0.035)  # the band along the lower lid DERED leaves alone: full to [0], gone by [1] x the face width; faded within [2] of the corners


def _lower_lid_keep(shape, lm, wf: float, sc: float, corners: bool = True) -> np.ndarray:
    """1 along each eye's lower-lid line (landmarks 36-41-40-39 / 45-46-47-42) out to EYE_WHITE_V2_RIM[0] x the face width, 0 by [1]; faded to 0 within [2] x the
    face width of the eye's two corners (the corners' veins are to go)."""
    h, w = int(shape[0]), int(shape[1])
    out = np.zeros((h, w), np.float32)
    L = np.asarray(lm, np.float32)[:, :2] * float(sc)
    wfc = float(wf) * float(sc)
    r0, r1, rc = (float(x) * wfc for x in EYE_WHITE_V2_RIM)
    for chain in ((36, 41, 40, 39), (45, 46, 47, 42)):
        P = L[list(chain)]
        if not np.isfinite(P).all():
            continue
        line = np.full((h, w), 255, np.uint8)
        cv2.polylines(line, [np.round(P).astype(np.int32)], False, 0, 1)
        d = cv2.distanceTransform(line, cv2.DIST_L2, 3)
        kb = np.clip((r1 - d) / max(1e-3, r1 - r0), 0, 1)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dc = np.minimum(np.hypot(xx - P[0, 0], yy - P[0, 1]), np.hypot(xx - P[-1, 0], yy - P[-1, 1]))
        if corners:
            kb = kb * np.clip(dc / max(1e-3, rc), 0, 1)
        # the inner corner's caruncle (pink flesh, not a vein) kept whole: a soft disk round landmark 39 / 42
        if EYE_WHITE_V2_CARUNCLE:
            rr = float(EYE_WHITE_V2_CARUNCLE) * wfc
            di = np.hypot(xx - P[-1, 0], yy - P[-1, 1])
            kb = np.maximum(kb, np.clip((1.5 * rr - di) / max(1e-3, 0.5 * rr), 0, 1))
        out = np.maximum(out, kb)
    return out


def _eye_white_apply_v2(Y: np.ndarray, Cb: np.ndarray, Cr: np.ndarray, mY: np.ndarray, mC: np.ndarray, wf: float, cs: float, k: float, lm=None, mC2=None):
    """Only the veins: a thin dark line in the luma is closed over (grey closing) and a thin red line in Cr opened away (grey opening), at the size of a vein; the white's own
    shading, its highlight and everything round it stay as they are (no lift, no bleach, no edge)."""
    if float(mY.max()) < 0.05:
        return Y, Cb, Cr
    r = max(1, int(round(EYE_WHITE_V2_VEIN * wf)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    Yc = cv2.morphologyEx(Y.astype(np.float32), cv2.MORPH_CLOSE, se)
    up = np.clip(Yc - Y, 0, EYE_WHITE_V2_CAP[0])
    # (11/24, INT_c006 f90: a white patch on the iris' rim) the closing lifts the dark ring where the white meets the iris: nothing is filled within a vein's size of the iris
    # (the eye area's dark part: well under the white's own level)
    try:
        sel_ = mY > 0.3
        if sel_.sum() > 20:
            ref_ = float(np.percentile(Yc[sel_], 70))
            dark_ = ((Y < 0.80 * ref_) & (cv2.dilate((mY > 0.05).astype(np.uint8), se) > 0)).astype(np.uint8)
            dark_ = cv2.morphologyEx(dark_, cv2.MORPH_OPEN, se)          # thin veins are no iris: only what survives an opening at the vein's size
            gr_ = int(round(EYE_WHITE_V2_GUARD * r))
            if dark_.any() and gr_ > 0:
                near_ = cv2.dilate(dark_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gr_ + 1, 2 * gr_ + 1)))
                up = up * (1.0 - near_.astype(np.float32))
    except Exception:
        pass
    rimY_ = rimC_ = None
    if EYE_WHITE_V2_RIM_ALL and lm is not None:
        try:
            rimY_ = _lower_lid_keep(mY.shape, lm, wf, 1.0, corners=False)
            rimC_ = _lower_lid_keep(mC.shape, lm, wf, float(mC.shape[1]) / float(max(1, mY.shape[1])), corners=False)
            mY = mY * (1.0 - rimY_)
            mC = mC * (1.0 - rimC_)
            if mC2 is not None:
                mC2 = mC2 * (1.0 - rimC_)
        except Exception:
            rimY_ = rimC_ = None
    rc = max(1, int(round(r * cs)))
    sec = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rc + 1, 2 * rc + 1))
    Cro = cv2.morphologyEx(Cr.astype(np.float32), cv2.MORPH_OPEN, sec)
    dn = np.clip(Cr - Cro, 0, EYE_WHITE_V2_CAP[1])
    Cbc = cv2.morphologyEx(Cb.astype(np.float32), cv2.MORPH_CLOSE, sec)      # a vein is low in Cb too (red / yellow): closed up to the white's
    upb = np.clip(Cbc - Cb, 0, EYE_WHITE_V2_CAP[1])
    # soften the corrections a little so a vein's edge does not leave a ring
    sm = max(0.5, 0.3 * r)
    up = cv2.GaussianBlur(up, (0, 0), sm)
    dn = cv2.GaussianBlur(dn, (0, 0), max(0.5, sm * cs))
    upb = cv2.GaussianBlur(upb, (0, 0), max(0.5, sm * cs))
    # never past the closed / opened picture itself (the blur may not carry a vein's fill onto the white beside it)
    Y = Y + k * mY * np.minimum(up, np.clip(Yc - Y, 0, None))
    Cr = Cr - k * mC * np.minimum(dn, np.clip(Cr - Cro, 0, None))
    Cb = Cb + k * mC * np.minimum(upb, np.clip(Cbc - Cb, 0, None))
    if EYE_WHITE_V2_FLAT > 1e-6:
        # (11/24, INT_c001 f119: faint red lines stayed) the white's colour taken to its own local level (a soft average over the white only, of the picture with its red
        # lines opened away): what is redder than that comes down to it, what is less yellow-blue goes up; the white's luma shading is not touched here
        try:
            wm_ = np.clip(mC, 0, 1).astype(np.float32)
            if float(wm_.max()) > 0.05:
                sg_ = max(1.5, 2.0 * rc)
                den_ = cv2.GaussianBlur(wm_, (0, 0), sg_) + 1e-4
                Crl_ = cv2.GaussianBlur((Cro * wm_).astype(np.float32), (0, 0), sg_) / den_
                Cbl_ = cv2.GaussianBlur((Cbc * wm_).astype(np.float32), (0, 0), sg_) / den_
                f_ = k * float(np.clip(EYE_WHITE_V2_FLAT, 0, 1)) * wm_
                Cr = Cr - f_ * np.clip(Cr - Crl_, 0, EYE_WHITE_V2_CAP[1])
                Cb = Cb + f_ * np.clip(Cbl_ - Cb, 0, EYE_WHITE_V2_CAP[1])
        except Exception:
            pass
    if EYE_WHITE_V2_DERED > 1e-6:
        # (12/08, IZNA IWALY 1207 JE_#2 / JE_#3, "실핏줄 더 지워져야": the red lines left are softer and wider than the vein opening above) the white's red taken to the
        # clean part of the same white: Cr to the white's own lower quartile, Cb half way to a little past its median; the luma is not touched. Kept out: the band
        # along the lower lid (the white's shadowed rim and the waterline are naturally pink: taken to the white's level they went grey, the user: "회색이 눈 아래까지
        # 침범"), from the landmarks' lower-lid line, fading out towards the eye's corners where the veins gather (a gate by the white's luma and thickness, tried
        # before, still greyed the rim and left the corners); and what is far redder than the white (lid skin inside the mask's soft edge)
        try:
            mD_ = mC if mC2 is None else np.maximum(mC, mC2)
            sel_ = mD_ > 0.5
            if sel_.sum() > 30:
                crr_ = float(np.percentile(Cr[mC > 0.5], 25)) if (mC > 0.5).sum() > 30 else float(np.percentile(Cr[sel_], 25))
                cbr_ = float(np.percentile(Cb[mC > 0.5], 60)) if (mC > 0.5).sum() > 30 else float(np.percentile(Cb[sel_], 60))
                ge_ = np.clip((0.055 - (Cr - crr_)) / 0.025, 0, 1)
                keep_ = _lower_lid_keep(mC.shape, lm, wf, float(mC.shape[1]) / float(max(1, mY.shape[1]))) if lm is not None else np.zeros(mC.shape, np.float32)
                f_ = k * float(np.clip(EYE_WHITE_V2_DERED, 0, 1)) * np.clip(mD_, 0, 1) * ge_ * (1.0 - keep_)
                if EYE_WHITE_V2_DERED_YGATE is not None:
                    selY_ = mY > 0.3
                    if selY_.sum() > 20:
                        lo_, hi_ = (float(x) for x in EYE_WHITE_V2_DERED_YGATE)
                        refY_ = float(np.percentile(Y[selY_], 70))
                        gY_ = np.clip((Y / max(1e-4, refY_) - lo_) / max(1e-3, hi_ - lo_), 0, 1).astype(np.float32)
                        gY_ = cv2.erode(gY_, se)                       # a vein's size away from the iris' rim
                        gY_ = cv2.GaussianBlur(gY_, (0, 0), max(0.5, 0.5 * r))
                        if gY_.shape != f_.shape:
                            gY_ = cv2.resize(gY_, (f_.shape[1], f_.shape[0]), interpolation=cv2.INTER_AREA)
                        f_ = f_ * gY_
                Cr = Cr - f_ * np.clip(Cr - crr_, 0, None)
                Cb = Cb + 0.5 * f_ * np.clip(cbr_ - Cb, 0, None)
        except Exception:
            pass
    if EYE_WHITE_V2_YSMOOTH > 1e-6:
        # (12/09, JE_#2 "눈 핏줄 삭제해", the white under the bangs' shadow: dotted veins that are more luma than red) the white's luma detail evened to its
        # own local level (a blur over the white only, so the iris and the lids do not bleed in), by this share; the band along the lower lid stays out
        # when RIM_ALL took it out of mY above
        try:
            wm_ = np.clip(mY, 0, 1).astype(np.float32)
            if float(wm_.max()) > 0.05:
                sg_ = max(0.8, 0.005 * wf)
                den_ = cv2.GaussianBlur(wm_, (0, 0), sg_) + 1e-4
                Yl_ = cv2.GaussianBlur((Y * wm_).astype(np.float32), (0, 0), sg_) / den_
                core_ = np.clip((wm_ - 0.3) / 0.5, 0, 1)
                Y = Y + k * float(np.clip(EYE_WHITE_V2_YSMOOTH, 0, 1)) * core_ * np.clip(Yl_ - Y, -0.04, EYE_WHITE_V2_CAP[0])
                rs_ = lambda a: a if a.shape == Cr.shape else cv2.resize(a, (Cr.shape[1], Cr.shape[0]), interpolation=cv2.INTER_AREA)
                sgc_ = max(0.6, sg_ * Cr.shape[1] / float(Y.shape[1]))
                wc_ = rs_(wm_)
                Crl_ = cv2.GaussianBlur((Cr * wc_).astype(np.float32), (0, 0), sgc_) / (cv2.GaussianBlur(wc_, (0, 0), sgc_) + 1e-4)
                Cr = Cr + k * float(np.clip(EYE_WHITE_V2_YSMOOTH, 0, 1)) * rs_(core_) * np.clip(Crl_ - Cr, -EYE_WHITE_V2_CAP[1], 0)
        except Exception:
            import traceback
            traceback.print_exc()
    if EYE_WHITE_V2_LIFT > 1e-6:
        Y = Y + k * mY * EYE_WHITE_V2_LIFT * (1 - Y)
    return Y, Cb, Cr


def knee_mask(kp: np.ndarray, widths, shape, sx: float, sy: float, prob: np.ndarray, alpha) -> np.ndarray:
    from ..warp import body as B
    h, w = shape
    out = np.zeros((h, w), np.uint8)
    for kn, hip, an, seg in ((S.L_KN, S.L_HIP, S.L_AN, "knee_tl"), (S.R_KN, S.R_HIP, S.R_AN, "knee_tr")):
        k = kp[kn, :2]
        if not np.isfinite(k).all():
            continue
        hp = kp[hip, :2]
        ax = (kp[an, :2] - hp) if np.isfinite(kp[an, :2]).all() and np.isfinite(hp).all() else np.array([0.0, 1.0])
        L = float(np.hypot(*ax))
        if L < 4:
            continue
        r = np.nan
        if widths is not None:
            ww = widths[B.SEG_INDEX[seg]]
            if np.isfinite(ww).any():
                r = float(np.nanmean(ww))
        if not np.isfinite(r):
            r = 0.055 * L
        ang = float(np.degrees(np.arctan2(ax[1], ax[0])))
        c = (int(round(k[0] * sx)), int(round(k[1] * sy)))
        cv2.ellipse(out, c, (max(2, int(r * 1.45 * sx)), max(2, int(r * 1.05 * sx))), ang, 0, 360, 255, -1, cv2.LINE_AA)
    f = _feather(out, 3.0)
    f = f * prob
    if alpha is not None:
        f = f * alpha
    return f


# --------------------------------------------------------------------------- building a frame's jobs

VIS_PARSE = True      # the face parser's view of the frame can lift the face weight (see _prepare_raw)
VIS_PARSE_SHARE = (0.40, 0.65)   # share of the face outline the parser calls skin: from .. to full weight
FOCUS_ZONE = True     # frames with a doubtful face: skin far from any sharp structure of the face is a defocused cover, not the face
FOCUS_ZONE_THR, FOCUS_ZONE_DIL = 0.40, 0.12
# (12/13, LNGSHOT BEEP c038 f25..f60, a face turning to the profile: its visibility goes 0.93, 0.93, 1.00, 0.97 from frame to frame, and on every frame
# under 1 the zone took the middle of the large smooth cheek (far from the eye, the nose's edge and the hairline) out of the person's matte and of the
# skin's probability, whole, and on the frames at 1 not at all: the frame's own view of the skin, which the steadying and the spots go by, had a hole in
# the cheek on some frames and none on others, and the retouch let go and came back) the zone takes away by how doubtful the face is: all of it up to
# a visibility of FOCUS_ZONE_DOUBT[0], nothing from [1] on. None = whole under 1, as before.
FOCUS_ZONE_DOUBT = (0.6, 0.9)
MATTE_PARSE = True    # the parser's sure skin inside the face outline belongs to the person even where the matte misses it


def _focus_zone(rgb_u8: np.ndarray, lm: np.ndarray) -> Optional[np.ndarray]:
    """A head or a hand that passes in front of the face out of focus (cut 086, TC 01:02:20:18) is skin coloured and
    smooth, and the parser and the matte hand it to the face. The face behind it is sharp: eyes, lashes, nose edge,
    lips, hairline. Returns a 0..1 map that is 1 within FOCUS_ZONE_DIL of the face's steep edges and falls to 0
    beyond; None when the face has too little structure to judge."""
    try:
        pts = np.asarray(lm[:, :2], np.float32)
        if not np.isfinite(pts).all():
            return None
        h, w = rgb_u8.shape[:2]
        wf = float(pts[:, 0].max() - pts[:, 0].min())
        if wf < 24:
            return None
        hull = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
        k = int(0.1 * wf) | 1
        hh = cv2.dilate(hull, np.ones((k, k), np.uint8)) > 0
        g = cv2.cvtColor(np.ascontiguousarray(rgb_u8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gs = cv2.GaussianBlur(g, (0, 0), max(0.7, 0.006 * wf))
        gm = np.hypot(cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
        if hh.sum() < 50:
            return None
        ref = float(np.percentile(gm[hh], 99.5))
        if ref < 1.0:
            return None
        sharp = (gm > FOCUS_ZONE_THR * ref).astype(np.uint8)
        sharp = cv2.morphologyEx(sharp, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        r = max(2, int(FOCUS_ZONE_DIL * wf))
        z = cv2.dilate(sharp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        return np.clip(cv2.GaussianBlur(z.astype(np.float32), (0, 0), max(1.0, 0.04 * wf)), 0.0, 1.0)
    except Exception:
        return None


SHARP_ADAPT = True     # the retouch follows the footage's own sharpness (see skin.FS_SQ)
SHARP_WIN = 12         # frames each side that make "the sharpness round it"
SHARP_BAND = (0.0016, 0.0064)   # the measured band, of the face width (Gaussian sigma)
SHARP_MAD_MAX = 0.30   # spread (median absolute deviation over the median) of the frames round it above which it is not followed
SHARP_MIN_WF = 60.0    # face width in proxy px below which the measure is not trusted


def _sharp_e(px, lm: np.ndarray, t: int) -> Optional[float]:
    """The structure of the skin at pore size on frame t: the 75th percentile of |fine band| over the cheeks and the
    forehead (eyes, brows, nose and mouth left out). A softer frame gives a smaller value, the same face sharp a larger."""
    try:
        pts = np.asarray(lm[:, :2], np.float32)
        if not np.isfinite(pts).all():
            return None
        wf = float(np.hypot(*(pts[16] - pts[0])))
        if wf < SHARP_MIN_WF:
            return None
        rgb = np.asarray(px.frame(t))
        h, w = rgb.shape[:2]
        x0 = int(max(0, pts[:, 0].min() - 4)); x1 = int(min(w, pts[:, 0].max() + 5))
        y0 = int(max(0, pts[:, 1].min() - 0.3 * wf)); y1 = int(min(h, pts[:, 1].max() + 5))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        Y = (0.299 * rgb[y0:y1, x0:x1, 0] + 0.587 * rgb[y0:y1, x0:x1, 1] + 0.114 * rgb[y0:y1, x0:x1, 2]).astype(np.float32) / 255.0
        o = np.array([x0, y0], np.float32)
        m = np.zeros(Y.shape, np.uint8)
        outline = np.concatenate([pts[0:17], pts[26:16:-1]]) - o
        cv2.fillPoly(m, [np.round(outline).astype(np.int32)], 1)
        k = max(3, int(0.06 * wf)) | 1
        m = cv2.erode(m, np.ones((k, k), np.uint8))
        kd = max(3, int(0.09 * wf)) | 1
        for a, b in ((17, 27), (36, 48), (48, 68), (27, 36)):
            hull = cv2.convexHull(np.round(pts[a:b] - o).astype(np.int32))
            z = np.zeros(Y.shape, np.uint8)
            cv2.fillConvexPoly(z, hull, 1)
            m[cv2.dilate(z, np.ones((kd, kd), np.uint8)) > 0] = 0
        if int(m.sum()) < 400:
            return None
        s1, s2 = SHARP_BAND[0] * wf, SHARP_BAND[1] * wf
        b = cv2.GaussianBlur(Y, (0, 0), max(0.3, s1)) - cv2.GaussianBlur(Y, (0, 0), max(0.6, s2))
        v = np.abs(b[m > 0])
        # skin brightness differs between frames: the band is taken relative to the local level
        lvl = float(Y[m > 0].mean())
        return float(np.percentile(v, 75)) / max(lvl, 0.05)
    except Exception:
        return None


def _sharp_q(tracker, st, p: int, t: int, px) -> float:
    """This frame's skin sharpness over the median of the frames round it (same shot, same face). 1 = as round it."""
    try:
        cache = tracker.__dict__.setdefault("_sharp_cache", {})
        key0 = id(st)

        def e(s):
            k_ = (key0, p, s)
            if k_ not in cache:
                v = None
                if 0 <= s < st.final.shape[1] and st.present[p, s] and np.isfinite(st.face[p, s, :, :2]).all():
                    lm_ = st.face[p, s].copy()
                    lm_[:, 0] *= px.sx
                    lm_[:, 1] *= px.sy
                    v = _sharp_e(px, lm_, s)
                cache[k_] = v
            return cache[k_]
        if len(cache) > 20000:
            cache.clear()
        own = [e(s) for s in (t - 1, t, t + 1) if st.connected(s, t)] if hasattr(st, "connected") else [e(t)]
        own = [x for x in own if x is not None]
        if not own:
            return 1.0
        cur = float(np.mean(own))
        ref = []
        for s in range(t - SHARP_WIN, t + SHARP_WIN + 1):
            if s == t or not (0 <= s < st.final.shape[1]):
                continue
            if hasattr(st, "connected") and not st.connected(s, t):
                continue
            v = e(s)
            if v is not None:
                ref.append(v)
        if len(ref) < 5:
            return 1.0
        r = float(np.median(ref))
        if r <= 1e-6:
            return 1.0
        # the frames round it must agree on what "sharp" is (a cut that goes from a dark blur to a lit face, a zoom, a
        # flash: the measure then says more about the light than the focus): otherwise no following (cut 018: 3.25)
        mad = float(np.median(np.abs(np.asarray(ref) - r))) / r
        q = float(cur / r)
        if mad > SHARP_MAD_MAX or not (0.45 <= q <= 1.8):
            return 1.0
        return q
    except Exception:
        return 1.0


FOCUS_GATE = None      # (lo, hi) or None (= off). 2611 IWALY c025 (2026-11-23, user: the dancers behind who are out of focus are not to be tracked or retouched, and the retouch comes in
                       # slowly again where the focus comes back): the face's edge ratio R (see _focus_r: about 1.0 for a face blurred past help, 1.3 and more for a sharp one) goes
                       # through smoothstep(lo, hi, R): 0 = the person is not worked on in that picture at all (no masks, no retouch), 1 = as without the gate. The values of the
                       # frames t - 1 .. t + 1 are averaged, so the retouch fades in and out over a few frames
FOCUS_BIG = (150.0, 1.08, 1.16)   # (face width in proxy px from which, lower, upper end) of the gate on the ratio at the fixed scales 0.8 / 2.4 px: c037 front dancer (blurred) 1.06..1.13, sharp big faces 1.16 and more (c025 front 1.16..1.45, c006 1.12..1.46; c006 f102's arm in front of a face: 1.06). None = the face-width scales for every size
FOCUS_MIN_WF = 24.0    # face width in proxy px below which the focus cannot be judged: the person is kept (weight 1)
FOLD_BIG_WF = (200.0, 260.0)    # face width in SOURCE px: from 200 the fold work is turned down by FOLD_BIG_AMOUNT, from 260 fully (close-ups; the wide shots' small faces are not touched)
FOLD_BIG_AMOUNT = None    # None = off; 0..1: the share of the nasolabial / mouth-line fold work a big face (FOLD_SIZE) keeps
FOCUS_TAKEBACK = (0.10, 0.06)    # an out-of-focus face gets its retouch taken back by (1 - focus_w): the face outline grown by this x wf, feathered by this x wf
FOCUS_SIG = (0.005, 0.015)    # the two scales of the edge ratio (fine, coarse) of the face width, never under (0.4, 1.2) px


def _edge_ratio(Y: np.ndarray, mask: np.ndarray, s1: float, s3: float, top: float = 0.05) -> Optional[float]:
    """Median of (gradient at scale s1) / (gradient at scale s3) over the pixels of mask where the coarse gradient is among the strongest `top` share: a sharp step gives s3/s1 (3 for a
    ratio of 3), the same step blurred by more than s3 gives about 1. Grain does not move it: it is read on the strongest edges only."""
    def grad(s):
        b = cv2.GaussianBlur(Y, (0, 0), s)
        gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3) * 0.125
        return np.hypot(gx, gy)
    g1, g3 = grad(s1), grad(s3)
    v3 = g3[mask > 0]
    if v3.size < 200:
        return None
    thr = np.percentile(v3, 100.0 * (1.0 - top))
    sel = (mask > 0) & (g3 >= thr) & (g3 > 1e-4)
    if int(sel.sum()) < 30:
        return None
    return float(np.median(g1[sel] / g3[sel]))


def _focus_r(px, lm: np.ndarray, t: int) -> Optional[float]:
    """How sharp this face is on frame t: the edge ratio on the face's own outline area (its strongest edges: eyes, brows, lips, hair line). None where it cannot be told."""
    try:
        pts = np.asarray(lm[:, :2], np.float32)
        if not np.isfinite(pts).all():
            return None
        wf = float(np.hypot(*(pts[16] - pts[0])))
        if wf < FOCUS_MIN_WF:
            return None
        rgb = np.asarray(px.frame(t))
        h, w = rgb.shape[:2]
        x0 = int(max(0, pts[:, 0].min() - 4)); x1 = int(min(w, pts[:, 0].max() + 5))
        y0 = int(max(0, pts[:, 1].min() - 0.25 * wf)); y1 = int(min(h, pts[:, 1].max() + 5))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        Y = (0.299 * rgb[y0:y1, x0:x1, 0] + 0.587 * rgb[y0:y1, x0:x1, 1] + 0.114 * rgb[y0:y1, x0:x1, 2]).astype(np.float32) / 255.0
        m = np.zeros(Y.shape, np.uint8)
        outline = np.concatenate([pts[0:17], pts[26:16:-1]]) - np.array([x0, y0], np.float32)
        cv2.fillPoly(m, [np.round(outline).astype(np.int32)], 1)
        if FOCUS_BIG is not None and wf >= FOCUS_BIG[0]:
            # a big face: the ratio at two fixed scales (0.8 and 2.4 px), where the one in face widths is too coarse to tell a blurred face from a sharp one (2611 IWALY c037 f6)
            r = _edge_ratio(Y, m, 0.8, 2.4)
            lo_, hi_ = FOCUS_BIG[1], FOCUS_BIG[2]
        else:
            r = _edge_ratio(Y, m, max(0.4, FOCUS_SIG[0] * wf), max(1.2, FOCUS_SIG[1] * wf))
            lo_, hi_ = float(FOCUS_GATE[0]), float(FOCUS_GATE[1])
        if r is None:
            return None
        return (float(r) - lo_) / max(1e-6, hi_ - lo_)        # 0 at the gate's lower end, 1 at its upper end (not clipped, so frames average fairly)
    except Exception:
        return None


FOCUS_STEADY = 8      # (12/07, the user: a person going out of focus and back - 보정 들어갔다가 풀렸다가 들어갔다가 - must run on smoothly) the focus
                      # weight of frame t comes from the scores of frames t - FOCUS_STEADY .. t + FOCUS_STEADY of the same shot (nearer frames more), each first
                      # taken as the median of itself and FOCUS_MED frames on each side: a frame or two judged soft (a blink, motion blur, a hand) no longer
                      # takes the retouch off, and a real focus change fades it out and in over about a second's third. Frames with no score (landmarks
                      # lost in the blur, the face too small) go by the frames round them instead of counting as sharp. 0: frames t - 1 .. t + 1 as before
FOCUS_MED = 2


def _focus_w(tracker, st, p: int, t: int, px) -> float:
    """0..1: the share of the retouch this person gets on frame t by how sharp its face is (FOCUS_GATE). 1 where the gate is off or the focus cannot be judged."""
    if FOCUS_GATE is None:
        return 1.0
    try:
        cache = tracker.__dict__.setdefault("_focus_cache", {})
        key0 = id(st)
        T = st.final.shape[1]

        def r(s):
            k_ = (key0, p, s)
            if k_ not in cache:
                v = None
                if 0 <= s < T and st.present[p, s] and np.isfinite(st.face[p, s, :, :2]).all():
                    lm_ = st.face[p, s].copy()
                    lm_[:, 0] *= px.sx
                    lm_[:, 1] *= px.sy
                    v = _focus_r(px, lm_, s)
                    v = None if v is None else float(np.clip(v, -1.0, 2.0))
                cache[k_] = v
            return cache[k_]

        def same_shot(s):
            return s == t or (0 <= s < T and (not hasattr(st, "connected") or st.connected(min(s, t), max(s, t))))
        if len(cache) > 6000:
            cache.clear()
        if FOCUS_STEADY <= 0:
            vals = [r(s) for s in (t - 1, t, t + 1) if (hasattr(st, "connected") and st.connected(s, t)) or s == t]
            vals = [x for x in vals if x is not None]
            x = float(np.clip(float(np.mean(vals)), 0.0, 1.0)) if vals else None
        else:
            def med(s):
                k_ = (key0, p, "m", s)
                if k_ not in cache:
                    v_ = [r(u) for u in range(s - FOCUS_MED, s + FOCUS_MED + 1) if same_shot(u)]
                    v_ = [y for y in v_ if y is not None]
                    cache[k_] = min(max(float(np.median(v_)), 0.0), 1.0) if v_ else None   # clipped: a very sharp / soft stretch counts as 1 / 0
                return cache[k_]

            def filled(s):
                # a frame with no score (the face lost in the blur, too small) between scored ones: the line between the nearest scored frames
                # before and after in the shot; one side only: that side's. Not 'sharp' (that put the retouch back on for a few frames in the
                # middle of a soft stretch: SUNRISE c001 f246..f267) and no step where the scored frames start again. None: no score in the shot
                k_ = (key0, p, "f", s)
                if k_ in cache:
                    return cache[k_]
                m_ = med(s)
                if m_ is None:
                    a_ = b_ = None
                    lo_ok = hi_ok = True
                    d = 0
                    while (lo_ok and a_ is None) or (hi_ok and b_ is None):
                        d += 1
                        if lo_ok and a_ is None:
                            if s - d < 0 or not same_shot(s - d):
                                lo_ok = False
                            else:
                                y = med(s - d)
                                if y is not None:
                                    a_ = (d, y)
                        if hi_ok and b_ is None:
                            if s + d >= T or not same_shot(s + d):
                                hi_ok = False
                            else:
                                y = med(s + d)
                                if y is not None:
                                    b_ = (d, y)
                    if a_ is None and b_ is None:
                        m_ = None
                    elif a_ is None or b_ is None:
                        m_ = (a_ or b_)[1]
                    else:
                        m_ = a_[1] + (b_[1] - a_[1]) * a_[0] / float(a_[0] + b_[0])
                cache[k_] = m_
                return m_
            num = den = 0.0
            for k in range(-FOCUS_STEADY, FOCUS_STEADY + 1):
                s = t + k
                if not (0 <= s < T and st.present[p, s] and same_shot(s)):
                    continue
                m_ = filled(s)
                if m_ is None:
                    continue
                w_k = float(FOCUS_STEADY + 1 - abs(k))
                num += w_k * m_
                den += w_k
            x = float(np.clip(num / den, 0.0, 1.0)) if den > 0 else None
        if x is None:
            return 1.0
        w_ = x * x * (3.0 - 2.0 * x)
        import os as _os_f
        if _os_f.environ.get("IWALY_FOCUS_DEBUG"):
            print("FOCUS t=%d p=%d x=%.3f -> weight %.3f" % (t, p, x, w_), flush=True)
        return w_
    except Exception:
        import os as _os_f
        if _os_f.environ.get("IWALY_FOCUS_DEBUG"):
            import traceback
            traceback.print_exc()
        return 1.0


def _focus_scale(v: dict, w: float) -> dict:
    """The person's values times the focus weight w: the face's keys only (the body's stay: a face out of focus says nothing of the body)."""
    return {k: (x if (k.startswith("body_") or k.startswith("knee") or k.startswith("leg_")) else x * w) for k, x in v.items()}


def _parse_visible(tracker, pid: int, t: int, face: np.ndarray, px) -> float:
    """0..1: how plainly this face shows on frame t going by the face parser (its skin inside the face outline)."""
    try:
        from ..track import facelayer as FL
        layer = FL.load(tracker)
        if layer is None:
            return 0.0
        fm = layer.maps(pid, t, (px.h, px.w))
        if fm is None or float(fm.get("trust", 0)) <= 0:
            return 0.0
        lm = np.asarray(face, np.float32)[:, :2] * np.array([px.sx, px.sy], np.float32)
        hull = cv2.convexHull(np.round(lm).astype(np.int32))
        x, y, w_, h_ = cv2.boundingRect(hull)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(px.w, x + w_), min(px.h, y + h_)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return 0.0
        mk = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(mk, hull - [x0, y0], 1)
        if int(mk.sum()) < 30:
            return 0.0
        share = float(fm["skin"][y0:y1, x0:x1][mk > 0].mean())
        return float(np.clip((share - VIS_PARSE_SHARE[0]) / (VIS_PARSE_SHARE[1] - VIS_PARSE_SHARE[0]), 0.0, 1.0)) * float(fm["trust"])
    except Exception:
        return 0.0


VIS_LO = 0.12         # face visibility where the face retouch starts
VIS_FULL = 0.5        # and where it is at full strength
# (1.26.2, 2611 LNGSHOT QA 11/26: 068 t31, a 500 px face with a hand passing in front: the tracker lost the face's landmarks on that one frame
# (visibility 0.57, 0.04, 0.57) and the whole retouch went off for it, a blink) a face missing, or its visibility dipping, for at most
# FACE_GAP_BRIDGE frames between frames where the person's face is known is taken from those frames (the landmarks in between, the lower
# of their two weights). 0 = as before.
FACE_GAP_BRIDGE = 2


def _vis_w(vis: float) -> float:
    return float(np.clip((float(vis) - VIS_LO) / (VIS_FULL - VIS_LO), 0.0, 1.0))


# (1.27.1, LNGSHOT BEEP BEEP 11/27: c084 f36 the head turned from 0.60 to 0.83 in one frame and 자갈턱 넓게 went off on that frame; the landmarks of a face
# turning fast or blurred swing from frame to frame) the stages that go by the face's turn (yaw_gate: the folds, the raised spots; _pebble_share) take
# it as the mean over TURN_STEADY frames on each side (weighted, nearer frames more; only frames where the face has landmarks). 0: this frame's own.
# (12/07, IZNA IWALY 1207 MAI_#1 f0, SR_#5 f0..1, SR_#3 f20..21: the cut's first / last frame or two had no landmarks and no retouch, the next
# one the whole) a cut's first or last frames (as many as FACE_GAP_BRIDGE) without landmarks take the nearest frame's. False = off (default).
FACE_EDGE_BRIDGE = False

# (12/07, IZNA IWALY 1207 KOKO_#1: an arm passes in front of the face, its landmarks are lost f43..f64 and the retouch came back whole at
# f65 on a face that had been in view since f55) where the face's landmarks start again after a gap within the shot (or end before
# one), the face's share of the retouch rises (falls) over FACE_RAMP frames: 1/R on the first frame back, the whole from R frames on.
# A gap is a stretch of frames of the person with no landmarks longer than FACE_GAP_BRIDGE; the cut's first and last frames and a
# shot change are not gaps. 0 = off (default: projects turn it on in their constants).
FACE_RAMP = 0


def _face_ramp(st, p: int, t: int, R: int) -> float:
    """0..1: the share of the face's retouch on frame t by how many frames with landmarks lie between t and a gap of the face."""
    try:
        T = st.present.shape[1]

        def have(s):
            return 0 <= s < T and bool(st.present[p, s]) and bool(np.isfinite(st.face[p, s, :, :2]).all())

        def conn(a, b):
            return (not hasattr(st, "connected")) or st.connected(min(a, b), max(a, b))
        if not have(t):
            return 1.0
        out = 1.0
        for step in (-1, 1):
            k = 0
            s = t
            while True:
                s2 = s + step
                if s2 < 0 or s2 >= T or not conn(s, s2):
                    k = R                     # the cut's edge or a shot change: not a gap
                    break
                if have(s2):
                    k += 1
                    s = s2
                    if k >= R:
                        break
                    continue
                g = 0                         # frames without landmarks from s2 on
                u = s2
                while 0 <= u < T and conn(s, u) and not have(u) and g <= max(0, FACE_GAP_BRIDGE):
                    g += 1
                    u += step
                if FACE_EDGE_BRIDGE and (u < 0 or u >= T) and g <= max(0, FACE_GAP_BRIDGE):
                    k = R                     # (FACE_EDGE_BRIDGE) the cut's last frames take these landmarks: no gap
                    break
                if (u < 0 or u >= T or not conn(s, u)) or g > max(0, FACE_GAP_BRIDGE):
                    break                     # a real gap (or the face never comes back before the edge) ends the run
                k += g                        # a short dip the bridge covers: go on past it
                s = u - step
            out = min(out, (k + 1) / float(R + 1)) if k < R else out
        return float(max(0.0, min(1.0, out)))
    except Exception:
        return 1.0


TURN_STEADY = 3


def _turn_steady(st, p: int, t: int, n: int) -> Optional[float]:
    """face_turn of person p round frame t: the weighted mean over the frames t-n..t+n that have the face (None when frame t has none)"""
    T = st.face.shape[1]
    if not (0 <= t < T) or not np.isfinite(st.face[p, t, :, :2]).all():
        return None
    num = den = 0.0
    for s_ in range(max(0, t - n), min(T, t + n + 1)):
        if not np.isfinite(st.face[p, s_, :, :2]).all():
            continue
        w_ = float(np.exp(-0.5 * ((s_ - t) / max(0.5, n / 1.5)) ** 2))
        num += w_ * face_turn(st.face[p, s_])
        den += w_
    return num / den if den > 0 else None


def _face_bridge(st, p: int, t: int, n: int):
    """((landmarks at t from the nearest frames before and after with the face known, within n each side), the lower of their weights)
    or None."""
    if n <= 0 or not getattr(st, "has_face", False):
        return None
    T = st.present.shape[1]
    got = []
    edge = []
    for step in (-1, 1):
        hit = None
        at_edge = False
        for k in range(1, n + 1):
            u = t + step * k
            if u < 0 or u >= T:
                at_edge = True
                break
            if not st.present[p, u]:
                break
            if np.isfinite(st.face[p, u, :, :2]).all():
                hit = (k, np.asarray(st.face[p, u], np.float32), float(st.face_vis[p, u]))
                break
        if hit is None:
            if FACE_EDGE_BRIDGE and at_edge:
                edge.append(step)
                continue
            return None
        got.append(hit)
    if edge:
        # (FACE_EDGE_BRIDGE) the cut's first / last frames without landmarks next to frames with them: the nearest one's
        if len(got) != 1 or got[0][0] > n:
            return None
        k_, f_, v_ = got[0]
        return f_, _vis_w(v_)
    (kb, fb, vb), (kf, ff, vf) = got
    if kb + kf - 1 > n:
        return None
    return fb + (ff - fb) * (kb / float(kb + kf)), min(_vis_w(vb), _vis_w(vf))


# (12/02, MG SUNRISE feedback slide 23 "첫 프레임 보정 없음": cut 011 f0 had the face's landmarks shrunk to a 56 px face where f1.. had 775: the retouch
# was a dot) a face whose width on this frame is off the frames round it (within FACE_SIZE_OUTLIER[0] each side, the face found there) by more than
# FACE_SIZE_OUTLIER[1] times (or less than its inverse) takes its landmarks from those frames: the line between the nearest before and after, or the
# nearest one on the side there is. None = off.
FACE_SIZE_OUTLIER = None

# (12/14, the user on LNGSHOT BEEP c038: "f42, f45 보정 풀리는 것 같은데? f52, f53, f54도 고개 돌릴 때". The face's width by its landmarks, which every
# stage of the retouch takes its sizes from (the smoothing's radius and bands, a spot's size), went 303, 230, 260, 323, 212 on f41..f45 of a head turning
# to the profile, and 255 -> 287 from f51 to f52: the smoothing was a quarter narrower on one frame than on the next) the size the stages go by is the
# middle one of the widths the face has on the frames round it (FACE_SIZE_STEADY each side, the same shot, this frame's own among them). A face that
# really grows or shrinks (a zoom, a walk up) does so over many frames and keeps its own size. The landmarks themselves are not touched. 0 = this
# frame's own width, as before.
FACE_SIZE_STEADY = 3


def _face_size_steady(st, p: int, t: int, own: float, n: int) -> float:
    """The face's width for the retouch's sizes on frame t: the median of its widths on the frames t-n..t+n that have its landmarks (own: this frame's)."""
    T = st.present.shape[1]
    ws = [float(own)]
    for u in range(max(0, t - n), min(T, t + n + 1)):
        if u == t or not bool(st.present[p, u]):
            continue
        if hasattr(st, "connected") and not st.connected(min(u, t), max(u, t)):
            continue
        f = st.face[p, u]
        if np.isfinite(f[[0, 16], :2]).all():
            w = float(np.hypot(*(f[16, :2] - f[0, :2])))
            if w > 1.0:
                ws.append(w)
    return float(np.median(ws)) if len(ws) >= 3 else float(own)
FACE_SIZE_OUTLIER_ON = (3, 1.6)


def _face_size_outlier(st, p: int, t: int):
    """Landmarks (68, 3) for frame t from the frames round it when t's face width is off theirs (FACE_SIZE_OUTLIER), else None."""
    if FACE_SIZE_OUTLIER is None or not getattr(st, "has_face", False):
        return None
    n, k_ = int(FACE_SIZE_OUTLIER[0]), float(FACE_SIZE_OUTLIER[1])
    T = st.present.shape[1]
    f0 = np.asarray(st.face[p, t], np.float32)
    w0 = float(np.hypot(*(f0[16, :2] - f0[0, :2])))
    near = {}
    ws = []
    for step in (-1, 1):
        for k in range(1, n + 1):
            u = t + step * k
            if u < 0 or u >= T or not st.present[p, u]:
                break
            if np.isfinite(st.face[p, u, :, :2]).all():
                fu = np.asarray(st.face[p, u], np.float32)
                ws.append(float(np.hypot(*(fu[16, :2] - fu[0, :2]))))
                near.setdefault(step, (k, fu))
    if len(ws) < 2:
        return None
    ref = float(np.median(ws))
    if ref <= 1e-3 or (1.0 / k_) <= w0 / ref <= k_:
        return None
    if -1 in near and 1 in near:
        (kb, fb), (kf, ff) = near[-1], near[1]
        wb, wf_ = float(np.hypot(*(fb[16, :2] - fb[0, :2]))), float(np.hypot(*(ff[16, :2] - ff[0, :2])))
        if (1.0 / k_) <= wb / max(wf_, 1e-3) <= k_:
            return fb + (ff - fb) * (kb / float(kb + kf))
        return fb if abs(wb - ref) <= abs(wf_ - ref) else ff
    return near[-1][1] if -1 in near else near[1][1]


# (11/28, the third check of the 1128 renders: c038 f45..48, 률's profile in plain sight, the cheek the client asked to clean at 01:21..01:23: the tracker kept
# no landmarks for four frames (visibility 0) while both face models had the face, 4 % apart and as sure as on the frames round it, and the retouch went off
# for those frames, between frames that had it) a face the tracker dropped for at most FACE_RAW_FILL[0] frames between frames it has is taken from the face
# models' own points when both see it (mean confidence from [1] for the whole-body model, [2] for the face model), where the other does (the mean distance of
# their points under [3] of the face width) and in line with the frames round it (its centre within [4] face widths of the line between them, its width
# within [5] times theirs). Its weight is the lower of the two frames' round it, each as the frame's own job has it (the tracker's visibility, lifted by the
# parser where it sees the face: VIS_PARSE). None = off.
FACE_RAW_FILL = (6, 5.0, 0.6, 0.12, 0.5, 1.5)
# (1128 check of the d18 c038: on the filled frames the masks took in the necklace's pendant under the jaw and the face of somebody behind it, which the
# frames round them, with the tracker's landmarks, did not: the pendant's sparkle was smoothed for four frames) on a frame whose face is filled the
# retouch keeps to the face: no neck stage, every mask held inside the face's polygon (jaw and forehead arc) grown by FACE_RAW_FILL_HOLD of the face
# width. None = as before.
FACE_RAW_FILL_HOLD = 0.03
# (12/14, the user on LNGSHOT BEEP c038: "f45 보정 풀리는 것 같은데", and a retouch that showed as a round patch: on the filled frames f45..f48 the face
# models' points make a far smaller polygon than the face (a profile: 212..234 px wide where the tracked frames beside have 245..323), and the
# retouch, held inside it, was a disk on the cheek with the rest of the face left raw for four frames) where a tracked frame of this face lies near
# (the steadying's own neighbours, and the nearest tracked frame each side of the gap) and its picture, carried here, lands on this frame's
# (STEADY_PICTURE), the filled frame's masks are held by what that frame's masks cover instead (grown by FACE_RAW_FILL_HOLD): the pendant and
# the face behind, which the tracked frames' masks never had, stay out, and the face keeps its whole retouch. False = the polygon alone, as before.
# (12/14, later: the reading was wrong. Seen wider, the retouch on f45, f46 covers the cheek as on f41, and on a plain patch of cheek it takes the same
# share of the skin's structure on f41, f43, f45, f46. Off by default; the render with it on differed by 0.09 levels.)
FACE_RAW_FILL_NEAR = False


def _face_raw_fill(st, p: int, t: int):
    """(the face at t from the two face models (their mean), (frame before, frame after) the gap) or None (FACE_RAW_FILL)"""
    if FACE_RAW_FILL is None or not getattr(st, "has_face", False):
        return None
    n, c_body, c_face, agree, off, wr = FACE_RAW_FILL
    raw = getattr(st, "face_raw", None)
    r106 = getattr(st, "face106_raw", None)
    if raw is None or r106 is None:
        return None
    T = st.present.shape[1]
    ends = []
    for step in (-1, 1):
        u = t + step
        while 0 <= u < T and abs(u - t) <= n and st.present[p, u] and not np.isfinite(st.face[p, u, :, :2]).all():
            u += step
        if not (0 <= u < T) or abs(u - t) > n or not st.present[p, u]:
            return None
        ends.append(u)
    ub, uf = ends
    if uf - ub - 1 > n:
        return None
    a = np.asarray(raw[p, t], np.float64)
    b = np.asarray(r106[p, t], np.float64)
    if a.shape[0] < 68 or b.shape[0] < 68 or not (np.isfinite(a[:68, :2]).all() and np.isfinite(b[:68, :2]).all()):
        return None
    if float(np.nanmean(a[:68, 2])) < c_body or float(np.nanmean(b[:68, 2])) < c_face:
        return None
    wa = float(np.hypot(*(a[16, :2] - a[0, :2])))
    wb = float(np.hypot(*(b[16, :2] - b[0, :2])))
    w = max(wa, wb, 1.0)
    if float(np.mean(np.hypot(*(a[:68, :2] - b[:68, :2]).T))) > agree * w:
        return None
    face = 0.5 * (a[:68] + b[:68])
    fb_, ff_ = np.asarray(st.face[p, ub], np.float64), np.asarray(st.face[p, uf], np.float64)
    k = (t - ub) / float(uf - ub)
    line = fb_[:, :2] + (ff_[:, :2] - fb_[:, :2]) * k
    wl = float(np.hypot(*(line[16] - line[0])))
    if wl < 1.0 or not (1.0 / wr <= w / wl <= wr):
        return None
    if float(np.hypot(*(face[:, :2].mean(0) - line.mean(0)))) > off * wl:
        return None
    face[:, 2] = np.minimum(a[:68, 2] / max(c_body, 1e-6), 1.0)
    return face.astype(np.float32), (ub, uf)


CACHE_BYTES = 900 * 2 ** 20   # the preview's mask cache
STEADY_R = 2          # frames each side
STEADY_SIGMA = 1.0
STEADY_LRU = 7


PREWARM_WORKERS = 6     # (1.26.3) pictures read side by side for the people's skin colour models before a render (prewarm_models); 0: off


def prewarm_models(cut, tracker, workers: Optional[int] = None) -> dict:
    """(1.26.3, from the 2611 IWALY batch) The skin colour model of every person (skin.model_for) is made from up to 10 pictures spread over the cut,
    each read by a reader started for it, person after person, by the thread that makes the first frame: 40 s a person at the start of a render of a
    cut read from its original (c029: 4 minutes for six people; LNGSHOT: the first frame 50 to 80 s). The same pictures are read here first, side by
    side, each by a reader of its own (SourceFrames.one) into the frame pool model_for reads from (same file, size and view: the same pixels).
    Nothing changes in what model_for makes. Returns what was done (frames, seconds) for the render's report."""
    import time as _time
    workers = PREWARM_WORKERS if workers is None else int(workers)
    st = getattr(tracker, "store", None)
    px = getattr(tracker, "proxy", None)
    one = getattr(px, "one", None)
    if workers <= 0 or st is None or one is None or not getattr(st, "has_face", False):
        return dict(frames=0)
    cache = getattr(tracker, "_skin_models", None) or {}
    picks = set()
    for person in cut.targets():
        if not st.has(person.id):
            continue
        p = st.index(person.id)
        if p in cache:
            continue
        cand = np.nonzero(st.face_vis[p] > 0.5)[0]
        if len(cand):
            for t in cand[np.linspace(0, len(cand) - 1, min(10, len(cand))).astype(int)]:
                if np.isfinite(st.face[p, t][:, :2]).any():
                    picks.add(int(t))
    if not picks:
        return dict(frames=0)
    from ..core import frames as _FRM
    fb = int(px.w) * int(px.h) * 3
    if len(picks) * fb > 0.75 * _FRM.pool().limit:
        return dict(frames=0, skipped="pool")
    peek = getattr(px, "peek", None)
    todo = sorted(t for t in picks if peek is None or peek(t) is None)
    t0 = _time.perf_counter()
    errs = []

    def rd(t):
        try:
            one(t)
        except Exception as e:                    # (model_for reads that picture itself then)
            errs.append(f"{t}: {str(e)[:80]}")
    if todo:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo))), thread_name_prefix="prewarm") as ex:
            list(ex.map(rd, todo))
    return dict(frames=len(todo), seconds=round(_time.perf_counter() - t0, 1), errors=errs[:3])


def prepare(cut, tracker, t: int, cache: Optional[dict] = None, steady: bool = True, quick: bool = False) -> Optional[RetouchFrame]:
    """Values and masks for frame t, held steady through time.

    quick (1.26.1, the preview's first picture after a change): this frame's own masks (kept, so the steady masks made
    right after use them) with the values of now, not averaged with the frames around it (which need those frames'
    masks: five frames' worth of work instead of one the first time a value is switched on).

    Every mask is built from one frame's pixels (colour, brightness, the parser's view), and small changes in
    those (grain, a light flicker, the neck sliding into shadow) made its edges shake or a mask blink on and off
    between neighbouring frames. Here each mask is averaged with the same person's masks of the frames around it
    (STEADY_R each side, same shot), each one first moved onto this frame along the face's own motion (a
    similarity from the stabilised landmarks), so real movement is followed exactly and only the shake goes."""
    if not steady or tracker.store is None:
        return _prepare_raw(cut, tracker, t, cache)
    st = tracker.store
    try:
        raw = _raw_cached(cut, tracker, t, cache)
        if raw is None or raw.empty():
            return raw
        import copy as _copy
        rf = _copy.copy(raw)
        rf.jobs = []
        for j in raw.jobs:
            jj = _copy.copy(j)
            jj.masks = dict(j.masks)
            # the slider values are read now, not when the masks were cached
            pp = cut.params_for(j.pid)
            jj.v = {k_: pp.amount(k_, t) / 100.0 for k_ in RETOUCH_KEYS}
            _knee_off(jj.v)
            if getattr(j, "free", False):
                jj.v = _free_values(jj.v)           # (PART_FREE) a face without landmarks: only the stages that need none
            if float(getattr(j, "focus_w", 1.0)) < 0.999:
                jj.v = _focus_scale(jj.v, float(j.focus_w))        # (a face out of focus gets less of it, FOCUS_GATE: the values read here would drop that)
            jj.keep = float(np.clip(pp.skin_detail / 100.0, 0, 1))
            jj.grain_size = float(pp.grain_size)
            jj.blemish_size = float(np.clip(getattr(pp, "blemish_size", 50.0) / 100.0, 0, 1))
            jj.body_keep = float(np.clip(getattr(pp, "body_detail", 60.0) / 100.0, 0, 1))
            jj.body_size = float(np.clip(getattr(pp, "body_blemish_size", 40.0) / 100.0, 0, 1))
            jj.bmarks = _body_marks(st, j.p, t, pp, jj.v)
            jj.fmarks = _face_marks_on(pp, t)
            jj.fkeeps = _face_marks_on(pp, t, "keep")
            if jj.fmarks and FACE_MARK_HANDS > 0 and jj.face is not None:
                try:
                    px_ = tracker.proxy
                    Lf_ = np.asarray(jj.face, np.float32)[:, :2]
                    wfp_ = float(np.hypot(*(Lf_[16] - Lf_[0]))) * float(px_.sx)
                    pw_, ph_ = rf.proxy_wh
                    fh_ = _frame_hands(st, t, (int(ph_), int(pw_)), float(px_.sx), float(px_.sy), wfp_, arms=bool(FACE_MARK_ARMS), raw_sure=float(HAND_RAW_SURE)) if np.isfinite(wfp_) else None
                    jj.fhands = None if fh_ is None else ((int(ph_), int(pw_)),) + tuple(fh_)
                except Exception:
                    jj.fhands = None
            if j.skin is not None:
                jj.skin = _copy.copy(j.skin)
                jj.skin.strength = float(np.clip(jj.v["skin"], 0, 1))
                jj.skin.keep = jj.keep
            rf.jobs.append(jj)
        if quick:
            for jj in rf.jobs:                  # (the kept masks whole again, as _steady gives the ones it does not steady)
                jj.masks = {n_: _mask_unpack(m_, np.float16) for n_, m_ in jj.masks.items()}
            return rf
        return _steady(cut, tracker, st, rf, cache)
    except Exception:
        import traceback
        traceback.print_exc()
        return _prepare_raw(cut, tracker, t, cache)


def _sig(cut, tracker) -> tuple:
    """What the raw masks depend on besides the frame: which ones exist (values on or off), scope, feather."""
    vals = []
    for person in cut.targets():
        pp = cut.params_for(person.id)
        fth = pp.feather_factor() if hasattr(pp, "feather_factor") else 1.5
        on = []
        for k_ in RETOUCH_KEYS:
            c_ = pp.amounts.get(k_)
            if c_ is not None and (abs(c_.base) > 1e-4 or any(abs(v_) > 1e-4 for v_ in c_.keys.values())):
                on.append(k_)
        vals.append((person.id, pp.skin_scope, round(float(fth), 3), tuple(on),
                     round(float(getattr(pp, "blemish_size", 50.0)), 1),      # the spot sizes the flaws are looked for at
                     getattr(pp, "body_scope", "all"), round(float(getattr(pp, "body_blemish_size", 40.0)), 1)))
    return (id(tracker.store), getattr(cut, "analysis_version", 0), tuple(vals), BS.garment_token(tracker))


def _raw_cached(cut, tracker, s: int, cache):
    from collections import OrderedDict
    lru = tracker.__dict__.get("_steady_lru")
    sig = _sig(cut, tracker)
    # the session clears its mask cache whenever an edit changes masks: start over then too (a cache that kept the
    # bodies' entries over a tracking change says so: kept_over_tracks). The bodies' motions between frames stay:
    # each is kept with what the tracks said of its two frames (_body_motion)
    if lru is None or tracker.__dict__.get("_steady_sig") != sig \
            or (cache is not None and (len(cache) == 0 or cache.pop("__new__", False))):
        lru = tracker.__dict__["_steady_lru"] = OrderedDict()
        tracker.__dict__["_steady_sig"] = sig
    if s in lru:
        lru.move_to_end(s)
        return lru[s]
    pool = tracker.__dict__.get("_raw_pool")             # (rawpool: the raw frames made ahead in helper processes, for the render)
    got = None
    if pool is not None:
        with _tm("raw.pool"):
            got = pool.take(s)
    if got is not None:
        rf = got
        for j in rf.jobs:                   # (a helper sends the masks packed: here they are what this function keeps, whole float16 arrays)
            j.masks = {k: _mask_unpack(v, np.float16) for k, v in j.masks.items()}
    else:
        # (1.27, retouch.rawahead) a render on a computer with memory and cores to spare has the next frames' own masks made
        # ahead in threads: taken from there (already kept as below); a frame not made there is made here as before
        ahead = tracker.__dict__.get("_raw_ahead") if cache is None else None
        made = False
        if ahead is not None:
            with _tm("raw.ahead"):
                made, rf = ahead.take(s)
        if not made:
            with _tm("raw"):
                rf = _prepare_raw(cut, tracker, s, cache)
            if rf is not None:
                for j in rf.jobs:
                    j.masks = {k: _raw_keep(v) for k, v in j.masks.items()}
    lru[s] = rf
    while len(lru) > STEADY_LRU:
        lru.popitem(last=False)
    return rf


def _raw_keep(v):
    """A mask as the table of raw frames keeps it: in float16, and of a float32 mask only the box of its non-zero part (_PackedMask: a person's mask is
    zero over most of the frame, and turning whole frames into float16 and back was seconds a frame with six people). _mask_unpack gives the same
    numbers back."""
    if isinstance(v, np.ndarray) and v.ndim == 2 and v.dtype == np.float32:
        return _mask_pack(v)
    return v.astype(np.float16)


STEADY_ROBUST = True   # a mask that drops out on one or two frames (the parser or the colour model missing the forehead for a
STEADY_WIN = 0.15      # frame: cut 086 frames 23/27/33, cut 100 frame 4) is pulled to the median of the frames round it


STEADY_NAME_THREADS = 0  # masks (names) of one person steadied side by side (0: by the computer's cores and the people steadied at once; 1: one after the other)
STEADY_THREADS = 0     # people of a frame whose face masks are held steady side by side (0: as PREP_THREADS). Every person's masks are steadied from
                       # that person's own masks alone, so what comes out is what one after the other gives


def _steady(cut, tracker, st, rf: RetouchFrame, cache) -> RetouchFrame:
    t = rf.t
    N = st.final.shape[1]
    try:
        _body_motions_ahead(cut, tracker, st, rf, cache)
    except Exception:
        import traceback
        traceback.print_exc()
    faces = []
    for j in rf.jobs:
        # the body's mask has no face to follow: it is held steady along the picture's own motion (_steady_bskin)
        if j.body and j.body.get("mask") is not None:
            try:
                with _tm("body.steady_area"):
                    j.body = dict(j.body, mask=_steady_bskin(cut, tracker, st, rf, j, cache))
            except Exception:
                import traceback
                traceback.print_exc()
        if getattr(j, "bdet", None) is not None:
            try:
                with _tm("body.steady_spots"):
                    j.bdet = _steady_bdet(cut, tracker, st, rf, j, cache)
            except Exception:
                import traceback
                traceback.print_exc()
        if j.face is None or not j.masks:
            if j.masks:                         # (not steadied: its masks whole again, in float16 as they always were)
                j.masks = {n_: _mask_unpack(m_, np.float16) for n_, m_ in j.masks.items()}
            continue
        faces.append(j)
    if not faces:
        return rf
    # the neighbouring frames the faces ask for, fetched here (one after the other: a frame not made yet is made once), then every person's masks
    # are steadied on their own
    px = tracker.proxy
    k = np.array([px.sx, px.sy])
    far = {}
    try:
        far = _det_far_list(cut, tracker, st, faces, t, N, k, cache)     # (before the near ones are fetched: those stay the last used of the raw table)
    except Exception:
        import traceback
        traceback.print_exc()
    raws: Dict[int, object] = {}
    for j in faces:
        for s in _steady_asks(st, j, t, N):
            if s not in raws:
                raws[s] = _raw_cached(cut, tracker, s, cache)
    if DET_FAR >= 1:
        _det_far_put(tracker, rf, t, k)
        for s_, r_ in raws.items():
            _det_far_put(tracker, r_, s_, k)
    n_thr = max(1, min(int(STEADY_THREADS or _prep_n()), len(faces)))
    # the names of one person's masks side by side too: as many threads as the computer has to spare for the people steadied at once
    try:
        k_names = int(STEADY_NAME_THREADS) if STEADY_NAME_THREADS else max(1, min(8, (os.cpu_count() or 4) * 3 // (4 * n_thr)))
    except Exception:
        k_names = 1
    if int(STEADY_THREADS or _prep_n()) <= 1 and not STEADY_NAME_THREADS:
        k_names = 1                             # (PREP_THREADS 1: everything one after the other, as it was)
    chk = bool(STEADY_BOX) and _STEADY_CHECKED[0] < int(STEADY_BOX_CHECK)
    if chk:
        _STEADY_CHECKED[0] += 1
    pic_ = None
    if STEADY_PICTURE is not None:
        pics_: dict = {}
        plock_ = threading.Lock()

        def pic_(s_):
            with plock_:
                if s_ not in pics_:
                    try:
                        pics_[s_] = np.asarray(tracker.proxy.gray(int(s_)))
                    except Exception:
                        pics_[s_] = None
                return pics_[s_]
    with _tm("steady.faces"):
        if n_thr > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=n_thr, thread_name_prefix="steady") as ex:
                list(ex.map(lambda j_: _steady_face(k, st, j_, t, N, raws, k_names, chk, far.get(j_.pid), pic_), faces))
        else:
            for j in faces:
                _steady_face(k, st, j, t, N, raws, k_names, chk, far.get(j.pid), pic_)
    return rf


STEADY_BOX = True      # the steadying of a mask worked on the part of the frame its frames can be other than 0 in (False: on the whole frame, as it was)
STEADY_BOX_CHECK = 0   # the first frames steadied in a process are worked both ways and compared (the whole frame's result is used for them); a
                       # difference is printed and switches the box off for the rest of the process
_STEADY_CHECKED = [0]


def _steady_box_off(what: str) -> None:
    global STEADY_BOX
    if STEADY_BOX:
        STEADY_BOX = False
        print("STEADY BOX MISMATCH: the steadying on the masks' own part of the frame gave another result than on the whole frame (%s); "
              "the whole frame is used from here on" % what, flush=True)


def _pm_box(v):
    """Where a mask can be other than 0: (y0, y1, x0, x1) of a kept mask (_PackedMask), None when it is empty, False when that is not known (a whole array)."""
    if isinstance(v, _PackedMask):
        if not v.a.size:
            return None
        return (int(v.y0), int(v.y0) + int(v.a.shape[0]), int(v.x0), int(v.x0) + int(v.a.shape[1]))
    return False


STEADY_BOX_ARRAYS = True   # (12/05) a mask given as a whole array (this frame's own, made just now) has its box measured (where it is not 0), so its
                           # steadying is worked there too (a fifth of the masks' time went to the whole frame's median); False: as before


def _arr_box(a):
    """_pm_box of a whole array: (y0, y1, x0, x1) of where it is not 0, None when it is 0 everywhere, False when it is not a 2-D array."""
    a = np.asarray(a)
    if a.ndim != 2:
        return False
    nz = a != 0
    ry = np.flatnonzero(nz.any(1))
    if not len(ry):
        return None
    rx = np.flatnonzero(nz[ry[0]:ry[-1] + 1].any(0))
    return (int(ry[0]), int(ry[-1]) + 1, int(rx[0]), int(rx[-1]) + 1)


def _box_union(a, b):
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


def _box_carried(b, A, shp):
    """The part of a frame of shape shp that cv2.warpAffine(mask, A, ..., INTER_LINEAR, borderValue=0) can make other than 0 from a mask that is 0 outside
    b: b a pixel wider (the reach of the interpolation), carried by A, 3 pixels more each way (far beyond the fixed-point steps of the carrying).
    None: nothing of it falls in the frame; False: A is not usable for this."""
    y0, y1, x0, x1 = b
    try:
        A = np.asarray(A, np.float64)
        if A.shape != (2, 3) or not np.isfinite(A).all():
            return False
        xs = np.array([x0 - 1.0, x1, x0 - 1.0, x1])
        ys = np.array([y0 - 1.0, y0 - 1.0, y1, y1])
        X = A[0, 0] * xs + A[0, 1] * ys + A[0, 2]
        Y = A[1, 0] * xs + A[1, 1] * ys + A[1, 2]
        rx0, rx1 = max(0, int(np.floor(X.min())) - 3), min(int(shp[1]), int(np.ceil(X.max())) + 4)
        ry0, ry1 = max(0, int(np.floor(Y.min())) - 3), min(int(shp[0]), int(np.ceil(Y.max())) + 4)
    except Exception:
        return False
    if rx1 <= rx0 or ry1 <= ry0:
        return None
    return (ry0, ry1, rx0, rx1)


# (12/13, LNGSHOT BEEP c038 f42..f44, p0 turning to the profile: the tracker has no landmarks on f45..f48 and the render fills them (FACE_RAW_FILL), but
# the steadying asked the tracker's own landmarks: f44, next to the gap, had no usable frame after it, so ("both sides or neither") it was not steadied
# at all, and its own skin mask, with the upper cheek left out by the parser on that one frame (0.29 round a cheek spot, 0.95 on f41), went into the
# picture as it was: the retouch let go on the frames beside the gap) a frame whose landmarks the render fills (the bridge, the raw fill) has a face
# for the steadying as well: its job carries those landmarks. False = the tracker's own landmarks alone, as before.
STEADY_FILLED = True


def _face_known(st, p: int, s: int) -> bool:
    """The render has landmarks for person p on frame s: the tracker's, or filled as _prepare_raw fills them (FACE_GAP_BRIDGE, FACE_RAW_FILL)."""
    try:
        if bool(np.isfinite(st.face[p, s, :, :2]).all()):
            return True
        if not STEADY_FILLED:
            return False
        if FACE_GAP_BRIDGE > 0:
            b_ = _face_bridge(st, p, s, FACE_GAP_BRIDGE)
            if b_ is not None and b_[1] > 0.0:
                return True
        return FACE_RAW_FILL is not None and _face_raw_fill(st, p, s) is not None
    except Exception:
        return False


def _steady_usable(st, j, s: int, t: int, N: int) -> bool:
    return 0 <= s < N and bool(st.present[j.p, s]) and st.connected(s, t) and _face_known(st, j.p, s)


def _steady_asks(st, j, t: int, N: int) -> List[int]:
    """The neighbouring frames a person's masks are steadied with, in the order they are asked for."""
    out = []
    for d in range(1, STEADY_R + 1):
        # both sides or neither: on the first and last frames of a shot (or next to a frame the face is missing on)
        # the frames of one side alone pulled the mask towards where the face was, and its cover dropped by a
        # quarter on that frame only (lngshot cut 011, last frame: 0.97 raw, 0.72 steadied)
        if not (_steady_usable(st, j, t - d, t, N) and _steady_usable(st, j, t + d, t, N)):
            break
        out += [t - d, t + d]
    for s in _fill_near(st, j, t, N):
        if s not in out:
            out.append(s)
    return out


def _fill_near(st, j, t: int, N: int) -> List[int]:
    """(FACE_RAW_FILL_NEAR) for a job whose face is filled: the nearest frame each side that has the tracker's own landmarks of this face."""
    if not FACE_RAW_FILL_NEAR or not getattr(j, "unheld", None) or FACE_RAW_FILL is None:
        return []
    out = []
    for step in (-1, 1):
        for d in range(1, int(FACE_RAW_FILL[0]) + 2):
            s = t + step * d
            if not (0 <= s < N) or not bool(st.present[j.p, s]) or not st.connected(min(s, t), max(s, t)):
                break
            if bool(np.isfinite(st.face[j.p, s, :, :2]).all()):
                out.append(s)
                break
    return out


_GRID_WARNED: set = set()


def _grid_warn(name, got, want) -> None:
    if name not in _GRID_WARNED:
        _GRID_WARNED.add(name)
        print("MASK GRID: mask %s was %s, resized to %s" % (name, got, want), flush=True)


def _on_grid(m, shp):
    """A neighbour's or own mask as an array on grid shp (resized when it was made on another one)."""
    a = _mask_unpack(m)
    if a.shape != tuple(shp):
        a = cv2.resize(a, (shp[1], shp[0]), interpolation=cv2.INTER_LINEAR)
    return a


# (12/13, LNGSHOT BEEP c038 f40..f46, a face turning to the profile: the landmarks of f42 and f44 sit about a seventh of the face off the other frames'
# (the neighbours' pictures carried onto f44 by the landmarks' motion matched it 0.0; moved 30 px they matched 0.34..0.75), so the neighbours' masks
# and spot maps were laid a seventh of a face beside the skin they belong to: the steadied mask thinned out over the cheek and the same spot was
# held on one frame and not on the next) the landmarks' motion is set right by the picture: the neighbour's picture, carried by it, is looked for
# on this frame's (band-passed, the face's box, within STEADY_PICTURE[0] of the face's size), and where it lands clearly better there ([1]: the least
# match that counts; [2]: the least gain over the landmarks' own) the motion is moved by that. A filled frame (STEADY_FILLED) is a neighbour only where
# its carried picture reaches [1]. None = the landmarks' motion as it is, and no filled frame is a neighbour.
STEADY_PICTURE = (0.35, 0.30, 0.15)
DET_PICTURE = False        # (12/14, beep c038 f58: a fast turn, the dot 26..49 px on per frame) a neighbour whose picture, carried here by its
                           # motion, does not land on this frame's (the match under STEADY_PICTURE[1]) has no say in this frame's spot scores. Its
                           # scores lay a spot's width off, said "no spot here" of a real spot and took its score down (0.55 > 0.42); what held
                           # the score up before was the shade beside the nose, found as a spot on the neighbours and carried onto the dot by
                           # the same error. False: every usable neighbour has its say (as before)


def _motion_by_picture(gt, gs, A, Lt, shp):
    """(the motion A of a neighbour's frame onto this one, moved by the shift at which its picture gs, carried by A, matches this frame's gt best;
    that match, -1..1) or (A, None) where it cannot be measured. gt, gs: the frames' grey pictures; Lt: this frame's landmarks on the grid shp."""
    if STEADY_PICTURE is None or gt is None or gs is None:
        return A, None
    reach, lo, gain = (float(x) for x in STEADY_PICTURE)
    H, W = int(shp[0]), int(shp[1])
    gt, gs = np.asarray(gt), np.asarray(gs)
    if gt.ndim == 3:
        gt = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY)
    if gs.ndim == 3:
        gs = cv2.cvtColor(gs, cv2.COLOR_RGB2GRAY)
    if gt.shape[:2] != (H, W):
        gt = cv2.resize(gt, (W, H), interpolation=cv2.INTER_AREA)
    if gs.shape[:2] != (H, W):
        gs = cv2.resize(gs, (W, H), interpolation=cv2.INTER_AREA)
    L = np.asarray(Lt, np.float64)
    if not np.isfinite(L).all():
        return A, None
    c = L.mean(0)
    size = float(max(np.ptp(L[:, 0]), np.ptp(L[:, 1])))
    if size < 24.0:
        return A, None
    r = 0.575 * size
    S = max(2, int(round(reach * size)))
    pad = int(round(0.25 * size)) + 2                      # (the band-pass's own reach: the crops are cut wider and trimmed after it)
    x0, y0, x1, y1 = int(max(0, c[0] - r)), int(max(0, c[1] - r)), int(min(W, c[0] + r)), int(min(H, c[1] + r))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return A, None
    wx0, wy0, wx1, wy1 = max(0, x0 - S - pad), max(0, y0 - S - pad), min(W, x1 + S + pad), min(H, y1 + S + pad)
    Aw = np.asarray(A, np.float32).copy()
    Aw[0, 2] -= wx0
    Aw[1, 2] -= wy0
    ws = cv2.warpAffine(gs.astype(np.float32), Aw, (wx1 - wx0, wy1 - wy0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wt = gt[wy0:wy1, wx0:wx1].astype(np.float32)
    a_, b_ = max(0.6, 0.012 * size), max(2.0, 0.08 * size)

    def bp(y):
        return cv2.GaussianBlur(y, (0, 0), a_) - cv2.GaussianBlur(y, (0, 0), b_)
    bt, bs = bp(wt), bp(ws)
    T = bt[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0]
    sx0, sy0 = max(0, x0 - S - wx0), max(0, y0 - S - wy0)
    R = bs[sy0:min(bs.shape[0], y1 + S - wy0), sx0:min(bs.shape[1], x1 + S - wx0)]
    if R.shape[0] < T.shape[0] or R.shape[1] < T.shape[1] or float(T.std()) < 1e-6:
        return A, None
    res = cv2.matchTemplate(R, T, cv2.TM_CCOEFF_NORMED)
    zx, zy = (x0 - wx0) - sx0, (y0 - wy0) - sy0            # the place of no shift in res
    if not (0 <= zy < res.shape[0] and 0 <= zx < res.shape[1]):
        return A, None
    own = float(res[zy, zx])
    _, mx, _, loc = cv2.minMaxLoc(res)
    if not np.isfinite(mx):
        return A, None
    dx, dy = int(loc[0]) - zx, int(loc[1]) - zy
    if (dx or dy) and mx >= lo and mx - own >= gain:
        A2 = np.asarray(A).copy()
        A2[0, 2] -= dx
        A2[1, 2] -= dy
        return A2, float(mx)
    return A, own


def _fill_hold_near(k, st, j, t: int, N: int, raws: dict, pic, Lt, shp) -> None:
    """(FACE_RAW_FILL_NEAR) A filled frame's masks, held inside the face models' small polygon when they were made, held instead by what the masks
    of the tracked frames near cover (each carried here by the landmarks' motion set right by the picture, and counted only where its picture
    lands on this frame's). Nothing is changed when no such frame is found."""
    near = []
    for s, rs in raws.items():
        if rs is None or s == t or not bool(np.isfinite(st.face[j.p, s, :, :2]).all()):
            continue
        js = next((x for x in rs.jobs if x.pid == j.pid), None)
        if js is None or js.face is None or not js.masks or getattr(js, "unheld", None):
            continue
        A, _ = cv2.estimateAffinePartial2D((js.face[:, :2] * k).astype(np.float32), Lt.astype(np.float32), method=cv2.LMEDS)
        if A is None:
            continue
        A, m_ = _motion_by_picture(pic(t), pic(s), A, Lt, shp)
        if m_ is None or m_ < float(STEADY_PICTURE[1]):
            continue
        near.append((js, A))
    if not near:
        return
    size = float(max(np.ptp(Lt[:, 0]), np.ptp(Lt[:, 1])))
    g_ = max(1, int(round(float(FACE_RAW_FILL_HOLD or 0.03) * size)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g_ + 1, 2 * g_ + 1))
    out = dict(j.masks)
    for n_, un_ in j.unheld.items():
        if n_ not in out or tuple(np.asarray(un_).shape) != tuple(shp):
            continue
        cover = None
        for js, A in near:
            ms = js.masks.get(n_)
            if ms is None:
                continue
            c_ = cv2.warpAffine(_on_grid(ms, shp).astype(np.float32), A, (shp[1], shp[0]), flags=cv2.INTER_LINEAR, borderValue=0)
            cover = c_ if cover is None else np.maximum(cover, c_)
        if cover is None:
            continue
        cover = cv2.GaussianBlur(cv2.dilate(cover, ker), (0, 0), max(1.0, 0.5 * g_))
        own = _on_grid(out[n_], shp).astype(np.float32)
        out[n_] = np.maximum(own, np.minimum(np.asarray(un_, np.float32), np.clip(cover, 0.0, 1.0))).astype(np.float32)
    j.masks = out


def _steady_face(k, st, j, t: int, N: int, raws: dict, name_threads: int = 1, check: bool = False, far=None, pic=None) -> None:
    """One person's face masks (and score maps) of frame t held steady with that person's masks of the frames round it (raws: those frames). The
    masks are worked through one name at a time (a neighbour's mask is carried here, used and let go), not all the names of all the frames at once:
    the same numbers with a few dozen MB in hand instead of more than a GB a person. k: the analysis picture's scale (sx, sy)."""
    Lt = j.face[:, :2] * k
    names = list(j.masks)
    # (11/24) every mask on the grid most of this person's masks are on: one made on another grid (the leg ownership read on the
    # analysis' 1280x720 while the masks are on the 2560x1440 picture: IWALY c016..c018 on the Mac) raised here, and the whole frame
    # fell back to its raw masks (masks that jump). It is resized to the common grid instead, and said once.
    shapes = [tuple(getattr(j.masks[n_], "shape", ())) for n_ in names]
    shp = max(set(shapes), key=shapes.count) if shapes else ()
    for n_, sh_ in zip(names, shapes):
        if sh_ != shp and len(shp) == 2:
            _grid_warn(n_, sh_, shp)
            j.masks[n_] = cv2.resize(_mask_unpack(j.masks[n_]), (shp[1], shp[0]), interpolation=cv2.INTER_LINEAR)
    if getattr(j, "unheld", None) and FACE_RAW_FILL_NEAR and pic is not None and STEADY_PICTURE is not None and len(shp) == 2:
        try:
            _fill_hold_near(k, st, j, t, N, raws, pic, Lt, shp)
        except Exception:
            import traceback
            traceback.print_exc()
    j.__dict__.pop("unheld", None)             # (this frame's copy goes on without them; the raw frame keeps its own)
    veto = getattr(j, "veto", None)
    vetos = [veto.astype(np.float32)] if veto is not None else []
    dets = []                                   # (weight, a neighbour's score maps, its motion onto this frame)
    nbrs = []                                   # (weight, the person's job on a neighbouring frame, its motion onto this frame)
    raw0_ = j.det                               # (_det_hold) the frame's own score maps before the fuse
    fwd_ = []                                   # (_det_hold) the near frames after this one that were fetched: (score maps, landmarks x k)
    if DET_FAR >= 1 and j.det is not None:
        for d in range(1, STEADY_R + 1):
            rs = raws.get(t + d)
            js = next((x for x in rs.jobs if x.pid == j.pid), None) if rs is not None else None
            if js is None or js.face is None or getattr(js, "det", None) is None or not _steady_usable(st, j, t + d, t, N):
                break
            fwd_.append((js.det, np.asarray(js.face[:, :2] * k, np.float32)))
    for d in range(1, STEADY_R + 1):
        w = float(np.exp(-0.5 * (d / STEADY_SIGMA) ** 2))
        if not (_steady_usable(st, j, t - d, t, N) and _steady_usable(st, j, t + d, t, N)):
            break
        pair_ = []
        drop_ = False
        for s in (t - d, t + d):
            rs = raws[s]
            js = next((x for x in rs.jobs if x.pid == j.pid), None) if rs is not None else None
            if js is None or js.face is None:
                continue
            Ls = js.face[:, :2] * k
            A, _ = cv2.estimateAffinePartial2D(Ls.astype(np.float32), Lt.astype(np.float32), method=cv2.LMEDS)
            if A is None:
                continue
            filled_ = not bool(np.isfinite(st.face[j.p, s, :, :2]).all())
            m_ = None
            if pic is not None and STEADY_PICTURE is not None:
                try:
                    A, m_ = _motion_by_picture(pic(t), pic(s), A, Lt, shp)
                except Exception:
                    import traceback
                    traceback.print_exc()
            if filled_ and (m_ is None or m_ < float(STEADY_PICTURE[1] if STEADY_PICTURE is not None else 2.0)):
                drop_ = True                    # a filled frame whose picture, carried here, does not land on this frame's: not a neighbour
                break
            pair_.append((s, js, A))
        if drop_:
            break                               # (both sides or neither)
        for s, js, A in pair_:
            nbrs.append((w, js, A))
            if j.det is not None and (not DET_PICTURE or m_ is None or m_ >= float(STEADY_PICTURE[1])):
                dets.append((w, js.det, A))
            vs = getattr(js, "veto", None)
            if veto is not None and vs is not None and vs.shape == veto.shape:
                q_ = veto.shape[1] / float(shp[1])
                Aq = A.copy(); Aq[:, 2] *= q_
                vetos.append(cv2.warpAffine(vs.astype(np.float32), Aq, (veto.shape[1], veto.shape[0]),
                                            flags=cv2.INTER_LINEAR, borderValue=0))
    wts = [1.0] + [w for w, _, _ in nbrs]       # (this frame's own masks first)
    wsum = float(sum(wts))
    robust = STEADY_ROBUST and len(wts) >= 3
    v_ = None
    if veto is not None and wsum > 1.0:
        h_, w_ = shp
        vv = vetos[0]
        if robust and len(vetos) >= 3:
            # what covers the face stays for more than a frame or two; a frame on which the skin is lost for
            # one or two frames is this frame's failure, not a cover
            vv = np.maximum(vv, np.median(np.stack(vetos), axis=0))
        v_ = cv2.resize(vv, (w_, h_), interpolation=cv2.INTER_LINEAR)
        wf_ = float(np.hypot(*(Lt[16] - Lt[0])))
        v_ = np.clip(cv2.GaussianBlur(v_, (0, 0), max(1.0, 0.02 * wf_)) * 2.5, 0, 1)
    def one_name(n):
        m0 = j.masks[n]
        o_ = _mask_unpack(m0)
        if n == "knee_visible":
            # Current leg ownership must never follow a neighbouring face transform.
            return o_
        if n.startswith("p_"):
            # (PART_MASKS) the part layer's masks are this frame's own: what lies in front of the skin (a hand, a dog's head, hair in the wind) moves
            # by itself, and the neighbours' masks carried here along the face's motion laid skin over it (slides 8, 11 again)
            return o_
        fr = [o_]                               # the mask on this frame's geometry: its own, then each neighbour's carried here
        box = _pm_box(m0) if STEADY_BOX else False      # where a frame can be other than 0: (y0, y1, x0, x1), None (nowhere), False (not known)
        if box is False and STEADY_BOX and STEADY_BOX_ARRAYS:
            box = _arr_box(o_)
        for _, js, A in nbrs:
            ms = js.masks.get(n)
            # that frame had none (below threshold): counts as empty
            if ms is None:
                fr.append(np.zeros(shp, np.float32))
                continue
            ms_a = _mask_unpack(ms)
            if ms_a.shape != tuple(shp):
                # (a neighbour's mask on another grid: its box is not on this grid either)
                _grid_warn(n, ms_a.shape, shp)
                ms_a = cv2.resize(ms_a, (shp[1], shp[0]), interpolation=cv2.INTER_LINEAR)
                box = False
            fr.append(cv2.warpAffine(ms_a, A, (shp[1], shp[0]), flags=cv2.INTER_LINEAR, borderValue=0))
            if box is not False:
                bs_ = _pm_box(ms)
                if bs_ is False and STEADY_BOX_ARRAYS:
                    bs_ = _arr_box(ms_a)
                if bs_ is False:
                    box = False
                elif bs_ is not None:
                    bw_ = _box_carried(bs_, A, shp)
                    box = False if bw_ is False else (box if bw_ is None else (bw_ if box is None else _box_union(box, bw_)))

        def in_box():
            """Every frame is 0 outside `box` (a kept mask is the box of its non-zero part: _raw_keep; a carried one lies within that box carried
            along), so all of this is worked there and not on the whole frame (it was 14 s of the threads' time a frame with six people); what
            comes out is 0 outside the part worked on, as it was (the veto leaves 0 where the mask is not negative: asked here). None: not this way."""
            out = np.zeros(shp, np.float32)
            if box is None:
                return out
            ry0, ry1, rx0, rx1 = box
            if v_ is not None and not bool((o_[ry0:ry1, rx0:rx1] >= 0).all()):
                return None
            any_ = np.zeros((ry1 - ry0, rx1 - rx0), bool)
            for ms in fr:
                any_ |= ms[ry0:ry1, rx0:rx1] > 0.004
            ys, xs = np.nonzero(any_.any(1))[0], np.nonzero(any_.any(0))[0]
            if not (len(ys) and len(xs)):
                return out
            y0, y1, x0, x1 = ry0 + int(ys[0]), ry0 + int(ys[-1]) + 1, rx0 + int(xs[0]), rx0 + int(xs[-1]) + 1
            stk = np.stack([ms[y0:y1, x0:x1] for ms in fr])
            med = np.median(stk, axis=0)
            stk = np.clip(stk, med - STEADY_WIN, med + STEADY_WIN)
            wv = np.array(wts, np.float32)[:, None, None]
            a_c = (stk * wv).sum(0)
            if v_ is not None:
                # where this frame sees no skin, a neighbour's mask may not hold more than this frame's own
                o_c = o_[y0:y1, x0:x1]
                avg = a_c / wsum
                a_c = (o_c + (avg - o_c).clip(None, 0) + (avg - o_c).clip(0, None) * v_[y0:y1, x0:x1]) * wsum
            out[y0:y1, x0:x1] = (a_c / wsum).astype(np.float32)
            return out

        def whole():
            if robust:
                # only where any of the frames has something: the median of five full masks is slow
                any_ = np.zeros(shp, bool)
                for ms in fr:
                    any_ |= ms > 0.004
                ys, xs = np.nonzero(any_.any(1))[0], np.nonzero(any_.any(0))[0]
                a_ = np.zeros(shp, np.float32)
                if len(ys) and len(xs):
                    y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
                    stk = np.stack([ms[y0:y1, x0:x1] for ms in fr])
                    med = np.median(stk, axis=0)
                    stk = np.clip(stk, med - STEADY_WIN, med + STEADY_WIN)
                    wv = np.array(wts, np.float32)[:, None, None]
                    a_[y0:y1, x0:x1] = (stk * wv).sum(0)
            else:
                a_ = np.zeros(shp, np.float32)
                for w, ms in zip(wts, fr):
                    a_ += w * ms
            if v_ is not None:
                # where this frame sees no skin, a neighbour's mask may not hold more than this frame's own
                avg = a_ / wsum
                a_ = (o_ + (avg - o_).clip(None, 0) + (avg - o_).clip(0, None) * v_) * wsum
            return (a_ / wsum).astype(np.float32)

        if n == "face_hold":
            # (11/24) the median of this frame's hold and its neighbours' carried here: a cover seen on one frame only (a parser or
            # hair-label slip) no longer takes the whole face's retouch away for that frame (retouch that switches off); hair
            # that stays over the face is held from its second frame on
            if len(fr) >= 3:
                return np.median(np.stack(fr), axis=0).astype(np.float32)
            return o_
        got = in_box() if (robust and box is not False) else None
        if got is not None and not check:
            return got
        full = whole()
        if got is not None and not (got.dtype == full.dtype and got.shape == full.shape and np.array_equal(got, full)):
            # (the first frames of a run are worked both ways: STEADY_BOX_CHECK. They never differed; if they do, the whole frame is what counts and
            # the box is not used again in this process)
            _steady_box_off("mask %s of person %s on frame %d" % (n, getattr(j, "pid", "?"), t))
        return full

    # (a mask is steadied from the masks of its own name alone: the names of a person side by side as well, when there are threads to spare)
    k_thr = max(1, min(len(names), int(name_threads)))
    if k_thr > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=k_thr, thread_name_prefix="steadyn") as ex:
            out_masks = dict(zip(names, ex.map(one_name, names)))
    else:
        out_masks = {n: one_name(n) for n in names}
    j.masks = out_masks
    if j.det is not None and dets:
        try:
            j.det = _det_fuse(j.det, dets)
        except Exception:
            import traceback
            traceback.print_exc()
    if j.det is not None and (far or fwd_) and DET_FAR >= 1:
        try:
            j.det = _det_hold(j.det, list(far or []) + fwd_, Lt, raw0_)
        except Exception:
            import traceback
            traceback.print_exc()


BODY_STEADY_HOLD = 2.5      # a neighbour's skin counts where this frame's own mask (softened) times this reaches 1


def _gray(px, t: int) -> np.ndarray:
    return cv2.cvtColor(np.asarray(px.frame(t)), cv2.COLOR_RGB2GRAY)


# (11/30, LNGSHOT WANNA GO teaser, the user: "뾰루지 있는 부분만 자연스럽게 제거" and "뾰루지 확실하게 지워 인식 안되면 엔진을 개선하고") on a face
# 170 px wide in a 4K wide shot the pimples are 3 to 5 px, soft, and hardly redder than the skin round them (Cr +2..3 of 255 at the nose's scab): the
# detector's thresholds take none of them, and on the nose a dark spot is the nose's own (FINAL_NOSE gives it back). A spot marked by hand on the face
# (PartParams.face_marks, core.project.norm_face_marks) is anchored to three landmarks (barycentric) and follows the face; on every frame of its range
# where those landmarks are there it is filled from the skin round it as a found spot is (_spot_fill, sure: brightness and colour, the finest grain
# band kept), and the last pass gives nothing of it back (not the nose's shape, not a mole). FACE_MARKS 0 = off.
FACE_MARKS = 1.0
# (12/07, the user: "손이 지나가는 구간에 손 메우는 거 자동으로 해") a hand passing over a face mark is skin to the skin mask (the hand's colour is the
# face's), and the mark filled the hand's edge into the cheek wherever it lay. Now a mark is held off the hands' area on each frame (the hands'
# keypoint hulls, and past each wrist along its forearm, as HAND_GUARD's: _hand_area_local) by this much; 0: off, as before
FACE_MARK_HANDS = 1.0
FACE_MARK_ARMS = False   # (12/07, R21 sunrise c011 f68/f80) the forearms' reach (hand_guard's capsules from elbow and wrist) is not taken as a hand over a mark: in a
                         # close-up the joints out of the picture are guesses, and the reach of one lay over the jaw where the user's marks are. Hands: their own points
FACE_MARK_SOFT = 0.7       # the mark's edge: soft over this share of its radius beyond it
FACE_MARK_RING = 3.0       # the skin it is filled from: within this many radii (the face's skin there, the mark's own disk out)
# (12/01 WANNAGO p3 f76..100: a face tilted up reads as turned 0.3..0.44 by face_turn and the forehead marks went out while their spots showed)
FACE_MARK_TURN = (0.7, 0.9)    # the face turned this much further than where the mark was made: the mark fades out (on a turned face the anchor
                                 # triangle no longer holds the spot's place: a mark on the forehead slid onto the cap's shade, 11/30 f60)
FACE_MARK_AREA = (0.55, 0.35)
# (11/30 WANNAGO p3, the user: "인물 옆으로 얼굴 돌리니까 문제 없게") a mark anchored on the nose alone (the bridge and wings, 27..35) keeps its
# place on a face turned three-quarters and more: the scab on the bridge showed again on f186..200, 263..299 where the forehead's marks rightly
# went out. Such a mark fades only from FACE_MARK_TURN_NOSE (and by its triangle's area, FACE_MARK_AREA, as any)
FACE_MARK_TURN_NOSE = (0.7, 0.95)
NOSE_IDX = set(range(27, 36))
# (11/30, the user on BTv1 f128: "코 뾰루지 지워진 부분은 살짝 회색 빛으로 원형 마스크 보임") the spot's colour was taken to the skin's just outside
# the mark, while the pimple's redness spread a little past it (Cr 23.8 in the mark, ~22 just round it, 20 further out): an evened disk
# inside a pink ring read as a grey round patch. The colour is now evened over FACE_MARK_CHROMA times the mark's radius, softly (colour has
# no grain to lose), the brightness over the mark itself as before; and a mark's edge is softer (FACE_MARK_SOFT 0.45 -> 0.7).
FACE_MARK_CHROMA = 1.0
# a pixel of a mark moves by how far it is off the membrane: not under FACE_MARK_GATE[0] 8-bit levels, fully from [0] + [1] (the skin in the
# disk that is no spot is left as it is)
FACE_MARK_GATE = (2.5, 1.5)          # levels: darker in Y, redder in Cr than the skin right round
# (11/30 t100: the landmarks under a mark slip a few pixels from frame to frame, the scab lay on the disk's edge) with only the spot's pixels
# moved the disks can reach past the mark as drawn
FACE_MARK_REACH = 3.6
# 8-bit levels: the most a pixel is lifted (gone from there, fading over the 25 % below): TOO_FAR[2] x the skin's level, never under
# TOO_FAR[0] nor over TOO_FAR[1] (a lift of 8 in the forehead's shade, level 34, is a pale fleck; one of 20 on a lit nose a scab taken out)
FACE_MARK_TOO_FAR = (6.0, 28.0, 0.2)
_MARK_DBG = None                          # a dict to see the mark fill's planes in (tests, tuning)
FACE_MARK_GATE_DARK = 0.45
FACE_MARK_Y_LIFT = 1.0
FACE_MARK_RED_RUNS = 0.0                  # > 0: only runs this red at their reddest are spots (see _face_marks_fill)
FACE_MARK_LONG_RUN = 3.0                  # x the mark's radius: a run longer than this and thin is a line of the face
FACE_MARK_CREASE = 0.0                    # > 0: a dark run this many radii long (and thin) keeps its brightness (see _face_marks_fill)
FACE_MARK_BASE_CUT = (0.04, 0.06)         # (see _face_marks_fill) None: no cut under the nose
FACE_MARK_FAR_MARGIN = 0.8               # x the mark's radius: the margin round what is far too dark (FACE_MARK_TOO_FAR) that no run reaches into
# (12/02 SUNRISE 017: the pimple sits 5 px off the jaw's shadow edge and a mark of radius 14 px kept 11 px off it) 0.8 as the eye's corner wants
FACE_MARK_BASE_ZONE = None                # (across, feather, below the lip) x the face's width: the cut only under the nose (see _face_marks_fill)
FACE_MARK_Y_FLOOR = True
FACE_MARK_Y_RED = 1.0                     # > 0: the brightness lifted only as far as the pixel is red (1 at this many gates)
FACE_MARK_FEATHER = 0.5                   # x the mark's radius
FACE_MARK_PICK = True                     # each mark takes only its own spot (see _face_marks_fill)
FACE_MARK_NEAR = 2.0                      # x the mark's radius: round the mark as drawn, any fleck goes (see _face_marks_fill)
FACE_MARK_NEAR_GATE = 0.3
FACE_MARK_MIN = 0.12                      # x the mark's area: a spot's core is no smaller
FACE_MARK_CORE = 1.6                      # x FACE_MARK_GATE: a spot's core
FACE_MARK_LOCAL = 0.6                     # x the mark's radius: the blur a spot's pixels are told from
FACE_MARK_WIDE = 1.6                      # x the mark's diameter: a dark/red run wider than this is no spot
FACE_MARK_SPOT = 3.5                      # x the mark's radius: the widest fleck a mark takes out (see _face_marks_fill)
FACE_MARK_EDGE = 0.5                      # x the mark's radius: how far in from the skin's edge
# (the same note) the brightness was filled both ways: on f100..128 the membrane under the nose bridge's light came out lower than the light
# itself (its edge took in the shade beside the nose) and the highlight below the scab went 9 levels darker, a dull grey patch. A marked spot
# is a dark, red spot: the fill only lightens, and only takes the colour's red and yellow out (FACE_MARK_ONE_WAY)
# (12/03, WANNA GO 024: a pimple on the nose's wing, the face seen from below: with PART_MASKS the skin a mark may fill is the part layer's, which
# leaves the nostrils and the wings out) True: a mark's skin is also what the masks held before the layer's (the wings in). False: as it was.
FACE_MARK_OLD_SKIN = False
FACE_MARK_ONE_WAY = True    # the anchor triangle's area (over the face width squared) under this share of where the mark was made: fades out by the second


HAND_MIN_POINTS = 6      # (12/07) a hand counts with at least this many of its points seen
HAND_RAW_SURE = 3.0      # (12/07, R22 sunrise c011 f68~81: no hand in the picture, the whole-body model's hand points 1.7 ~ 2.9 sure, on the jaw) for the face
HAND_RAW_POINTS = 15     # marks a hand of the whole-body model (no hand tracking in the cut) counts when its points are this sure on average and this many


AREA_HOLE = 0.04           # (12/07) a hole in the body's area up to this share of it (a blotch, a bruise: not skin coloured) is the area's


def _with_holes(a: np.ndarray) -> np.ndarray:
    """The area with its holes (what it encloses, small against it) taken in, feathered as the area is; what reaches its edge is not a hole."""
    m = (a > 0.5).astype(np.uint8)
    n_ = int(m.sum())
    if n_ < 16:
        return a
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = max(0, ys.min() - 1), min(m.shape[0], ys.max() + 2), max(0, xs.min() - 1), min(m.shape[1], xs.max() + 2)
    inv = (1 - m[y0:y1, x0:x1]).astype(np.uint8)
    k_, lab, st_, _ = cv2.connectedComponentsWithStats(inv, 4)
    hh, ww = inv.shape
    fill = np.zeros_like(inv, np.float32)
    for i in range(1, k_):
        x, y, w, h, ar = st_[i]
        if x == 0 or y == 0 or x + w >= ww or y + h >= hh or ar > AREA_HOLE * n_:
            continue
        box_, sel_ = _comp(lab, st_, i)
        fill[box_][sel_] = 1.0
    if not fill.any():
        return a
    out = a.copy()
    out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], cv2.GaussianBlur(fill, (0, 0), 1.0))
    return out


def _keep_in(before, after, allow: np.ndarray):
    """(12/07) after's change from before kept to allow (0..1 on Y's grid; the chroma planes' at their size): nothing changes where allow is 0."""
    out = []
    for b_, a_ in zip(before, after):
        if a_ is b_:
            out.append(a_)
            continue
        w_ = allow if a_.shape == allow.shape else cv2.resize(allow, (a_.shape[1], a_.shape[0]), interpolation=cv2.INTER_AREA)
        out.append((b_ + np.clip(w_, 0, 1) * (a_ - b_)).astype(np.float32))
    return tuple(out)


def _frame_hands(st, t: int, shape, sx: float, sy: float, wf: float, arms: bool = True, raw_sure: float = 0.0):
    """Every hand in the picture on frame t as _hand_area_local gives it ((y0, y1, x0, x1), 0..1 there) at `shape` (sx, sy: source px to it; wf:
    the face's width there), from the same points as hand_guard: tracked hands, else the whole-body model's sure hand points, and the forearms.
    None: no hand."""
    try:
        hl_ = []
        for q_ in np.nonzero(st.present[:, t])[0]:
            for side_ in range(2):
                h_ = None
                raw_ = False
                if getattr(st, "has_hands", False):
                    h_ = st.hand[q_, t]
                if h_ is None or not np.isfinite(np.asarray(h_)[:, :2]).any():
                    raw_ = True
                    h_ = st.hand_raw[q_, t].copy()
                    h_[~(np.nan_to_num(h_[:, 2]) >= 1.5)] = np.nan
                h_ = np.asarray(h_)
                n_ = h_.shape[0]
                part_ = h_[side_ * (n_ // 2):(side_ + 1) * (n_ // 2)] if n_ >= 42 else (h_ if side_ == 0 else None)
                if part_ is None:
                    continue
                seen_ = np.isfinite(np.asarray(part_)[:, :2]).all(1)
                if int(seen_.sum()) < HAND_MIN_POINTS:
                    continue
                if raw_ and raw_sure > 0 and (int(seen_.sum()) < HAND_RAW_POINTS or float(np.nanmean(np.asarray(part_)[seen_, 2])) < raw_sure):
                    continue
                hl_.append(part_)
        arms_ = []
        for q_ in (np.nonzero(st.present[:, t])[0] if arms else ()):
            kq_ = st.final[q_, t]
            for e_, w_ in ((S.L_EL, S.L_WR), (S.R_EL, S.R_WR)):
                if np.isfinite(kq_[e_, :2]).all() and np.isfinite(kq_[w_, :2]).all():
                    arms_.append((kq_[e_, :2], kq_[w_, :2]))
        return _hand_area_local(hl_, shape, sx, sy, wf, arms_)
    except Exception:
        return None


def _face_marks_on(pp, t: int, kind: str = "remove") -> Optional[list]:
    """The person's face spot marks of this kind ("remove", "keep") that are on frame t (None: none)."""
    ms = getattr(pp, "face_marks", None)
    if not ms or FACE_MARKS <= 0:
        return None
    out = []
    for m in ms:
        if str(m.get("kind", "remove")) != kind or not (int(m.get("t0", 0)) <= int(t) and (int(m.get("t1", -1)) < 0 or int(t) <= int(m.get("t1", -1)))):
            continue
        path = m.get("path")
        if path:
            # (12/13) a mark followed on the picture (retouch.marktrack): its place on this frame is the one found; where it was not found the mark
            # is off (no guess from the landmarks: on LNGSHOT BEEP c038's turning profile their guess slid tens of pixels off the dot)
            at = path.get(str(int(t)))
            if at is None:
                continue
            th_ = float(at[2]) if len(at) > 2 else 1.0
            if th_ <= 0.02:
                continue                        # (12/14) no spot at its place on this frame (marktrack.presence): the mark is off, nothing is touched
            m = dict(m, at=[float(at[0]), float(at[1])], there=th_)
        out.append(m)
    return out or None


def _tri_area(P) -> float:
    return 0.5 * abs(float((P[1][0] - P[0][0]) * (P[2][1] - P[0][1]) - (P[1][1] - P[0][1]) * (P[2][0] - P[0][0])))


def face_mark_make(L, x: float, y: float, r_px: float, t: int = 0, mid: str = "") -> Optional[dict]:
    """A face mark (core.project.norm_face_marks) for the point (x, y) and radius r_px (source px) on a face whose landmarks on this frame are L
    ((68, 2+) source px): anchored to the three landmarks round it (the smallest well-shaped triangle of its nearest landmarks that holds it, else
    the nearest such triangle's), with the face's turn and the triangle's area kept. None: no face there."""
    try:
        L = np.asarray(L, np.float64)[:, :2]
        if L.shape[0] < 68 or not np.isfinite(L[[0, 16, 27, 30]]).all():
            return None
        wf = float(np.hypot(*(L[16] - L[0])))
        if wf < 8:
            return None
        ok = np.where(np.isfinite(L).all(1))[0]
        q = np.array([x, y], np.float64)
        near = ok[np.argsort(np.hypot(*(L[ok] - q).T))[:9]]
        best, best_key = None, None
        from itertools import combinations
        for tri in combinations(near.tolist(), 3):
            P = L[list(tri)]
            ar = _tri_area(P)
            per = sum(float(np.hypot(*(P[i] - P[(i + 1) % 3]))) for i in range(3))
            if ar < 0.004 * wf * wf or ar / max(per * per, 1e-9) < 0.02:     # (a sliver: the spot's place would swing with the landmarks' jitter)
                continue
            A = np.array([[P[0][0], P[1][0], P[2][0]], [P[0][1], P[1][1], P[2][1]], [1.0, 1.0, 1.0]])
            b = np.linalg.solve(A, np.array([x, y, 1.0]))
            outside = float(-np.minimum(b, 0).sum())
            key = (outside > 1e-6, outside, ar)
            if best_key is None or key < best_key:
                best, best_key = (list(tri), [float(v) for v in b], ar), key
        if best is None:
            return None
        tri, bary, ar = best
        return dict(id=mid or __import__("uuid").uuid4().hex[:8], kind="remove", tri=[int(i) for i in tri], bary=bary,
                    r=float(np.clip(float(r_px) / wf, 0.003, 0.08)), t0=0, t1=-1, note="", turn=float(face_turn(L)), area=float(ar / (wf * wf)))
    except Exception:
        return None


def face_mark_place(L, m: dict) -> Optional[Tuple[float, float, float]]:
    """Where a face mark lies on a frame whose landmarks are L ((68, 2+) source px): (x, y, radius) in source px, None when its landmarks are not
    there."""
    try:
        L = np.asarray(L, np.float64)[:, :2]
        if m.get("at") is not None and np.isfinite(L[[0, 16]]).all():
            return float(m["at"][0]), float(m["at"][1]), float(m["r"]) * float(np.hypot(*(L[16] - L[0])))
        P = L[[int(i) for i in m["tri"]]]
        if not np.isfinite(P).all() or not np.isfinite(L[[0, 16]]).all():
            return None
        c = (np.asarray(m["bary"], np.float64)[:, None] * P).sum(0)
        return float(c[0]), float(c[1]), float(m["r"]) * float(np.hypot(*(L[16] - L[0])))
    except Exception:
        return None


def face_mark_centres(job, y_per_src: float, wf: float) -> list:
    """(x, y, r, g) of the job's marks on this frame at the Y plane's scale (g: their fade, 0..1)."""
    out = []
    if not getattr(job, "fmarks", None) or job.face is None or wf <= 0:
        return out
    L = np.asarray(job.face, np.float32)[:, :2] * y_per_src
    for m in job.fmarks:
        try:
            if m.get("at") is not None:                 # followed on the picture: there, whole
                out.append((float(m["at"][0]) * y_per_src, float(m["at"][1]) * y_per_src, max(1.0, float(m["r"]) * wf), 1.0))
                continue
            P = L[[int(x) for x in m["tri"]]]
            if not np.isfinite(P).all():
                continue
            c = (np.asarray(m["bary"], np.float32)[:, None] * P).sum(0)
            out.append((float(c[0]), float(c[1]), max(1.0, float(m["r"]) * wf), _mark_fade(m, L, P, wf)))
        except Exception:
            continue
    return out


def _mark_fade(m, L, P, wf) -> float:
    g = 1.0
    if m.get("turn") is not None:
        dt_ = face_turn(L) - float(m["turn"])
        tl_ = FACE_MARK_TURN_NOSE if set(int(i) for i in m["tri"]) <= NOSE_IDX else FACE_MARK_TURN
        g *= float(1.0 - np.clip((abs(dt_) - tl_[0]) / max(1e-3, tl_[1] - tl_[0]), 0.0, 1.0))
    if m.get("area"):
        ar_ = _tri_area(P) / (wf * wf)
        q_ = ar_ / max(1e-9, float(m["area"]))
        q_ = min(q_, 1.0 / max(q_, 1e-6))
        g *= float(np.clip((q_ - FACE_MARK_AREA[1]) / max(1e-3, FACE_MARK_AREA[0] - FACE_MARK_AREA[1]), 0.0, 1.0))
    return g


def face_mark_disks(job, shape, y_per_src: float, wf: float, grow: float = 1.0, marks: Optional[list] = None) -> Optional[np.ndarray]:
    """0..1 at `shape` (the Y plane): the job's face marks on this frame (or the marks given), soft disks (their radius times `grow`); None when
    there are none or the face is not there."""
    ms_ = getattr(job, "fmarks", None) if marks is None else marks
    if not ms_ or job.face is None or wf <= 0:
        return None
    L = np.asarray(job.face, np.float32)[:, :2] * y_per_src
    hY, wY = shape
    out = None
    for m in ms_:
        try:
            if m.get("at") is not None:                 # followed on the picture: there, whole (no fade by the face's turn)
                c = np.array([float(m["at"][0]) * y_per_src, float(m["at"][1]) * y_per_src], np.float32)
                g = 1.0
            else:
                tri = [int(x) for x in m["tri"]]
                P = L[tri]
                if not np.isfinite(P).all():
                    continue
                c = (np.asarray(m["bary"], np.float32)[:, None] * P).sum(0)
                g = _mark_fade(m, L, P, wf)
            r = max(1.0, float(m["r"]) * wf * float(grow))
            if g < 0.02:
                continue
            if not (-2 * r <= c[0] < wY + 2 * r and -2 * r <= c[1] < hY + 2 * r):
                continue
            R = int(np.ceil(r * (1 + 2 * FACE_MARK_SOFT))) + 2
            x0, y0 = max(0, int(c[0]) - R), max(0, int(c[1]) - R)
            x1, y1 = min(wY, int(c[0]) + R + 1), min(hY, int(c[1]) + R + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            d = np.hypot(xx - c[0], yy - c[1])
            disk = np.clip(1.0 - (d - r) / max(0.5, FACE_MARK_SOFT * r), 0.0, 1.0)
            disk = g * disk * disk * (3.0 - 2.0 * disk)
            if out is None:
                out = np.zeros(shape, np.float32)
            out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], disk)
        except Exception:
            continue
    return out


def _harmonic_fill(P: np.ndarray, hole: np.ndarray, soft: np.ndarray, valid: np.ndarray, sig: float, iters: int = 0,
                   lean: float = 0.0) -> np.ndarray:
    """P with what lies in `hole` (bool) replaced by the smooth surface its surround gives (a membrane: Laplace's equation with the surround's
    values at its edge, so a gradient across it, the light of a nose's bridge running down to its tip, goes on through it); only the surround
    that is `valid` (skin) is listened to. What is finer than `sig` of P stays (the grain), the change is laid on by `soft` (0..1)."""
    dlt = _membrane_delta(P, hole, valid, sig)
    if lean > 0:
        dlt = np.maximum(dlt, 0.0)          # only up (a dark spot lightened, a yellow-red spot's Cb)
    elif lean < 0:
        dlt = np.minimum(dlt, 0.0)          # only down (a red spot's Cr)
    return P + soft * dlt


def _line_se(D: int, ang: float) -> np.ndarray:
    se = np.zeros((D, D), np.uint8)
    c = (D - 1) / 2.0
    dx, dy = np.cos(ang) * c, np.sin(ang) * c
    cv2.line(se, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return se


def _spot_delta(P: np.ndarray, D: int, dark: bool, sig: float) -> np.ndarray:
    """What a fleck shorter than D px every way is off its surround by (dark=True: a dark fleck, > 0 on it; else a bright/red one, < 0):
    the least over 8 directions of a closing (opening) along a D-long line. A spot is bridged along every line and comes out whole; a crease,
    a fold, the shade down a nose's side, a brow's edge is not bridged along its own length and comes out about 0 (11/30 f204: the crease by
    the nose's wing was lifted as a spot by a disk-shaped closing)."""
    Ps = cv2.GaussianBlur(P.astype(np.float32), (0, 0), max(0.5, 0.7 * sig))
    # (11/30 f128: the scab sits on the bridge's steep slope, a dip of 6 levels where the slope climbs 10 a pixel: along most lines it is no
    # lowest point and no closing saw it) the slope is taken off first (Ps less its blur at half the spot's size)
    # (and what moves is held under the skin round it: never past its mean at the spot's size, so a pixel by the bridge's light is not
    # lifted into the light, which would widen it)
    cap = cv2.GaussianBlur(Ps, (0, 0), max(1.0, D / 3.0)) - Ps
    cap = np.maximum(cap, 0.0) if dark else np.maximum(-cap, 0.0)
    Ps = Ps - cv2.GaussianBlur(Ps, (0, 0), max(1.0, D / 6.0))
    st_ = []
    for i in range(8):
        C = cv2.morphologyEx(Ps, cv2.MORPH_CLOSE if dark else cv2.MORPH_OPEN, _line_se(D, np.pi * i / 8.0))
        st_.append((C - Ps) if dark else (Ps - C))
    # the FACE_MARK_DIRS-th least: a scab running into the slope's shade is not bridged one way or two; a crease longer than D only along
    # its own line, and the neighbouring lines bridge little of it (Ps, D)
    best = np.sort(np.stack(st_), axis=0)[min(7, max(0, FACE_MARK_DIRS))]
    best = cv2.GaussianBlur(np.minimum(np.maximum(best, 0.0), cap), (0, 0), 0.8)
    return best if dark else -best


def _membrane_delta(P: np.ndarray, hole: np.ndarray, valid: np.ndarray, sig: float, iters: int = 0) -> np.ndarray:
    """The membrane of _harmonic_fill less P's own smooth values (what the fill would add, pixel by pixel)."""
    low = cv2.GaussianBlur(P.astype(np.float32), (0, 0), max(0.5, sig))
    Hm = low.copy()
    if hole.any():
        ring = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~hole & valid
        Hm[hole] = float(low[ring].mean()) if ring.any() else float(low[hole].mean())
    w = (valid | hole).astype(np.float32)
    n = iters or int(max(60, 2.5 * hole.sum() ** 0.5 * 10))
    for _ in range(min(n, 600)):
        num = np.zeros_like(Hm)
        den = np.zeros_like(Hm)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            num += np.roll(Hm * w, (dy, dx), (0, 1))
            den += np.roll(w, (dy, dx), (0, 1))
        upd = num / np.maximum(den, 1e-6)
        Hm = np.where(hole & (den > 0), upd, Hm)
    return Hm - low


FACE_MARK_NOT_MOLE = 1.5     # x the mark's radius: a spot under a "remove" mark is no mole (None: the mole steps do not look at marks). 12/13 LNGSHOT
                             # BEEP c038 f41, the user's mark on the cheek: the dot is small, dark, round, alone and not red, so the spot step left
                             # it (MOLE_KEEP) and the last step gave it back (FINAL_MOLE); the mark's own fill took none of it, and with a mark on
                             # it the dot stayed 7.2 levels deep of 10.0. The operator's mark says what it is.


def _marks_not_mole(job, shape, y_per_src: float, wf: float) -> Optional[np.ndarray]:
    """0..1 at shape: the job's "remove" marks as drawn (FACE_MARK_NOT_MOLE radii), where nothing is kept as a mole. None: no marks."""
    if FACE_MARK_NOT_MOLE is None or not getattr(job, "fmarks", None) or not (FACE_MARKS > 0):
        return None
    c_ = job.__dict__.setdefault("_not_mole", {})
    key = (tuple(shape), float(y_per_src), tuple((str(m.get("id")), tuple(m.get("at") or ())) for m in job.fmarks))
    if key not in c_:
        try:
            d_ = face_mark_disks(job, shape, y_per_src, wf, float(FACE_MARK_NOT_MOLE))
            c_[key] = None if d_ is None or float(d_.max()) < 0.05 else np.clip(d_, 0.0, 1.0)
        except Exception:
            import traceback
            traceback.print_exc()
            c_[key] = None
    return c_[key]


FACE_MARK_AT_FILL = 1.0      # 0..1: a mark followed on the picture (it carries "at") has its own disk healed whole from the skin round it
FACE_MARK_AT_GROW = 1.5      # x the mark's radius: the healed disk (a raised spot's shaded side lies beside its top)
# (12/14, the user on BEEP c038's crops with the mark: "보정 마스크가 너무 원형으로 눈에 띄게": the healed disk kept the grain alone (under a pixel or two) and
# was flat between that and the membrane: a third less fine texture than the skin round it, a smooth round patch on textured skin) the disk takes the
# texture of the skin beside it: read FACE_MARK_AT_TEX radii of the disk aside. 0 = the grain alone, as before.
FACE_MARK_AT_TEX = 2.4
# (12/17, ILLIT c027 and the user: "코 옆 잡티 빠지면 안되는데") a followed mark beside the nose is healed from the cheek alone: the nose (the hull of
# landmarks 27..35, grown by this x the face width) is no skin to the heal: the disk stops at it, the light's run is fitted to the ring of skin off it
# and the borrowed texture is never taken from it (the nose's highlight and shade came into a disk by the nose wing as a pale patch). <= 0: as before.
FACE_MARK_AT_NOSE = 0.012
FACE_MARK_AT_TEX_REF = (1.8, 1.2)   # (12/16) the borrowed patch's detail against the skin's right round the disk: none stronger than [0] times it, brought
                                    # down to [1] times it (see texture() in _followed_marks_fill). None: the middle patch by strength (as before)
# (12/14, the user on BEEP c038 f25..f36 with the mark: "보정 마스크가 너무 원형으로 눈에 띄게": there the marked place lies in the narrow shade between the
# lit cheek and the face's edge and has next to no spot; the disk, filled from the skin round it, came out 11..25 levels lighter than that shade: a
# round light patch) the heal takes away what is smaller than the disk and leaves the disk's own shade: of its change, the part that is smooth over
# FACE_MARK_AT_TONE of the disk's radius stays out. 0 = the disk filled whole, as before.
FACE_MARK_AT_TONE = 0.5
FACE_MARK_AT_DONE = True     # the spot stages find nothing in a followed mark's healed disk (False: they go on by the detection, as before)
FACE_MARK_AT_GRAIN = 0.004   # of the face width (at least 1 px): the blur under which the skin's own grain is kept in the healed disk


def _followed_marks_fill(Y, Cb, Cr, job, y_per_src: float, wf: float, M):
    """(12/13, LNGSHOT BEEP c038 f42..f44: with the mark on the spot, the spot (raised there: a light top and a shaded side, neither dark nor red
    enough for _face_marks_fill's gates) stayed.) A mark that is followed on the picture is the operator's own choice of that very spot, found
    frame by frame: its disk is healed whole, lighter and darker alike, from the skin round it (a membrane over its rim under FACE_MARK_AT_GRAIN's blur, the
    grain above it kept), softly edged, on the skin only. Returns (Y, Cb, Cr, disks or None)."""
    # (a followed mark's path says how much of a spot is at its place on this frame, marktrack.presence: where there is none, nothing is healed)
    ms_ = [m for m in (job.fmarks or []) if m.get("at") is not None and float(m.get("there", 1.0)) > 0.02]
    if not ms_ or FACE_MARK_AT_FILL <= 0:
        return Y, Cb, Cr, None
    hY, wY = Y.shape
    d = face_mark_disks(job, (hY, wY), y_per_src, wf, float(FACE_MARK_AT_GROW), ms_)
    if d is None or float(d.max()) < 0.05:
        return Y, Cb, Cr, None
    skin_ = None
    for nm_ in ("skinx", "skin", "neck"):
        if nm_ in job.masks:
            a_ = M(job.masks[nm_], (hY, wY))
            skin_ = a_ if skin_ is None else np.maximum(skin_, a_)
    nose_off = None
    if FACE_MARK_AT_NOSE > 0 and getattr(job, "face", None) is not None:
        try:
            Ln = np.asarray(job.face, np.float32)[27:36, :2] * y_per_src
            if np.isfinite(Ln).all():
                nz = np.zeros((hY, wY), np.uint8)
                cv2.fillConvexPoly(nz, cv2.convexHull(np.round(Ln).astype(np.int32)), 1)
                g_ = max(1, int(round(float(FACE_MARK_AT_NOSE) * wf)))
                # the disk stops at the nose itself (a spot right by it is healed whole on the cheek's side); the ring the light is fitted to
                # and the texture's patches keep the grown margin off it
                d = d * (1.0 - cv2.GaussianBlur(nz.astype(np.float32), (0, 0), 1.0))
                nz = cv2.dilate(nz, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g_ + 1, 2 * g_ + 1)))
                nose_off = 1.0 - cv2.GaussianBlur(nz.astype(np.float32), (0, 0), max(1.0, 0.5 * g_))
        except Exception:
            import traceback
            traceback.print_exc()
    fh_ = getattr(job, "fhands", None)
    if fh_ is not None and FACE_MARK_HANDS > 0:
        # (12/17, the user: "손 겹치거나 보정 이상하게 안 들어가게 조심해") as in _face_marks_fill: what of a followed mark a hand lies over stays as it is,
        # and the hand is no skin to the heal's ring or texture either
        try:
            hs_, (a0, a1, b0, b1), fa_ = fh_
            full_ = np.zeros(hs_, np.float32)
            full_[a0:a1, b0:b1] = fa_
            hand_ = np.clip(M(full_, (hY, wY)), 0, 1) * float(np.clip(FACE_MARK_HANDS, 0, 1))
            d = d * (1.0 - hand_)
            nose_off = (1.0 - hand_) if nose_off is None else nose_off * (1.0 - hand_)
        except Exception:
            import traceback
            traceback.print_exc()
    if skin_ is not None:
        d = d * np.clip(skin_ * 1.5, 0, 1)
    if float(d.max()) < 0.05:
        return Y, Cb, Cr, None
    if nose_off is not None:
        skin_ = nose_off if skin_ is None else skin_ * nose_off   # (for the ring's fit and the texture's patches below)
    rmax = max(float(m["r"]) for m in ms_) * wf * float(FACE_MARK_AT_GROW)
    r_ = _roi(d, int((3.0 + 2.0 * max(0.0, float(FACE_MARK_AT_TEX))) * rmax) + 6)
    if r_ is None:
        return Y, Cb, Cr, None
    y0, y1, x0, x1 = r_
    k = float(np.clip(FACE_MARK_AT_FILL, 0, 1)) * float(np.clip(FACE_MARKS, 0, 1)) * float(np.clip(min(float(m.get("there", 1.0)) for m in ms_), 0, 1))
    sg = max(1.0, float(FACE_MARK_AT_GRAIN) * wf)

    def texture(p, hole, sk):
        """The skin's own texture for the disk, taken from the skin beside it: p's detail under a blur of a third of the disk, read at the disk
        moved FACE_MARK_AT_TEX of its radii aside, in the direction (of 12) whose patch lies on plain skin and whose detail is the most ordinary of them
        (the middle one by its strength: not a patch with another spot in it, not a blurred one). None: no such patch."""
        if FACE_MARK_AT_TEX <= 0:
            return None
        hb = hole > 0
        ys, xs = np.nonzero(hb)
        rh = float(np.sqrt(len(ys) / np.pi))               # the disk's own radius as it is healed (its soft edge counts)
        hp = p - cv2.GaussianBlur(p, (0, 0), max(1.5, 0.35 * rmax))
        H_, W_ = p.shape
        grown = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        cands = []
        for i in range(12):
            a = 2.0 * np.pi * i / 12.0
            ox, oy = int(round(np.cos(a) * FACE_MARK_AT_TEX * rh)), int(round(np.sin(a) * FACE_MARK_AT_TEX * rh))
            yy_, xx_ = ys + oy, xs + ox
            if yy_.min() < 0 or xx_.min() < 0 or yy_.max() >= H_ or xx_.max() >= W_:
                continue
            if grown[yy_, xx_].any():
                continue
            if sk is not None and float(sk[yy_, xx_].min()) < 0.6:
                continue
            v = hp[yy_, xx_]
            cands.append((float(v.std()), i, v))
        if len(cands) < 3:
            return None
        if FACE_MARK_AT_TEX_REF is None:
            cands.sort(key=lambda c: c[0])
            v = cands[len(cands) // 2][2]
        else:
            # (12/16, beep c020 f40..53: the middle patch by strength held the edge of the nose's highlight and the disk took its shape, 46 levels)
            # the patch whose detail is nearest the ordinary detail of the skin right round the disk (its robust spread), none stronger than
            # FACE_MARK_AT_TEX_REF[0] times that, and its detail brought down to FACE_MARK_AT_TEX_REF[1] times it at most
            ring_ = grown ^ (cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(rh) + 1, 2 * int(rh) + 1))) > 0)
            if sk is not None:
                ring_ &= sk > 0.6
            if int(ring_.sum()) < 16:
                return None
            rv = hp[ring_]
            ref = 1.4826 * float(np.median(np.abs(rv - np.median(rv)))) + 1e-6
            ok_ = [c for c in cands if c[0] <= float(FACE_MARK_AT_TEX_REF[0]) * ref]
            if not ok_:
                return None
            sd_, _, v = min(ok_, key=lambda c: abs(c[0] - ref))
            if sd_ > float(FACE_MARK_AT_TEX_REF[1]) * ref:
                v = v * (float(FACE_MARK_AT_TEX_REF[1]) * ref / sd_)
        out = np.zeros_like(p)
        out[ys, xs] = v - float(v.mean())
        return out

    def heal(P, dd, sk=None):
        p = np.ascontiguousarray(P, np.float32)
        hole = (dd > 0.2).astype(np.uint8)
        if not hole.any() or hole.all():
            return P
        pb = cv2.GaussianBlur(p, (0, 0), sg)
        # the light's own run across the disk is taken from the skin round it: a curved surface (second order) fitted to the ring of skin about
        # the disk and carried through it, so that a slope and a bend of the cheek's shade run on; what the ring has apart from that surface
        # is stretched over the disk as a membrane (Laplace's equation inside, the rim held). (Filling the brightness itself, by OpenCV's
        # Telea or by a membrane alone, left a lighter patch on every frame of BEEP c038 where the shade runs steeply and bent: 15..35 levels.)
        hb = hole > 0
        ring2 = (~hb) & (cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(rmax) + 1, 2 * int(rmax) + 1))) > 0)
        if FACE_MARK_AT_NOSE > 0 and sk is not None and int((ring2 & (sk > 0.6)).sum()) >= 24:
            ring2 &= sk > 0.6                              # (FACE_MARK_AT_NOSE) the light's run from the skin's ring alone, not the nose
        yy, xx = np.mgrid[0:p.shape[0], 0:p.shape[1]].astype(np.float32)
        cy_, cx_ = float(yy[hb].mean()), float(xx[hb].mean())
        u_, v_ = (xx - cx_) / max(rmax, 1.0), (yy - cy_) / max(rmax, 1.0)
        low = None
        if int(ring2.sum()) >= 24:
            Aq = np.stack([np.ones_like(u_), u_, v_, u_ * u_, u_ * v_, v_ * v_], -1)
            try:
                coef, *_ = np.linalg.lstsq(Aq[ring2].astype(np.float64), pb[ring2].astype(np.float64), rcond=None)
                low = (Aq @ coef.astype(np.float32)).astype(np.float32)
            except Exception:
                low = None
        if low is None:
            low = cv2.GaussianBlur(pb, (0, 0), max(2.0, rmax))
        det_ = pb - low
        valid = (~hb).astype(np.float32)
        sgm = max(1.5, 0.7 * rmax)
        fd = np.where(hb, cv2.GaussianBlur(det_ * valid, (0, 0), sgm) / np.maximum(cv2.GaussianBlur(valid, (0, 0), sgm), 1e-4), det_)
        for _ in range(int(max(40, 4 * rmax))):
            fd = np.where(hb, cv2.blur(fd, (3, 3), borderType=cv2.BORDER_REPLICATE), det_)
        fill = low + fd
        w_ = cv2.GaussianBlur(dd, (0, 0), max(0.8, 0.15 * rmax))
        w_ = k * np.clip(np.maximum(w_, dd), 0, 1)
        gr = p - pb                                       # the grain kept: no stronger in the disk than the skin round it has it
        ring_ = (hole == 0) & (cv2.dilate(hole, np.ones((3, 3), np.uint8), iterations=int(max(2, rmax))) > 0)
        if ring_.any():
            lim = 2.5 * float(np.std(gr[ring_])) + 1e-6
            gr = np.clip(gr, -lim, lim)
        tx = None
        try:
            tx = texture(p, hole, sk)                      # (FACE_MARK_AT_TEX) the disk has the texture of the skin beside it, not the grain alone
        except Exception:
            import traceback
            traceback.print_exc()
        if tx is not None:
            gr = np.where(hb, tx, gr)
        dl = (fill + gr) - p
        if FACE_MARK_AT_TONE > 0:
            # (FACE_MARK_AT_TONE) what the heal would change over the disk as a whole is not a spot: the disk keeps its own shade, and what is
            # smaller than the disk (the spot, its light top and shaded side) goes
            hf = hb.astype(np.float32)
            st_ = max(1.5, float(FACE_MARK_AT_TONE) * float(np.sqrt(max(1.0, float(hf.sum())) / np.pi)))
            dl = dl - hf * (cv2.GaussianBlur(dl * hf, (0, 0), st_) / np.maximum(cv2.GaussianBlur(hf, (0, 0), st_), 1e-4))
        return (p + w_ * dl).astype(P.dtype, copy=False)
    Y = Y.astype(np.float32, copy=True)
    Y[y0:y1, x0:x1] = heal(Y[y0:y1, x0:x1], d[y0:y1, x0:x1], None if skin_ is None else skin_[y0:y1, x0:x1])
    hC, wC = Cb.shape
    if (hC, wC) == (hY, wY):
        dc, (cy0, cy1, cx0, cx1) = d, (y0, y1, x0, x1)
    else:
        dc = cv2.resize(d, (wC, hC), interpolation=cv2.INTER_AREA)
        fy, fx = hC / float(hY), wC / float(wY)
        cy0, cy1, cx0, cx1 = int(y0 * fy), max(int(y0 * fy) + 1, int(np.ceil(y1 * fy))), int(x0 * fx), max(int(x0 * fx) + 1, int(np.ceil(x1 * fx)))
    Cb = Cb.astype(np.float32, copy=True)
    Cr = Cr.astype(np.float32, copy=True)
    Cb[cy0:cy1, cx0:cx1] = heal(Cb[cy0:cy1, cx0:cx1], dc[cy0:cy1, cx0:cx1])
    Cr[cy0:cy1, cx0:cx1] = heal(Cr[cy0:cy1, cx0:cx1], dc[cy0:cy1, cx0:cx1])
    return Y, Cb, Cr, d


def _face_marks_fill(Y, Cb, Cr, job, y_per_src: float, wf: float, cs: float, M):
    """FACE_MARKS: the job's marked spots filled from the face's skin round them (_harmonic_fill: brightness and colour, the light's run across
    them kept, the finest grain kept). Returns (Y, Cb, Cr, disks or None)."""
    disks = face_mark_disks(job, Y.shape, y_per_src, wf, FACE_MARK_REACH)
    if disks is None or float(disks.max()) < 0.05:
        return Y, Cb, Cr, None
    hY, wY = Y.shape
    hC, wC = Cb.shape
    rmax = max(float(m["r"]) for m in job.fmarks) * wf * FACE_MARK_REACH
    skin_ = None
    for nm_ in ("skinx", "skin", "neck"):          # (not the tone's area: it reaches over a cap's brim, whose grey was filled with the forehead's dark)
        if nm_ in job.masks:
            a_ = M(job.masks[nm_], (hY, wY))
            skin_ = a_ if skin_ is None else np.maximum(skin_, a_)
    if FACE_MARK_OLD_SKIN and skin_ is not None and getattr(job, "_part_old", None) is not None and job._part_old.shape == skin_.shape:
        skin_ = np.maximum(skin_, np.clip(job._part_old.astype(np.float32) * 1.4, 0.0, 1.0))
    if skin_ is not None:
        disks = disks * np.clip(skin_ * 1.5, 0, 1)         # what of a mark lies off the skin (a brim, a brow, hair) stays as it is
        if float(disks.max()) < 0.05:
            return Y, Cb, Cr, None
    fh_ = getattr(job, "fhands", None)
    if fh_ is not None and FACE_MARK_HANDS > 0:
        # (FACE_MARK_HANDS) what of a mark a hand lies over stays as it is: the hand is skin to the skin mask
        try:
            hs_, (a0, a1, b0, b1), fa_ = fh_
            if True:
                full_ = np.zeros(hs_, np.float32)
                full_[a0:a1, b0:b1] = fa_
                disks = disks * (1.0 - float(np.clip(FACE_MARK_HANDS, 0, 1)) * np.clip(M(full_, (hY, wY)), 0, 1))
                if float(disks.max()) < 0.05:
                    return Y, Cb, Cr, None
        except Exception:
            import traceback
            traceback.print_exc()
    r_ = _roi(disks, int(FACE_MARK_RING * rmax) + 4)
    if r_ is None:
        return Y, Cb, Cr, None
    y0, y1, x0, x1 = r_
    k = float(np.clip(FACE_MARKS, 0, 1))
    d_ = disks[y0:y1, x0:x1]
    hole = d_ > 0.08
    if skin_ is None:
        valid = np.ones_like(hole)
    else:
        # the skin a little in from its edge: what the membrane listens to and how far the reached disks go (the skin's edge under a cap's
        # brim is soft, and the brim's grey in the ring lifted the dark forehead into a pale patch, 11/30)
        e_ = max(1, int(round(FACE_MARK_EDGE * rmax / FACE_MARK_REACH)))
        sk_ = cv2.erode((skin_[y0:y1, x0:x1] > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e_ + 1, 2 * e_ + 1)))
        valid = sk_.astype(bool)
        d_ = d_ * cv2.GaussianBlur(sk_.astype(np.float32), (0, 0), max(1.0, 0.5 * e_))
        hole = d_ > 0.08
    if FACE_MARK_BASE_CUT is not None and job.face is not None:
        # (12/01, the user on BTv5 f5/f11: "코 아래는 작업 안되어도 되잖아. 코옆에만" - the lines under the nose, the nostrils' rims and the
        # philtrum, are no place for a mark) below the nose's base (the line through landmarks 31 and 35, FACE_MARK_BASE_CUT[0] x the face's
        # width up from it) the marks fade out over FACE_MARK_BASE_CUT[1] x the face's width
        Lf = np.asarray(job.face, np.float32)[:, :2] * y_per_src
        if np.isfinite(Lf[[31, 35, 8, 27]]).all():
            a_, b_ = Lf[31], Lf[35]
            t_ = b_ - a_
            nt = float(np.hypot(*t_))
            if nt > 1e-3:
                n_ = np.array([-t_[1], t_[0]]) / nt
                if float(n_ @ (Lf[8] - a_)) < 0:
                    n_ = -n_                                  # down the face
                yy_, xx_ = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                dn = (xx_ - a_[0]) * n_[0] + (yy_ - a_[1]) * n_[1] + FACE_MARK_BASE_CUT[0] * wf * y_per_src / max(y_per_src, 1e-6)
                fw = max(1.0, FACE_MARK_BASE_CUT[1] * wf)
                cut_ = np.clip(1.0 - dn / fw, 0.0, 1.0)
                if FACE_MARK_BASE_ZONE is not None:
                    # (12/02 MG SUNRISE BTv3, the marks on 007/009/011/014/017 left their pimples: every one lies below the nose's base -
                    # the cheek's lower half, the jaw, the neck - and the cut above took them all) the cut holds only under the nose: across
                    # the nose's base (its width plus ZONE[0] x the face's width each side) and down to the upper lip (landmark 51) plus
                    # ZONE[2]; it fades out over ZONE[1] x the face's width beyond both
                    zw_, zf_, zl_ = (float(v_) for v_ in FACE_MARK_BASE_ZONE)
                    tu_ = t_ / nt
                    mid_ = 0.5 * (a_ + b_)
                    lat_ = np.abs((xx_ - mid_[0]) * tu_[0] + (yy_ - mid_[1]) * tu_[1])
                    half_ = 0.5 * nt + zw_ * wf
                    zone_ = 1.0 - _ss(half_, half_ + max(1.0, zf_ * wf), lat_)
                    dl_ = float(n_ @ (Lf[51] - a_)) if np.isfinite(Lf[51]).all() else nt
                    dn0_ = (xx_ - a_[0]) * n_[0] + (yy_ - a_[1]) * n_[1]
                    zone_ = zone_ * (1.0 - _ss(dl_ + zl_ * wf, dl_ + (zl_ + zf_) * wf + 1.0, dn0_))
                    cut_ = 1.0 - zone_ * (1.0 - cut_)
                d_ = d_ * cut_
                hole = d_ > 0.08
    sig = float(np.clip(GRAIN_SIGMA * _ph(hY) / 1080.0 * 0.5, 0.6 / _pxs(), 1.2 / _pxs()))     # (what is finer than about half the grain band stays; _pxs: APPLY_SCALE_WF)
    # (11/30 BTv1 f128, the user: the spot gone but "a grey round mask" there) the whole disk was laid on the membrane: the skin in it that was
    # no spot at all went flat and, its colour taken from a ring that holds the shade beside the nose, paler and greyer than the bridge. Now
    # only the spot's own pixels move: those darker than the membrane (the scab) or redder (its flush), by as much as they are off, never past
    # it; the rest of the disk keeps its own values, grain and colour
    Y = Y.astype(np.float32, copy=True)
    ymax = float(np.nanmax(Y)) if Y.size else 1.0
    u = (2.0 ** np.ceil(np.log2(max(ymax, 1e-3) + 1e-6))) / 256.0        # one 8-bit level in these values
    Yr = Y[y0:y1, x0:x1]
    # (11/30 BTv2 f128/f205, the user: the nose-bridge pimple not removed) a membrane over the whole disk was off by tens of levels on the
    # bridge's slope; closings did not see a scab lying in the slope's shade. Now: the spot's pixels are found against the skin right round
    # them (P less its blur at a third of the mark's size: darker in Y or redder in Cr than that by FACE_MARK_GATE[0]/[1] levels), kept to
    # flecks (a run with a pixel darker than FACE_MARK_TOO_FAR - a nostril, an eye's corner, the gap under a brim - or wider than
    # FACE_MARK_WIDE x the radius is no spot), and only they are painted over from the skin round them (cv2.inpaint), in all three planes
    r_px = rmax / FACE_MARK_REACH
    sg = max(1.0, FACE_MARK_LOCAL * r_px)
    Ys = cv2.GaussianBlur(Yr, (0, 0), max(0.5, 0.7 * sig))
    rY = (Ys - cv2.GaussianBlur(Ys, (0, 0), sg)) / u
    if Cb.shape == Y.shape:
        c0, c1, e0, e1 = y0, y1, x0, x1
    else:
        c0, c1, e0, e1 = _croi(y0, y1, x0, x1, Y.shape, Cb.shape)
    Cb = Cb.astype(np.float32, copy=True)
    Cr = Cr.astype(np.float32, copy=True)
    Crr = Cr[c0:c1, e0:e1]
    Crs = cv2.GaussianBlur(Crr, (0, 0), max(0.5, 0.7 * sig * cs))
    rC = (Crs - cv2.GaussianBlur(Crs, (0, 0), max(1.0, sg * cs))) / u
    if rC.shape != rY.shape:
        rC = cv2.resize(rC, (rY.shape[1], rY.shape[0]), interpolation=cv2.INTER_LINEAR)
    gy, gc = FACE_MARK_GATE
    # (11/30 f128: the forehead's flecks in the brim's shade are 2..3 levels darker than the skin there, which is itself at 30) the gates go
    # with the skin's level, down to FACE_MARK_GATE_DARK of themselves
    lev0 = np.maximum(cv2.GaussianBlur(Yr, (0, 0), 3.0) / u - (16.0 if ymax > 1.5 else 0.0), 0.0)
    sc_g = np.clip(lev0 / 80.0, FACE_MARK_GATE_DARK, 1.0)
    gy = gy * sc_g
    gc = gc * sc_g
    weak = ((-rY > gy) | (rC > gc)) & (d_ > 0.3)
    # the runs are judged by their cores (darker/redder by FACE_MARK_CORE x the gates): at the gates alone a scab in the shade by the nose
    # ran into the shade and came out as wide as it (f128)
    m = ((-rY > FACE_MARK_CORE * gy) | (rC > FACE_MARK_CORE * gc)) & (d_ > 0.3)
    lev = np.maximum(cv2.GaussianBlur(Yr, (0, 0), 3.0) / u - (16.0 if ymax > 1.5 else 0.0), 0.0)
    hi1 = np.clip(FACE_MARK_TOO_FAR[2] * lev, FACE_MARK_TOO_FAR[0], FACE_MARK_TOO_FAR[1])
    # (12/01 BTv4 f69..72: the scab by the eye's inner corner ran into the eye's dark and went out whole with it) what is far too dark (an eye,
    # a nostril, a gap) and a margin round it are taken out of the runs before they are judged, not the runs that touch it
    far_ = cv2.dilate((-rY > hi1).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(2, int(round(FACE_MARK_FAR_MARGIN * r_px))) + 1,) * 2)) > 0
    # (in the margin a red pixel is still taken: the scab by the eye's corner is red, the shade there is not, f69)
    far_ = far_ & ~((rC > gc) & ~(-rY > hi1))
    m = m & ~far_
    weak = weak & ~far_
    n_, lab, stt, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n_ > 1:
        bad = np.zeros(n_, bool)
        wide = FACE_MARK_WIDE * 2.0 * r_px
        bad |= (np.maximum(stt[:, cv2.CC_STAT_WIDTH], stt[:, cv2.CC_STAT_HEIGHT]) > wide)
        bad |= stt[:, cv2.CC_STAT_AREA] < FACE_MARK_MIN * np.pi * r_px * r_px      # a grain's fleck (f207: a pale dot by the bridge)
        bad[0] = True
        # (12/01 BTv4 f69..72 / f208, the user: the bridge scab flickering back, a white dot by the nose) on a tilted-up face the landmarks put a
        # mark 10..15 px off its scab, and every fleck in the reached disks was taken - a grain's dot by the nose lifted white. Each mark takes
        # the runs that reach within FACE_MARK_NEAR x its radius of it, or, when none does, the one run that best answers it (strength over
        # distance) within the reach; any other run is left
        keep = np.zeros(n_, bool)
        cen_ = []
        if FACE_MARK_PICK:
            strength = np.maximum(-rY / np.maximum(gy, 1e-3), rC / np.maximum(gc, 1e-3))
            sv = np.zeros(n_, np.float64)
            np.add.at(sv, lab, np.clip(strength, 0, 6))
            ys_all, xs_all = np.nonzero(lab > 0)
            ls_all = lab[ys_all, xs_all]
            for (cx_, cy_, rr_, gg_) in face_mark_centres(job, y_per_src, wf):
                if gg_ < 0.02:
                    continue
                cx_, cy_ = cx_ - x0, cy_ - y0
                if ls_all.size == 0:
                    cen_.append((cx_, cy_, rr_))
                    continue
                dd = np.hypot(xs_all - cx_, ys_all - cy_)
                dmin = np.full(n_, np.inf)
                np.minimum.at(dmin, ls_all, dd)
                ok = ~bad & (dmin <= FACE_MARK_NEAR * rr_)
                if ok.any():
                    keep |= ok
                    pick = np.nonzero(ok)[0]
                else:
                    sc = np.where(~bad & (dmin <= FACE_MARK_REACH * rr_), sv / (1.0 + (dmin / rr_) ** 2), -1.0)
                    i_ = int(np.argmax(sc))
                    if sc[i_] <= 0:
                        cen_.append((cx_, cy_, rr_))
                        continue
                    keep[i_] = True
                    pick = [i_]
                yy_, xx_ = np.nonzero(np.isin(lab, pick))
                cen_.append((float(xx_.mean()), float(yy_.mean()), rr_))
        else:
            keep = ~bad
        if FACE_MARK_RED_RUNS:
            # (12/01 CLNv1 of BTv4: everything the user took back was a dark run that is not red - the crease along the nose's side, the wing's
            # rim, the shade at the bridge - lifted by the fill 7..14 levels; what he left lifted were the red scabs) a run is a spot only when
            # some of it is red (its reddest pixel FACE_MARK_RED_RUNS x the colour gate over the skin round) and it is not a long thin line
            rmx = np.full(n_, -np.inf)
            np.maximum.at(rmx, lab.ravel(), (rC / np.maximum(gc, 1e-3)).ravel())
            longr = np.zeros(n_, bool)
            for i_ in np.nonzero(keep)[0]:
                if i_ == 0:
                    continue
                ys_, xs_ = _comp_yx(lab, stt, i_)
                if len(xs_) < 5:
                    continue
                (_, _), (w2, h2), _ = cv2.minAreaRect(np.column_stack([xs_, ys_]).astype(np.float32))
                lng, wid = max(w2, h2), max(1.0, min(w2, h2))
                longr[i_] = lng > FACE_MARK_LONG_RUN * r_px and lng > 3.0 * wid
            keep = keep & (rmx >= FACE_MARK_RED_RUNS) & ~longr
        if _MARK_DBG is not None:
            _MARK_DBG.update(pick_lab=lab.copy(), pick_keep=keep.copy(), pick_bad=bad.copy(), pick_cen=list(cen_),
                             marks_c=[(cx_ - x0, cy_ - y0, rr_, gg_) for (cx_, cy_, rr_, gg_) in face_mark_centres(job, y_per_src, wf)])
        m = keep[lab]
        m = m | (weak & (cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0))
    else:
        m = np.zeros_like(m)
        cen_ = []
    # (12/01 f68..100, the user: the scab back from 00:00:02:20) close round the mark as drawn (FACE_MARK_NEAR x its radius) the user has said
    # there is a spot: what is even a little darker or redder there (FACE_MARK_NEAR_GATE x the gates) goes too, without the core and size tests
    # (the scab on the tilted-up bridge, a thin red line 2..3 levels over the skin round it, came out in pieces under them)
    if FACE_MARK_PICK:
        nr_ = np.zeros(Yr.shape, bool)
        if not cen_:
            cen_ = [(cx_ - x0, cy_ - y0, rr_) for (cx_, cy_, rr_, gg_) in face_mark_centres(job, y_per_src, wf) if gg_ >= 0.02]
        for (cx_, cy_, rr_) in cen_:         # (round where each mark found its spot)
            cv2.circle(nr_.view(np.uint8), (int(round(cx_)), int(round(cy_))), int(round(FACE_MARK_NEAR * rr_)), 1, -1)
        near0 = nr_
    else:
        near0 = face_mark_disks(job, Y.shape, y_per_src, wf, FACE_MARK_NEAR)
        if near0 is not None:
            near0 = near0[y0:y1, x0:x1] > 0.5
    if near0 is not None:
        nr_ = near0 & (d_ > 0.05)
        # (redder only: the shade at an eye's inner corner is a little darker too, and lifting it came out a grey-blue patch, f72)
        add = (rC > FACE_MARK_NEAR_GATE * gc) & nr_ & ~far_
        m = m | add
    wY = np.zeros(Yr.shape, np.float32)
    if m.any():
        mk = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        rad = max(2.0, 0.5 * r_px)

        def paint(P_, mk_):
            lo_, hi_ = float(P_.min()), float(P_.max())
            sc_ = 65535.0 / max(1e-6, hi_ - lo_)
            q = np.clip((P_ - lo_) * sc_, 0, 65535).astype(np.uint16)
            return cv2.inpaint(q, mk_, rad, cv2.INPAINT_TELEA).astype(np.float32) / sc_ + lo_
        # (12/01, the user: "어떤 보정이던간에 페더값이 존재해야해" - no line at a mask's edge, ever) the painted spots are feathered over
        # FACE_MARK_FEATHER x the mark's radius, and the reached disks' own edge with them
        fe_ = max(1.5, FACE_MARK_FEATHER * r_px)
        mkf = cv2.GaussianBlur(cv2.dilate(mk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(np.float32), (0, 0), fe_)
        mkf = np.clip(mkf * 1.6, 0.0, 1.0)
        wY = k * cv2.GaussianBlur(d_, (0, 0), fe_) * mkf
        dY = paint(Yr, mk) - Yr
        if mk.shape == Crr.shape:
            mkc, wC = mk, wY
        else:
            mkc = (cv2.resize(mk.astype(np.float32), (Crr.shape[1], Crr.shape[0]), interpolation=cv2.INTER_AREA) > 0.2).astype(np.uint8)
            wC = cv2.resize(wY, (Crr.shape[1], Crr.shape[0]), interpolation=cv2.INTER_AREA)
        dCr = paint(Crr, mkc) - Crr
        dCb = paint(Cb[c0:c1, e0:e1], mkc) - Cb[c0:c1, e0:e1]
        if FACE_MARK_ONE_WAY:
            dY = np.maximum(dY, 0.0)
            dCr = np.minimum(dCr, 0.0)
        # never more than the pixel is off the skin right round it (f128: the paint drew on the bridge's light above the scab and left a pale
        # smear; f207 a pale fleck)
        # (the skin round taken without the spot itself: its blur took a third of a spot's depth in and left it there)
        def ref(P_, mk_, sg_):
            w_ = 1.0 - mk_.astype(np.float32)
            return cv2.GaussianBlur(P_ * w_, (0, 0), sg_) / np.maximum(cv2.GaussianBlur(w_, (0, 0), sg_), 1e-3)
        sgr = max(sg, 1.2 * r_px)
        offY = ref(Ys, mk, sgr) - Ys
        dY = np.clip(dY, -np.maximum(-offY, 0.0) - 0.5 * u, np.maximum(offY, 0.0) + 0.5 * u)
        # (and at least what the pixel is under its own surround at the spot's size: a thin dark line by the bridge's light was painted from
        # its own dark neighbours and stayed, f84)
        if FACE_MARK_Y_FLOOR:
            dY = np.maximum(dY, np.maximum(-rY, 0.0) * u * m)
        # (12/01 CLNv1 of BTv4: where the user went over the nose he took the brightness back down by 7..13 levels - the fill had lifted the
        # creases by the wing and the bridge's edge into light patches, "코쪽 튀어보여") the brightness is lifted by FACE_MARK_Y_LIFT of what the
        # fill finds; the colour (the red of a scab) is taken whole
        dY = dY * FACE_MARK_Y_LIFT
        if FACE_MARK_CREASE > 0:
            # (12/01 CLNv1 of BTv4 f11/f31/f70: on every frame the user took the brightness back down along the nose's side and the wing's
            # crease - long thin dark runs the fill had lifted - and left only the scab's dot lifted) a dark run longer than FACE_MARK_CREASE x
            # the mark's radius and at least 2.5 times as long as it is wide is a crease: its brightness stays
            dk = ((-rY > gy) & (d_ > 0.05)).astype(np.uint8)
            n2, lab2, st2, _ = cv2.connectedComponentsWithStats(dk, connectivity=8)
            crease = np.zeros(dk.shape, np.float32)
            for i2 in range(1, n2):
                if st2[i2, cv2.CC_STAT_AREA] < 4:
                    continue
                box2, sel2 = _comp(lab2, st2, i2)
                ys2, xs2 = np.nonzero(sel2)
                ys2, xs2 = ys2 + box2[0].start, xs2 + box2[1].start
                (_, _), (w2, h2), _ = cv2.minAreaRect(np.column_stack([xs2, ys2]).astype(np.float32))
                lng, wid = max(w2, h2), max(1.0, min(w2, h2))
                if lng > FACE_MARK_CREASE * r_px and lng > 2.5 * wid:
                    crease[box2][sel2] = 1.0
            if crease.any():
                crease = np.clip(cv2.GaussianBlur(cv2.dilate(crease, np.ones((3, 3), np.uint8)), (0, 0), max(1.0, 0.3 * r_px)) * 1.5, 0, 1)
                dY = dY * (1.0 - crease)
            if _MARK_DBG is not None:
                _MARK_DBG.update(crease=crease)
        if FACE_MARK_Y_RED > 0:
            # (a scab is dark and red: lifted; a crease, the shade under a wing, is dark and not red: left - by how red the pixel or what is
            # right round it is)
            rr = cv2.dilate(np.clip(rC / np.maximum(gc, 1e-3), 0, None), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            rr = cv2.GaussianBlur(rr, (0, 0), 1.0)
            dY = dY * np.clip(rr / FACE_MARK_Y_RED, 0.0, 1.0)
        offC = ref(Crs, mkc, sgr * cs) - Crs
        dCr = np.clip(dCr, -np.maximum(-offC, 0.0), np.maximum(offC, 0.0))
        # (12/01 f84: the skin round took in the eye's corner, lower in Cr, and the line by the bridge went 8 under its skin: a grey line) never
        # more down than the pixel is over its own surround at the spot's size
        rCc_ = rC if rC.shape == dCr.shape else cv2.resize(rC, (dCr.shape[1], dCr.shape[0]), interpolation=cv2.INTER_LINEAR)
        dCr = np.maximum(dCr, -1.4 * np.maximum(rCc_, 0.0) * u)
        # (Cb up with Cr down turns skin grey-blue: Cb rises at most a quarter of what Cr falls)
        dCb = np.clip(dCb, -np.abs(dCr) - 0.5 * u, 0.25 * np.abs(dCr))
        Y[y0:y1, x0:x1] = Yr + wY * dY
        Cr[c0:c1, e0:e1] += wC * dCr
        Cb[c0:c1, e0:e1] += wC * dCb
    if _MARK_DBG is not None:
        _MARK_DBG.update(roi=(y0, y1, x0, x1), rY=rY, rC=rC, m=m, d=d_, wY=wY, shape=Y.shape, u=u, rmax=rmax, sig=sig, Yr=Yr.copy(), face=np.asarray(job.face, np.float32)[:, :2] * y_per_src)
    # what the final pass gives nothing back on: the painted spots alone (11/30 f207: the whole reached disks held the final pass off a
    # fleck the blemish removal had lifted too far by the bridge, a pale dot)
    if not wY.any():
        return Y, Cb, Cr, None
    out_ = np.zeros(Y.shape, np.float32)
    out_[y0:y1, x0:x1] = np.clip(cv2.dilate(wY, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) / max(k, 1e-6), 0, 1)
    if FACE_MARK_OLD_SKIN and getattr(job, "_part_old", None) is not None:
        _keep_extra(job, Y.shape, (y0, y1, x0, x1), out_[y0:y1, x0:x1])
    return Y, Cb, Cr, out_


def _body_marks(st, p: int, t: int, pp, v) -> Optional[list]:
    """The person's body spot marks as they lie on frame t (None: no marks, or 몸 잡티 제거 is off)."""
    marks = getattr(pp, "body_marks", None)
    if not marks or v.get("body_blemish", 0) <= 1e-4:
        return None
    try:
        return BS.marks_at(st, p, t, marks) or None
    except Exception:
        return None


# (11/24, the user: render c016..c023 without the knee retouch for now) KNEE_OFF > 0 sets the knee tone and the knee fold to 0 for every person
# at render time; the saved slider values in the cut's project are not changed, so turning it back to 0 restores them
KNEE_OFF = 0.0


def _knee_off(v):
    if KNEE_OFF:
        v["knee_tone"] = 0.0
        v["knee_fold"] = 0.0
    return v


BODY_EFFECTS = ("body_skin", "body_blemish", "knee_tone", "knee_fold", "leg_bruise", "belly_fold")   # the values that bring the body skin's area with them
BDET_NOW = True            # a job that came without its spots (a single frame, a test) has them found on the plane


def _bdet_raw(cut, px, t: int, job, rgb_u8: np.ndarray) -> Optional[dict]:
    """One frame's body spot candidates for a job, on the best picture there is of the body: the original where it
    has clearly more pixels than the analysis picture (never more than the body's size asks for: bodyspots.DET_REF),
    else the analysis picture. One piece of the original is read for the whole body and looked at tile by tile."""
    info = job.body
    bm = BS.unpack_mask(info.get("mask")) if info else None
    if not info or bm is None or not info.get("box"):
        return None
    ref_src = float(info["ref"])
    x0, y0, x1, y1 = info["box"]
    W, H = int(px.info.width), int(px.info.height)
    box_src = (max(0, int(x0 / px.sx) // 2 * 2), max(0, int(y0 / px.sy) // 2 * 2),
               min(W, -(-int(np.ceil(x1 / px.sx)) // 2) * 2), min(H, -(-int(np.ceil(y1 / px.sy)) // 2) * 2))
    want = min(1.0, BP.DET_REF / max(ref_src, 1.0))                # picture px per source px
    img, scale, from_src = None, min(px.sx, want), False
    if DET_SRC and want > px.sx * BP.DET_GAIN:
        try:
            from ..core import frames as FRM
            from ..warp.render import _vs_for
            sc = FRM.source_crops(px, vs=_vs_for(cut))
            if sc is not None:
                sc_scale = float(np.clip(round(want * 8.0) / 8.0, 0.125, 1.0))
                with _tm("body.spots.read"):
                    img = sc.piece(t, box_src, sc_scale)
                scale, from_src = sc_scale, True
        except Exception:
            import traceback
            traceback.print_exc()
            img = None
    if img is None:
        ax0, ay0 = int(box_src[0] * px.sx), int(box_src[1] * px.sy)
        ax1, ay1 = min(rgb_u8.shape[1], int(np.ceil(box_src[2] * px.sx))), min(rgb_u8.shape[0], int(np.ceil(box_src[3] * px.sy)))
        img = rgb_u8[ay0:ay1, ax0:ax1]
        box_src = (ax0 / px.sx, ay0 / px.sy, ax1 / px.sx, ay1 / px.sy)
        scale, from_src = px.sx, False
        if want < px.sx * 0.9:
            f_ = want / px.sx
            img = cv2.resize(img, (max(8, int(round(img.shape[1] * f_))), max(8, int(round(img.shape[0] * f_)))),
                             interpolation=cv2.INTER_AREA)
            scale = want
    if img is None or img.shape[0] < 8 or img.shape[1] < 8:
        return None
    ih, iw = img.shape[:2]
    fx, fy = iw / max(box_src[2] - box_src[0], 1e-6), ih / max(box_src[3] - box_src[1], 1e-6)
    bmf = bm

    def pieces(sx0, sy0, sx1, sy1):
        u0, v0 = int(round((sx0 - box_src[0]) * fx)), int(round((sy0 - box_src[1]) * fy))
        u1, v1 = int(round((sx1 - box_src[0]) * fx)), int(round((sy1 - box_src[1]) * fy))
        u0, v0, u1, v1 = max(0, u0), max(0, v0), min(iw, u1), min(ih, v1)
        if u1 - u0 < 8 or v1 - v0 < 8:
            return None
        return img[v0:v1, u0:u1]

    def region_at(sx0, sy0, sx1, sy1, shp):
        # analysis px -> this piece's px
        u0, v0 = max(0, int(round((sx0 - box_src[0]) * fx))), max(0, int(round((sy0 - box_src[1]) * fy)))
        A = np.array([[fx / px.sx, 0, -box_src[0] * fx - u0 + 0.5 * fx / px.sx - 0.5],
                      [0, fy / px.sy, -box_src[1] * fy - v0 + 0.5 * fy / px.sy - 0.5]], np.float32)
        return cv2.warpAffine(bmf, A, (shp[1], shp[0]), flags=cv2.INTER_LINEAR, borderValue=0)

    net_for = None
    if BP.SPOTNET:
        from . import spotnet_run as SR
        if SR.available():
            net_for = lambda im, ref_: (lambda region, size: SR.run(im.astype(np.float32) / 255.0, region, ref_, max_size=size))
    with _tm("body.spots.find"):
        det = BP.detect(pieces, region_at, info.get("model"), ref_src, job.body_size, 0.5 * (fx + fy), box_src, net_for)
    det["src"] = from_src
    if BP.HANDS_HELD and info.get("hands"):
        c = det["cands"]
        for i in range(len(c)):
            if c["hold"][i] in (BP.HOLD_NONE, BP.HOLD_WEAK) and BS.on_hand(info["hands"], float(c["x"][i]), float(c["y"][i])):
                c["hold"][i] = BP.HOLD_HAND
    return det


def _bdet_now(job, Y, Cb, Cr, bmY, y_per_src: float) -> Optional[dict]:
    """The body's spots of a job found on this very picture (no candidates came with the job)."""
    info = job.body
    if not info or not info.get("box"):
        return None
    hY, wY = Y.shape
    cbY = Cb if Cb.shape == Y.shape else cv2.resize(Cb, (wY, hY), interpolation=cv2.INTER_LINEAR)
    crY = Cr if Cr.shape == Y.shape else cv2.resize(Cr, (wY, hY), interpolation=cv2.INTER_LINEAR)
    ys = np.nonzero(bmY.max(1) > 0.3)[0]
    xs = np.nonzero(bmY.max(0) > 0.3)[0]
    if not len(ys) or not len(xs):
        return None
    k = y_per_src
    box_src = (int(xs[0] / k) // 2 * 2, int(ys[0] / k) // 2 * 2, -(-int(np.ceil((xs[-1] + 1) / k)) // 2) * 2,
               -(-int(np.ceil((ys[-1] + 1) / k)) // 2) * 2)

    def cut_(a, sx0, sy0, sx1, sy1):
        u0, v0 = max(0, int(round(sx0 * k))), max(0, int(round(sy0 * k)))
        u1, v1 = min(wY, int(round(sx1 * k))), min(hY, int(round(sy1 * k)))
        return a[v0:v1, u0:u1] if (u1 - u0 >= 8 and v1 - v0 >= 8) else None

    def pieces(sx0, sy0, sx1, sy1):
        y_ = cut_(Y, sx0, sy0, sx1, sy1)
        return None if y_ is None else (y_, cut_(cbY, sx0, sy0, sx1, sy1), cut_(crY, sx0, sy0, sx1, sy1))

    def region_at(sx0, sy0, sx1, sy1, shp):
        r_ = cut_(bmY, sx0, sy0, sx1, sy1)
        return r_ if (r_ is not None and r_.shape == tuple(shp)) else None
    return BP.detect(pieces, region_at, None, float(info["ref"]), job.body_size, k, box_src)


def _steady_bskin(cut, tracker, st, rf: RetouchFrame, j, cache) -> Optional[dict]:
    """The body skin mask of job j held steady through time (float32, the analysis picture's size).

    As with the face's masks: the same person's masks of the frames round it (STEADY_R each side, same shot, both
    sides or neither), each carried onto this frame, pulled to their median and averaged. A body has no landmarks,
    so each neighbour is carried along the picture's own motion (bodyskin.motion); where the carried picture is not
    this frame's picture (something came in front, another person, a jump) that neighbour has no say. And whatever
    the neighbours say, skin is only where this frame's own mask has it close by: nothing is carried onto a cover,
    across a cut, or onto a person who took the place."""
    t = rf.t
    raw = j.body["mask"]
    box = j.body.get("box")
    if box is None or STEADY_R < 1:
        return raw
    # it does not depend on the sliders: kept with the frame's other masks (a slider being dragged asks for it again
    # and again, and the motion of four neighbours is not measured each time)
    key = (t, j.pid, "bskin+", "")
    tok = _body_tok(tracker, st, j.p, t, STEADY_R, j.body.get("key"))
    got = _cache_look(cache, key, tok)
    if got is not _MISS:
        return got["pm"]
    out = BS.pack_mask(_steady_bskin_make(cut, tracker, st, rf, j, cache, BS.unpack_mask(raw), box))
    if out is None:
        out = raw
    if cache is not None and len(cache) > 0:
        _cache_put(cache, key, dict(maps={"m": out["m"]}, thumb=None, pm=out), tok)
    return out


def _body_neighbours(cut, tracker, st, rf: RetouchFrame, j, cache, both: bool = True) -> list:
    """The frames round rf.t that can say something about job j's body on this frame: [(weight, frame, that frame's
    job of the same person or None, the motion of this frame onto it)], nearest first. Same shot, the person there.
    both: a distance counts only with both of its frames (the masks: one side alone pulls an edge its way); else
    whichever are there (the spots: at a shot's first and last frames one side is better than none). Measured once
    for a frame and job (the mask and the spots ask for the same)."""
    memo = rf.__dict__.setdefault("_bnb", {})
    key = (j.pid, both)
    if key in memo:
        return memo[key]
    t = rf.t
    px = tracker.proxy
    N = st.final.shape[1]
    box = (j.body or {}).get("box")
    out = []
    memo[key] = out
    if box is None:
        return out
    full = memo.get((j.pid, False)) if both else None

    def usable(s):
        return 0 <= s < N and bool(st.present[j.p, s]) and st.connected(s, t)
    for d in range(1, STEADY_R + 1):
        ok = [s_ for s_ in (t - d, t + d) if usable(s_)]
        if both and len(ok) < 2:
            break
        w = float(np.exp(-0.5 * (d / STEADY_SIGMA) ** 2))
        got = []
        for s_ in ok:
            hit = next((e for e in (full or []) if e[1] == s_), None)
            if hit is not None:
                got.append(hit)
                continue
            rs = _raw_cached(cut, tracker, s_, cache)
            js = next((x for x in rs.jobs if x.pid == j.pid), None) if rs is not None else None
            mo = _body_motion(tracker, j, t, s_, box, (js.body or {}).get("box") if js is not None else None)
            if mo is None:
                if both:
                    got = None
                    break
                continue
            got.append((w, s_, js, mo))
        if got is None:
            break
        out += got
    return out


BFLOW_LRU = 10          # pairs of frames a person's motion is kept for (a frame asks for four: two each side)
import threading as _threading_mod
_BFLOW_LOCK = _threading_mod.Lock()


def _body_motion(tracker, j, t: int, s: int, box_t, box_s) -> Optional[dict]:
    """The motion of person j's piece of frame t onto frame s (bodyskin.motion_pair). A pair of frames is measured
    once, both ways (each way checks the other): frame s asks for the other way when its turn comes. Kept on the
    tracker beside the frames of _raw_cached and dropped with them."""
    from collections import OrderedDict
    lru = tracker.__dict__.get("_bflow")
    sig = tracker.__dict__.get("_steady_sig")
    if lru is None or tracker.__dict__.get("_bflow_sig") != sig:
        lru = tracker.__dict__["_bflow"] = OrderedDict()
        tracker.__dict__["_bflow_sig"] = sig
    lo, hi = (t, s) if t < s else (s, t)
    key = (j.pid, lo, hi)
    tok = _motion_tok(tracker, lo, hi)
    with _BFLOW_LOCK:
        got = lru.get(key)
        if got is not None and got[0] != tok:
            got = None                              # (measured with other owners: a tracking update since)
        if got is not None:
            lru.move_to_end(key)
    if got is None:
        px = tracker.proxy
        size = (px.w, px.h)
        try:
            w_t = BS.ownership(tracker, t, j.p, size, others=False)[0]
            w_s = BS.ownership(tracker, s, j.p, size, others=False)[0]
        except Exception:
            w_t = w_s = None
        with _tm("body.motion"):
            a, b = BS.motion_pair(_gray(px, t), _gray(px, s), box_t, box_s, w_t, w_s)
        got = (tok,) + ((a, b) if t < s else (b, a))
        with _BFLOW_LOCK:
            lru[key] = got
            lru.move_to_end(key)
            n = BFLOW_LRU * max(1, len({k[0] for k in lru}))
            while len(lru) > n:
                lru.popitem(last=False)
    return got[1] if t < s else got[2]


def _motion_tok(tracker, lo: int, hi: int) -> tuple:
    """What a body's motion between two frames was measured with besides the pictures: the owners of both frames'
    pixels, which the tracks of those frames give (bodyskin.track_token)."""
    st = tracker.store
    return (BS.track_token(st, lo, lo), BS.track_token(st, hi, hi))


MOTION_PAIRS = 4        # motions of the bodies of a frame measured side by side (1: each when it is asked for, one after
                        # the other: 0.07 to 0.12 s a pair, two new pairs a person and frame: j2799)


def _body_motions_ahead(cut, tracker, st, rf: RetouchFrame, cache) -> None:
    """The motions the steadying of this frame's bodies will ask for (_body_neighbours), measured side by side and
    kept where _body_motion finds them. What each needs of the tracker (the frames, the owners) is fetched here,
    one after the other; the measuring itself touches nothing shared."""
    if MOTION_PAIRS <= 1 or STEADY_R < 1:
        return
    from collections import OrderedDict
    t = rf.t
    px = tracker.proxy
    N = st.final.shape[1]
    todo = []
    for j in rf.jobs:
        box = (j.body or {}).get("box") if j.body else None
        if box is None or j.body.get("mask") is None:
            continue
        # (a frame whose steadied area and spots are kept asks for no motion at all)
        tok = _body_tok(tracker, st, j.p, t, STEADY_R, j.body.get("key"))
        if _cache_look(cache, (t, j.pid, "bskin+", ""), tok) is not _MISS and \
                (getattr(j, "bdet", None) is None or _cache_look(cache, (t, j.pid, "bdet+", f"{j.body_size:.3f}"), tok) is not _MISS):
            continue
        for d in range(1, STEADY_R + 1):
            for s_ in (t - d, t + d):
                if not (0 <= s_ < N and bool(st.present[j.p, s_]) and st.connected(s_, t)):
                    continue
                rs = _raw_cached(cut, tracker, s_, cache)       # (this may start the motions' table over)
                lru = tracker.__dict__.get("_bflow")
                key = (j.pid, min(t, s_), max(t, s_))
                with _BFLOW_LOCK:
                    known = lru is not None and tracker.__dict__.get("_bflow_sig") == tracker.__dict__.get("_steady_sig") \
                        and key in lru and lru[key][0] == _motion_tok(tracker, key[1], key[2])
                if known or any(e[0] == key for e in todo):
                    continue
                js = next((x for x in rs.jobs if x.pid == j.pid), None) if rs is not None else None
                todo.append((key, j, s_, box, (js.body or {}).get("box") if (js is not None and js.body) else None))
    if len(todo) < 2:
        return
    size = (px.w, px.h)
    grays, owns = {}, {}
    for _key, j, s_, _b, _bs in todo:
        for f in (t, s_):
            if f not in grays:
                grays[f] = _gray(px, f)
            if (j.p, f) not in owns:
                try:
                    owns[(j.p, f)] = BS.ownership(tracker, f, j.p, size, others=False)[0]
                except Exception:
                    owns[(j.p, f)] = None

    def one(e):
        _key, j, s_, box, box_s = e
        with _tm("body.motion"):
            return BS.motion_pair(grays[t], grays[s_], box, box_s, owns[(j.p, t)], owns[(j.p, s_)])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(MOTION_PAIRS, len(todo))) as ex:
        got = list(ex.map(one, todo))
    sig = tracker.__dict__.get("_steady_sig")
    lru = tracker.__dict__.get("_bflow")
    if lru is None or tracker.__dict__.get("_bflow_sig") != sig:
        lru = tracker.__dict__["_bflow"] = OrderedDict()
        tracker.__dict__["_bflow_sig"] = sig
    with _BFLOW_LOCK:
        for (key, _j, s_, _b, _bs), (a, b) in zip(todo, got):
            lru[key] = (_motion_tok(tracker, key[1], key[2]),) + ((a, b) if t < s_ else (b, a))
            lru.move_to_end(key)
        n = BFLOW_LRU * max(1, len({k[0] for k in lru}))
        while len(lru) > n:
            lru.popitem(last=False)


def _steady_bdet(cut, tracker, st, rf: RetouchFrame, j, cache) -> dict:
    """The body's spots of job j held through time (bodyspots.fuse), kept with the frame's masks: they do not
    depend on the sliders' strengths."""
    t = rf.t
    px = tracker.proxy
    own = j.bdet
    if STEADY_R < 1 or not j.body:
        return own
    key = (t, j.pid, "bdet+", f"{j.body_size:.3f}")
    tok = _body_tok(tracker, st, j.p, t, STEADY_R, j.body.get("key"))
    got = _cache_look(cache, key, tok)
    if got is not _MISS:
        return got
    nb = _body_neighbours(cut, tracker, st, rf, j, cache, both=False)

    def where_on(s_, js):
        """A place of this frame on frame s_ by the body part it lies on, with that frame's own skin area there."""
        if js is None or not js.body:
            return None
        box = {}

        def where(x, y):
            q = BS.carry_point(st, j.p, t, s_, (x, y))
            if q is None:
                return None
            if "m" not in box:
                box["m"] = BS.unpack_mask(js.body.get("mask"))
            ms = box["m"]
            if ms is None:
                return None
            u, v = int(round(q[0] * px.sx)), int(round(q[1] * px.sy))
            vis = float(ms[v, u]) if (0 <= v < ms.shape[0] and 0 <= u < ms.shape[1]) else 0.0
            return q[0], q[1], vis
        return where
    others = [(w, getattr(js, "bdet", None) if js is not None else BP.empty(own["scale"]), mo, where_on(s_, js))
              for w, s_, js, mo in nb]
    out = BP.fuse(own, others, float(j.body["ref"]), px.sx, px.sy)
    if cache is not None and len(cache) > 0:
        _cache_put(cache, key, out, tok)
    return out


STEADY_PIECE = True     # the body's area is steadied on the piece the person and their neighbours' pieces take (False:
                        # every map of it the whole picture's, 1.23's first build)


def _steady_bskin_make(cut, tracker, st, rf: RetouchFrame, j, cache, own: np.ndarray, box) -> np.ndarray:
    shp = own.shape
    nb = _body_neighbours(cut, tracker, st, rf, j, cache, both=True)
    if len(nb) < 2:
        return own
    # the piece of the picture anything can happen on: this frame's own area and the pieces the neighbours' motion
    # was measured on (outside them a neighbour says what this frame says, and this frame says nothing)
    wx0, wy0, wx1, wy1 = 0, 0, shp[1], shp[0]
    if STEADY_PIECE:
        r_ = _roi(own, 0)
        bx = [mo["box"] for _w, _s, _js, mo in nb] + ([(r_[2], r_[0], r_[3], r_[1])] if r_ is not None else [])
        wx0, wy0 = max(0, min(int(b_[0]) for b_ in bx)), max(0, min(int(b_[1]) for b_ in bx))
        wx1, wy1 = min(shp[1], max(int(b_[2]) for b_ in bx)), min(shp[0], max(int(b_[3]) for b_ in bx))
        if wx1 <= wx0 or wy1 <= wy0:
            return own
    win = (wx0, wy0, wx1, wy1)
    own_w = own[wy0:wy1, wx0:wx1]
    frames = [(1.0, own_w)]
    for w, _s, js, mo in nb:
        ms = BS.unpack_mask(js.body.get("mask")) if (js is not None and js.body) else None
        carried, conf = BS.carry(mo, ms if (ms is not None and ms.shape == shp) else np.zeros(shp, np.float32), shp, win)
        # where the neighbour's picture is not this one, it says what this frame says
        frames.append((w, conf * carried + (1.0 - conf) * own_w))
    any_ = np.zeros(own_w.shape, bool)
    for _, m in frames:
        any_ |= m > 0.004
    ys, xs = np.nonzero(any_.any(1))[0], np.nonzero(any_.any(0))[0]
    if not len(ys) or not len(xs):
        return own
    y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
    stk = np.stack([m[y0:y1, x0:x1] for _, m in frames])
    med = np.median(stk, axis=0)
    stk = np.clip(stk, med - STEADY_WIN, med + STEADY_WIN)
    wv = np.array([w for w, _ in frames], np.float32)[:, None, None]
    avg = (stk * wv).sum(0) / float(wv.sum())
    o_ = own_w[y0:y1, x0:x1]
    ref_px = float((j.body or {}).get("ref", 0.0)) * tracker.proxy.sx
    near = np.clip(cv2.GaussianBlur(o_, (0, 0), max(1.0, 0.02 * ref_px)) * BODY_STEADY_HOLD, 0, 1)
    # what the frames round it add comes only beside this frame's own area, and never onto what this frame itself
    # rules out: something that lies over the skin here (a sleeve, hair, a prop, another person) is not retouched
    # because the skin under it was seen a frame ago
    allow = BS.unpack_allow((j.body or {}).get("allow"))
    if allow is not None and allow.shape == shp:
        near = near * allow[wy0 + y0:wy0 + y1, wx0 + x0:wx0 + x1]
    else:
        near = near * 0.0
    out = own.copy()
    out[wy0 + y0:wy0 + y1, wx0 + x0:wx0 + x1] = o_ + (avg - o_).clip(None, 0) + (avg - o_).clip(0, None) * near
    return out


def person_masks(cut, tracker, t: int, pid: int) -> Optional[RetouchFrame]:
    """The selected person's skin area for the K overlay, also before any skin slider was moved (with the
    person's own region and scope settings), so the area can be checked before retouching."""
    return _prepare_raw(cut, tracker, t, None, only=pid)


PARSE_NOW = True          # a face the analysis kept no parser maps for is parsed when its frame is retouched
PARSE_NOW_MIN = 60.0      # proxy px of face width from which that is done
_FPARSER = [None]
_FP_COOL = [0.0]          # out of GPU memory: no parse-now until then (time.time())
import threading as _threading
import time as _time
_FPLOCK = _threading.Lock()


def _drop_parser() -> None:
    """GPU memory is short: the parser is made again the next time it is needed."""
    if _FPARSER[0]:
        _FPARSER[0] = None


try:
    from ..track import models as _M
    _M.on_low_gpu_memory(_drop_parser)
except Exception:
    pass


def _parse_now(rgb_u8: np.ndarray, lm: np.ndarray) -> Optional[dict]:
    """The face layer's maps for one face, made on the spot (v3). Without them only the colour model says what is
    skin, and a fringe, a pale collar or bleached hair pass for it (cut 059, the person on the right)."""
    try:
        if not np.isfinite(lm[:, :2]).all() or float(np.hypot(*(lm[16, :2] - lm[0, :2]))) < PARSE_NOW_MIN:
            return None
        from ..track import faceparse as FP
        from ..track import facelayer as FL
        if _FP_COOL[0] > _time.time():
            return None
        with _FPLOCK:                           # frames are prepared on several threads: one parser, one call at a time
            if _FPARSER[0] is None:
                _FPARSER[0] = FP.make_parser() if FP.ready() else False
            if not _FPARSER[0]:
                return None
            r = _FPARSER[0].parse(rgb_u8, np.asarray(lm, np.float32))
        if r is None:
            return None
        shape = rgb_u8.shape[:2]
        cover = FP.to_image(np.ones((FP.KEEP, FP.KEEP), np.float32), r["M"], shape)
        rel = FL._reliability(r["skin"], FL._crop_lm(np.asarray(lm, np.float32), r["M"]))
        return dict(tex=None, skin=FP.to_image(r["skin"], r["M"], shape), neck=FP.to_image(r["neck"], r["M"], shape),
                    cover=cover, trust=float(np.clip((rel - 0.35) / 0.25, 0, 1)))
    except Exception as e_:
        from ..track import models as M_
        if M_.is_oom(e_):
            # short of GPU memory (an analysis or another program): not for good, again in a while
            print("parse-now paused (GPU memory):", repr(e_)[:200], flush=True)
            _FPARSER[0] = None
            _FP_COOL[0] = _time.time() + 30.0
            return None
        if _FPARSER[0] is not False:
            print("parse-now off:", repr(e_)[:200], flush=True)
        _FPARSER[0] = False
        return None


DOUBLE_DIST = 0.3     # face centres closer than this share of the face width: one face held by two tracks


# (11/28, LNGSHOT BEEP BEEP c023 f2: one person held by two tracks for the cut's first four frames. The face finder's face of a frame goes to one of
# the two, the other's landmarks are carried there from the frames beside it (their score 0); the face itself stays with the track the person's matte
# gives it to. On f2 that was the track with the carried landmarks, their jaw 0.035 of the face width inside the real one: a band of the jaw fell
# out of the face's skin, was taken for neck, and the neck's tone darkened it by 8 levels for that frame.) A face held by two tracks takes, on each
# frame, the landmarks that were found on it: where this track's score is DOUBLE_SURER[0] or less and the other's [1] or more, the other's, when
# the two jaw lines lie [2] of the face width or more apart (carried landmarks that sit where the found ones do are left: c003's, 0.01 to 0.03
# apart on faces 90 px wide) and no more than [3] (c022 f11: two tracks whose faces lay 0.22 apart are two faces crossing, not one). None = off.
DOUBLE_SURER = (0.1, 0.5, 0.03, 0.10)


def _double_face(st, p: int, t: int) -> Optional[np.ndarray]:
    """The landmarks (68, 3) of another track that holds person p's face on frame t (_same_face) and found it there, when p's own were only carried to
    the frame (DOUBLE_SURER); None otherwise."""
    if DOUBLE_SURER is None or not getattr(st, "has_face", False):
        return None
    F = st.face
    if not np.isfinite(F[p, t, :, :2]).all():
        return None
    lo, hi, apart, far = (float(x_) for x_ in DOUBLE_SURER)
    if not float(np.nan_to_num(F[p, t, :, 2]).mean()) <= lo:
        return None
    best, bs = None, hi
    for q in np.nonzero(st.present[:, t])[0]:
        q = int(q)
        if q == int(p) or not _same_face(st, t, int(p), q):
            continue
        sq = float(np.nan_to_num(F[q, t, :, 2]).mean())
        if sq >= bs:
            best, bs = q, sq
    if best is None:
        return None
    d = F[best, t, :17, :2] - F[p, t, :17, :2]
    wf = float(np.hypot(*(F[p, t, 16, :2] - F[p, t, 0, :2])))
    if wf <= 0 or not (apart * wf <= float(np.hypot(d[:, 0], d[:, 1]).mean()) <= far * wf):
        return None
    return F[best, t]


def _same_face(st, t: int, a: int, b: int) -> bool:
    """Tracks a and b hold one face on frame t: both have landmarks there, of about one size (within 1.6 times), their centres within DOUBLE_DIST of
    the face width (the test _double_faces goes by)."""
    F = getattr(st, "face", None)
    if F is None or not getattr(st, "has_face", True):
        return False
    Fa, Fb = F[a, t, :, :2], F[b, t, :, :2]
    if not (np.isfinite(Fa).all() and np.isfinite(Fb).all()):
        return False
    wa, wb = float(np.hypot(*(Fa[16] - Fa[0]))), float(np.hypot(*(Fb[16] - Fb[0])))
    if min(wa, wb) <= 0 or max(wa, wb) / min(wa, wb) > 1.6:
        return False
    return float(np.hypot(*(Fa.mean(0) - Fb.mean(0)))) <= DOUBLE_DIST * max(wa, wb)


def _double_faces(st, tracker, t: int) -> set:
    """Tracks whose face on frame t is another track's face: one person taken for two (lngshot cut 005: a girl
    holding a magazine up to her eyes became one track for her head and one for the magazine and her hands, both
    with her face). Retouched twice, and the second one's mask spread over the magazine (the first track's pixels).
    The face stays with the track the person matte gives it to (then the surer face); the other loses it."""
    if st is None or not getattr(st, "has_face", False):
        return set()
    ids = [p for p in np.nonzero(st.present[:, t])[0] if np.isfinite(st.face[p, t, :, :2]).all()]
    if len(ids) < 2:
        return set()
    geo = {}
    for p in ids:
        F = st.face[p, t, :, :2]
        geo[p] = (F.mean(0), float(np.hypot(*(F[16] - F[0]))))
    lab = None
    try:
        lab = tracker.labels(t)
    except Exception:
        lab = None

    def owns(p):
        if lab is None:
            return 0
        c_ = geo[p][0]
        x = int(c_[0] * lab.shape[1] / max(1.0, float(tracker.cut.info.width)))
        y = int(c_[1] * lab.shape[0] / max(1.0, float(tracker.cut.info.height)))
        return int(0 <= x < lab.shape[1] and 0 <= y < lab.shape[0] and int(lab[y, x]) == p)

    out = set()
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if a in out or b in out:
                continue
            (ca, wa), (cb, wb) = geo[a], geo[b]
            if min(wa, wb) <= 0 or max(wa, wb) / min(wa, wb) > 1.6:
                continue
            if float(np.hypot(*(ca - cb))) > DOUBLE_DIST * max(wa, wb):
                continue
            ka = (owns(a), float(st.face_vis[a, t]))
            kb = (owns(b), float(st.face_vis[b, t]))
            out.add(b if ka >= kb else a)
    return out


def _nbytes(m) -> int:
    """Memory of a cached mask, or of a frame's score maps (a dict of them)."""
    if isinstance(m, dict):
        return int(sum(int(getattr(x, "nbytes", 0)) for x in m.get("maps", {}).values()) + int(getattr(m.get("thumb"), "nbytes", 0)))
    return int(getattr(m, "nbytes", 0))


_CACHE_OWN = ("__bytes__", "__tok__", "__new__")     # a frame cache's own entries: its byte count, what its kept
                                                    # entries were made from, and that it was just started over
_MISS = object()
_CACHE_LOCK = threading.RLock()                     # the people of a frame are prepared side by side (PREP_THREADS): the frame
                                                    # cache's book-keeping (its byte count, its tokens, what it lets go of) is
                                                    # changed by one of them at a time


def _cache_look(cache: Optional[dict], key, tok=None):
    """What a frame cache keeps under key, or _MISS. tok: what the entry must have been made from (_body_tok): one
    made from something else is not there."""
    if cache is None:
        return _MISS
    with _CACHE_LOCK:
        if key not in cache:
            return _MISS
        if tok is not None and (cache.get("__tok__") or {}).get(key) != tok:
            return _MISS
        return cache[key]


def _cache_put(cache: Optional[dict], key, m, tok=None) -> None:
    """m kept under key in a frame cache (prepare's), within its memory. tok: what it was made from, kept with it
    (an entry with one outlives a tracking update: kept_over_tracks)."""
    if cache is None:
        return
    with _CACHE_LOCK:
        nb = cache.get("__bytes__", 0)
        toks = cache.get("__tok__")
        if key in cache:                                # made again (the tracks changed where it reaches): in its place
            nb -= _nbytes(cache.pop(key))
            if toks:
                toks.pop(key, None)
        cache[key] = m
        if tok is not None:
            if toks is None:
                toks = cache["__tok__"] = {}
            toks[key] = tok
        # bounded by memory, not by count: at a 1920 proxy every mask is 8 MB, and 400 of them took
        # over 3 GB in the preview
        nb += _nbytes(m)
        n = len(cache) - sum(1 for k_ in _CACHE_OWN if k_ in cache)
        while (n > 400 or nb > CACHE_BYTES) and n > 1:
            k0 = next(k_ for k_ in cache if k_ not in _CACHE_OWN)
            nb -= _nbytes(cache.pop(k0))
            if toks:
                toks.pop(k0, None)
            n -= 1
        cache["__bytes__"] = max(0, nb)


def kept_over_tracks(cache: Optional[dict]) -> dict:
    """The frame cache to go on with after the tracks changed (a joint moved, a person swapped, a range solved
    again): a new one holding only the entries that were kept with what they were made from, the bodies' areas and
    spots. Whether each is still good its next use says (_body_tok: the tracks of the frames it reaches, as they
    are then), so a tracking update makes the body's maps again on the frames it reaches and nowhere else
    (instruction 2026-11-20 §2). Everything else is made again, as it was with an empty cache."""
    out: dict = {}
    try:
        toks = list(((cache or {}).get("__tok__") or {}).items())
        kept = {}
        nb = 0
        for k_, tk in toks:
            m = cache.get(k_, _MISS)
            if m is _MISS:
                continue
            out[k_] = m
            kept[k_] = tk
            nb += _nbytes(m)
        if out:
            out["__tok__"] = kept
            out["__bytes__"] = nb
            out["__new__"] = True
    except Exception:
        return {}
    return out


def _body_tok(tracker, st, p: int, t: int, reach: int = 0, extra=None) -> tuple:
    """What a body's area and spots of person p (store index) on frame t were made from besides the picture, short
    enough to compare at every use: what the tracks say of the frames they read (bodyskin.track_token: the frames
    round t that the body's size is taken over; reach: and the frames either side a steadied one is made from), and
    the colour of the person's face in this shot that the area starts from."""
    r = BS.REF_FRAMES + int(reach)
    mt = 0
    try:
        m = SK.model_for(tracker, p)
        if m is not None:
            import zlib
            mt = zlib.crc32(np.concatenate([np.asarray(x, np.float64).ravel() for x in m]).tobytes())
    except Exception:
        mt = -1
    return (BS.track_token(st, t - r, t + r), mt, extra)


MASK_THREADS: Optional[int] = None   # None (1.26.3): by the computer and the people of the frame (core.perf.mask_threads; CONTOUR_MASK_THREADS
                                     # overrides); a number: that (0 / 1: one after the other, as before 1.26.3)
# MASK_THREADS > 1: the masks of ONE person are made side by side as well (the tone, skin, blemish, under-eye, nasolabial, mouth-line and neck masks and
# the body's area: each is made from the frame's shared maps and writes nothing shared, so they come out as one after the other gives). A person's
# masks one after the other were 5 s a frame whatever the number of people: the floor of a render's speed. 0 / 1: one after the other, as ever. Not
# used while the armpit stage is on (its skin is laid into the shared map by the skin mask).
PREP_THREADS: Optional[int] = None   # None (1.26.3): by the computer's memory and cores (core.perf.prep_threads: 4 with 28 GB or more, 2 with 20, else 1;
                           # CONTOUR_PREP_THREADS overrides). A number: that. (The same result, one after the other or side by side: tests/test_prepare_threads.)
                           # people of one frame whose masks are made side by side (_prepare_raw: the face's maps and masks, the body's area, the
                           # spots: each person's own, from the picture and the tracks). 1: one after the other, as ever. A batch sets it where the
                           # computer has cores to spare: the masks of one picture were the one thing a render did on a single core (j2815)
BDET_PEOPLE = 4            # people of one frame whose body spots are looked for side by side, each on their own piece
                           # of the original (looking is most of what a frame of an export costs once the areas are
                           # made on the people's own pieces: 0.3 to 1 s a person, one after the other: j2796).
                           # 1: one after the other, as 1.23's first build


def _prep_n() -> int:
    """PREP_THREADS as it applies now (None: by the computer)."""
    if PREP_THREADS is not None:
        return max(1, int(PREP_THREADS))
    from ..core import perf as _PF
    return _PF.prep_threads()


def _mask_n(people: int) -> int:
    """MASK_THREADS as it applies to a frame of this many people (None: by the computer)."""
    if MASK_THREADS is not None:
        return int(MASK_THREADS)
    from ..core import perf as _PF
    return _PF.mask_threads(people)


def _bdet_people(cut, px, t: int, later: list, cache: Optional[dict]) -> None:
    """The body spots of the jobs in later [(job, cache key, the frame's picture, what they are made from)]: found,
    set on the jobs and kept.
    Several people: side by side (the same lists, in the people's order: each looks at their own pixels)."""
    failed = object()

    def one(e):
        try:
            with _tm("body.spots"):
                return _bdet_raw(cut, px, t, e[0], e[2])
        except Exception:
            import traceback
            traceback.print_exc()
            return failed
    if len(later) > 1:
        if DET_SRC:
            try:                                    # (the piece reader is made once, before the threads ask for it)
                from ..core import frames as FRM
                from ..warp.render import _vs_for
                FRM.source_crops(px, vs=_vs_for(cut))
            except Exception:
                pass
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(BDET_PEOPLE, len(later))) as ex:
            got = list(ex.map(one, later))
    else:
        got = [one(later[0])]
    for (job, key, _rgb, tok), d in zip(later, got):
        if d is failed:
            continue
        job.bdet = d
        _cache_put(cache, key, d, tok)


def _prime(tracker, st, px, t: int, people) -> None:
    """What the people of a frame all ask the tracker for, asked once, here, before they are made side by side (PREP_THREADS): the frame's owners, its
    picture and matte and clothing map, the face layer, the colour model of each person present. What the tracker makes on its first ask is then made
    once, by this thread, and the people only find it. Nothing here changes what anybody gets: the same asks, made a moment earlier."""
    def ask(fn):
        try:
            fn()
        except Exception:
            pass
    ask(lambda: tracker.labels(t))
    ask(lambda: tracker.matte.get(t))
    ask(lambda: px.frame(t))
    ask(lambda: _prime_face_layer(tracker))
    ask(lambda: _prime_cloth(tracker, t))
    for q in people:
        try:
            if st.has(q.id) and st.present[st.index(q.id), t]:
                SK.model_for(tracker, st.index(q.id))
        except Exception:
            pass


def _prime_face_layer(tracker) -> None:
    from ..track import facelayer as FL
    FL.load(tracker)


def _prime_cloth(tracker, t: int) -> None:
    from ..track import skincloth as SC
    SC.get(tracker, t)


def _prepare_raw(cut, tracker, t: int, cache: Optional[dict] = None, only: Optional[int] = None) -> Optional[RetouchFrame]:
    """One frame's masks on their own (see prepare). only: just this person, skin shown even at 0."""
    st = tracker.store
    if st is None:
        return None
    px = tracker.proxy
    jobs = []
    bdet_later = []                 # (job, cache key, the frame's picture): body spots still to be looked for
    people = cut.targets() if only is None else [q for q in cut.persons if q.id == only]
    doubles = _double_faces(st, tracker, t)

    def one_person(person):
        with _tm("raw.person"):
            return one_person_(person)

    def one_person_(person):
        """One person's job of this frame: (the job or None, [(job, cache key, the frame's picture, what it is made from): body spots still to be
        looked for]). A person's masks are made from the picture, the tracks and the caches (kept under the person's own keys) and from nothing
        another person makes, so the people of a frame can be made side by side (PREP_THREADS)."""
        bdet_here = []
        if not st.has(person.id):
            return None, bdet_here
        p = st.index(person.id)
        if PART_FREE is not None and PART_MASKS is not None and only is None \
                and not (st.present[p, t] and st.has_face and np.isfinite(st.face[p, t, :, :2]).all()):
            try:
                jf_ = _free_job(cut, tracker, person, p, t, px)      # (PART_FREE) a face the part layer found where the tracker has none
            except Exception:
                import traceback
                traceback.print_exc()
                jf_ = None
            if jf_ is not None:
                return jf_, bdet_here
        if not st.present[p, t]:
            return None, bdet_here
        pp = cut.params_for(person.id)
        v = {k: pp.amount(k, t) / 100.0 for k in RETOUCH_KEYS}
        _knee_off(v)
        fg_ = 1.0
        if only is not None:
            v["skin"] = max(v["skin"], 0.5)
        elif FOCUS_GATE is not None and st.has_face:
            # a person out of focus is not worked on (FOCUS_GATE); the retouch comes in again with the focus
            fg_ = _focus_w(tracker, st, p, t, px)
            if fg_ < 0.999:
                # (12/07) below 0.01 the face keys go to 0, but the job is kept while a body / knee / leg key is on: dropping the whole job took the
                # body's retouch off with the face's and put it back with the focus (보정 들어갔다 풀렸다); with none on, the check below drops it
                fg_ = 0.0 if fg_ <= 0.01 else fg_
                v = _focus_scale(v, fg_)
        if FACE_RAMP > 0 and only is None and st.has_face and fg_ > 0.0:
            rw_ = _face_ramp(st, p, t, int(FACE_RAMP))
            if rw_ < 0.999:
                v = _focus_scale(v, rw_)          # (FACE_RAMP) the face's keys only; the takeback at the end uses focus_w too
                fg_ = fg_ * rw_
        if not any(abs(x) > 1e-4 for x in v.values()):
            return None, bdet_here
        face = None
        fw = 0.0
        fw_doubt = False
        filled_ = False
        bridge_ = _face_bridge(st, p, t, FACE_GAP_BRIDGE) if (FACE_GAP_BRIDGE > 0 and p not in doubles) else None
        if st.has_face and np.isfinite(st.face[p, t, :, :2]).all() and p not in doubles:
            face = st.face[p, t]
            if DOUBLE_SURER is not None:
                try:
                    fd_ = _double_face(st, p, t)      # (DOUBLE_SURER) the landmarks found on this frame, by the other track of this face
                    if fd_ is not None:
                        face = fd_
                except Exception:
                    pass
            if FACE_SIZE_OUTLIER is not None:
                try:
                    fo_ = _face_size_outlier(st, p, t)       # (FACE_SIZE_OUTLIER) a face shrunk or blown up on this one frame
                    if fo_ is not None:
                        face = fo_
                except Exception:
                    pass
            # face visibility as a strength: full strength once the face is reasonably sure, so the retouch does
            # not breathe with small confidence changes (a zoom, a turn); it still fades out where the face is
            # really doubtful (heavily covered, carried by motion alone for many frames)
            fw = float(np.clip((float(st.face_vis[p, t]) - VIS_LO) / (VIS_FULL - VIS_LO), 0.0, 1.0))
            if bridge_ is not None and fw < bridge_[1] - 0.25:
                fw = bridge_[1]                     # (FACE_GAP_BRIDGE) a dip of a frame or two between surer frames
            fw_doubt = fw < 1.0
            if fw < 1.0 and VIS_PARSE:
                # the tracker's visibility drops on the frames next to a cover (cut 086: a head passes in front, and
                # the two frames before it and the ones after it came out raw or half strength although the face is
                # in plain view). The face parser looks at the frame itself: where it is sure of this face's skin
                # over a good part of the outline, the face is visible
                fw = max(fw, _parse_visible(tracker, person.id, t, face, px))
        elif bridge_ is not None and bridge_[1] > 0.0:
            # (FACE_GAP_BRIDGE) the landmarks lost for a frame or two: from the frames round it
            face, fw = bridge_[0], bridge_[1]
            fw_doubt = fw < 1.0
        elif FACE_RAW_FILL is not None and st.has_face and p not in doubles:
            # (FACE_RAW_FILL) dropped by the tracker for a few frames while both face models see it where the frames round it have it
            fill_ = _face_raw_fill(st, p, t)
            if fill_ is not None:
                ws_ = []
                for u_ in fill_[1]:
                    w_u = float(np.clip((float(st.face_vis[p, u_]) - VIS_LO) / (VIS_FULL - VIS_LO), 0.0, 1.0))
                    if w_u < 1.0 and VIS_PARSE:
                        w_u = max(w_u, _parse_visible(tracker, person.id, u_, st.face[p, u_], px))
                    ws_.append(w_u)
                if min(ws_) > 0.0:
                    face, fw = fill_[0], min(ws_)
                    fw_doubt = fw < 1.0
                    filled_ = True
        sc = float(st.scale[p, t]) if np.isfinite(st.scale[p, t]) else 0.0
        job = Job(p, person.id, v, float(np.clip(pp.skin_detail / 100.0, 0, 1)), pp.skin_scope,
                  float(pp.grain_size), face, fw, sc,
                  blemish_size=float(np.clip(getattr(pp, "blemish_size", 50.0) / 100.0, 0, 1)),
                  body_keep=float(np.clip(getattr(pp, "body_detail", 60.0) / 100.0, 0, 1)),
                  body_size=float(np.clip(getattr(pp, "body_blemish_size", 40.0) / 100.0, 0, 1)))
        job.focus_w = float(fg_)
        if face is not None and TURN_STEADY > 0:
            try:
                job.turn = _turn_steady(st, p, t, TURN_STEADY)
            except Exception:
                job.turn = None
        if face is not None:
            try:
                job.slip = _face_slip(st, p, t)
            except Exception:
                job.slip = None
        fth = pp.feather_factor() if hasattr(pp, "feather_factor") else 1.5
        if face is not None:
            job.wf_src = float(np.hypot(*(face[16, :2] - face[0, :2])))
            if FACE_SIZE_STEADY > 0:
                try:
                    job.wf_src = _face_size_steady(st, p, t, job.wf_src, int(FACE_SIZE_STEADY))
                except Exception:
                    import traceback
                    traceback.print_exc()
            if SHARP_ADAPT and getattr(SK, "TEX_FS", False) and v.get("skin", 0.0) > 1e-4:
                job.sharp_q = _sharp_q(tracker, st, p, t, px)
        shape = (px.h, px.w)
        lm = None
        if face is not None:
            lm = face.copy()
            lm[:, 0] *= px.sx
            lm[:, 1] *= px.sy
        state = {}
        # the person's shared maps are made once, by whoever asks first (MASK_THREADS: the makers ask side by side). A lock a map: a maker that needs
        # the frame's base maps alone does not wait for the body's regions or the painted lines being made (they take the base's lock inside their own,
        # never the other way round)
        slock = threading.RLock()       # base(), body_base()
        block_ = threading.RLock()      # body()
        plock_ = threading.RLock()      # paint()
        alock_ = threading.RLock()      # armpit(), armpit_fold()

        def body_base():
            with slock:
                return _body_base()

        def _body_base():
            """What the body's area needs of the frame: the picture and the face's colour model of it (none without
            a face). Not the face's own maps: a job with nothing but body values on never asks for them (they were
            0.6 to 0.9 s a person of a 2560 px picture, a quarter of an export's time: j2796). The same picture and
            the same model base() has when the face's values are on as well."""
            if "rgb" in state:
                return state
            if "bbase" not in state:
                rgb_ = np.asarray(px.frame(t))
                from ..track import facelayer as FL
                layer_ = FL.load(tracker)
                centre_ = layer_.colour(person.id, t) if (layer_ is not None and lm is not None) else None
                state["bbase"] = dict(rgb=rgb_, model=SK.frame_model_for(tracker, p, t, rgb_, lm, centre_))
            return state["bbase"]

        def base():
            with slock:
                return _base()

        def _base():
          with _tm("raw.base"):
            return _base_()

        def _base_():
            if "rgb" not in state:
                state["rgb"] = state["bbase"]["rgb"] if "bbase" in state else np.asarray(px.frame(t))
                state["rgbf"] = state["rgb"].astype(np.float32) / 255.0
                from ..track import facelayer as FL
                layer = FL.load(tracker)
                fmaps = layer.maps(person.id, t, shape) if (layer is not None and lm is not None) else None
                centre = layer.colour(person.id, t) if (layer is not None and lm is not None) else None
                if fmaps is None and lm is not None and PARSE_NOW:
                    fmaps = _parse_now(state["rgb"], lm)
                state["parse"] = fmaps
                state["model"] = SK.frame_model_for(tracker, p, t, state["rgb"], lm, centre)
                state["prob"], state["protect"] = SK.face_skin_and_protect(state["rgb"], state["model"], lm if fw > 0.3 else None,
                                                                          fmaps if fw > 0.3 else None)
                state["prob0"] = state["prob"]      # before the cover and the focus zone: what the skin mask starts from too
                if lm is not None:
                    # an arm, a leg or a hand in front of the face: skin coloured, but not this face's skin
                    try:
                        cv_ = limb_cover(st, t, lm, shape, px.sx, px.sy, p, fmaps)
                    except Exception:
                        cv_ = None
                    if cv_ is not None and fmaps is not None:
                        # the face parser leaves anything in front of the face out of its skin (CelebAMask-HQ
                        # marks occluders as background): where it is sure of face skin, no limb is in front.
                        # A cheek resting on a hand, a head lying on an arm put the limb's capsule over the
                        # whole face and the face lost its retouch (cut 095: 88 % of the skin gone)
                        # ... but the parser also calls a forearm across the face or fingers at the mouth skin
                        # (cuts 032, 033, 035). A limb in front hides part of the face; one that would hide most
                        # of a face whose landmarks are all found is a wrong limb, and only then the parser wins
                        sure = np.clip((fmaps["skin"] - 0.5) / 0.35, 0.0, 1.0) * float(fmaps.get("trust", 1.0))
                        sk_ = float(sure.sum())
                        hid = float((sure * cv_).sum()) / max(sk_, 1.0)
                        if sk_ > 50 and hid > LIMB_FALSE:
                            cv_ = (cv_ * (1.0 - sure)).astype(np.float32)
                        elif LIMB_PARSE_TRIM is not None and float(fmaps.get("trust", 0)) > 0:
                            lo_, hi_ = float(LIMB_PARSE_TRIM[0]), float(LIMB_PARSE_TRIM[1])
                            tr_ = np.clip((np.asarray(fmaps["skin"], np.float32) - lo_) / max(1e-6, hi_ - lo_), 0.0, 1.0) * float(fmaps.get("trust", 1.0))
                            cv_ = (cv_ * (1.0 - tr_)).astype(np.float32)
                    if cv_ is not None:
                        state["prob"] = state["prob"] * (1.0 - cv_)
                    state["cover"] = cv_
                state["alpha"] = SK.person_alpha(tracker, t, p, (px.w, px.h))
                if state["alpha"] is not None and lm is not None and fw > 0.5:
                    try:
                        state["alpha"] = face_owned(st, t, p, lm, state["alpha"], shape, px.sx, px.sy)
                    except Exception:
                        pass
                if MATTE_PARSE and state["alpha"] is not None and lm is not None and fw > 0.3 and fmaps is not None \
                        and float(fmaps.get("trust", 0)) > 0:
                    # the person's matte can miss its own face (cut 086, first frame: the matte gave the face to
                    # the head passing in front, a fifth of it was left). Inside the face's own outline, what the
                    # parser is sure is this face's skin belongs to the person
                    try:
                        own = SK.face_polygon(lm, SK.FOREHEAD_PARSED)
                        if own is not None:
                            oz = np.zeros(shape, np.uint8)
                            cv2.fillPoly(oz, [np.round(own).astype(np.int32)], 255)
                            Wo = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
                            oz = cv2.GaussianBlur(oz.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.02 * Wo))
                            sure = np.clip((fmaps["skin"].astype(np.float32) - 0.6) / 0.25, 0, 1) * float(fmaps["trust"])
                            state["alpha"] = np.maximum(state["alpha"], oz * sure).astype(np.float32)
                    except Exception:
                        pass
                fzd_ = 1.0 if FOCUS_ZONE_DOUBT is None else float(np.clip((float(FOCUS_ZONE_DOUBT[1]) - fw) / max(1e-6, float(FOCUS_ZONE_DOUBT[1]) - float(FOCUS_ZONE_DOUBT[0])), 0.0, 1.0))
                if FOCUS_ZONE and fw_doubt and lm is not None and fw > 0.3 and fzd_ > 0.0:
                    fz = _focus_zone(state["rgb"], lm)
                    if fz is not None and fzd_ < 1.0:
                        fz = (1.0 - (1.0 - fz) * fzd_).astype(np.float32)
                    if fz is not None:
                        state["prob"] = (state["prob"] * fz).astype(np.float32)
                        if state["alpha"] is not None:
                            state["alpha"] = (state["alpha"] * fz).astype(np.float32)
                        state["focus_zone"] = fz
            return state

        ahead = {}                      # (name, extra) -> a mask being made ahead on another thread (MASK_THREADS)

        def _get_now(name, fn, extra="", tok=None):
            key = (t, person.id, name, extra)
            got = _cache_look(cache, key, tok)
            if got is not _MISS:
                return got
            with _tm("raw.mask." + str(name)):
                m = fn()
            _cache_put(cache, key, m, tok)
            return m

        def get(name, fn, extra="", tok=None):
            f_ = ahead.pop((name, extra), None)
            if f_ is not None:
                return f_.result()          # (what it raised is raised here, where the mask is asked for)
            return _get_now(name, fn, extra, tok)

        from ..core.project import scope_set
        regions = scope_set(job.scope)

        arm_on = ARMPIT > 0 and (ARMPIT_PIDS is None or person.id in ARMPIT_PIDS)

        def body():
            with block_, _tm("raw.body"):
                return _body()

        def _body():
            """The chosen body regions of this person (neck, shoulders, arms, hands, legs), or None."""
            if not (regions - {"face"}):
                return None
            if "body" not in state:
                kpb, wdb = _steady_body(st, p, t)
                hd = None
                if getattr(st, "has_hands", False) and np.isfinite(st.hand[p, t][:, :2]).any():
                    hd = st.hand[p, t]
                nk = None
                if "neck" in regions and lm is not None:
                    b_ = base()
                    nk = neck_mask(lm, kpb, wdb, shape, px.sx, px.sy, b_["prob"], b_["alpha"], fth, b_["rgb"], None,
                                   b_.get("parse"), protect=b_.get("protect"))
                br = body_regions(regions, kpb, hd, shape, px.sx, px.sy, nk, fth)
                state["body"] = br
            return state["body"]

        def armpit():
            with alock_:
                return _armpit()

        def _armpit():
            """The armpit skin of this person on this frame (0..1), or None."""
            if not arm_on:
                return None
            if "armpit" not in state:
                state["armpit"] = None
                try:
                    kpa, _wa = _steady_body(st, p, t)
                    zinfo_ = []
                    zones = armpit_region(kpa, shape, px.sx, px.sy, parts=True, info=zinfo_)
                    # only the armpits that are open (ARMPIT_OPEN): the arm held away from the body. Closed, there is no fold to take out
                    wts_ = None
                    if zones and ARMPIT_OPEN is not None:
                        wts_ = armpit_open_weights(st, p, t, px.sx, px.sy, ARMPIT_OPEN, int(ARMPIT_OPEN_SPAN))
                    try:
                        import os as _os_dbg
                        if _os_dbg.environ.get("IWALY_ARMPIT_DEBUG"):
                            print("ARMPIT zones t=%d pid=%d: open weights %s, zones (side, centre, radius, shoulder width) %s" % (
                                t, int(person.id), None if wts_ is None else [round(x, 2) for x in wts_], [(i_[0], (round(i_[1][0]), round(i_[1][1])), round(i_[2]), round(i_[3])) for i_ in zinfo_]), flush=True)
                    except Exception:
                        pass
                    if zones and ARMPIT_LINE_HOLD > 1e-4:
                        # the hanging arms among the open ones: their own line is left as it is (ARMPIT_LINE_HOLD)
                        try:
                            job.arm_axes = armpit_hold_axes(st, p, t, px.sx, px.sy, zinfo_, wts_, int(ARMPIT_OPEN_SPAN)) or None
                        except Exception:
                            import traceback
                            traceback.print_exc()
                    if zones:
                        b_ = base()
                        ap = None
                        al_ = b_["alpha"]
                        try:
                            # people lying against each other: the matte hands this person's shoulder to the one
                            # beside (cut 055). Anybody's matte counts in the zone, other people's faces left out
                            ma_ = tracker.matte.get(t)
                            if ma_ is not None:
                                ma_ = cv2.resize(np.asarray(ma_).astype(np.float32) / 255.0, (px.w, px.h), interpolation=cv2.INTER_LINEAR)
                                oth = np.zeros(shape, np.uint8)
                                for q_ in np.nonzero(st.present[:, t])[0]:
                                    if q_ == p or not (st.has_face and np.isfinite(st.face[q_, t, :, :2]).all()):
                                        continue
                                    lq = st.face[q_, t].copy(); lq[:, 0] *= px.sx; lq[:, 1] *= px.sy
                                    pq = SK.face_polygon(lq, SK.FOREHEAD_PARSED)
                                    if pq is not None:
                                        cv2.fillPoly(oth, [np.round(pq).astype(np.int32)], 255)
                                        wq = float(np.hypot(*(lq[16, :2] - lq[0, :2])))
                                        kq = max(3, int(0.12 * wq) | 1)
                                        oth = cv2.dilate(oth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kq, kq)))
                                ma_ = ma_ * (1.0 - cv2.GaussianBlur(oth.astype(np.float32) / 255.0, (0, 0), 2.0))
                                al_ = ma_ if al_ is None else np.maximum(al_, ma_)
                        except Exception:
                            pass
                        for zi_, zone in enumerate(zones):
                            if wts_ is not None and (zi_ >= len(wts_) or wts_[zi_] <= 1e-3):
                                continue
                            a1 = armpit_skin(b_["rgb"], zone, al_, b_["prob"])
                            if a1 is not None:
                                if wts_ is not None:
                                    a1 = (a1 * np.float32(wts_[zi_])).astype(np.float32)
                                ap = a1 if ap is None else np.maximum(ap, a1)
                        if ap is not None:
                            state["armpit"] = (ap * float(min(1.0, ARMPIT))).astype(np.float32)
                            # a person whose face is not in the picture: the stage's size reference from its zone (source px)
                            try:
                                rs_ = [zi[2] for zi_i, zi in enumerate(zinfo_) if wts_ is None or wts_[zi[0]] > 1e-3]
                                if rs_ and px.sx > 0:
                                    job.wf_arm = float(ARMPIT_FACE_PER_RADIUS) * max(rs_) / float(px.sx)
                            except Exception:
                                pass
                except Exception:
                    import traceback
                    traceback.print_exc()
            return state["armpit"]

        def armpit_fold():
            with alock_:
                return _armpit_fold()

        def _armpit_fold():
            """The armpit skin the fold stage works on: armpit() without this person's hair and garments (ARMPIT_HAIR_REACH), or None."""
            ap0 = armpit()
            if ap0 is None:
                return None
            if "armpit_fold" not in state:
                state["armpit_fold"] = ap0
                try:
                    wfp_ = (float(job.wf_src) if job.wf_src > 0 else float(job.wf_arm)) * float(px.sx)
                    state["armpit_fold"] = _armpit_without_hair(ap0, tracker, t, p, base()["rgb"], shape, wfp_)
                except Exception:
                    import traceback
                    traceback.print_exc()
                if ARMPIT_HAND_GUARD > 1e-4:
                    try:
                        g_ = hand_guard(ARMPIT_HAND_GUARD, "hand_guard_arm")
                        af_ = state["armpit_fold"]
                        if g_ is not None and af_ is not None and tuple(af_.shape[:2]) == tuple(shape):
                            state["armpit_fold"] = _times_local(af_, g_[0], g_[1])
                    except Exception:
                        import traceback
                        traceback.print_exc()
            return state["armpit_fold"]

        tone_on = any(abs(v.get(k, 0)) > 1e-4 for k in ("skin_bright", "skin_warm", "skin_sat", "grain", "redness"))
        skin_on = v["skin"] > 1e-4
        skinx_on = v.get("blemish", 0) > 1e-4 or v.get("shine", 0) > 1e-4
        face_on = lm is not None and fw > 0.05
        neck_on = face_on and (v.get("neck_lines", 0) > 1e-4 or v.get("neck_bumps", 0) > 1e-4) \
            and not (filled_ and FACE_RAW_FILL_HOLD is not None)
        body_on = any(v.get(k_, 0) > 1e-4 for k_ in BODY_EFFECTS)
        sj = None
        if skin_on:
            sj = SK.SkinJob(p, float(np.clip(v["skin"], 0, 1)), job.keep, job.scope, face, fw, sc,
                            st.final[p, t, 0:5, :2].copy())
        kpn = wdn = None
        if neck_on:
            kpn, wdn = _steady_body(st, p, t)

        # ---- the makers of the masks: each reads the person's shared maps (base(), body(), paint()) and writes nothing shared (but the skin mask
        # with the armpit stage on), so they can be made one after the other or side by side (MASK_THREADS)
        def mk_tone():
            b = base()
            return tone_mask(lm, shape, b["prob"], b["alpha"], job.scope, fw, fth, body())

        def mk_skin():
            b = base()
            m_ = SK.skin_mask(sj, b["rgb"], px.sx, px.sy, b["alpha"], b["model"], b.get("parse"), body(),
                              b.get("cover"), prob0=b.get("prob0"))
            ap_ = armpit()
            if ap_ is not None:
                m_ = np.maximum(m_, ap_)
                # the steadied masks go by what this frame takes for skin: the armpit counts
                b["prob"] = np.maximum(b["prob"], ap_)
            return m_

        def mk_skinx():
            b = base()
            reg = tone_mask(lm, shape, b["prob"], b["alpha"], job.scope, fw, fth, body())
            if lm is not None:
                reg = reg * (1 - feature_exclusion(lm, shape))
            return np.clip(reg * np.clip(b["prob"] * 1.4, 0, 1), 0, 1)

        def paint():
            with plock_:
                if "paint" not in state:
                    b_p = base()
                    with _tm("raw.paint"):
                        state["paint"] = SK.paint_mask(b_p["rgb"], lm)
                return state["paint"]

        def pa():
            b = base()
            return b["prob"] * (b["alpha"] if b["alpha"] is not None else 1.0)

        def mk_dark():
            return under_eye_mask(lm, shape, pa(), fth)

        def mk_naso():
            m_ = _hg(_parse_off(_cover_off(wrinkle_masks(lm, shape, pa(), "naso", fth, 1.7 * NASO_WIDE_MUL, paint()), base().get("cover"), lm), base().get("parse"), lm))
            if NASO_NOSTRIL_HOLD > 1e-4 and lm is not None and np.isfinite(lm[31:36, :2]).all():
                # (11/24, INT_c006 f90: a face looking up shows its nostrils; the band's top ran round them and lifted them) the nostrils and the nose's base (31..35 and the
                # wings' outer points), grown by NASO_NOSTRIL_HOLD of the face width, are out of the band
                try:
                    wfm_ = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
                    kn_ = max(3, int(round(NASO_NOSTRIL_HOLD * wfm_)) * 2 + 1)
                    q_ = np.round(lm[[31, 32, 33, 34, 35], :2]).astype(np.int32)
                    loc_ = _soft_local(m_.shape, lambda c_, o_: cv2.fillConvexPoly(c_, cv2.convexHull(q_ - np.int32(o_)), 255), q_, kn_,
                                       max(1.0, 0.4 * NASO_NOSTRIL_HOLD * wfm_))
                    if loc_ is not None:
                        m_ = _times_local(m_, loc_[0], 1.0 - loc_[1])
                except Exception:
                    import traceback
                    traceback.print_exc()
            if NASO_SHADE_GUARD is not None and m_ is not None and lm is not None and np.isfinite(lm[[0, 16], :2]).all():
                # (the check of the 1128 files, c087 f34: a hand's shadow lay over the cheek and its edge beside the nasolabial band, and the band's
                # filler lifted a light stripe into the shadow for one frame) a fold's shade is narrow and a little darker than the skin round it; a
                # cast shadow is broad and far darker: where the band lies in one, it is left
                try:
                    r_ = _roi(m_, int(3 * NASO_SHADE_GUARD[2] * float(np.hypot(*(lm[16, :2] - lm[0, :2])))) + 4)
                    b_ = base()
                    if r_ is not None and "rgbf" in b_ and b_.get("prob0") is not None:
                        y0_, y1_, x0_, x1_ = r_
                        wfm_ = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
                        Yf_ = b_["rgbf"] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
                        pz_ = SK.face_polygon(lm)
                        if pz_ is not None:
                            fz_ = np.zeros(shape, np.uint8)
                            cv2.fillPoly(fz_, [np.round(pz_).astype(np.int32)], 1)
                            sel_ = (fz_ > 0) & (np.asarray(b_["prob0"]) > 0.6)
                            if int(sel_.sum()) > 50:
                                ref_ = float(np.percentile(Yf_[sel_], 70))
                                Yb_ = cv2.GaussianBlur(Yf_[y0_:y1_, x0_:x1_], (0, 0), max(1.0, NASO_SHADE_GUARD[2] * wfm_))
                                g_ = _ss(NASO_SHADE_GUARD[0] * ref_, NASO_SHADE_GUARD[1] * ref_, Yb_)
                                if float(g_.min()) < 0.999:
                                    m_ = _times_local(m_, r_, g_)
                except Exception:
                    import traceback
                    traceback.print_exc()
            return m_

        def mk_mouthl():
            return _hg(_parse_off(_cover_off(wrinkle_masks(lm, shape, pa(), "mouth", fth, 1.5, paint()), base().get("cover"), lm), base().get("parse"), lm))

        def hand_guard(weight=None, key="hand_guard"):
            """1 - the hands' area (HAND_GUARD, or `weight`), at `shape`, or None (off / no hands)"""
            wgt_ = HAND_GUARD if weight is None else float(weight)
            if wgt_ <= 1e-4:
                return None
            if key not in state:
                g_ = None
                try:
                    hl_ = []
                    for q_ in np.nonzero(st.present[:, t])[0]:
                        for side_ in range(2):
                            h_ = None
                            if getattr(st, "has_hands", False):
                                h_ = st.hand[q_, t]
                            if h_ is None or not np.isfinite(np.asarray(h_)[:, :2]).any():
                                h_ = st.hand_raw[q_, t].copy()
                                h_[~(np.nan_to_num(h_[:, 2]) >= 1.5)] = np.nan
                            h_ = np.asarray(h_)
                            # the hand arrays hold both hands one after the other (21 points each) or one hand: split them so each hull is one hand
                            n_ = h_.shape[0]
                            if n_ >= 42:
                                hl_.append(h_[side_ * (n_ // 2):(side_ + 1) * (n_ // 2)])
                            elif side_ == 0:
                                hl_.append(h_)
                    arms_ = []
                    for q_ in np.nonzero(st.present[:, t])[0]:
                        kq_ = st.final[q_, t]
                        for e_, w_ in ((S.L_EL, S.L_WR), (S.R_EL, S.R_WR)):
                            if np.isfinite(kq_[e_, :2]).all() and np.isfinite(kq_[w_, :2]).all():
                                arms_.append((kq_[e_, :2], kq_[w_, :2]))
                    if lm is not None:
                        wfm_ = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
                    else:
                        wfm_ = float(job.wf_arm) * float(px.sx) if job.wf_arm > 0 else 0.1 * float(shape[1])
                    a_ = _hand_area_local(hl_, shape, float(px.sx), float(px.sy), wfm_, arms_)
                    if __import__("os").environ.get("IWALY_HAND_GUARD_LOG"):
                        print("hand_guard t", t, "hands", [int(np.isfinite(np.asarray(x)[:, :2]).all(1).sum()) for x in hl_], "arms", len(arms_),
                              "area", None if a_ is None else round(float(a_[1].sum()) / float(shape[0] * shape[1]), 4), flush=True)
                    if a_ is not None:
                        g_ = (a_[0], 1.0 - wgt_ * a_[1])          # (box, 1 - the hands' area there; 1 outside)
                except Exception:
                    import traceback
                    traceback.print_exc()
                state[key] = g_
            return state[key]

        def _hg(m_):
            g_ = hand_guard()
            return m_ if (g_ is None or m_ is None or tuple(m_.shape[:2]) != tuple(shape)) else _times_local(m_, g_[0], g_[1])

        def mk_neck():
            b_ = base()
            # every hand in the picture (anyone's hand can be in front of this neck): tracked hands, else
            # the whole-body model's hand points where it is sure of them
            hl = []
            for q_ in np.nonzero(st.present[:, t])[0]:
                h_ = st.hand[q_, t] if getattr(st, "has_hands", False) else None
                if h_ is None or not np.isfinite(h_[:, :2]).any():
                    h_ = st.hand_raw[q_, t].copy()
                    h_[~(np.nan_to_num(h_[:, 2]) >= 1.5)] = np.nan
                hl.append(h_)
            hnd = np.concatenate(hl, 0) if hl else None
            return _hg(neck_mask(lm, kpn, wdn, shape, px.sx, px.sy, b_["prob"], b_["alpha"], fth,
                                 b_["rgb"], hnd, b_.get("parse"), protect=b_.get("protect")))

        def mk_body_of(bscope_):
            from ..core.project import body_scope_set as _bss
            with _tm("body.base"):
                b = body_base()
            with _tm("body.area"):
                m_, info_ = BS.body_mask(tracker, p, t, b["rgb"], _bss(bscope_), b.get("model"))
            pm_ = BS.pack_mask(m_) if m_ is not None else None
            pa_ = BS.pack_allow(info_.allow) if pm_ is not None else None
            maps_ = {"m": pm_["m"]} if pm_ is not None else {}
            if pa_ is not None:
                maps_["a"] = pa_["m"]
            return dict(maps=maps_, thumb=None, pm=pm_,
                        info=dict(ref=float(info_.ref), model=info_.model, parsed=bool(info_.parsed),
                                  box=info_.box, allow=pa_, hands=BS.hand_shapes(st, p, t, info_)))

        # ---- MASK_THREADS: the masks asked for below, started now, side by side; get() hands each out where it is asked for (the same masks under the
        # same names: what is listed here is what the lines below ask for, under the same conditions)
        exm = None
        mthr_ = _mask_n(len(people))
        if mthr_ > 1 and not arm_on:
            plan = []
            if tone_on:
                plan.append(("tone", mk_tone, f"{job.scope}:{fth:.2f}", None))
            if skin_on:
                plan.append(("skin", mk_skin, job.scope, None))
            if skinx_on:
                plan.append(("skinx", mk_skinx, f"{job.scope}:{fth:.2f}", None))
            if face_on:
                if v.get("dark_circle", 0) > 1e-4:
                    plan.append(("dark", mk_dark, f"{fth:.2f}", None))
                if v["nasolabial"] > 1e-4:
                    plan.append(("naso", mk_naso, f"{fth:.2f}:w", None))
                if v["mouth_lines"] > 1e-4:
                    plan.append(("mouthl", mk_mouthl, f"{fth:.2f}:w", None))
                if neck_on:
                    plan.append(("neck", mk_neck, f"{fth:.2f}", None))
            if body_on:
                try:
                    from ..core.project import norm_body_scope as _nbs
                    bsc_ = _nbs(getattr(pp, "body_scope", "all"))
                    plan.append(("bskin", (lambda bsc_=bsc_: mk_body_of(bsc_)), f"{bsc_}:{BS.garment_token(tracker)}", _body_tok(tracker, st, p, t)))
                except Exception:
                    pass                    # (the body's block below meets the same and deals with it)
            if len(plan) > 1:
                from concurrent.futures import ThreadPoolExecutor
                exm = ThreadPoolExecutor(max_workers=min(mthr_, len(plan)), thread_name_prefix="mask")
                for n_, fn_, ex_, tk_ in plan:
                    ahead[(n_, ex_)] = exm.submit(_get_now, n_, fn_, ex_, tk_)

        if tone_on:
            tm = get("tone", mk_tone, f"{job.scope}:{fth:.2f}")
            if tm.max() > 0.01:
                job.masks["tone"] = tm
        if skin_on:
            m = get("skin", mk_skin, job.scope + (":armpit" if arm_on else ""))
            if SKIN_BROW_HOLD > 1e-4 and lm is not None and np.isfinite(lm[17:27, :2]).all():
                # (11/24, INT_c001 f119: the left brow made lighter, by the skin stage alone) the brows (their landmarks' hulls, grown) are no skin to smooth
                try:
                    wfm_ = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
                    kb_ = max(3, int(round(SKIN_BROW_HOLD * wfm_)) * 2 + 1)
                    qb_ = [np.round(lm[list(idx_), :2]).astype(np.int32) for idx_ in (range(17, 22), range(22, 27))]

                    def _db(c_, o_, qb_=qb_):
                        for q_ in qb_:
                            cv2.fillConvexPoly(c_, cv2.convexHull(q_ - np.int32(o_)), 255)
                    loc_ = _soft_local(m.shape, _db, np.vstack(qb_), kb_, max(1.0, 0.5 * SKIN_BROW_HOLD * wfm_))
                    if loc_ is not None:
                        m = _times_local(m, loc_[0], 1.0 - loc_[1])
                except Exception:
                    import traceback
                    traceback.print_exc()
            fh_ = float(SKIN_FOREHEAD_HOLD)
            if SKIN_FOREHEAD_AUTO is not None and lm is not None:
                try:
                    cov_ = _forehead_cover(base().get("parse"), base().get("alpha"), lm)
                    if cov_ is not None:
                        lo_, hi_ = SKIN_FOREHEAD_AUTO
                        fh_ = max(fh_, float(_ss(float(lo_), float(hi_), np.float32(cov_))))
                        job.forehead_cover = float(cov_)
                except Exception:
                    import traceback
                    traceback.print_exc()
            job.forehead_hold = fh_
            if fh_ > 1e-4 and lm is not None and np.isfinite(lm[[8, 17, 21, 22, 26, 27], :2]).all():
                # (11/24, INT_c005: bangs cover the forehead, the skin stage on the strands flickered) the forehead above the brows is no skin to smooth
                try:
                    L_ = np.asarray(lm[:, :2], np.float64)
                    wfm_ = float(np.hypot(*(L_[16] - L_[0])))
                    up_ = L_[27] - L_[8]
                    up_ = up_ / max(1e-6, float(np.hypot(*up_)))
                    br_ = L_[17:27] + up_ * (0.012 * wfm_)
                    poly_ = np.round(np.vstack([br_, (br_ + up_ * (0.9 * wfm_))[::-1]])).astype(np.int32)
                    loc_ = _soft_local(m.shape, lambda c_, o_: cv2.fillPoly(c_, [poly_ - np.int32(o_)], 255), poly_, 0, max(1.0, 0.02 * wfm_))
                    if loc_ is not None:
                        m = _times_local(m, loc_[0], 1.0 - float(np.clip(fh_, 0, 1)) * loc_[1])
                except Exception:
                    import traceback
                    traceback.print_exc()
            if HAND_GUARD > 1e-4 and lm is not None:
                # (HAND_GUARD) the skin by a hand at the face's edge (a fist at the jaw: the crease between them was smoothed into a light line); inside the face's
                # outline, a little in from it, the skin keeps its retouch (an arm across the face does not take the face's retouch away)
                try:
                    g_ = hand_guard()
                    if g_ is not None and tuple(m.shape[:2]) == tuple(shape) and float(g_[1].min()) < 0.99:
                        wfm_ = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
                        ke_ = max(3, int(round(HAND_GUARD_SKIN_IN * wfm_)) * 2 + 1)
                        sg_ = max(1.0, 0.5 * HAND_GUARD_SKIN_IN * wfm_)
                        (gy0, gy1, gx0, gx1) = g_[0]
                        # the face's inside on a canvas round the hands' box, wide enough that the erosion and the blur see there what the whole picture shows
                        mg_ = ke_ // 2 + ((int(round(sg_ * 8.0 + 1.0)) | 1) // 2) + 3
                        cy0, cy1, cx0, cx1 = max(0, gy0 - mg_), min(shape[0], gy1 + mg_), max(0, gx0 - mg_), min(shape[1], gx1 + mg_)
                        hl_ = np.zeros((cy1 - cy0, cx1 - cx0), np.uint8)
                        cv2.fillConvexPoly(hl_, cv2.convexHull(np.round(lm[0:27, :2]).astype(np.int32) - np.int32([cx0, cy0])), 255)
                        hl_ = cv2.erode(hl_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke_, ke_)))
                        inner_ = cv2.GaussianBlur(hl_.astype(np.float32) / 255.0, (0, 0), sg_)[gy0 - cy0:gy1 - cy0, gx0 - cx0:gx1 - cx0]
                        m = _times_local(m, g_[0], 1.0 - (1.0 - g_[1]) * (1.0 - inner_))
                except Exception:
                    import traceback
                    traceback.print_exc()
            if FACE_NOSE_ADD > 1e-4 and lm is not None and m is not None:
                # (11/24) the nose in the skin area where the skin model left it out (its shiny tip), weighted, inside the person's own matte
                try:
                    wfn_ = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
                    na_ = _nose_area(lm, shape, wfn_)
                    if na_ is not None:
                        al_ = base().get("alpha")
                        if al_ is not None and al_.shape == na_.shape:
                            na_ = na_ * np.clip(al_, 0, 1)
                        m = np.maximum(m, (float(FACE_NOSE_ADD) * na_).astype(np.float32))
                except Exception:
                    pass
            if m.max() > 0.01:
                job.skin = sj
                job.masks["skin"] = m
            if arm_on and ARMPIT_FOLD > 1e-4:
                try:
                    ap2_ = armpit_fold()
                    if ap2_ is not None and float(ap2_.max()) > 0.05:
                        job.masks["armpit"] = ap2_
                except Exception:
                    pass
        if skinx_on:
            sx_ = get("skinx", mk_skinx, f"{job.scope}:{fth:.2f}")
            if SKINX_WIDE is not None and "skin" in job.masks and lm is not None:
                # (SKINX_WIDE) the blemishes looked for on the whole of the face's skin, not only where the colour model is sure of it
                kw_ = float(np.clip((v.get("blemish", 0) - SKINX_WIDE[0]) / max(SKINX_WIDE[1] - SKINX_WIDE[0], 1e-3), 0, 1))
                if kw_ > 1e-4:
                    try:
                        skw_ = job.masks["skin"]
                        skw_ = skw_ if skw_.shape == sx_.shape else cv2.resize(skw_.astype(np.float32), (sx_.shape[1], sx_.shape[0]), interpolation=cv2.INTER_LINEAR)
                        sx_ = np.maximum(sx_, (kw_ * np.clip(skw_, 0, 1) * (1.0 - feature_exclusion(lm, sx_.shape))).astype(sx_.dtype))
                    except Exception:
                        import traceback
                        traceback.print_exc()
            if sx_.max() > 0.01:
                job.masks["skinx"] = sx_
        if PART_MASKS is not None and lm is not None:
            # (PART_MASKS) this face's skin, face, nose and no-spot zone from the cut's part layer, when it holds this frame (a face the tracks
            # are not sure of too: the layer saw the picture itself)
            try:
                from ..track import partlayer as PLY_
                pm_ = PLY_.maps(tracker, person.id, t, shape, free=True)
                pk_ = part_masks(pm_, lm, shape) if pm_ is not None else None
                if pk_:
                    job.masks.update(_part_not(pk_, shape, t, float(px.sx), float(px.sy)))
            except Exception:
                import traceback
                traceback.print_exc()
        if face_on:
            from ..track import skincloth
            if FACE_HAIR_HOLD > 1e-4:
                job.masks["face_hold"] = _face_hair_hold(base().get("parse"), skincloth.get(tracker, t), lm, shape)
            if v.get("dark_circle", 0) > 1e-4:
                job.masks["dark"] = get("dark", mk_dark, f"{fth:.2f}") * fw
            if v.get("shine", 0) > 1e-4:
                job.masks["hot"] = get("hot", lambda: hot_zone_mask(lm, shape, pa(), fth), f"{fth:.2f}") * fw
            if v["nasolabial"] > 1e-4:
                job.masks["naso"] = _fold_fade(get("naso", mk_naso, f"{fth:.2f}:w"), lm) * fw
            if v["mouth_lines"] > 1e-4:
                job.masks["mouthl"] = _fold_fade(get("mouthl", mk_mouthl, f"{fth:.2f}:w"), lm) * fw
            if v["nasolabial"] > 1e-4 or v["mouth_lines"] > 1e-4 or v.get("dark_circle", 0) > 1e-4:
                def mk_ex():
                    b = base()
                    ex = feature_exclusion(lm, shape)
                    return np.clip(ex + (1 - np.clip(b["prob"] * 1.5, 0, 1)), 0, 1)
                job.masks["excl"] = get("excl", mk_ex)
            if neck_on:
                nm_ = get("neck", mk_neck, f"{fth:.2f}")
                if nm_.max() > 0.01:
                    job.masks["neck"] = nm_ * fw
            if CHIN_RIM_MASK and CHIN_LEVEL_ON and CHIN_LEVEL_RIM is not None \
                    and max(float(FINAL_CHIN), float(v.get("chin_lines", 0.0))) > 1e-4 \
                    and _pebble_share(face, v, getattr(job, "turn", None), getattr(job, "slip", None)) > 1e-4:
                # (CHIN_RIM_MASK) the chin level's rim with this frame's hand cover taken off (a fingertip at the chin is no chin)
                cr_ = get("chinrim", lambda: _chin_rim_mask(shape, lm, base().get("cover")), "")
                job.chinrim = True
                if cr_ is not None and float(cr_.max()) > 0.01:
                    job.masks["chinrim"] = cr_ * fw
            mk_which = [n for n, key in (("blush", "blush"), ("shade", "shading"), ("hilite", "highlight"))
                        if v.get(key, 0) > 1e-4]
            if mk_which:
                def mk_makeup(n):
                    b_ = base()
                    ex_ = feature_exclusion(lm, shape)
                    return makeup_masks(lm, shape, b_["prob"], ex_, [n], fth)[n]
                for n in mk_which:
                    job.masks[n] = get(n, lambda n=n: mk_makeup(n), f"{fth:.2f}") * fw
            if any(abs(v[k]) > 1e-4 for k in ("lip_hue", "lip_sat", "lip_bright")):
                job.masks["lips"] = get("lips", lambda: lip_mask(lm, shape)) * fw
            if v["teeth"] > 1e-4:
                job.masks["teeth"] = get("teeth", lambda: teeth_mask(lm, base()["rgbf"])) * fw
            if v["eye_white"] > 1e-4 and (EYE_WHITE_MIN_WF is None or float(job.wf_src) >= float(EYE_WHITE_MIN_WF)):
                job.masks["eyew"] = get("eyew", lambda: eye_white_mask(lm, base()["rgbf"])) * fw
                if EYE_WHITE_V2 > 1e-4 and EYE_WHITE_V2_DERED > 1e-6 and EYE_WHITE_V2_DERED_SHRINK is not None:
                    # (12/08) DERED's own white: the landmark polygon less shrunk, so the eye's corners (where the user's veins are) are in it
                    job.masks["eyew2"] = get("eyew2", lambda: _eye_white_mask_v2(lm, base()["rgbf"], EYE_WHITE_V2_DERED_SHRINK), f"{float(EYE_WHITE_V2_DERED_SHRINK):.3f}") * fw
        if body_on:
            # body skin (1.23): its own area, apart from the face's regions (retouch.bodyskin)
            try:
                from ..core.project import body_scope_set, norm_body_scope
                bscope = norm_body_scope(getattr(pp, "body_scope", "all"))
                if v.get("knee_tone", 0) > 1e-4 or v.get("knee_fold", 0) > 1e-4 or v.get("belly_fold", 0) > 1e-4:
                    # (from the tracks alone: the knee tone reads the leg's skin from the picture itself where the body
                    # skin's area is not there)
                    # (the legs' widths are the median of the neighbouring pictures': the measure of one picture jumps, the leg does not)
                    job.tone = BTN.person_geometry_t(st.final[p], st.widths[p] if getattr(st, "widths", None) is not None else None, int(t))
                    # (12/07, 지시서 §3) the knees are the legs' and the belly the trunk's: a person whose body retouch is on the arms only has neither
                    sc_ = body_scope_set(bscope)
                    if job.tone and "leg" not in sc_:
                        job.tone = {k_: v_ for k_, v_ in job.tone.items() if k_ != "knees"}
                    if job.tone and "torso" not in sc_:
                        job.tone = {k_: v_ for k_, v_ in job.tone.items() if k_ != "belly"}

                if v.get("leg_bruise", 0) > 1e-4 and "leg" in body_scope_set(bscope):
                    # 다리 멍 정리 (retouch.legbruise): the thighs and the calves, their widths the median of the pictures round
                    from . import legbruise as LBR
                    legs_ = LBR.legs_of_t(st.final[p], st.widths[p] if getattr(st, "widths", None) is not None else None, int(t), BTN.GEO_WIN)
                    if legs_:
                        job.tone = dict(job.tone or {}, legs=legs_)
                if v.get("knee_fold", 0) > 1e-4 or v.get("knee_tone", 0) > 1e-4:
                    # Use measured segmentation only. Pose-based label fallback can assign an occluder to this knee.
                    seg = tracker.seglab.get(t) if tracker.seglab.exists() else None
                    alpha = tracker.matte.get(t)
                    owned = None
                    if seg is not None and alpha is not None:
                        owner_ids = [int(st.pids[p]) + 1]
                        owner_ids.extend(int(src) + 1 for src, dst in tracker._seg_alias().items()
                                         if dst == st.pids[p])
                        measured = np.isin(seg, owner_ids) & (seg != 255) & (seg != 0)
                        owned = measured.astype(np.float32) * (alpha.astype(np.float32) / 255.0)
                    if owned is None:
                        # (11/24) no measured labels for this frame: the person's own matte (as the body skin uses), not no knee at all
                        try:
                            pa_ = SK.person_alpha(tracker, t, p, (px.w, px.h))
                            owned = None if pa_ is None else np.clip(pa_.astype(np.float32), 0, 1)
                        except Exception:
                            owned = None
                    if owned is not None:
                        # (bilinear, on the masks' own grid: the labels' 1280x720 steps are not carried to the picture)
                        job.masks["knee_visible"] = cv2.resize(owned, (shape[1], shape[0]),
                                                              interpolation=cv2.INTER_LINEAR)

                if job.tone and "knee_visible" in job.masks and "leg" in body_scope_set(bscope):
                    reviewed = cut.status.get("reviewed_knee_masks", {})
                    if (reviewed.get("analysis") == cut.analysis_version and
                            t in reviewed.get("frames", {}).get(str(person.id), [])):
                        path = tracker.path.parent / "knee_review" / f"p{person.id}_f{t}.npz"
                        if path.is_file():
                            with np.load(path, allow_pickle=False) as data:
                                if "m" in data:
                                    job.tone["reviewed_skin"] = dict(shape=tuple(data["shape"]),
                                        box=tuple(data["box"]), m=data["m"].astype(np.float32) / 255.0)
                                if "atten" in data:
                                    job.tone["knee_attenuation"] = dict(shape=tuple(data["atten_shape"]),
                                        box=tuple(data["atten_box"]), m=data["atten"].astype(np.float32) / 255.0)

                def mk_body():
                    return mk_body_of(bscope)
                # the clothing the analysis found is part of the area: masks made before it was found (or with
                # another state of it) are made again
                ctok = BS.garment_token(tracker)
                # ... and so are the tracks: an area is kept with what they said of the frames it was made from, and
                # is made again when that changed (a tracking update reaches the frames round it, not the cut)
                btok = _body_tok(tracker, st, p, t)
                bd = get("bskin", mk_body, f"{bscope}:{ctok}", btok)
                if bd["pm"] is not None and tuple(bd["pm"]["shape"]) == tuple(shape) and bd["info"]["ref"] > 0:
                    job.body = dict(bd["info"], mask=bd["pm"], key=f"{bscope}:{ctok}")
                    if v.get("body_blemish", 0) > 1e-4:
                        def mk_bdet():
                            with _tm("body.spots"):
                                return _bdet_raw(cut, px, t, job, body_base()["rgb"])
                        bkey = f"{bscope}:{ctok}:{job.body_size:.3f}:sn{int(BP.SPOTNET)}h{int(BP.HANDS_HELD)}"
                        if BDET_PEOPLE > 1 and _cache_look(cache, (t, person.id, "bdet", bkey), btok) is _MISS:
                            # looked for after the loop, every person of the frame side by side (_bdet_people)
                            bdet_here.append((job, (t, person.id, "bdet", bkey), body_base()["rgb"], btok))
                        else:
                            job.bdet = get("bdet", mk_bdet, bkey, btok)
                        job.bmarks = _body_marks(st, p, t, pp, v)
                        job.fmarks = _face_marks_on(pp, t)
                        job.fkeeps = _face_marks_on(pp, t, "keep")
            except Exception:
                import traceback
                traceback.print_exc()
        if v["knee_dark"] > 1e-4:
            kp = st.final[p, t]

            def mk_knee():
                b = base()
                return knee_mask(kp, st.widths[p, t], shape, px.sx, px.sy, b["prob"], b["alpha"])
            km = get("knee", mk_knee)
            if km.max() > 0.01:
                job.masks["knee"] = km
        if filled_ and FACE_RAW_FILL_HOLD is not None and lm is not None and job.masks:
            # (FACE_RAW_FILL_HOLD) the face of this frame taken from the face models: its retouch keeps to the face's own polygon
            try:
                poly_ = SK.face_polygon(lm)
                if poly_ is not None:
                    wfm_ = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
                    g_ = max(1, int(round(float(FACE_RAW_FILL_HOLD) * wfm_)))
                    hold_ = np.zeros(shape, np.uint8)
                    cv2.fillPoly(hold_, [np.round(poly_).astype(np.int32)], 255)
                    hold_ = cv2.dilate(hold_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g_ + 1, 2 * g_ + 1)))
                    hold_ = cv2.GaussianBlur(hold_.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.5 * g_))
                    unheld_ = {}
                    for k_ in list(job.masks):
                        if k_ in ("excl", "face_hold") or job.masks[k_] is None or np.asarray(job.masks[k_]).shape != hold_.shape:
                            continue
                        if FACE_RAW_FILL_NEAR:
                            unheld_[k_] = np.asarray(job.masks[k_], np.float16)
                        job.masks[k_] = (np.asarray(job.masks[k_], np.float32) * hold_).astype(np.float32)
                    if unheld_:
                        job.__dict__["unheld"] = unheld_          # (FACE_RAW_FILL_NEAR: _steady_face holds them by the tracked frames beside)
            except Exception:
                import traceback
                traceback.print_exc()
        if DET_ON and job.masks and lm is not None and _det_wanted(v):
            try:
                job.det = get("det", lambda: _det_raw(cut, px, t, job, lm, base()["rgb"]),
                              f"{job.blemish_size:.3f}:{int(v.get('blemish', 0) > 1e-4)}{int(v.get('neck_lines', 0) > 1e-4)}{int(v.get('neck_bumps', 0) > 1e-4)}:{fth:.2f}"
                              f":sn{int(_spot_net_wanted(job))}")
            except Exception:
                import traceback
                traceback.print_exc()
                job.det = None
        if exm is not None:
            exm.shutdown(wait=True)
        if job.masks or job.body:
            if "prob" in state:
                # this frame's own view of what is skin (colour, parser, texture): the steadied masks may not
                # carry a neighbour's mask onto something that covers the face here (a hand, a sleeve)
                pr_ = state["prob"]
                if state.get("alpha") is not None:
                    pr_ = pr_ * state["alpha"]
                job.veto = cv2.resize(pr_, (max(1, pr_.shape[1] // 4), max(1, pr_.shape[0] // 4)),
                                      interpolation=cv2.INTER_AREA).astype(np.float16)
            return job, bdet_here
        return None, bdet_here

    n_thr = max(1, min(_prep_n(), len(people)))
    if n_thr > 1:
        _prime(tracker, st, px, t, people)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=n_thr, thread_name_prefix="prep") as ex:
            made = list(ex.map(one_person, people))             # (in the people's order: what comes out is what one after the other gives)
    else:
        made = [one_person(q) for q in people]
    for job_, later_ in made:
        if job_ is not None:
            jobs.append(job_)
        bdet_later.extend(later_)
    if bdet_later:
        _bdet_people(cut, px, t, bdet_later, cache)
    if not jobs:
        return None
    if PART_FREE is not None and any(getattr(j_, "free", False) for j_ in jobs):
        jobs = _free_dedupe(jobs)
    return RetouchFrame(t, jobs, (px.w, px.h), (cut.info.width, cut.info.height))


# --------------------------------------------------------------------------- the knee tone through time (1.26)

def knee_probe(rf: Optional["RetouchFrame"], px) -> Dict[tuple, float]:
    """The support of each knee of a prepared picture in its person's body skin area (bodytone.knee_support): {(person id, 'l' | 'r'): 0..1}. A person
    without an area (the knee tone then reads the leg's own strip) is not limited: 1."""
    out: Dict[tuple, float] = {}
    if rf is None:
        return out
    sc = 0.5 * (float(px.sx) + float(px.sy))
    todo = []
    for job in rf.jobs:
        tone = getattr(job, "tone", None)
        if not tone or not tone.get("knees"):
            continue
        todo.append((job, tone))

    def one(e):
        job, tone = e
        pm = (job.body or {}).get("mask") if getattr(job, "body", None) else None
        m = None
        if pm is not None:
            try:
                m = BS.unpack_mask(pm)
            except Exception:
                m = None
        if getattr(BTN, "KNEE_V4", False):
            # (v4: the knee is evened on its own skin; only another person in front of it ramps its strength, not the leg's ring)
            sup = [1.0] * len(tone["knees"])
        else:
            sup = BTN.knee_support(m, sc, tone["knees"]) if m is not None else [1.0] * len(tone["knees"])
        vis = job.masks.get("knee_visible") if getattr(job, "masks", None) else None
        if vis is not None:
            try:
                sup = [float(a_) * BTN.knee_owned_share(_mask_unpack(vis), sc, kn_) for a_, kn_ in zip(sup, tone["knees"])]
            except Exception:
                pass
        return sup

    # (each person's knees are read from that person's own area: the people side by side where the frame's people are prepared so, in their order)
    n_thr = max(1, min(_prep_n(), len(todo)))
    if n_thr > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=n_thr, thread_name_prefix="kneep") as ex:
            sups = list(ex.map(one, todo))
    else:
        sups = [one(e) for e in todo]
    for (job, tone), sup in zip(todo, sups):
        sides = tone.get("sides") or []
        for i, v_ in enumerate(sup):
            out[(job.pid, sides[i] if i < len(sides) else str(i))] = float(v_)
    return out


class _PackedMask:
    """A float32 mask kept small while its picture waits: the box of its non-zero part, in float16 (a person's mask is zero over most of the frame)."""
    __slots__ = ("shape", "y0", "x0", "a")

    def __init__(self, shape, y0, x0, a):
        self.shape, self.y0, self.x0, self.a = shape, y0, x0, a

    def __getstate__(self):
        return (self.shape, self.y0, self.x0, self.a)

    def __setstate__(self, st):
        self.shape, self.y0, self.x0, self.a = st


def _mask_pack(v):
    if not isinstance(v, np.ndarray) or v.ndim != 2 or v.dtype != np.float32:
        return v
    rows = np.flatnonzero(v.any(1))
    if rows.size == 0:
        return _PackedMask(v.shape, 0, 0, np.zeros((0, 0), np.float16))
    cols = np.flatnonzero(v.any(0))
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    return _PackedMask(v.shape, y0, x0, v[y0:y1, x0:x1].astype(np.float16))


def _mask_unpack(v, dtype=np.float32):
    if isinstance(v, _PackedMask):
        out = np.zeros(v.shape, dtype)
        if v.a.size:
            out[v.y0:v.y0 + v.a.shape[0], v.x0:v.x0 + v.a.shape[1]] = v.a
        return out
    if dtype == np.float32 and getattr(v, "dtype", None) == np.float16:
        return v.astype(np.float32)
    return v


def masks_f32(rf: Optional["RetouchFrame"]) -> None:
    """The masks of a prepared picture as float32 again (KneeLook keeps them packed while the picture waits: _mask_pack): called by whoever applies
    the picture."""
    if rf is None:
        return
    for j_ in rf.jobs:
        j_.masks = {k_: _mask_unpack(v_) for k_, v_ in j_.masks.items()}


def knee_gains_apply(rf: Optional["RetouchFrame"], gain_of) -> None:
    """Lay the strength each knee of a prepared picture may be corrected with on it: gain_of(person id, side) -> 0..1."""
    if rf is None:
        return
    for job in rf.jobs:
        tone = getattr(job, "tone", None)
        if not tone or not tone.get("knees"):
            continue
        sides = tone.get("sides") or []
        tone["gain"] = [float(gain_of(job.pid, sides[i] if i < len(sides) else str(i))) for i in range(len(tone["knees"]))]


class KneeLook:
    """The render's look ahead for the knee tone. The pictures of a cut are prepared here, in order, in a thread of their own, a few ahead of the pictures
    that are worked on (the work of preparing is the same as ever, it is only made a little earlier, and once); every prepared picture is looked at for the support
    its knees have (knee_probe), and a picture is handed to the work only when the pictures round it have been looked at: its knees are given the strength
    bodytone.knee_envelope allows them. get(t) -> (RetouchFrame or None, the field input) for the picture t, as prepare and build_input would give.

    prepare, build_input: callables (t) -> ..., lock: the one the render holds while it prepares, a, b: the pictures [a, b) that are worked on, px: the
    analysis picture's scale (tracker.proxy), lead: how many pictures it may be ahead of the first not yet handed on (at least reach + 1)."""

    def __init__(self, prepare, build_input, lock, a: int, b: int, px, step: Optional[float] = None, lead: Optional[int] = None):
        import threading
        self.prepare, self.build_input, self.lock, self.a, self.b, self.px = prepare, build_input, lock, int(a), int(b), px
        self.step = step
        self.reach = BTN.env_reach(step)
        # how far ahead: the pictures the render's threads work on at once need their look ahead (reach), no more. Every prepared picture waiting here
        # holds its masks (hundreds of MB with six people), so the lead is kept to that (it was reach + 12: 17 pictures, 12 GB on c005) and the masks
        # wait in float16 (get() gives them back as float32)
        try:
            nw_ = max(1, int(os.environ.get("CONTOUR_RENDER_THREADS", "4") or 4))
        except ValueError:
            nw_ = 4
        self.lead = max(int(lead if lead is not None else self.reach + nw_ + 2), self.reach + 2)
        self.cv = threading.Condition()
        self.items: Dict[int, tuple] = {}
        self.sup: Dict[int, dict] = {}
        self.done = self.a - 1
        self.low = self.a
        self.taken: set = set()
        self.err: Optional[BaseException] = None
        self.stopped = False
        self.th = threading.Thread(target=self._run, name="knee-look", daemon=True)

    def start(self) -> "KneeLook":
        self.th.start()
        return self

    def stop(self) -> None:
        with self.cv:
            self.stopped = True
            self.cv.notify_all()

    def _run(self) -> None:
        try:
            for t in range(self.a, self.b):
                with self.cv:
                    while not self.stopped and t - self.low > self.lead:
                        self.cv.wait(0.5)
                    if self.stopped:
                        return
                with self.lock:
                    rf = self.prepare(t)
                    fi = self.build_input(t)
                sup = knee_probe(rf, self.px) if rf is not None else {}
                # (11/24) a person's knees crossing (close and their distance changing fast): the knee work ramps down for it (c017 f28/29 flash)
                try:
                    prev_ = self.__dict__.setdefault("_knees_prev", {})
                    for j_ in (rf.jobs if (rf is not None and getattr(BTN, "KNEE_V4", False)) else []):
                        tn_ = getattr(j_, "tone", None)
                        if not tn_ or not tn_.get("knees"):
                            continue
                        f_ = BTN.knee_overlap_support(tn_["knees"], prev_.get(j_.pid))
                        sides_ = tn_.get("sides") or []
                        for i_, fv_ in enumerate(f_):
                            key_ = (j_.pid, sides_[i_] if i_ < len(sides_) else str(i_))
                            if key_ in sup:
                                sup[key_] = float(sup[key_]) * float(fv_)
                        prev_[j_.pid] = tn_["knees"]
                except Exception:
                    pass
                if rf is not None:
                    for j_ in rf.jobs:
                        if getattr(j_, "masks", None):
                            j_.masks = {k_: _mask_pack(v_) for k_, v_ in j_.masks.items()}
                with self.cv:
                    self.items[t] = (rf, fi)
                    self.sup[t] = sup
                    self.done = t
                    self.cv.notify_all()
        except BaseException as e:        # (handed to whoever is waiting: the render stops with it as it would have)
            with self.cv:
                self.err = e
                self.cv.notify_all()

    def get(self, t: int):
        need = min(t + self.reach, self.b - 1)
        with self.cv:
            while self.done < need and self.err is None and not self.stopped:
                self.cv.wait(0.5)
            if self.err is not None:
                raise self.err
            if self.stopped:
                raise RuntimeError("knee look stopped")
            rf, fi = self.items.pop(t)
            lo, hi = self.a, self.b - 1
            window = {u: self.sup.get(u, {}) for u in range(max(lo, t - self.reach), min(hi, t + self.reach) + 1)}
            self.taken.add(t)
            while self.low in self.taken:
                self.taken.discard(self.low)
                self.sup.pop(self.low - self.reach - 1, None)
                self.low += 1
            self.cv.notify_all()
        if rf is not None:
            def gain_of(pid, side):
                return BTN.knee_envelope({u: w.get((pid, side), 0.0) for u, w in window.items()}, t, lo, hi, self.step)
            knee_gains_apply(rf, gain_of)
        return rf, fi


# --------------------------------------------------------------------------- operations

def _roi(m: np.ndarray, pad: int):
    sel = m > 0.004
    ys = np.flatnonzero(sel.any(1))
    if not len(ys):
        return None
    xs = np.flatnonzero(sel.any(0))
    h, w = m.shape
    return (max(0, int(ys[0]) - pad), min(h, int(ys[-1]) + pad + 1), max(0, int(xs[0]) - pad), min(w, int(xs[-1]) + pad + 1))


def _comp(lab: np.ndarray, st: np.ndarray, i: int):
    """(1.38.5, the user's test001, a face 2,420 px wide: _final_moles and _final_bumps compared the face's 7 million pixels with every one of
    thousands of candidates' numbers, half of a frame's retouch) component i of cv2.connectedComponentsWithStats' labels as (box, sel): the
    slices of its bounding box (st's) and its pixels inside the box. a[box][sel] is what a[lab == i] picks, the same values in the same
    order; only the box is compared."""
    x, y, w, h = int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])
    box = (slice(y, y + h), slice(x, x + w))
    return box, lab[box] == i


def _comp_yx(lab: np.ndarray, st: np.ndarray, i: int):
    """(ys, xs) of component i's pixels in the labels' own coordinates: np.nonzero(lab == i), from its box alone (_comp)."""
    box, sel = _comp(lab, st, i)
    ys, xs = np.nonzero(sel)
    return ys + box[0].start, xs + box[1].start


def _lift(I: np.ndarray, m: np.ndarray, k: float, sig: float, keep: float = 0.35) -> np.ndarray:
    """Even out a darker/redder fold with its surroundings, keeping a share of the fine texture."""
    if k < 1e-4:
        return I
    r = _roi(m, int(3 * sig) + 4)
    if r is None:
        return I
    y0, y1, x0, x1 = r
    roi = I[y0:y1, x0:x1].astype(np.float32)
    mm = m[y0:y1, x0:x1]
    wsur = (1 - np.clip(mm * 1.5, 0, 1)).astype(np.float32)
    num = cv2.GaussianBlur(roi * wsur, (0, 0), sig)
    den = cv2.GaussianBlur(wsur, (0, 0), sig)
    sur = np.where(den > 1e-3, num / np.maximum(den, 1e-3), roi)
    small = cv2.GaussianBlur(roi, (0, 0), max(0.7, 0.18 * sig))
    target = sur + (roi - small) * keep
    out = I.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = roi + mm * k * (target - roi)
    return out


FOLD_OWN = 1.0        # a fold is filled up to this share of its own depth (1.25 overshot: on a face screaming or laughing
                      # the deep fold beside the mouth came out as a pale stripe, cut 097)
MOUTH_OPEN = (0.30, 0.65)   # mouth opening (gap between the lips over the mouth's width) from which the folds beside the
MOUTH_OPEN_KEEP = 0.75       # mouth are expression: at the widest only this share of the fold filling is left


def mouth_open(lm: Optional[np.ndarray]) -> float:
    """0 closed .. 1 wide open (a scream, a big laugh), from the inner lip landmarks."""
    try:
        L = np.asarray(lm, np.float32)[:, :2]
        if not np.isfinite(L[[48, 54, 62, 66]]).all():
            return 0.0
        w = float(np.hypot(*(L[54] - L[48])))
        g = float(np.hypot(*(L[66] - L[62])))
        return float(_ss(MOUTH_OPEN[0], MOUTH_OPEN[1], np.array(g / max(w, 1e-3))))
    except Exception:
        return 0.0


def _fold_fill(I: np.ndarray, m: np.ndarray, excl: Optional[np.ndarray], k: float, sig_f: float, sig_s: float,
               luma: bool = True, valley: float = 0.0, cap: float = 0.25) -> np.ndarray:
    """Fill in the shading of a crease from the skin around it.

    The skin next to the crease (eyes, lips, nostrils and non-skin left out) gives the level the crease
    should have; the crease's own shading at its width is compared with it and only the missing part is
    added back. Fine texture is untouched, and luma is only ever lightened, so nothing turns grey or dark."""
    if k < 1e-4:
        return I
    r = _roi(m, int(3 * sig_s) + 4)
    if r is None:
        return I
    y0, y1, x0, x1 = r
    roi = I[y0:y1, x0:x1].astype(np.float32)
    mm = m[y0:y1, x0:x1]
    wsur = (1 - np.clip(mm * 1.8, 0, 1))
    if excl is not None:
        wsur = wsur * (1 - excl[y0:y1, x0:x1])
    wsur = wsur.astype(np.float32)
    num = cv2.GaussianBlur(roi * wsur, (0, 0), sig_s)
    den = cv2.GaussianBlur(wsur, (0, 0), sig_s)
    loc = cv2.GaussianBlur(roi, (0, 0), sig_f)
    ok = den > 0.05
    sur = np.where(ok, num / np.maximum(den, 1e-3), loc)
    d = sur - loc
    if luma and valley > 0:
        # never more than the crease's own depth against the skin right beside it: the broad shading of a
        # cheek in side light is the face's modelling, not a fold
        own = cv2.GaussianBlur(roi, (0, 0), valley) - loc
        d = np.minimum(d, np.clip(own, 0, None) * FOLD_OWN)
    if luma:
        d = np.clip(d, 0.0, cap)
    else:
        d = np.clip(d, -0.035, 0.035)
    d = cv2.GaussianBlur(d, (0, 0), max(0.6, 0.6 * sig_f))
    out = I.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = roi + mm * k * d * ok
    return out


# 2611 cut 024 (user 2026-11-17: at 강하게 with 팔자주름·입가주름 제거 the folds stayed). On a young full face the fold
# is not a thin valley but a soft shading band from the nose wing to the mouth corner, a tenth of the face wide: the
# valley finder above sees nothing (the band lifted 4 %). This lifts what is darker than the skin around it at that
# width, inside the fold's band only, the lips and nostrils (and a margin round them) left alone.
FOLD_BROAD = 0.8            # share of the fold's value
FOLD_BROAD_SCALE = {"nasolabial": 0.12, "mouth_lines": 0.08}   # widest shading taken, share of the face width
FOLD_BROAD_CAP = 0.06


def _fold_broad(Y: np.ndarray, m: np.ndarray, excl: Optional[np.ndarray], wf: float, k: float, scale: float,
                cap: float = FOLD_BROAD_CAP) -> np.ndarray:
    """Lift the dark shading of a broad fold: a closing (black-hat) at `scale` of the face width finds what is darker
    than the skin either side of it; only that is added back, smoothly, inside m. Luma only, never darker."""
    if k < 1e-4:
        return Y
    r = _roi(m, int(scale * wf) + 8)
    if r is None:
        return Y
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    mm = m[y0:y1, x0:x1].astype(np.float32)
    Ys = cv2.GaussianBlur(roi, (0, 0), max(1.0, 0.006 * wf))
    ks = max(3, int(scale * wf) | 1)
    bh = cv2.morphologyEx(Ys, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    bh = cv2.GaussianBlur(np.clip(bh, 0, cap), (0, 0), max(1.0, 0.01 * wf))
    if excl is not None:
        e = np.clip(excl[y0:y1, x0:x1].astype(np.float32), 0, 1)
        d_ = max(3, int(0.04 * wf) | 1)
        e = cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_, d_)))
        mm = mm * (1.0 - np.clip(cv2.GaussianBlur(e, (0, 0), max(1.0, 0.02 * wf)), 0, 1))
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = roi + k * mm * bh
    return out


FOLD_LEVEL = 1.25          # 2611 cut 024 again (2026-11-18): at 강하게 the soft nasolabial shading stayed: on a young face
                           # the fold is a soft step on the cheek's gradient, which neither the valley fill nor the
                           # closing sees. Its middle scale (between FOLD_LEVEL_SIG) is evened out inside the band, the
                           # broad shading of the face and the fine texture kept; times the fold value (강하게 0.8 -> 1.0).
                           # A first version only lifted what was darker than the skin beside the band: around a
                           # dimple at the mouth corner (2611 cut 011) that left a dark notch, so lips and nostrils
                           # are kept out of the reference and the band fades out well before them.
FOLD_LEVEL_SIG = (0.008, 0.12)  # fine .. broad scale kept (share of the face width)
FOLD_LEVEL_CAP = (0.08, 0.008)  # most lift / most darkening (0..1 luma). 2611 IWALY c001 (2026-11-22, user): on a profile the fold's band
                                # runs over the cheek and the jaw, and evening out the middle scale pressed the cheek's soft highlight down by
                                # up to 1.7 % (0.03 here): the cheek looked darker. A fold is only ever lightened; the little darkening left
                                # is what keeps a dimple's edge from standing out
FOLD_LEVEL_EXCL = (0.08, 0.04)  # the band fades out this far from the lips and nostrils (dilation, blur; face width)
FOLD_LEVEL_EDGE = (0.02, 0.03)  # the same round hair strands and sharp edges in the band
# 2611 IWALY c029 f96, c010 f0 (2026-11-22, user, 팔자주름이 보정이 안 됨): on a young face the fold from the nose wing to the mouth corner is a soft step in
# the cheek's shading, 1 to 3 % deep: the fold's steps above (the valley fill, the closing, the evening of the middle scale) took 0.5 to 1 % of it (the
# middle scale's lift capped at 0.8 %, faded out over a tenth of the face round the nose and the lips, and round every edge). The nasolabial fold's own
# values, over the general ones (the mouth lines keep theirs): a stronger share of the broad steps, the evening's cap raised, the fades shorter.
# None = the general values for the nasolabial fold too.
NASO_FOLD = {"broad": 2.0, "broad_cap": 0.15, "level": 2.0, "excl": (0.05, 0.02), "edge": (0.012, 0.02), "cap": (0.12, 0.004)}
NECK_LEVEL = 1.25          # the same on the neck (cut 024: the rings and the broad band across the neck stayed)
NECK_LEVEL_SIG = (0.008, 0.10)
NECK_LEVEL_CAP = (0.08, 0.008)   # the neck's own cap of the evening (the nasolabial fold's is raised above: the neck keeps this)

# 2611 IWALY c029 (2026-11-22, user, 00:01:50:19): a black sleeve cuff under the chin lay inside the neck's mask (the colour model
# and the steadied masks let dark brown through) and the neck stages lifted it by a quarter of its own brightness, in the shape of the
# mask's straight edge. The neck stages now go by the picture too: where it is far darker than the skin the mask covers, they stop.
NECK_CLOTH_GATE = (0.36, 0.55)    # of the neck's own skin brightness (a high percentile of the picture under its mask): the stages fade out
                                  # between these. A neck in shade is 0.6 to 0.9 of its lit side, black cloth and hair under 0.45. None = off
NECK_CLOTH_Q = 75.0


def _skin_level(Y: np.ndarray, m: np.ndarray, q: float = NECK_CLOTH_Q) -> float:
    """The skin's brightness under m (0..1): a high percentile of Y where m is above a half; 0 where there is too little of it to say."""
    r = _roi(m, 6)
    if r is None:
        return 0.0
    y0, y1, x0, x1 = r
    sel = m[y0:y1, x0:x1] > 0.5
    if int(sel.sum()) < 40:
        return 0.0
    return float(np.percentile(cv2.GaussianBlur(Y[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.2)[sel], q))


def _skin_gate(Y: np.ndarray, m: np.ndarray, lo: float, hi: float, q: float = NECK_CLOTH_Q, ref_min: float = 0.0) -> Optional[np.ndarray]:
    """0..1 at Y's size: 0 where Y is far darker than the skin that m covers (a sleeve, hair, a dark top), 1 on the skin itself and
    wherever m has nothing. The skin's level is a high percentile of Y under the mask, so a mask that is half cloth still finds it.
    ref_min: the level is at least this (the person's own face when m may be all cloth)."""
    r = _roi(m, 6)
    if r is None:
        return None
    y0, y1, x0, x1 = r
    sel = m[y0:y1, x0:x1] > 0.5
    if int(sel.sum()) < 40:
        return None
    Ys = cv2.GaussianBlur(Y[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.2)
    ref = max(float(np.percentile(Ys[sel], q)), float(ref_min))
    if ref < 0.02:
        return None
    out = np.ones(Y.shape, np.float32)
    out[y0:y1, x0:x1] = _ss(lo * ref, hi * ref, Ys)
    return out


# 2611 IWALY c029 (2026-11-22, user, 00:01:50:19, "mask error" at the black sleeve cuff under the chin) - the skin smoothing itself. Its bands are taken
# down by a factor wherever the mask reaches, and a black cuff against skin is a step as big as the skin's own brightness, with a soft edge (an out of
# focus cuff: 25 px from black to skin): the bands of the edge are taken down too, which blurs it (a lighter line along the black's edge, a darker band on
# the skin beside it, +2.2 % and -2.6 % of the brightness), and the mask (soft edged, steadied through time) reaches ten pixels into the cloth. Now,
# outside the face's outline (the face is held by its own maps and kept as it was), beside cloth and hair:
#  - the cloth's CORE is found by the picture (darker than the middle of SKIN_CLOTH_GATE of the skin's own brightness, wider than a few pixels: a strand
#    or a chain is not cloth), and the edge's RAMP: what lies within SKIN_CLOTH_REACH of the core and is darker than SKIN_CLOTH_RAMP of the skin's level beside it
#  - the smoothing is faded out there (zone, soft edged), and
#  - its input has the zone replaced by the skin's own level taken from the skin beside it (a blur weighted by what is not in the zone), faded in the same
#    way, so that there is no step or ramp for the bands to take down; what comes out is added to the picture as it was (the cloth keeps its own pixels).
# None = off
SKIN_CLOTH_GATE = (0.20, 0.38)    # of the skin's own brightness (a high percentile of the picture under the mask): the cloth's core is darker than the middle of these
SKIN_CLOTH_REACH = 0.016          # of the picture's height (35 px at 2160): how far from the core the ramp is looked for
SKIN_CLOTH_RAMP = 0.90            # the ramp: darker than this much of the skin's level beside the cloth
SKIN_CLOTH_THIN = 0.004           # of the face's width: cloth that is not wider than this (twice) is a strand or a chain, not cloth
SKIN_CLOTH_SOFT = 0.004           # of the picture's height: the fade of the zone's edge
SKIN_CLOTH_FILL = 0.01            # of the picture's height: the reach of the fill


def _cloth_zone(Y: np.ndarray, m: np.ndarray, wf: float) -> Optional[np.ndarray]:
    """0..1 at Y's size: 1 on the cloth (or hair) beside the skin m covers and on the ramp of its edge, soft edged, 0 on the skin; None where there is none"""
    r = _roi(m, 6)
    if r is None:
        return None
    y0, y1, x0, x1 = r
    sel = m[y0:y1, x0:x1] > 0.5
    if int(sel.sum()) < 40:
        return None
    ref = float(np.percentile(cv2.GaussianBlur(Y[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.2)[sel], NECK_CLOTH_Q))
    if ref < 0.02:
        return None
    hh = _ph(Y.shape[0])
    reach = max(6, int(round(SKIN_CLOTH_REACH * hh)))
    sg = max(2.0, SKIN_CLOTH_SOFT * hh)
    pad = reach + int(3 * sg) + 4
    w0, w1 = max(0, y0 - pad), min(Y.shape[0], y1 + pad)
    v0, v1 = max(0, x0 - pad), min(Y.shape[1], x1 + pad)
    Ys = cv2.GaussianBlur(Y[w0:w1, v0:v1].astype(np.float32), (0, 0), 1.2)
    core = Ys < 0.5 * (SKIN_CLOTH_GATE[0] + SKIN_CLOTH_GATE[1]) * ref
    kt = max(1, int(round(SKIN_CLOTH_THIN * wf)))
    if kt > 1:
        core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kt + 1, 2 * kt + 1))) > 0
    if not core.any():
        return None
    dist = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 3)
    lit = _ss(0.80 * ref, 0.97 * ref, Ys)
    sl = max(8.0, 0.02 * hh)
    lvl = (cv2.GaussianBlur(Ys * lit, (0, 0), sl) + 0.02 * ref) / (cv2.GaussianBlur(lit, (0, 0), sl) + 0.02)     # the skin's level beside the cloth
    zone = (core | ((dist <= reach) & (Ys < SKIN_CLOTH_RAMP * lvl))).astype(np.float32)
    out = np.zeros(Y.shape, np.float32)
    out[w0:w1, v0:v1] = np.clip(2.0 * cv2.GaussianBlur(zone, (0, 0), sg), 0.0, 1.0)
    return out


def _cloth_input(I: np.ndarray, dk: np.ndarray) -> np.ndarray:
    """I with the cloth's zone dk replaced by the level of the skin beside it (a blur of I weighted by what is not in the zone), by dk. I itself where there is no zone."""
    bad = dk > 0.01
    ys = np.flatnonzero(bad.any(1))
    if not len(ys):
        return I
    xs = np.flatnonzero(bad.any(0))
    s = max(6.0, SKIN_CLOTH_FILL * _ph(I.shape[0]))
    pad = int(3 * s) + 3
    y0, y1 = max(0, int(ys[0]) - pad), min(I.shape[0], int(ys[-1]) + pad + 1)
    x0, x1 = max(0, int(xs[0]) - pad), min(I.shape[1], int(xs[-1]) + pad + 1)
    Ic = I[y0:y1, x0:x1].astype(np.float32)
    dc = dk[y0:y1, x0:x1].astype(np.float32)
    w = (1.0 - dc) ** 3
    num = cv2.GaussianBlur(Ic * w, (0, 0), s)
    den = cv2.GaussianBlur(w, (0, 0), s)
    fill = np.where(den > 1e-3, num / np.maximum(den, 1e-3), Ic)
    out = I.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = (1.0 - dc) * Ic + dc * fill
    return out


# 2611 IWALY c001 (2026-11-22, user, 00:00:31:14, the green ellipse on the cheek: "it gets darker"). On a face turned to a profile or three quarters the landmarks' outline of the face
# (jaw line, forehead arc) lies out over the hair beside the cheek, and the cloth zone above was kept out of that outline: the hair's edge (hair 0.11, skin 0.35..0.5 of the picture's
# brightness, a step of the skin's own size) reached the skin smoothing as it is, whose bands are taken down across it: a band of skin along the hair, 10 to 20 px wide, came out 1.5 %
# darker (and the hair's edge softer). Now the zone is kept inside the outline too wherever the exterior (hair, the background, cloth: what the exclusion holds that is not a feature,
# and not wider than a strand or a brow: SKIN_CLOTH_EXT) is near, which is as far as the zone itself reaches (the core's ramp and its fade). Away from the exterior nothing changes: a
# dark thing inside the face (a brow, an eye, a nostril, a mole) is no cloth. False = the zone stops at the outline as before.
SKIN_CLOTH_INFACE = True
SKIN_CLOTH_EXT = 0.10        # of the face width: the exterior is what is wider than this (a brow is not: it is thinner; hair, the background and cloth are wider)


def _exterior_near(exY: Optional[np.ndarray], lm: Optional[np.ndarray], shape, y_per_src: float, wf: float, m: np.ndarray, near: float, soft: float) -> Optional[np.ndarray]:
    """0..1 at `shape`: 1 within `near` px of the face's exterior (hair, the background, cloth: what the exclusion exY holds that is not a feature (feature_exclusion), wider than
    SKIN_CLOTH_EXT of the face width), fading out over `soft` px beyond it; 0 elsewhere. Worked out round the skin mask m only. None where there is no exterior near it (or it cannot be made)."""
    if exY is None or lm is None:
        return None
    try:
        r = _roi(m, int(near + soft) + 6)
        if r is None:
            return None
        y0, y1, x0, x1 = r
        lmc = np.array(lm, np.float32, copy=True)
        if not np.isfinite(lmc[:, :2]).all():
            return None
        lmc[:, :2] = lmc[:, :2] * float(y_per_src) - np.array([x0, y0], np.float32)
        fx = feature_exclusion(lmc, (y1 - y0, x1 - x0))
        nonf = np.clip(np.clip(exY[y0:y1, x0:x1].astype(np.float32), 0, 1) - fx, 0.0, 1.0)
        ext = (nonf > 0.5).astype(np.uint8)
        ko = max(3, int(round(SKIN_CLOTH_EXT * wf)) | 1)
        ext = cv2.morphologyEx(ext, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
        if not bool(ext.any()):
            return None
        d = cv2.distanceTransform((1 - ext).astype(np.uint8), cv2.DIST_L2, 3)
        out = np.zeros(shape[:2], np.float32)
        out[y0:y1, x0:x1] = 1.0 - _ss(float(near), float(near) + float(soft), d)
        return out
    except Exception:
        return None


# 2611 IWALY c003, c010 (2026-11-22, user, 00:00:39:17 and 00:00:58:12): "the retouch of the neck is too strong, the neck's bones cannot be seen".
# The neck lines' broad steps (the flattening of the soft folds, the ring filling, the levelling, the found folds) work on the middle scale, and the
# neck's own build (the tendons, the collarbone, the hollow between them, the shadow under the chin) is middle scale too: on a small neck they took
# 1.5 to 3.5 % of the picture's brightness out of it (the structure's own contrast is 3 to 8 %), under a jaw in shade up to 9 %. Now
#  - these steps change a place only where the structure there lies ACROSS the neck, as the rings do (its brightness changes along the neck's axis):
#    the tendons run along it, a hollow or a bone's relief has no one direction, and both are left as they are (NECK_ACROSS: the cosine between the
#    neck's axis and the direction the brightness changes most in, from where .. in full; NECK_ACROSS_COH: the same for how one-directional the
#    structure is). None = off
#  - the whole of the neck lines' change of a pixel is capped (NECK_CAP: most lighter, most darker; luma 0..1), softly: a crease is 1 to 3 % deep
NECK_ACROSS = (0.45, 0.80)
NECK_ACROSS_COH = (0.20, 0.50)
NECK_CAP = (0.015, 0.006)
# ... and (2026-11-22, the same review, after the first fix: c010's neck still moved by up to 1.8 % and the shadow under the chin was lifted by 3 to 6 %):
#  - the broad steps are made at half of their value (NECK_BROAD): a neck of a young person has no soft rings to take out, and what the broad steps
#    find on it is its own modelling (the hollow above the collarbone, the shadow the chin throws). The thin creases are filled in full.
#  - the broad steps fade in below the jaw (NECK_UNDER_CHIN: from this distance from the jaw line to this one, in face widths; None = off): the
#    underside of a raised chin is a broad shadow, not a fold
NECK_BROAD = 0.5
NECK_UNDER_CHIN = (0.05, 0.30)
# (1.27.1, the user 11/27 on LNGSHOT BEEP BEEP c059: "목 가로 주름 제거와 목 피부결 보정은 별도야. 목 피부결은 과했고 주름은 제거가 맞아".) The cap above was
# laid on the whole of the neck lines' change, the thin creases' filling with it, so a crease 3 % deep came out half filled. Now NECK_CAP holds the broad
# steps only (the neck's own modelling, what IWALY's review was about); the creases' filling (_crease_lift) has a cap of its own, NECK_CREASE_CAP (most
# lighter, most darker; None: not capped), as deep as a crease of the neck gets.
NECK_CREASE_CAP = (0.05, 0.008)
NECK_CREASE_JAW = 0.6       # the jaw line's hold for the creases' filling, of its width (1: as the broad steps)


def jaw_under(lm: Optional[np.ndarray], shape, scale: float, wf: float, reach) -> Optional[np.ndarray]:
    """0 on the jaw line, 1 at reach[1] face widths from it (smooth in between; reach[0] is where it starts to rise): what is only to be changed
    away from the jaw. lm in source px, scale = px of `shape` per source px, wf in px of `shape`."""
    if lm is None or not np.isfinite(lm[2:15, :2]).all():
        return None

    def make():
        pts = np.round(lm[2:15, :2] * scale).astype(np.int32)
        far = reach[1] * wf
        x0, y0, x1, y1 = _window(shape, pts, far + 6)
        out = np.ones(shape[:2], np.float32)
        if x1 <= x0 or y1 <= y0:
            return out
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.polylines(m, [pts - np.array([x0, y0], np.int32)], False, 255, 1, cv2.LINE_AA)
        d = cv2.distanceTransform((m < 128).astype(np.uint8), cv2.DIST_L2, 3)
        out[y0:y1, x0:x1] = _ss(reach[0] * wf, reach[1] * wf, d).astype(np.float32)
        return out
    return _cached("jawunder_%.3f_%.3f" % (reach[0], reach[1]), lm, shape, scale, wf, make)


def _across_weight(Y: np.ndarray, m: np.ndarray, axis, wf: float) -> Optional[np.ndarray]:
    """0..1 at Y's size: where the structure of Y under the mask m (the neck) lies across the neck's axis (its brightness changes most along the axis, and
    in one direction), 1 outside the mask's region. None where there is no axis or no mask."""
    if axis is None:
        return None
    r = _roi(m, int(0.12 * wf) + 6)
    if r is None:
        return None
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    s = max(1.0, 0.012 * wf)
    Ys = cv2.GaussianBlur(roi, (0, 0), s)
    gx = cv2.Sobel(Ys, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(Ys, cv2.CV_32F, 0, 1, ksize=3)
    sg = max(2.0, 0.06 * wf)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sg)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sg)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sg)
    coh = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-9)
    th = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)                      # the direction the brightness changes most in
    c = np.abs(np.cos(th) * float(axis[0]) + np.sin(th) * float(axis[1]))
    out = np.ones(Y.shape, np.float32)
    out[y0:y1, x0:x1] = (_ss(NECK_ACROSS[0], NECK_ACROSS[1], c) * _ss(NECK_ACROSS_COH[0], NECK_ACROSS_COH[1], coh)).astype(np.float32)
    return out


def _cap_change(Y0: np.ndarray, Y1: np.ndarray, m: np.ndarray, cap) -> np.ndarray:
    """Y1 with its change against Y0 capped softly (most lighter cap[0], most darker cap[1]) inside the region of the mask m: small changes pass as they are,
    large ones are pressed towards the cap (c * (1 - exp(-d / c)))."""
    r = _roi(m, 6)
    if r is None:
        return Y1
    y0, y1, x0, x1 = r
    a = Y0[y0:y1, x0:x1].astype(np.float32)
    d = Y1[y0:y1, x0:x1].astype(np.float32) - a
    up, dn = max(float(cap[0]), 1e-4), max(float(cap[1]), 1e-4)
    dc = np.where(d > 0, up * (1.0 - np.exp(-np.maximum(d, 0.0) / up)), -dn * (1.0 - np.exp(-np.maximum(-d, 0.0) / dn))).astype(np.float32)
    out = Y1.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = a + dc
    return out


def _masked_blur(Y: np.ndarray, w: np.ndarray, sx: float, sy: float) -> np.ndarray:
    num = cv2.GaussianBlur(Y * w, (0, 0), sigmaX=max(0.5, sx), sigmaY=max(0.5, sy))
    den = cv2.GaussianBlur(w, (0, 0), sigmaX=max(0.5, sx), sigmaY=max(0.5, sy))
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), Y).astype(np.float32)


def _even_mid(roi: np.ndarray, w: np.ndarray, wf: float, sig, cap=None) -> np.ndarray:
    """What evens out the middle scale of roi: the broad level minus the level at the fine scale (both measured on
    w only), capped (cap = (most lift, most darkening); default FOLD_LEVEL_CAP)."""
    cp = FOLD_LEVEL_CAP if cap is None else cap
    mid = _masked_blur(roi, w, sig[0] * wf, sig[0] * wf)
    low = _masked_blur(roi, w, sig[1] * wf, sig[1] * wf)
    return np.clip(low - mid, -cp[1], cp[0])


def _fold_level(Y: np.ndarray, band: np.ndarray, skin: np.ndarray, excl: Optional[np.ndarray], wf: float,
                k: float, edges: Optional[np.ndarray] = None, fade_excl=None, fade_edge=None, cap=None) -> np.ndarray:
    """Even out a fold's soft shading inside its band (luma): the fold's own scale goes, the face's broad modelling
    and the skin's fine texture stay. Lips, nostrils and eyes (excl) are out of the reference, and the band fades
    out before them."""
    if k < 1e-4:
        return Y
    r = _roi(band, int(3 * FOLD_LEVEL_SIG[1] * wf) + 8)
    if r is None:
        return Y
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    b = np.clip(band[y0:y1, x0:x1].astype(np.float32), 0, 1)
    w = np.clip(skin[y0:y1, x0:x1].astype(np.float32), 0, 1)
    if excl is not None:
        e = np.clip(excl[y0:y1, x0:x1].astype(np.float32), 0, 1)
        d_ = max(3, int(0.03 * wf) | 1)
        w = w * (1.0 - cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_, d_))))
        fx_ = FOLD_LEVEL_EXCL if fade_excl is None else fade_excl
        d2 = max(3, int(fx_[0] * wf) | 1)
        e2 = cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d2, d2)))
        b = b * (1.0 - np.clip(cv2.GaussianBlur(e2, (0, 0), max(1.0, fx_[1] * wf)), 0, 1))
    if edges is not None:
        # a strand of hair or a sharp edge in the band is left as it is, and the skin round it is evened less the
        # nearer it is: lifted right up to it, a dark strand stood out as a notch (2611 cut 011)
        h = np.clip(edges[y0:y1, x0:x1].astype(np.float32), 0, 1)
        w = w * (1.0 - h)
        fe_ = FOLD_LEVEL_EDGE if fade_edge is None else fade_edge
        d3 = max(3, int(fe_[0] * wf) | 1)
        h = cv2.dilate(h, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d3, d3)))
        b = b * (1.0 - np.clip(cv2.GaussianBlur(h, (0, 0), max(1.0, fe_[1] * wf)), 0, 1))
    out = Y.astype(np.float32, copy=True)
    d_ = _even_mid(roi, w, wf, FOLD_LEVEL_SIG, cap)
    if FOLD_LEVEL_LIFT_ONLY:
        # (11/24 IWALY c016 f38: the levelling darkened the lit cheek beside a turned face's fold: a dark patch with the band's outline)
        d_ = np.maximum(d_, 0.0)
    out[y0:y1, x0:x1] = roi + k * b * d_
    return out


# (Mac IWALY, 11/24) the Mac batch's own face changes, on in its control.json engine_cfg; the app's defaults since 1.26.2 (2611 LNGSHOT QA
# 11/26, 4K close-ups: without them a beanie's knit and the hair over the forehead were smoothed and a line ran inside the jaw's outline)
FACE_HAIR_HOLD = 1.0       # > 0: hair / cover over the face (face parsing + the hair class) takes the face's retouch back there (job mask face_hold)
FOLD_EDGE_FADE = 1.0       # > 0: the nasolabial / mouth line bands fade in from their own edge (no rim)
FINAL_NASO_IN_BAND = 1.0   # > 0: the last pass's nasolabial lift only inside the nasolabial band's mask
FOLD_LEVEL_LIFT_ONLY = True   # True: the fold levelling only lifts (a fold is darker than the skin round it; nothing in its band is darkened)
SKIN_EDGE_KEEP = 0.01      # > 0: the skin smoothing fades in from the skin area's own edge over this many face widths (the jaw's contour
                          # against the neck's shade was smoothed away: a bright band inside the jaw line and a dark one under it, c016 f38)
FACE_NOSE_ADD = 0.8       # > 0: the nose (bridge, tip, wings from the landmarks) is added to the skin area at this weight where the skin
                          # model left it out (a shiny nose tip is not 'skin coloured': the nose was not retouched at all, c016)


def _skin_edge_ramp(m: np.ndarray, wf: float) -> np.ndarray:
    rad = max(2.0, SKIN_EDGE_KEEP * wf)
    inside = cv2.distanceTransform((m > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    t = np.clip(inside / rad, 0.0, 1.0)
    return cv2.GaussianBlur((t * t * (3.0 - 2.0 * t)).astype(np.float32), (0, 0), max(1.0, 0.25 * rad))


def _nose_area(lm: np.ndarray, shape, wf: float) -> Optional[np.ndarray]:
    try:
        pts = np.rint(lm[27:36, :2]).astype(np.int32)
        m = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(pts), 1)
        d = max(3, int(0.035 * wf) | 1)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
        # the nostrils' shadows are the nose's shape: kept out
        nost = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(nost, cv2.convexHull(np.rint(lm[31:36, :2]).astype(np.int32)), 1)
        m = m.astype(np.float32) * (1.0 - 0.7 * nost.astype(np.float32))
        return cv2.GaussianBlur(m, (0, 0), max(1.0, 0.02 * wf))
    except Exception:
        return None


def _neck_level(Y: np.ndarray, m: np.ndarray, hold: Optional[np.ndarray], wf: float, k: float, axis=None) -> np.ndarray:
    """Even out the neck's soft rings and bands (luma), measured on the neck only; hold (the jaw line) keeps the
    jaw's own shadow."""
    if k < 1e-4:
        return Y
    r = _roi(m, int(3 * NECK_LEVEL_SIG[1] * wf) + 8)
    if r is None:
        return Y
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    mm = np.clip(m[y0:y1, x0:x1].astype(np.float32), 0, 1)
    d = _even_mid(roi, (mm > 0.3).astype(np.float32), wf, NECK_LEVEL_SIG, NECK_LEVEL_CAP)
    if hold is not None:
        mm = mm * hold[y0:y1, x0:x1]
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = roi + k * mm * d
    return out


NECK_RING = 0.8            # 2611 cut 024: the soft rings across the neck (a tenth of the face high) stayed at 강하게
NECK_RING_HW = (0.35, 0.10)  # the closing's width and height (share of the face width): lies across the neck


def _ring_fill(Y: np.ndarray, m: np.ndarray, hold: Optional[np.ndarray], wf: float, k: float, axis=None,
               cap: float = FOLD_BROAD_CAP) -> np.ndarray:
    """Lift the broad soft rings across the neck: darker than the skin above and below them at a tenth of the face
    width, measured with a wide flat closing turned to lie across the neck. Luma only, never darker; hold (the
    jaw line) keeps the jaw's own shadow."""
    if k < 1e-4:
        return Y
    w_, h_ = NECK_RING_HW
    r = _roi(m, int(w_ * wf) + 8)
    if r is None:
        return Y
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    mm = m[y0:y1, x0:x1].astype(np.float32)
    Ys = cv2.GaussianBlur(roi, (0, 0), max(1.0, 0.006 * wf))
    W, H = max(3, int(w_ * wf) | 1), max(3, int(h_ * wf) | 1)
    se = np.zeros((max(W, H), max(W, H)), np.uint8)
    cv2.ellipse(se, (se.shape[1] // 2, se.shape[0] // 2), (W // 2, H // 2),
                float(np.degrees(np.arctan2(-axis[0], axis[1]))) if axis is not None else 0.0, 0, 360, 1, -1)
    bh = cv2.morphologyEx(Ys, cv2.MORPH_BLACKHAT, se)
    bh = cv2.GaussianBlur(np.clip(bh, 0, cap), (0, 0), max(1.0, 0.012 * wf))
    if hold is not None:
        mm = mm * hold[y0:y1, x0:x1]
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = roi + k * mm * bh
    return out


def _fold_find(Y: np.ndarray, band: np.ndarray, wf: float, width: float) -> np.ndarray:
    """Where in the search band the fold really is: a dark valley at the fold's width (curved strongly across,
    little along), darker than the skin beside it. Returns 0..1 at Y resolution (only inside the band's ROI).
    Continuous, so it does not blink from frame to frame."""
    out = np.zeros(Y.shape, np.float32)
    r = _roi(band, int(4 * width) + 6)
    if r is None:
        return out
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    bb = band[y0:y1, x0:x1].astype(np.float32)
    sv = max(1.0, 0.45 * width)
    Yh = cv2.GaussianBlur(roi, (0, 0), sv)
    Ixx = cv2.Sobel(Yh, cv2.CV_32F, 2, 0, ksize=3)
    Iyy = cv2.Sobel(Yh, cv2.CV_32F, 0, 2, ksize=3)
    Ixy = cv2.Sobel(Yh, cv2.CV_32F, 1, 1, ksize=3)
    tr = Ixx + Iyy
    disc = np.sqrt((Ixx - Iyy) ** 2 + 4 * Ixy * Ixy)
    l1 = 0.5 * (tr + disc)
    l2 = 0.5 * (tr - disc)
    line = np.where(l1 > 1e-7, 1 - _ss(0.35, 0.8, np.abs(l2) / np.maximum(l1, 1e-7)), 0.0).astype(np.float32)
    # depth against the skin a fold-width or two to either side
    Ym = cv2.GaussianBlur(roi, (0, 0), max(0.8, 0.25 * width))
    wsk = (bb > 0.02).astype(np.float32)
    sl = max(2.0, 1.6 * width)
    b0 = _gm(Ym, wsk, sl)
    dev = Ym - b0
    tex = np.sqrt(np.maximum(_gm(dev * dev, wsk, sl), 0)) + 0.003
    wv = wsk * np.exp(-(np.clip(-dev, 0, None) / tex) ** 2)
    base = _gm(Ym, wv, sl)
    D = np.clip(base - Ym, 0, 0.3)
    rel = D / np.maximum(base, 0.02)                          # depth relative to the skin's level (any grade)
    ev = _ss(0.015, 0.08, rel) * line * np.clip(bb * 1.5, 0, 1)
    rd = max(1, int(round(0.6 * width)))
    ev = cv2.dilate(ev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rd + 1, 2 * rd + 1)))
    ev = np.clip(cv2.GaussianBlur(ev, (0, 0), max(0.8, 0.5 * width)) * 1.4, 0, 1)
    out[y0:y1, x0:x1] = ev
    return out


def _gm(x: np.ndarray, w: np.ndarray, sig: float) -> np.ndarray:
    """Gaussian mean of x weighted by w (falls back to the plain blur where w has no support)."""
    num = cv2.GaussianBlur(x * w, (0, 0), sig)
    den = cv2.GaussianBlur(w, (0, 0), sig)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), cv2.GaussianBlur(x, (0, 0), sig))


SKIN_CHROMA = 0.3    # colour smoothing relative to brightness smoothing (fit to a hand retouch: 0.55 overdid colour)


def _ss(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def _croi(y0, y1, x0, x1, ys, cs_):
    """Luma ROI -> the same area in the chroma planes (any subsampling)."""
    fy, fx = cs_[0] / ys[0], cs_[1] / ys[1]
    c0, d0 = int(y0 * fy), int(x0 * fx)
    c1 = min(cs_[0], max(c0 + 1, int(np.ceil(y1 * fy))))
    d1 = min(cs_[1], max(d0 + 1, int(np.ceil(x1 * fx))))
    return c0, c1, d0, d1


# (12/02, MG SUNRISE feedback slide 10 "블러 영역 입 안과 치아까지": 008 f100, a head thrown back, the mouth's landmarks on the chin: the open mouth's dark
# corner was filled as a dark spot (5 of its 8 levels), the slit lifted. A spot is round and small; a mouth, an eye's slit, a shadow's edge is a long dark
# line) BLEMISH_SLIT_GUARD: no spot is filled on a dark line (black-hat of [0] of the face width deeper than [1] of the local brightness) at least [2] of
# the face width long and [3] times longer than wide, grown by [4]. Found on the picture itself, so it holds where the landmarks slid. None = off.
BLEMISH_SLIT_GUARD = None
BLEMISH_SLIT_GUARD_ON = (0.06, 0.06, 0.12, 3.0, 0.02)


def _slit_guard(Y: np.ndarray, reg: np.ndarray, wf: float) -> Optional[np.ndarray]:
    """0..1 at Y's size: the long dark lines (BLEMISH_SLIT_GUARD) inside reg's reach; None: none."""
    size, thr, span, elong, grow = BLEMISH_SLIT_GUARD
    r = _roi(reg, int(0.1 * wf) + 8)
    if r is None:
        return None
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    k = max(5, int(size * wf) | 1)
    base = cv2.GaussianBlur(roi, (0, 0), max(2.0, 0.05 * wf)) + 0.02
    bh = cv2.morphologyEx(cv2.GaussianBlur(roi, (0, 0), 1.0), cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) / base
    n, lab, st, _c = cv2.connectedComponentsWithStats((bh > thr).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if st[i, 4] < 20:
            continue
        sub = lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i
        ys, xs = np.nonzero(sub)
        ev = np.linalg.eigvalsh(np.cov(np.c_[xs, ys].T.astype(np.float64)))
        L_, W_ = 4.0 * float(np.sqrt(max(ev[1], 1e-9))), 4.0 * float(np.sqrt(max(ev[0], 1e-9)))
        if L_ >= span * wf and L_ >= elong * max(W_, 1.0):
            keep[i] = True
    if not keep.any():
        return None
    m = keep[lab].astype(np.uint8)
    rg = max(1, int(round(grow * wf)))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rg + 1, 2 * rg + 1)))
    out = np.zeros(Y.shape, np.float32)
    out[y0:y1, x0:x1] = np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, 0.01 * wf)) * 1.5, 0, 1)
    return out


# (12/02, MG SUNRISE feedback slides 6 "목 블러 범위", 16 "목 부분 블러의 경계가 잘 보여서 풀어서": the neck mask stopped mid-neck where the lower neck lies
# in the collar's shade (NECK_DARK), and its edge was a line between smoothed and raw skin) the neck mask's edge fades in from inside over this share of the
# face width (eroded by it, then blurred by half of it): no edge of the neck's retouch is sharper than that. None / 0 = off.
NECK_MASK_FEATHER = None
NECK_MASK_FEATHER_ON = 0.06


def _feather_in(m: np.ndarray, r: float) -> np.ndarray:
    """m (0..1) with its edge faded in from inside over about r px: eroded by r/2, blurred by r/2 (never larger than m)."""
    r = max(1.0, float(r))
    k = max(1, int(round(0.5 * r)))
    e = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    return np.minimum(m, cv2.GaussianBlur(e, (0, 0), max(1.0, 0.5 * r))).astype(np.float32)


def _blemish(Y, Cb, Cr, mY, mC, k: float, size: float, cs: float):
    """Remove small dark or red spots (blemishes, acne, small moles) inside the skin mask.

    A spot is a blob (curved in both directions, unlike a hair strand or a crease) that is darker or redder
    than the skin around it by clearly more than the skin's own texture, and no larger than `size` (Y px).
    Its broad shading and colour are replaced by the surrounding skin's; the finest texture stays. The test
    is continuous (no on/off threshold), so spots fade in and out smoothly from frame to frame."""
    r = _roi(mY, int(2.5 * size) + 6)
    if r is None or k < 1e-4:
        return Y, Cb, Cr
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    mm = mY[y0:y1, x0:x1].astype(np.float32)
    sig_s = max(0.6, 0.10 * size)            # finer than this is texture and stays
    sig_l = max(2.0, 0.85 * size)            # the skin around a spot
    Ys = cv2.GaussianBlur(roi, (0, 0), sig_s)
    wsk = (mm > 0.05).astype(np.float32)
    base0 = _gm(Ys, wsk, sig_l)
    dev = Ys - base0
    tex = np.sqrt(np.maximum(_gm(dev * dev, wsk, sig_l), 0)) + 0.004
    # the surround without the spot itself (dark outliers do not count)
    w = wsk * np.exp(-(np.clip(-dev, 0, None) / tex) ** 2)
    base = _gm(Ys, w, sig_l)
    D = np.clip(base - Ys, 0, 0.2)
    # blob test on the Hessian at the spot scale: both curvatures positive (a dark dot), not a line
    Yh = cv2.GaussianBlur(roi, (0, 0), max(0.7, 0.28 * size))
    Ixx = cv2.Sobel(Yh, cv2.CV_32F, 2, 0, ksize=3)
    Iyy = cv2.Sobel(Yh, cv2.CV_32F, 0, 2, ksize=3)
    Ixy = cv2.Sobel(Yh, cv2.CV_32F, 1, 1, ksize=3)
    tr = Ixx + Iyy
    disc = np.sqrt((Ixx - Iyy) ** 2 + 4 * Ixy * Ixy)
    l1 = 0.5 * (tr + disc)
    l2 = 0.5 * (tr - disc)
    blob = np.where(l1 > 1e-6, _ss(0.08, 0.40, l2 / np.maximum(l1, 1e-6)), 0.0).astype(np.float32)
    blob = cv2.GaussianBlur(blob, (0, 0), max(0.8, 0.35 * size))
    # depth judged against the skin's own level: the same spot is a smaller code-value step on a face in a
    # dark or coloured grade than in daylight
    rel = D / np.maximum(base, 0.05)
    # a short mark (a small scratch, a dry flake, a thin spot) is not round but is no line either: a crease or a
    # hair runs on. Dark marks whose whole extent is within the spot size count like a blob.
    # (from a hand retouched shot, TEST003: the one mark the retoucher took was such a short streak)
    cand = ((D / tex > 1.6) & (rel > 0.015) & (mm > 0.5)).astype(np.uint8)
    short = np.zeros_like(blob)
    if cand.any():
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        ok_ = (np.maximum(st_[:, 2], st_[:, 3]) <= 1.0 * size) & (st_[:, 4] >= 3)
        ok_[0] = False
        if ok_.any():
            short = ok_[lab_].astype(np.float32)
            short = cv2.GaussianBlur(short, (0, 0), max(0.6, 0.15 * size))
    score = _ss(1.2, 2.8, D / tex) * _ss(0.012, 0.05, rel) * np.clip(np.maximum(blob * 1.6, short * 1.5), 0, 1)
    # only with skin all around: where the skin meets hair, a hat brim or the jaw shadow, the dark side bleeds
    # into the skin's edge and looks like a spot (the hand retouch never touched those)
    rin = max(1, int(round(0.6 * size)))
    inner = cv2.erode((mm > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rin + 1, 2 * rin + 1)))
    inner = cv2.GaussianBlur(inner.astype(np.float32), (0, 0), max(0.6, 0.3 * size))
    score = score * inner
    # redness (acne) in the colour planes, measured at luma resolution
    c0, c1, d0, d1 = _croi(y0, y1, x0, x1, Y.shape, Cr.shape)
    Crr = cv2.resize(Cr[c0:c1, d0:d1], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) \
        if Cr.shape != Y.shape else Cr[y0:y1, x0:x1]
    Crs = cv2.GaussianBlur(Crr.astype(np.float32), (0, 0), sig_s)
    cbase0 = _gm(Crs, wsk, sig_l)
    cdev = Crs - cbase0
    ctex = np.sqrt(np.maximum(_gm(cdev * cdev, wsk, sig_l), 0)) + 0.002
    cw = wsk * np.exp(-(np.clip(cdev, 0, None) / ctex) ** 2)
    cbase = _gm(Crs, cw, sig_l)
    R = np.clip(Crs - cbase, 0, 0.1)
    rscore = _ss(1.5, 3.0, R / ctex) * _ss(0.004, 0.015, R) * np.clip(blob * 1.6 + 0.3, 0, 1)
    spot = np.maximum(score, rscore * inner)
    # the test is strongest in the middle of a spot: spread it over the whole spot so no ring is left
    rd = max(1, int(round(0.5 * size)))
    spot = cv2.dilate(spot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rd + 1, 2 * rd + 1)))
    spot = np.clip(cv2.GaussianBlur(spot, (0, 0), max(0.6, 0.25 * size)) * 1.3, 0, 1) * mm
    Yo = Y.astype(np.float32, copy=True)
    Yo[y0:y1, x0:x1] = roi + k * spot * D
    # colour: back to the surrounding skin's colour where a spot was taken
    Cbo, Cro = Cb.astype(np.float32, copy=True), Cr.astype(np.float32, copy=True)
    if Cb.shape == Y.shape:
        c0, c1, d0, d1 = y0, y1, x0, x1
        spc = spot
    else:
        spc = cv2.resize(spot, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
    sgc, slc = max(0.5, sig_s * cs), max(1.0, sig_l * cs)
    wkc = (cv2.resize(wsk, (d1 - d0, c1 - c0), interpolation=cv2.INTER_NEAREST) if spc.shape != wsk.shape else wsk)
    for P, O in ((Cb, Cbo), (Cr, Cro)):
        pr = P[c0:c1, d0:d1].astype(np.float32)
        ps = cv2.GaussianBlur(pr, (0, 0), sgc)
        wexcl = wkc * (1 - np.clip(spc * 2, 0, 1))
        pb = _gm(ps, wexcl, slc)
        O[c0:c1, d0:d1] = pr + k * spc * np.clip(pb - ps, -0.06, 0.06)
    return Yo, Cbo, Cro


# ----------------------------------------------------------------------------- flaws found by detect.py (1.19)
FOLD_ZONE_OLD = False     # with 팔자주름·입가주름 on, the pre-1.19 spot finder still works along those folds
DET_ON = True              # False: every correction looks for its flaw itself, on the frame, at one size (before 1.19)
DET_SURE = (0.45, 0.85)        # score from which a flaw is sure enough for the grain band inside it to be given up .. in full
DET_FINE = (0.04, 0.5, 1.2)    # what is finer than this stays inside a filled spot (share of the spot size, px floor and cap):
                               # the picture's own grain at pixel size; the grain protection of the skin around is not changed


def spot_size(job, wf: float) -> float:
    """The largest spot's diameter in pixels of a picture where the face is wf pixels wide."""
    return max(2.0, (0.012 + 0.05 * job.blemish_size) * wf)


DET_WF_MAX = 640.0         # the face is at most this many pixels wide on the picture the flaws are looked for on
DET_SRC = True             # read the piece from the original where it has clearly more pixels than the analysis picture
DET_SRC_GAIN = 1.25        # "clearly more": this many times the analysis picture's


def _det_wanted(v) -> bool:
    """A correction that works from the detection maps is on (잡티 제거, 목주름, 목 오돌토돌)."""
    return any(v.get(k, 0) > 1e-4 for k in ("blemish", "neck_lines", "neck_bumps"))


DET_CACHE: Optional[str] = None   # (11/24) a folder: the score maps of each frame and person kept there and used again while everything they are
                                  # made from is the same (the original's piece, the masks there, the landmarks, the face's size, the detector's settings
                                  # and code). A render again after a fix of the apply (most feedback) skips the detection, the most of the masks'
                                  # time (78 %, 2611 IWALY c057). None: off (the app). The batch sets it per cut
_DETC = {"hit": 0, "miss": 0, "fail": 0}
_DETC_CODE: list = []


def _det_key(cut, px, t: int, job, lm, rgb_u8) -> Optional[str]:
    """What the score maps of _det_raw_make depend on, as one hash (None: not to be kept)."""
    import hashlib
    import inspect
    from . import spotnet_run as SR
    v = job.v
    use_sk = v.get("blemish", 0) > 1e-4
    use_nk = _det_wanted(v)
    sk = job.masks.get("skinx") if use_sk else None
    nk = job.masks.get("neck") if use_nk else None
    if sk is None and nk is None:
        return None
    h = hashlib.blake2b(digest_size=20)
    if not _DETC_CODE:
        src_ = []
        for mod in (DT, SR):
            try:
                src_.append(open(mod.__file__, "rb").read())
            except Exception:
                src_.append(repr(mod).encode())
        src_.append(inspect.getsource(_det_raw_make).encode() + inspect.getsource(_det_fuse).encode())
        _DETC_CODE.append(hashlib.blake2b(b"\0".join(src_), digest_size=16).hexdigest())
    _det_cfg()
    cfg = {k: v_ for k, v_ in vars(DT).items() if k.isupper() and isinstance(v_, (int, float, str, tuple, bool, type(None)))}
    scfg = {k: (str(v_) if k == "MODEL" else v_) for k, v_ in vars(SR).items() if k.isupper() and isinstance(v_, (int, float, str, tuple, bool, type(None), type(SR.MODEL)))}
    try:
        from ..warp.render import _vs_for
        vs_ = repr(_vs_for(cut))
    except Exception:
        vs_ = "?"
    try:
        st_ = os.stat(str(cut.source))
        srcid = f"{cut.source}|{st_.st_size}|{int(st_.st_mtime)}"
    except Exception:
        srcid = str(getattr(cut, "source", ""))
    h.update(repr((_DETC_CODE[0], sorted(cfg.items()), sorted(scfg.items()), SR.available(), vs_, srcid, int(t), DET_WF_MAX, DET_SRC, DET_SRC_GAIN,
                   float(px.sx), float(px.sy), tuple(rgb_u8.shape), float(job.wf_src), float(job.blemish_size), use_sk, use_nk)).encode())
    h.update(np.ascontiguousarray(np.asarray(lm, np.float32)).tobytes())
    for m in (sk, nk):
        if m is None:
            h.update(b"none")
        else:
            a = np.ascontiguousarray(m)
            h.update(repr((a.shape, str(a.dtype))).encode())
            h.update(a.tobytes())
    if not DET_SRC:
        h.update(np.ascontiguousarray(rgb_u8).tobytes())
    return h.hexdigest()


def _det_raw(cut, px, t: int, job, lm: np.ndarray, rgb_u8: np.ndarray) -> Optional[dict]:
    """_det_raw_make, kept in DET_CACHE when it is set."""
    if not DET_CACHE:
        return _det_raw_make(cut, px, t, job, lm, rgb_u8)
    try:
        key = _det_key(cut, px, t, job, lm, rgb_u8)
    except Exception:
        _DETC["fail"] += 1
        key = None
    if key is None:
        return _det_raw_make(cut, px, t, job, lm, rgb_u8)
    path = os.path.join(DET_CACHE, key[:2], key + ".npz")
    if os.path.exists(path):
        try:
            with np.load(path, allow_pickle=False) as z:
                if int(z["none"]):
                    _DETC["hit"] += 1
                    return None
                maps = {k[2:]: z[k] for k in z.files if k.startswith("m_")}
                d = dict(box=tuple(float(x) for x in z["box"]), maps=maps, thumb=z["thumb"], src=bool(z["src"]), wf=float(z["wf"]))
            _DETC["hit"] += 1
            return d
        except Exception:
            _DETC["fail"] += 1
    d = _det_raw_make(cut, px, t, job, lm, rgb_u8)
    _DETC["miss"] += 1
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as f:
            if d is None:
                np.savez(f, none=np.array(1))
            else:
                np.savez_compressed(f, none=np.array(0), box=np.array(d["box"], np.float64), thumb=d["thumb"], src=np.array(bool(d.get("src"))),
                                    wf=np.array(float(d["wf"])), **{"m_" + k: m for k, m in d["maps"].items()})
        os.replace(tmp, path)
    except Exception:
        _DETC["fail"] += 1
    return d


def _det_raw_make(cut, px, t: int, job, lm: np.ndarray, rgb_u8: np.ndarray) -> Optional[dict]:
    """One frame's score maps for a job, on the best picture there is of its face and neck: a piece of the original
    at (up to) its own resolution where the analysis picture is a reduced copy (a 4K original seen at 1920: fine
    lines and small spots are gone from the copy), else the analysis picture itself. Never a reduced picture made
    larger. The masks, the landmarks and the frame number are the analysis picture's; the piece is in the same
    display view."""
    v = job.v
    sk = job.masks.get("skinx") if v.get("blemish", 0) > 1e-4 else None
    nk = job.masks.get("neck") if _det_wanted(v) else None
    if sk is None and nk is None:
        return None
    reg = sk if nk is None else (nk if sk is None else np.maximum(sk, nk))
    wf_p = float(job.wf_src) * px.sx
    r = _roi(reg, int(0.08 * wf_p) + 4)
    if r is None or wf_p < 8:
        return None
    y0, y1, x0, x1 = r
    want = min(1.0 / px.sx, DET_WF_MAX / max(wf_p, 1.0))        # picture pixels per analysis pixel wanted
    img = None
    from_src = False
    if DET_SRC and want > DET_SRC_GAIN:
        try:
            from ..core import frames as FRM
            from ..warp.render import _vs_for
            sc = FRM.source_crops(px, vs=_vs_for(cut))
            if sc is not None:
                # steps of an eighth: the reader of the piece goes on while the step stays the same
                scale = float(np.clip(round(want * px.sx * 8.0) / 8.0, 0.125, 1.0))
                bx = (int(x0 / px.sx) // 2 * 2, int(y0 / px.sy) // 2 * 2,
                      min(int(px.info.width), -(-int(np.ceil(x1 / px.sx)) // 2) * 2),
                      min(int(px.info.height), -(-int(np.ceil(y1 / px.sy)) // 2) * 2))
                img = sc.piece(t, bx, scale)
                from_src = True
                # the piece's place in analysis pixels (it was widened to whole source pixels)
                x0f, y0f, x1f, y1f = bx[0] * px.sx, bx[1] * px.sy, bx[2] * px.sx, bx[3] * px.sy
        except Exception:
            import traceback
            traceback.print_exc()
            img = None
    if img is None:
        img = rgb_u8[y0:y1, x0:x1]
        x0f, y0f, x1f, y1f = float(x0), float(y0), float(x1), float(y1)
        if wf_p > DET_WF_MAX * 1.1:
            f_ = DET_WF_MAX / wf_p
            img = cv2.resize(img, (max(8, int(round(img.shape[1] * f_))), max(8, int(round(img.shape[0] * f_)))),
                             interpolation=cv2.INTER_AREA)
    hd, wd = img.shape[:2]
    fx, fy = wd / max(x1f - x0f, 1e-6), hd / max(y1f - y0f, 1e-6)
    # analysis pixels -> picture pixels
    A = np.array([[fx, 0, -x0f * fx], [0, fy, -y0f * fy]], np.float32)

    def to_pic(m):
        return None if m is None else cv2.warpAffine(m.astype(np.float32), A, (wd, hd), flags=cv2.INTER_LINEAR,
                                                     borderValue=0)
    Y, Cb, Cr = rgb_to_ycc(img.astype(np.float32) / 255.0)
    lmd = np.asarray(lm, np.float32)[:, :2].copy()
    lmd[:, 0] = (lmd[:, 0] - x0f) * fx
    lmd[:, 1] = (lmd[:, 1] - y0f) * fy
    wf_d = wf_p * fx
    _det_cfg()
    maps = DT.detect(Y, Cb, Cr, to_pic(sk), to_pic(nk), wf_d, spot_size(job, wf_d), neck_axis(lmd), lmd,
                     net=_spot_net(job, img.astype(np.float32) / 255.0, wf_d))
    if FINAL_MOLE_AGREE:
        maps["mole"] = _mole_vote(Y, Cr, to_pic(sk), to_pic(nk), wf_d, lmd)
    th = cv2.resize(Y, (max(4, wd // 4), max(4, hd // 4)), interpolation=cv2.INTER_AREA)
    return dict(box=(x0f, y0f, x1f, y1f), maps={k: (np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8) for k, m in maps.items()},
                thumb=(np.clip(th, 0, 1) * 255 + 0.5).astype(np.uint8), src=from_src, wf=float(wf_d))


DET_ALIGN = 0.006          # of the face width: how far a neighbour's score may sit from this frame's (the alignment's slack)
DET_SAME = 0.07            # brightness difference (0..1) from which a neighbour's picture is not this frame's skin (a hand, a turn)
DET_CONFIRM = (0.10, 0.40)  # the neighbours' score from which a flaw found here counts .. counts in full


DET_LAND = None                 # (0.22, 0.30, 0.10) as made; off by default: it did not change c038 f58 and moved other frames both ways (j3156a) # (12/14, beep c038 f58, a fast turn: j3155c) a neighbour's scores are carried here by the landmarks' motion; on the
                                # turn that put f59's dot 32 px beside f58's (and f60's 65 px), on skin that looks the same, so the neighbour said
                                # "no spot here" of a real spot and its score went down (what had held it up was the shade beside the nose, found
                                # as a spot on the neighbour and carried onto the dot by the same error). The neighbour's own picture (the
                                # detection's thumb, band-passed) is set on this frame's within [0] of the face width; where it lands clearly
                                # better there (the match at least [1], and [2] better than where the landmarks put it) its scores are carried
                                # there. Where the landmarks are right nothing changes. None: by the landmarks alone (as before)


def _det_land(th_t: np.ndarray, ths: np.ndarray, wf: float):
    """(dx, dy) in thumb pixels by which the carried neighbour thumb ths lands better on this frame's th_t, or None."""
    reach, lo, gain = (float(x) for x in DET_LAND)
    r = int(round(reach * float(wf) / 4.0))
    h, w = th_t.shape
    if r < 1 or h - 2 * r < 24 or w - 2 * r < 24:
        return None
    ok = ths >= 0
    if float(ok[r:h - r, r:w - r].mean()) < 0.6:
        return None
    bp = lambda a: cv2.GaussianBlur(a, (0, 0), 1.0) - cv2.GaussianBlur(a, (0, 0), 4.0)
    src = bp(np.where(ok, ths, float(ths[ok].mean()))) * cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 2.0)
    res = cv2.matchTemplate(src.astype(np.float32), bp(th_t)[r:h - r, r:w - r].astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, best, _, at = cv2.minMaxLoc(res)
    if best < lo or best - float(res[r, r]) < gain:
        return None
    # this frame's picture is found in the carried one at (at - r): the carried one moves back by that
    return float(r - at[0]), float(r - at[1])


def _det_fuse(own: dict, others: list) -> dict:
    """The frame's score maps held steady through time. others: [(weight, det of a neighbouring frame, A)], A the
    similarity that carries that frame's analysis pixels onto this frame's (the face's own motion).

    A flaw is on the skin for as long as the skin is in view; grain is new on every frame. So each neighbour's
    scores are carried onto this frame, and
    - where a neighbour's picture is not this frame's picture (something in front of the skin, a turn, a blur, the
      alignment off: its carried brightness differs) it has no say there;
    - a score found here that the neighbours do not have is taken down (grain taken for a spot);
    - a score the neighbours have and this frame misses (the grain hid it) is raised.
    With no neighbour that has a say, the frame's own scores stand: nothing is carried across a cut, a cover or a
    failed alignment, and nothing lags behind (the window is the same both ways)."""
    if not others:
        return own
    hd, wd = next(iter(own["maps"].values())).shape
    x0, y0, x1, y1 = own["box"]
    fx, fy = wd / max(x1 - x0, 1e-6), hd / max(y1 - y0, 1e-6)
    Tt = np.array([[fx, 0, -x0 * fx], [0, fy, -y0 * fy], [0, 0, 1]], np.float64)
    th_t = own["thumb"].astype(np.float32) / 255.0
    rad = max(1, int(round(DET_ALIGN * own.get("wf", 300.0))))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    acc = {k: np.zeros((hd, wd), np.float32) for k in own["maps"]}
    wn = np.zeros((hd, wd), np.float32)
    wtot = 0.0
    for w, ds, A in others:
        if ds is None or not ds.get("maps"):
            continue
        hs, ws = next(iter(ds["maps"].values())).shape
        sx0, sy0, sx1, sy1 = ds["box"]
        gx, gy = ws / max(sx1 - sx0, 1e-6), hs / max(sy1 - sy0, 1e-6)
        Ts_inv = np.array([[1 / gx, 0, sx0], [0, 1 / gy, sy0], [0, 0, 1]], np.float64)
        A3 = np.vstack([np.asarray(A, np.float64), [0, 0, 1]])
        Mm = (Tt @ A3 @ Ts_inv)[:2].astype(np.float32)
        # the same skin? the neighbour's picture carried here against this frame's (a quarter of the size)
        q = np.diag([0.25, 0.25, 1.0])
        qi = np.diag([4.0, 4.0, 1.0])
        Mt = (q @ np.vstack([Mm, [0, 0, 1]]) @ qi)[:2].astype(np.float32)
        ths = cv2.warpAffine(ds["thumb"].astype(np.float32) / 255.0, Mt, (th_t.shape[1], th_t.shape[0]),
                             flags=cv2.INTER_LINEAR, borderValue=-1.0)
        if DET_LAND is not None:
            sh_ = _det_land(th_t, ths, own.get("wf", 300.0))
            if sh_ is not None:
                Mm = Mm.copy()
                Mm[0, 2] += 4.0 * sh_[0]
                Mm[1, 2] += 4.0 * sh_[1]
                Mt = (q @ np.vstack([Mm, [0, 0, 1]]) @ qi)[:2].astype(np.float32)
                ths = cv2.warpAffine(ds["thumb"].astype(np.float32) / 255.0, Mt, (th_t.shape[1], th_t.shape[0]),
                                     flags=cv2.INTER_LINEAR, borderValue=-1.0)
        dif = cv2.GaussianBlur(np.abs(ths - th_t), (0, 0), 1.5)
        g = np.exp(-np.square(dif / DET_SAME)) * (ths >= 0)
        g = cv2.resize(g.astype(np.float32), (wd, hd), interpolation=cv2.INTER_LINEAR) * float(w)
        for k in acc:
            ms = ds["maps"].get(k)
            if ms is None:
                continue
            mw = cv2.warpAffine(ms, Mm, (wd, hd), flags=cv2.INTER_LINEAR, borderValue=0)
            acc[k] += g * cv2.dilate(mw, se).astype(np.float32) / 255.0
        wn += g
        wtot += float(w)
    if wtot <= 0:
        return own
    conf = np.clip(wn / (0.5 * wtot), 0, 1)                     # how much the neighbours have a say at each point
    out = {}
    for k, m in own["maps"].items():
        o = m.astype(np.float32) / 255.0
        p = acc[k] / np.maximum(wn, 1e-3)                       # what the neighbours found here
        if k == "protect":
            f = np.maximum(o, p * conf)                         # kept wherever any frame says so
        else:
            both = (o + p * wn) / (1.0 + wn)
            f = conf * both * _ss(DET_CONFIRM[0], DET_CONFIRM[1], p) + (1.0 - conf) * o
        out[k] = (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)
    return dict(own, maps=out)


# (12/13, the user: "프레임간 잡티 추적 계속 되어야하고 보정 풀리는 거 없어야해") _det_fuse looks STEADY_R (2) frames each way: a spot the detector loses
# for longer (c038, the raised pimple on the profile's cheek: found on f40..41 and f49..62, lost on the 7 frames between, where the turn changes its
# shading) came back for those frames (보정 풀림). A spot is on the skin for as long as the skin is in view: what the frame's own detections of the
# DET_FAR frames before this one (the near ones too: K9, the pimple was found on f39 and f40 only, and with the two nearest left out of the
# count f41 had one frame that knew it) found at a place on at least DET_FAR_MIN of them is held here too (the frames' raw detections, carried by
# the face's own motion, with the same "is it the same skin" check as the near ones). Only raises, never takes down; "protect" is held the same way
# (a mole left on those frames stays left). The frames before are a render's own (made once, kept: _det_far_list), so a frame's result depends on
# the same frames wherever the render starts. 0 = off
# (12/13, K9/K10 and the taps of j3113f on c038) as first made ("at least 2 of the frames before, each surer than this one") it did not clear the
# lapse it was made for: the pimple's own score is about a half on most of its frames (raw 134, 146, 79 of 255 on f40..f42, 255 on f43 only) and
# the near fuse takes the sure frame down (255 -> 165), so the spot was lifted by half (the lapse the measure counts on f41, f43, f44). The user:
# "1번 ... 시작해": a spot's STRENGTH from its track's surest frame. Over the frames before (DET_FAR), the frame's own raw detection and the near
# frames after it (those the fuse has anyway: nothing more is prepared), where the place has a score of DET_FAR_SUPPORT on at least DET_FAR_MIN of
# them (a spot seen more than once; one frame's grain is not), the score is the LARGEST of them.
# (12/14, the user on c038 f56: "보정된 곳 밝아짐". The shade between the nose and the cheek of the turning head is scored as a dark spot at about a half on
# every frame (0.40..0.50 before the hold, a lift of 4 levels); the hold, taking the largest score of the frames round it, made that 0.67..1.0 and
# the lift 6.5..20 levels (f53..f56: measured with the hold on, off, and with the code before it, j3146a). It cannot tell a spot found at half
# strength from anything else found at half strength: the red streak at the hair's edge of sunrise c004 (12/13) came with it too. Off by default
# until what it holds is known to be a spot; 8 = as it was.)
DET_FAR = 0
DET_FAR_SUPPORT = (0.10, 0.20)   # the DET_FAR_MIN-th largest score at the place: from here the hold comes in, wholly from the second
# (12/13, M10_1213: sunrise_c017_nose f143 got a dark mark on the cheek under the eye, max change 2 -> 30; beep_c020_forehead_a a patch at the
# hairline) held wherever two other frames had a score, a carried score landed where this frame has nothing of the kind (the carry is a few
# pixels off on a turning head; the fill then takes a wrong patch). So only where this frame's OWN detection has something there too (its raw
# score, with the carry's slack): from the first value the hold comes in, wholly from the second. c038's pimple has 0.08 on its weakest frame.
# And only the spot scores (and protect): lines and folds are not spots that come and go with a turn.
DET_FAR_OWN = (0.03, 0.10)
DET_FAR_KEYS = ("dark", "red", "bump", "protect")
DET_FAR_PROTECT = 1.0      # 0..1: how far the held protect map stops the hold from raising a spot score (0 = not at all)
DET_FAR_MIN = 3
DET_FAR_ALIGN = 0.012      # of the face width: the slack of a far frame's place (DET_ALIGN for the near ones)
DET_FAR_KEEP = 96          # frames of raw detections kept a person


def _det_hold(own: dict, far: list, Lt, raw: Optional[dict] = None) -> dict:
    """own: the frame's score maps (after _det_fuse); far: [(det of another frame, its landmarks on the analysis picture)]; Lt: this frame's;
    raw: the frame's own maps before the fuse (one more of the frames that are asked)."""
    if not far or not own or not own.get("maps") or DET_FAR_MIN < 1:
        return own
    hd, wd = next(iter(own["maps"].values())).shape
    x0, y0, x1, y1 = own["box"]
    fx, fy = wd / max(x1 - x0, 1e-6), hd / max(y1 - y0, 1e-6)
    Tt = np.array([[fx, 0, -x0 * fx], [0, fy, -y0 * fy], [0, 0, 1]], np.float64)
    th_t = own["thumb"].astype(np.float32) / 255.0
    rad = max(1, int(round(DET_FAR_ALIGN * own.get("wf", 300.0))))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    n_ = int(DET_FAR_MIN)
    keys_ = [k for k in own["maps"] if DET_FAR_KEYS is None or k in DET_FAR_KEYS]     # only the maps that are held are carried (speed)
    top = {k: [np.zeros((hd, wd), np.float32) for _ in range(max(n_, 1))] for k in keys_}     # the n largest carried scores at each point, descending
    used = 0
    if raw is not None and raw.get("maps") and next(iter(raw["maps"].values())).shape == (hd, wd):
        used += 1
        for k in top:
            if raw["maps"].get(k) is not None:
                top[k][0] = raw["maps"][k].astype(np.float32) / 255.0
    q = np.diag([0.25, 0.25, 1.0])
    qi = np.diag([4.0, 4.0, 1.0])
    for ds, Ls in far:
        if ds is None or not ds.get("maps"):
            continue
        A, _ = cv2.estimateAffinePartial2D(np.asarray(Ls, np.float32), np.asarray(Lt, np.float32), method=cv2.LMEDS)
        if A is None:
            continue
        hs, ws = next(iter(ds["maps"].values())).shape
        sx0, sy0, sx1, sy1 = ds["box"]
        gx, gy = ws / max(sx1 - sx0, 1e-6), hs / max(sy1 - sy0, 1e-6)
        Ts_inv = np.array([[1 / gx, 0, sx0], [0, 1 / gy, sy0], [0, 0, 1]], np.float64)
        Mm = (Tt @ np.vstack([np.asarray(A, np.float64), [0, 0, 1]]) @ Ts_inv)[:2].astype(np.float32)
        Mt = (q @ np.vstack([Mm, [0, 0, 1]]) @ qi)[:2].astype(np.float32)
        ths = cv2.warpAffine(ds["thumb"].astype(np.float32) / 255.0, Mt, (th_t.shape[1], th_t.shape[0]), flags=cv2.INTER_LINEAR, borderValue=-1.0)
        dif = cv2.GaussianBlur(np.abs(ths - th_t), (0, 0), 1.5)
        g = np.exp(-np.square(dif / DET_SAME)) * (ths >= 0)
        g = cv2.resize(g.astype(np.float32), (wd, hd), interpolation=cv2.INTER_LINEAR)
        used += 1
        for k in top:
            ms = ds["maps"].get(k)
            if ms is None:
                continue
            if not ms.any():
                continue
            dl = ds.setdefault("_far_dil", {})                  # the map widened once per frame, not once per frame that asks for it (speed)
            md = dl.get((k, rad))
            if md is None:
                md = dl[(k, rad)] = cv2.dilate(ms, se)
            c = g * cv2.warpAffine(md, Mm, (wd, hd), flags=cv2.INTER_LINEAR, borderValue=0).astype(np.float32) / 255.0
            for i in range(n_):                                 # insert into the descending list
                hi = np.maximum(top[k][i], c)
                c = np.minimum(top[k][i], c)
                top[k][i] = hi
    if used < n_:
        return own
    out = {}
    src_ = raw if (raw is not None and raw.get("maps")) else own
    for k, m in own["maps"].items():
        if DET_FAR_KEYS is not None and k not in DET_FAR_KEYS:
            out[k] = m
            continue
        o = m.astype(np.float32) / 255.0
        w_ = _ss(DET_FAR_SUPPORT[0], DET_FAR_SUPPORT[1], top[k][n_ - 1]) if DET_FAR_SUPPORT is not None else (top[k][n_ - 1] > 0).astype(np.float32)
        if DET_FAR_OWN is not None and k != "protect":
            e_ = src_["maps"].get(k)
            e_ = np.maximum(o, cv2.dilate(e_, se).astype(np.float32) / 255.0) if (e_ is not None and e_.shape == m.shape) else o
            w_ = w_ * _ss(DET_FAR_OWN[0], DET_FAR_OWN[1], e_)
        out[k] = np.clip(np.maximum(o, top[k][0] * w_), 0, 1)
    if DET_FAR_PROTECT and "protect" in out and out["protect"].dtype != np.uint8:
        # what is kept (hair's edge, a brow, a mole: the protect map, itself held) is not raised by the hold: the frame's own score stays there
        # (12/13 sunrise_c004 f77: a red score on the hair's edge beside the cheek, which the near fuse had taken down, came back as a red streak)
        keep_ = np.clip(out["protect"] * float(DET_FAR_PROTECT), 0, 1)
        for k in out:
            if k != "protect" and out[k].dtype != np.uint8:
                o = own["maps"][k].astype(np.float32) / 255.0
                out[k] = o + (out[k] - o) * (1.0 - keep_)
    for k in out:
        if out[k].dtype != np.uint8:
            out[k] = (out[k] * 255 + 0.5).astype(np.uint8)
    return dict(own, maps=out)


def _det_far_list(cut, tracker, st, faces, t: int, N: int, k, cache) -> dict:
    """{pid: [(det, landmarks x k)]} of the frames t - 1 .. t - DET_FAR of the same shot, for _det_hold. The raw detections are kept as
    the render passes them (_det_far_put); one not kept (the render starts here) is made now, in a render (cache None): its raw frame through
    _raw_cached. In the session's preview (a cache given) only what is kept is used: nothing is made for it."""
    if DET_FAR < 1 or not faces:
        return {}
    from collections import OrderedDict
    sig = _sig(cut, tracker)
    store = tracker.__dict__.get("_det_far")
    if store is None or tracker.__dict__.get("_det_far_sig") != sig or (cache is not None and len(cache) == 0):
        store = tracker.__dict__["_det_far"] = OrderedDict()
        tracker.__dict__["_det_far_sig"] = sig
    out = {}
    if cache is None:
        # a render that starts inside a shot has none of the earlier frames: they are made here, once each (a frame whose face has no
        # detection is not made again for every later frame that asks), and side by side when the render makes frames ahead in threads
        # (12/13: one after the other they were 94 s before the first frame of the test clip's range 20..49)
        need = []
        for j in faces:
            if j.det is None:
                continue
            for d in range(1, int(DET_FAR) + 1):
                s = t - d
                if not _steady_usable(st, j, s, t, N):
                    break
                if (j.pid, s) not in store and ("seen", s) not in store and s not in need:
                    need.append(s)
        if need:
            lru = tracker.__dict__.get("_steady_lru") or {}
            ra = tracker.__dict__.get("_raw_ahead")
            n_thr = max(1, min(len(need), int(getattr(ra, "threads", 1) or 1)))

            def mk(s):
                try:
                    return s, (lru.get(s) if s in lru else _prepare_raw(cut, tracker, s, None))
                except Exception:
                    import traceback
                    traceback.print_exc()
                    return s, None
            if n_thr > 1:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=n_thr, thread_name_prefix="det-far") as ex:
                    got = list(ex.map(mk, need))
            else:
                got = [mk(s) for s in need]
            for s, rf in got:
                store[("seen", s)] = None
                _det_far_put(tracker, rf, s, k)
    for j in faces:
        if j.det is None:
            continue
        lst = []
        for d in range(1, int(DET_FAR) + 1):
            s = t - d
            if not _steady_usable(st, j, s, t, N):
                break
            e = store.get((j.pid, s))
            if e is not None and e[0] is not None:
                lst.append(e)
        if lst:
            out[j.pid] = lst
    return out


def _det_far_put(tracker, raw, s: int, k) -> None:
    """A raw frame's detections (before any fusing) into the far table."""
    store = tracker.__dict__.get("_det_far")
    if store is None or raw is None:
        return
    store[("seen", s)] = None
    for x in getattr(raw, "jobs", ()):
        if getattr(x, "det", None) is not None and x.face is not None and (x.pid, s) not in store:
            store[(x.pid, s)] = (x.det, np.asarray(x.face[:, :2] * k, np.float32))
    cap = int(DET_FAR_KEEP) * 8
    while len(store) > cap:
        store.popitem(last=False)


def _det_now(job, Y, Cb, Cr, wf: float, y_per_src: float, M) -> dict:
    """The score maps of this job found on this picture (no detection came with the job: a single frame worked on
    without its neighbours, a test)."""
    hY, wY = Y.shape
    v = job.v
    skin = M(job.masks["skinx"], (hY, wY)) if ("skinx" in job.masks and v.get("blemish", 0) > 1e-4) else None
    neck = None
    if "neck" in job.masks and _det_wanted(v):
        neck = M(job.masks["neck"], (hY, wY))
    if skin is None and neck is None:
        return {}
    cbY = Cb if Cb.shape == Y.shape else cv2.resize(Cb, (wY, hY), interpolation=cv2.INTER_LINEAR)
    crY = Cr if Cr.shape == Y.shape else cv2.resize(Cr, (wY, hY), interpolation=cv2.INTER_LINEAR)
    lm = None if job.face is None else np.asarray(job.face, np.float32)[:, :2] * y_per_src
    rgb = None
    if _spot_net_wanted(job):
        rgb = ycc_to_rgb(Y, cbY, crY)
    _det_cfg()
    return DT.detect(Y, cbY, crY, skin, neck, wf, spot_size(job, wf), neck_axis(lm), lm,
                     net=_spot_net(job, rgb, wf))


def _spot_net_wanted(job) -> bool:
    """The learned spot detector is used: 잡티 제거 on, a large face (SPOTNET_WF source px), the model there."""
    from . import spotnet_run as SR
    return job.v.get("blemish", 0) > 1e-4 and float(job.wf_src) >= SR.SPOTNET_WF and SR.available()


def _spot_net(job, rgb, wf: float):
    """The callable DT.detect runs on its region, or None (the rule detector's spots)."""
    if rgb is None or not _spot_net_wanted(job):
        return None
    from . import spotnet_run as SR
    return lambda region, size: SR.run(rgb, region, wf, max_size=size)


def _mole_vote(Y, Cr, skin, neck, wf: float, lm) -> np.ndarray:
    """0..1 at Y's shape: what this picture takes for moles (FINAL_MOLE_AGREE), at FINAL_MOLE_VOTE of the depth."""
    out = np.zeros(Y.shape, np.float32)
    try:
        reg = None
        for a_ in (skin, neck):
            if a_ is not None and a_.shape == Y.shape:
                reg = a_ if reg is None else np.maximum(reg, a_)
        if reg is None or float(reg.max()) < 0.5 or wf <= 0:
            return out
        k_ = float(FINAL_MOLE_VOTE)
        mm = _final_moles(Y, Cr, reg, wf, lm, depth=(FINAL_MOLE_DEPTH[0] * k_, FINAL_MOLE_DEPTH[1] * k_))
        if mm is not None and mm.shape == Y.shape:
            out = np.clip(mm, 0.0, 1.0).astype(np.float32)
    except Exception:
        import traceback
        traceback.print_exc()
    return out


def _mole_agree(job, rf, shape, wf: float) -> Optional[np.ndarray]:
    """0..1 at shape: how far the shot's frames take a place for a mole (the steadied "mole" map, widened a little, x FINAL_MOLE_AGREE). None:
    no such map (an analysis saved before it, a frame detected on the spot) or the rule off: the frame decides alone."""
    if not FINAL_MOLE_AGREE:
        return None
    d = getattr(job, "det", None)
    if not d or not d.get("maps") or "mole" not in d["maps"]:
        return None
    a = _det_place(job, rf, shape, only=("mole",)).get("mole")
    if a is None:
        return None
    k = max(3, int(round(0.012 * wf)) | 1)
    return np.clip(cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) * float(FINAL_MOLE_AGREE), 0.0, 1.0)


def _det_place(job, rf, shape, only=None) -> dict:
    """The job's steadied score maps put on a plane of this shape (float32 0..1); only: these maps alone."""
    out = {}
    d = job.det
    if not d or not d.get("maps"):
        return out
    hY, wY = shape
    pw, ph = rf.proxy_wh
    fx, fy = wY / float(pw), hY / float(ph)
    x0, y0, x1, y1 = d["box"]
    hd, wd = next(iter(d["maps"].values())).shape
    # picture pixels -> plane pixels
    ax, ay = (x1 - x0) * fx / wd, (y1 - y0) * fy / hd
    A = np.array([[ax, 0, x0 * fx], [0, ay, y0 * fy]], np.float32)
    inter = cv2.INTER_AREA if ax < 0.75 else cv2.INTER_LINEAR
    for k, m in d["maps"].items():
        if only is not None and k not in only:
            continue
        if inter == cv2.INTER_AREA:
            a = np.zeros(shape, np.float32)
            X0, Y0 = max(0, int(round(x0 * fx))), max(0, int(round(y0 * fy)))
            X1, Y1 = min(wY, int(round(x1 * fx))), min(hY, int(round(y1 * fy)))
            if X1 - X0 >= 2 and Y1 - Y0 >= 2:
                a[Y0:Y1, X0:X1] = cv2.resize(m, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        else:
            a = cv2.warpAffine(m, A, (wY, hY), flags=cv2.INTER_LINEAR, borderValue=0).astype(np.float32) / 255.0
        out[k] = a
    return out


# the most a found spot's colour is moved. 0.06 left a strong pimple (Cr +0.1) 40 % red (review 6c3dcb3); what is far
# redder than any pimple is protected (detect.RED_THING) and never reaches this
SPOT_CHROMA_CAP = 0.12
SPOT_FULL = None             # (11/29, the user's own work of 1100AM: a pimple the detector was sure of to two thirds, c038 f14, was lifted two thirds of
                             # the way and stayed a dot) (from, to): a spot's fill reaches all the way from `to` of the detector's score, rising from `from`
                             # (the score as it is below; None = the score itself, as before)


def _spot_fill(Y, Cb, Cr, mY, S, Sred, k: float, size: float, cs: float, plane_h: Optional[int] = None):
    """Fill what detect.py found from the skin around it: S (dark spots and raised bumps, with their dark side) in
    brightness and colour, Sred (red spots) in colour and brightness. The spot is replaced by the level of the
    skin beside it (the spots themselves left out of that level), whichever way it differs: a dark spot is lifted,
    a bump's bright top is taken down and its dark side lifted. What is finer than DET_FINE stays as it is (the
    picture's grain goes on through the spot), nothing is added."""
    Sall = np.maximum(S, Sred) if Sred is not None else S
    r = _roi(Sall, int(2.5 * size) + 6)
    if r is None or k < 1e-4:
        return Y, Cb, Cr
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    mm = mY[y0:y1, x0:x1].astype(np.float32)
    sp = np.clip(Sall[y0:y1, x0:x1], 0, 1) * np.clip(mm * 1.5, 0, 1)
    # a red spot is filled in colour; in brightness only half as far (a pimple is hardly darker than the skin, and
    # what is redder for another reason, skin in shade, must keep its shade)
    spl = sp if Sred is None else np.clip(np.maximum(S[y0:y1, x0:x1], 0.5 * Sred[y0:y1, x0:x1]), 0, 1) * np.clip(mm * 1.5, 0, 1)
    if SPOT_FULL is not None:
        sp = np.maximum(sp, _ss(float(SPOT_FULL[0]), float(SPOT_FULL[1]), sp))
        spl = np.maximum(spl, _ss(float(SPOT_FULL[0]), float(SPOT_FULL[1]), spl))
    sig_f = float(np.clip(DET_FINE[0] * size, DET_FINE[1], DET_FINE[2]))
    # what stays of the picture's fine detail inside a fill: the whole grain band (the one the skin smoothing gives
    # back, _keep_fine) where the flaw is only likely; where it is sure, only what is finer than DET_FINE, because
    # a small spot's sharp core is in that band and stayed as a dot. Nothing is put in its place
    # (plane_h: the plane's height when Y is only a piece of it: the grain band follows the plane, not the piece)
    sig_g = float(np.clip(GRAIN_SIGMA * (plane_h or _ph(Y.shape[0])) / 1080.0, 0.8 / _pxs(), 2.4 / _pxs()))
    Ys = cv2.GaussianBlur(roi, (0, 0), sig_f)
    if sig_g > sig_f * 1.2:
        sure = _ss(DET_SURE[0], DET_SURE[1], sp)
        Yg = cv2.GaussianBlur(roi, (0, 0), sig_g)
        Ys = Yg + sure * (Ys - Yg)
    wex = (mm > 0.05).astype(np.float32) * (1.0 - np.clip(sp * 2.0, 0, 1))

    def around(P, w, sizes):
        # the nearest skin that is not a spot: the narrow surround where it has enough of it, else a wider one
        out, have = None, None
        for sg in sizes:
            num = cv2.GaussianBlur(P * w, (0, 0), sg)
            den = cv2.GaussianBlur(w, (0, 0), sg)
            b = num / np.maximum(den, 1e-3)
            ok = np.clip((den - 0.15) / 0.2, 0, 1)
            if out is None:
                out, have = b * ok, ok
            else:
                out = out + b * ok * (1 - have)
                have = have + ok * (1 - have)
        return np.where(have > 0.05, out / np.maximum(have, 0.05), P), np.clip(have * 2, 0, 1)

    sizes = (max(1.5, 0.45 * size), max(3.0, 0.9 * size), max(6.0, 2.0 * size))
    base, ok = around(Ys, wex, sizes)
    Yo = Y.astype(np.float32, copy=True)
    Yo[y0:y1, x0:x1] = roi + k * spl * ok * np.clip(base - Ys, -0.2, 0.2)
    Cbo, Cro = Cb.astype(np.float32, copy=True), Cr.astype(np.float32, copy=True)
    if Cb.shape == Y.shape:
        c0, c1, d0, d1 = y0, y1, x0, x1
        spc, wc = sp, wex
    else:
        c0, c1, d0, d1 = _croi(y0, y1, x0, x1, Y.shape, Cb.shape)
        spc = cv2.resize(sp, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
        wc = cv2.resize(wex, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
    csz = tuple(max(1.0, x * cs) for x in sizes)
    for P, O in ((Cb, Cbo), (Cr, Cro)):
        pr = P[c0:c1, d0:d1].astype(np.float32)
        ps = cv2.GaussianBlur(pr, (0, 0), max(0.5, sig_f * cs))
        pb, okc = around(ps, wc, csz)
        O[c0:c1, d0:d1] = pr + k * spc * okc * np.clip(pb - ps, -SPOT_CHROMA_CAP, SPOT_CHROMA_CAP)
    return Yo, Cbo, Cro


def _fold_any(Y: np.ndarray, m: np.ndarray, S: np.ndarray, hold: Optional[np.ndarray], wf: float, k: float,
              cap: float = 0.06) -> np.ndarray:
    """Broad folds found by detect.py in any direction (a head turned or tilted: the rings do not lie across the
    picture's neck axis): what is darker than the skin either side at a tenth of the face width, inside the found
    fold only. Luma only, never darker."""
    if k < 1e-4:
        return Y
    r = _roi(S * m, int(0.12 * wf) + 8)
    if r is None:
        return Y
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    ww = (S[y0:y1, x0:x1] * m[y0:y1, x0:x1]).astype(np.float32)
    Ys = cv2.GaussianBlur(roi, (0, 0), max(1.0, 0.006 * wf))
    ks = max(3, int(0.10 * wf) | 1)
    bh = cv2.morphologyEx(Ys, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    bh = cv2.GaussianBlur(np.clip(bh, 0, cap), (0, 0), max(1.0, 0.012 * wf))
    if hold is not None:
        ww = ww * hold[y0:y1, x0:x1]
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = roi + k * ww * bh
    return out


# 2611 cut 024 (user 2026-11-17): the shine's white went the skin's colour. A highlight keeps its own colour; the
# shine slider only takes its brightness down (and the basic adjustment no longer sets it)
SHINE_KEEP_COLOUR = True


def _shine(Y, Cb, Cr, mY, mC, k: float, wf: float, cs: float, zone: Optional[np.ndarray] = None):
    """Press down oily specular shine: patches brighter than the skin base and whiter than the skin colour.
    Pores and fine texture stay; the shine's colour goes back to the skin's."""
    r = _roi(mY, int(0.12 * wf) + 6)
    if r is None or k < 1e-4:
        return Y, Cb, Cr
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    mm = mY[y0:y1, x0:x1].astype(np.float32)
    sig_s = max(0.7, 0.006 * wf)
    sig_b = max(4.0, 0.11 * wf)
    Ys = cv2.GaussianBlur(roi, (0, 0), sig_s)
    wsk = (mm > 0.05).astype(np.float32)
    b0 = _gm(Ys, wsk, sig_b)
    dev = Ys - b0
    tex = np.sqrt(np.maximum(_gm(dev * dev, wsk, sig_b), 0)) + 0.006
    w = wsk * np.exp(-(np.clip(dev, 0, None) / tex) ** 2)
    base = _gm(Ys, w, sig_b)
    H = np.clip(Ys - base, 0, 0.35)
    # whiteness: chroma lower than the skin around it
    if Cb.shape == Y.shape:
        cb, cr = Cb[y0:y1, x0:x1], Cr[y0:y1, x0:x1]
    else:
        sz = (x1 - x0, y1 - y0)
        c0, c1, d0, d1 = _croi(y0, y1, x0, x1, Y.shape, Cb.shape)
        cb = cv2.resize(Cb[c0:c1, d0:d1].astype(np.float32), sz, interpolation=cv2.INTER_LINEAR)
        cr = cv2.resize(Cr[c0:c1, d0:d1].astype(np.float32), sz, interpolation=cv2.INTER_LINEAR)
    chroma = cv2.GaussianBlur(np.sqrt(cb.astype(np.float32) ** 2 + cr.astype(np.float32) ** 2), (0, 0), sig_s)
    cbase = _gm(chroma, w, sig_b)
    white = np.clip(1 - chroma / np.maximum(cbase, 1e-3), 0, 1)
    # only the front of the face: rim and back light along the hairline, jaw and cheek edge is lighting
    # design (it shapes the face), not oil. Hand retouches leave it and press the broad frontal hotspots
    # (forehead, under-eye cheek, nose bridge) a little.
    solid = (mm > 0.3).astype(np.uint8)
    cnts, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(solid, cnts, -1, 1, -1)             # eyes and mouth are holes, not edges of the face
    inside = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    interior = _ss(0.035 * wf, 0.10 * wf, inside)
    # broad, low hotspots count too (a whole forehead or cheek top catching the key light)
    Hm = np.clip(cv2.GaussianBlur(roi, (0, 0), max(1.0, 0.02 * wf)) - base, 0, 0.35)
    H = np.maximum(H, Hm)
    sw = _ss(0.003, 0.035, H) * (0.5 + 0.5 * _ss(0.02, 0.3, white)) * mm * interior
    zr = None
    if zone is not None:
        # in the hotspot zones a lower lift already counts, and the bright speckle inside is calmed too
        zr = np.clip(zone[y0:y1, x0:x1], 0, 1) * mm
        sw = np.maximum(sw, _ss(0.0, 0.02, H) * zr)
    sw = cv2.GaussianBlur(sw, (0, 0), sig_s)
    Yo = Y.astype(np.float32, copy=True)
    out = roi - k * 0.5 * sw * H
    if zr is not None:
        fine = roi - Ys
        out = out - k * 0.3 * zr * np.clip(fine, 0, None)
    Yo[y0:y1, x0:x1] = out
    Cbo, Cro = Cb.astype(np.float32, copy=True), Cr.astype(np.float32, copy=True)
    if SHINE_KEEP_COLOUR:
        return Yo, Cbo, Cro
    if Cb.shape == Y.shape:
        c0, c1, d0, d1 = y0, y1, x0, x1
        swc = sw
        wc = w
    else:
        swc = cv2.resize(sw, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
        wc = cv2.resize(w, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
    for P, O in ((Cb, Cbo), (Cr, Cro)):
        pr = P[c0:c1, d0:d1].astype(np.float32)
        ps = cv2.GaussianBlur(pr, (0, 0), max(0.5, sig_s * cs))
        pb = _gm(ps, wc, max(2.0, sig_b * cs))
        O[c0:c1, d0:d1] = pr + k * 0.7 * swc * np.clip(pb - ps, -0.05, 0.05)
    return Yo, Cbo, Cro


def _bump_soften(Y, Cb, Cr, mY, mC, k: float, wf: float, cs: float):
    """Goose bumps (and similar fine bumpy texture): the band of detail between the grain and the size of a
    bump is turned down, by at most 85 %, so the skin still has its texture and nothing looks wiped.
    Detail much stronger than the skin's own bumps (a necklace, the edge of a collar, a crease, a tendon's
    shading) is left alone: the amount falls off with how far a pixel's detail stands above the typical
    bump in the mask, measured on this frame, so it holds in dark and flash-lit frames alike."""
    if mY.max() < 0.02:
        return Y, Cb, Cr
    s0 = max(0.6, 0.0015 * wf)            # finer than this is grain and pores: kept
    s1 = max(2.0, 0.016 * wf)             # about the size of one bump with its blotch of colour
    fine = cv2.GaussianBlur(Y, (0, 0), s0)
    coarse = cv2.GaussianBlur(Y, (0, 0), s1)
    d = fine - coarse
    sel = mY > 0.5
    if sel.sum() < 50:
        sel = mY > 0.1
    if sel.sum() < 20:
        return Y, Cb, Cr
    ref = float(np.median(np.abs(d[sel]))) * 1.4826 + 1e-5
    # the bumps themselves (even their tops) are turned down evenly; only detail far beyond them is spared
    # (anything the skin mask let through that is not skin: a glint of the necklace, a hair across the neck)
    keep_strong = np.exp(-np.square(np.abs(d) / (6.0 * ref)) * 0.5)
    a = np.clip(mY, 0, 1) * (0.85 * k) * keep_strong
    Y = Y - a * d
    if Cb is not None and Cr is not None:
        s0c, s1c = max(0.6, s0 * cs), max(1.5, s1 * cs)
        ac = np.clip(mC, 0, 1) * (0.8 * k)
        Cb = Cb - ac * (cv2.GaussianBlur(Cb, (0, 0), s0c) - cv2.GaussianBlur(Cb, (0, 0), s1c))
        Cr = Cr - ac * (cv2.GaussianBlur(Cr, (0, 0), s0c) - cv2.GaussianBlur(Cr, (0, 0), s1c))
    return Y, Cb, Cr


CHIN_DIMPLE = 0.0      # 0..1: soften a pebbled chin, only on frames where it shows (set by the caller; no slider yet)
FACE_LINES = 0.0       # 0..1: fill fine lines on the face skin (forehead, under the eyes, cheeks)
CHIN_LO, CHIN_HI = 0.02, 0.045


# (1.26.2, 2611 LNGSHOT QA 11/26: 046 t12, 065 t18, 026 t17 (a profile), 068 close-ups at 4K: with 턱주름 at 100 the chin's stages lifted the
# shade right under the lower lip (the lip-chin crease) and the shade under the chin's outline, the chin came out flat; IWALY c005/c006 had the
# same under the lip on small faces) the chin's zone stays CHIN_KEEP_LIP of the face width off the lower lip (the crease lies about a tenth of
# the face width under it) and CHIN_KEEP_EDGE inside the face's outline: the crease and the outline are the chin's shape, the pebbles (the
# chin's ball) lie between them. 0 = as before.
CHIN_KEEP_LIP = 0.12
CHIN_KEEP_EDGE = 0.05
# (1.26.2, LNGSHOT QA 11/26, 024 t22: a face looking down, the shade under the chin inside the zone was lifted into a light patch) the chin's
# stages stay off steep edges of light and shade too (skin.edge_keep, FS_EDGE_GRAD). False = as before.
CHIN_EDGE_GATE = True


# (1.27, LNGSHOT BEEP BEEP 11/27, the user: "턱주름 ... 안된 거 확인되면 알아서 해결"; QA c046 t18, c034 t7, c084 t18: the pebbles stayed with 턱주름 at 100) with
# the keep-outs above the zone is a thin strip on a face whose mouth is open (the lower lip comes down to the chin's ball: CHIN_KEEP_LIP takes most of what
# is left), and on a chin in hard light the edge gate holds the pebbles themselves (each one has a steep edge of light). The pebbled way (the slider
# 자갈턱 넓게, "chin_pebble", a person's share 0..1; CHIN_PEBBLE: the same for every face): the chin's stages work on the whole chin, with only
# CHIN_PEBBLE_KEEP (lip, outline) kept clear and without the edge gate; what the last pass takes from a point is bounded (CHIN_PEBBLE_CAP of the luma, soft:
# a pebble is a few levels high, a shape is more); a face turned away (face_turn from CHIN_PEBBLE_YAW[0], none of it from [1]: its chin landmarks lie
# anywhere) keeps the stages of 1.26.2. It is not the default and has no finder of its own: tried for every face it lifted the shade under the lower lip
# (c072 t41: 24 levels), the edge of a hard light on the chin (c087 t28, c027 t70) and the shade under the jaw of a face looking down (c024 t22: a light
# patch of 27 levels), the very things the keep-outs and the edge gate are for; neither the dimple measure nor the direction of the gradients (a long edge
# against pebbles lying every way) told these from a pebbled chin in side light. So it is the operator's to switch on where the pebbles stay.
CHIN_PEBBLE = 0.0
CHIN_PEBBLE_KEEP = (0.05, 0.03)
CHIN_PEBBLE_CAP = 0.05
CHIN_PEBBLE_YAW = (0.60, 0.80)
# (11/28, LNGSHOT BEEP BEEP c030 f41..43: the head swings round and for two frames the face's fit slides down onto the collar, 0.2 and 0.5 of the face
# width off, back on the third. The pebbled way has no keep-outs: on f42 it levelled the dark gap between the collar and the neck by 25 levels, a patch
# for one frame. The frame itself does not tell a chin from what the landmarks call one (the zone's skin share and brightness are those of a chin in hard
# light); the frames round it do: landmarks that sit CHIN_PEBBLE_SLIP[0] of the face width or more off the middle of the frames before and after them
# (_face_slip: 0.17, 0.23, 0.13 on f41..43; a head moving a third of its width a frame with its landmarks on it stays under 0.06) have slid, and the
# pebbled way fades out up to [1]: the chin keeps the stages of 1.26.2 on that frame. None = off.
CHIN_PEBBLE_SLIP = (0.10, 0.18)
_SLIP_PTS = (0, 8, 16, 27, 30, 57)


def _face_slip(st, p: int, t: int) -> Optional[float]:
    """How far person p's landmarks at t lie off the middle of those of the frames before and after, in face widths (the median over the jaw's ends and
    tip, the nose's bridge and tip, the lower lip); None where one of the three frames has no face."""
    F = getattr(st, "face", None)
    if F is None:
        return None
    T = F.shape[1]
    if not (0 < t < T - 1):
        return None
    a, b, c = F[p, t - 1, :, :2], F[p, t, :, :2], F[p, t + 1, :, :2]
    if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(c).all()):
        return None
    wf = float(np.hypot(*(b[16] - b[0])))
    if wf < 1.0:
        return None
    i = list(_SLIP_PTS)
    d = b[i] - 0.5 * (a[i] + c[i])
    return float(np.median(np.hypot(d[:, 0], d[:, 1]))) / wf


def late(rf, tracker):
    """What a prepared frame takes from the tracks alone, set again on a frame read from a saved analysis (prepcache): a frame saved by an earlier
    version gets what prepare() gives it now (Job.slip)."""
    st = getattr(tracker, "store", None)
    if rf is None or st is None:
        return rf
    for job in rf.jobs:
        try:
            job.slip = _face_slip(st, job.p, rf.t) if job.face is not None else None
        except Exception:
            job.slip = None
    return rf


def _pebble_share(lm: Optional[np.ndarray], v: Optional[dict] = None, turn: Optional[float] = None, slip: Optional[float] = None) -> float:
    """0..1: how far the chin's stages work the pebbled way on this face: the person's 자갈턱 넓게 (or CHIN_PEBBLE), none of it on a face turned away
    (CHIN_PEBBLE_YAW) or on landmarks that slid on this frame (CHIN_PEBBLE_SLIP, slip: _face_slip)."""
    g = float(np.clip(max(float(CHIN_PEBBLE), float((v or {}).get("chin_pebble", 0.0) or 0.0)), 0.0, 1.0))
    if g <= 1e-4 or lm is None:
        return 0.0
    if CHIN_PEBBLE_YAW is not None:
        lo, hi = float(CHIN_PEBBLE_YAW[0]), float(CHIN_PEBBLE_YAW[1])
        tu = face_turn(lm) if turn is None else float(turn)
        g *= float(1.0 - np.clip((tu - lo) / max(hi - lo, 1e-3), 0.0, 1.0))
    if CHIN_PEBBLE_SLIP is not None and slip is not None:
        lo, hi = float(CHIN_PEBBLE_SLIP[0]), float(CHIN_PEBBLE_SLIP[1])
        x = float(np.clip((float(slip) - lo) / max(hi - lo, 1e-3), 0.0, 1.0))
        g *= 1.0 - x * x * (3.0 - 2.0 * x)
    return g


def chin_zone(shape, lm: np.ndarray, wf: float, pebble: bool = False, keep=None) -> Optional[np.ndarray]:
    """The chin between the lower lip and the jaw (soft), lm in px of `shape`: off the lower lip's shade and the face's outline
    (CHIN_KEEP_LIP, CHIN_KEEP_EDGE; pebble: CHIN_PEBBLE_KEEP, the zone of the pebbled way)."""
    if lm is None or not np.isfinite(lm[[57, 8], :2]).all():
        return None
    keep_lip, keep_edge = (float(CHIN_PEBBLE_KEEP[0]), float(CHIN_PEBBLE_KEEP[1])) if pebble else (float(CHIN_KEEP_LIP), float(CHIN_KEEP_EDGE))
    if keep is not None:
        keep_lip, keep_edge = float(keep[0]), float(keep[1])
    a, b = lm[57, :2], lm[8, :2]
    c = 0.4 * a + 0.6 * b
    v = b - a
    L = float(np.hypot(*v))
    if L < 4:
        return None
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int(c[0]), int(c[1])), (max(2, int(0.42 * L)), max(2, int(0.24 * wf))),
                float(np.degrees(np.arctan2(v[1], v[0]))), 0, 360, 255, -1)
    z = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.03 * wf))
    r = _roi(z, 2)
    if r is None or (keep_lip <= 1e-4 and keep_edge <= 1e-4):
        return z
    # (the zone's box, grown by what the blurs below reach: they work on that piece of the picture only)
    g = int(max(keep_lip, keep_edge) * wf * 2) + 8
    y0, y1, x0, x1 = max(0, r[0] - g), min(shape[0], r[1] + g), max(0, r[2] - g), min(shape[1], r[3] + g)
    o = np.float32([x0, y0])
    keep = np.ones((y1 - y0, x1 - x0), np.float32)
    if keep_lip > 1e-4 and np.isfinite(lm[48:60, :2]).all():
        lip = np.zeros(keep.shape, np.uint8)
        cv2.fillConvexPoly(lip, cv2.convexHull(np.round(lm[48:60, :2] - o).astype(np.int32)), 255)
        kl = max(3, int(round(keep_lip * wf)) * 2 + 1)
        lip = cv2.dilate(lip, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kl, kl)))
        keep *= 1.0 - cv2.GaussianBlur(lip.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.15 * keep_lip * wf))
    if keep_edge > 1e-4 and np.isfinite(lm[0:17, :2]).all():
        hull = np.zeros(keep.shape, np.uint8)
        pts = lm[0:17, :2] if not np.isfinite(lm[17:27, :2]).all() else np.vstack([lm[0:17, :2], lm[17:27, :2]])
        cv2.fillConvexPoly(hull, cv2.convexHull(np.round(pts - o).astype(np.int32)), 255)
        ke = max(3, int(round(keep_edge * wf)) * 2 + 1)
        hull = cv2.erode(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke, ke)))
        keep *= cv2.GaussianBlur(hull.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.25 * keep_edge * wf))
    z[y0:y1, x0:x1] *= keep
    return z


def _dimple_map(Y: np.ndarray, wf: float) -> np.ndarray:
    """Pits and bumps a hundredth of the face wide (a pebbled chin): the determinant of the Hessian, so the
    edge of a shadow or the lip line (curved one way only) does not answer."""
    sg = max(1.0, 0.01 * wf)
    ys = cv2.GaussianBlur(Y, (0, 0), sg)
    base = cv2.GaussianBlur(Y, (0, 0), 4 * sg) + 8.0 / 255.0
    xx = cv2.Sobel(ys, cv2.CV_32F, 2, 0, ksize=3)
    yy = cv2.Sobel(ys, cv2.CV_32F, 0, 2, ksize=3)
    xy = cv2.Sobel(ys, cv2.CV_32F, 1, 1, ksize=3)
    return np.sqrt(np.maximum(xx * yy - xy * xy, 0)) * sg * sg / base


def _chin_weight(Y: np.ndarray, lm: Optional[np.ndarray], skin: np.ndarray, wf: float, pad: int, k: float, measured: bool, share: float = 0.0):
    """Where the chin's stages work and how much: (box y0, y1, x0, x1; the weight on the box, k at most) or None. The way of 1.26.2 (the zone with its
    keep-outs, off steep edges) and the pebbled way (the wider zone, no edge gate), mixed by the face's share of the pebbled way (_pebble_share).
    measured: each way's weight times how pebbled its zone is on this frame (the 90th percentile of the dimple measure between CHIN_LO and CHIN_HI: a
    smooth chin gets nothing, and nothing is done below 0.02)."""
    g = float(np.clip(share, 0.0, 1.0))
    z0 = chin_zone(Y.shape, lm, wf) if g < 0.999 else None
    z1 = chin_zone(Y.shape, lm, wf, pebble=True) if g > 1e-4 else None
    if z0 is None and z1 is None:
        return None
    r_ = _roi(z0 if z1 is None else (z1 if z0 is None else np.maximum(z0, z1)), pad)
    if r_ is None:
        return None
    y0, y1, x0, x1 = r_
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    ss = skin[y0:y1, x0:x1] if measured else np.clip(skin[y0:y1, x0:x1], 0, 1)
    dm = _dimple_map(roi, wf) if measured else None

    def amount(zz):
        if not measured:
            return float(k)
        reg = (zz > 0.5) & (ss > 0.5)
        if reg.sum() < 40:
            return 0.0
        amt = float(np.clip((float(np.percentile(dm[reg], 90)) - CHIN_LO) / (CHIN_HI - CHIN_LO), 0, 1)) * k
        return amt if amt >= 0.02 else 0.0

    m = None
    if z0 is not None:
        zz = z0[y0:y1, x0:x1]
        a0 = amount(zz)
        if a0 > 0.0:
            m = (zz * ss * a0).astype(np.float32)
            if CHIN_EDGE_GATE:
                ek_ = SK.edge_keep(roi, wf)
                if ek_ is not None:
                    m = m * (1.0 - ek_)
            if z1 is not None:
                m = (1.0 - g) * m
    if z1 is not None:
        zz = z1[y0:y1, x0:x1]
        a1 = amount(zz)
        if a1 > 0.0:
            m1 = g * (zz * ss * a1).astype(np.float32)
            m = m1 if m is None else m + m1
    if m is None:
        return None
    return (y0, y1, x0, x1), m, roi


def _chin_dimple(Y: np.ndarray, lm: Optional[np.ndarray], skin: np.ndarray, wf: float, k: float, share: float = 0.0) -> np.ndarray:
    """Soften a pebbled chin (the chin muscle pulled tight). How pebbled the chin is, is measured on this very
    frame: on a frame where the chin is smooth the amount is 0 and nothing is touched, and it rises with the
    dimples. The broad light and shade of the chin stay as they are. share: of the pebbled way (_pebble_share)."""
    w_ = _chin_weight(Y, lm, skin, wf, int(0.15 * wf) + 8, k, True, share)
    if w_ is None:
        return Y
    (y0, y1, x0, x1), m, roi = w_
    r = max(2, int(round(0.03 * wf)))
    out = SK.smooth_channel(roi, m, 1.0, 0.0, r, eps=0.003, relative=True)
    d = out - roi
    sig = max(3.0, 4.0 * r)
    low = cv2.GaussianBlur(d, (0, 0), sig) / np.maximum(cv2.GaussianBlur(m, (0, 0), sig), 0.05)
    Yo = Y.astype(np.float32, copy=True)
    Yo[y0:y1, x0:x1] = out - m * np.clip(low, -0.2, 0.2)
    return Yo


THIN_LO, THIN_HI = 0.4, 0.7
LINE_DEEP_LO, LINE_DEEP_HI = 0.20, 0.32   # a skin line is at most this much darker than the skin beside it


def neck_axis(lm: Optional[np.ndarray]):
    """Unit vector down the face (nose bridge to chin): the direction the neck runs in, picture coordinates."""
    if lm is None or not np.isfinite(lm[[27, 8], :2]).all():
        return None
    v = lm[8, :2] - lm[27, :2]
    n = float(np.hypot(*v))
    return None if n < 1e-3 else (float(v[0] / n), float(v[1] / n))


_MCACHE = __import__("collections").OrderedDict()
_MC_LOCK = threading.Lock()         # (people of a frame are prepared side by side: PREP_THREADS)
MCACHE_N = 48                       # masks kept at most
MCACHE_BYTES = 192 * 2 ** 20        # ... and their bytes (1.27): a mask is the size of the picture it is for, and with a body effect that is the whole
                                    # frame (4K: 33 MB a mask, nearly all of it zeros round one face): 48 of them were up to 1.6 GB held between frames
                                    # (IWALY c004, 6 people: four kinds of mask, about 1 GB at the render's highest point, j2905). The least
                                    # recently used go first; a mask asked for again is made again (a hull, a dilation and a blur in a small window)


def _mc_bytes(v) -> int:
    if isinstance(v, np.ndarray):
        return int(v.nbytes)
    if isinstance(v, (tuple, list)):
        return sum(_mc_bytes(x) for x in v)
    return 0


def _cached(name: str, lm: np.ndarray, shape, scale: float, wf: float, make):
    """The face masks below depend only on the landmarks and the frame size; they are asked for more than once
    per face per frame (by several retouch steps), and are made once."""
    key = (name, np.asarray(lm[:, :2], np.float32).tobytes(), tuple(shape), float(scale), float(wf))
    with _MC_LOCK:
        hit = _MCACHE.get(key)
        if hit is not None:
            _MCACHE.move_to_end(key)
    if hit is None:
        hit = make()                # (made outside the lock: the same mask made twice by two threads is the same mask)
        with _MC_LOCK:
            _MCACHE[key] = hit
            _MCACHE.move_to_end(key)
            size = sum(_mc_bytes(v) for v in _MCACHE.values())
            while len(_MCACHE) > 1 and (len(_MCACHE) > MCACHE_N or size > MCACHE_BYTES):
                _, old = _MCACHE.popitem(last=False)
                size -= _mc_bytes(old)
    return hit


def _window(shape, pts: np.ndarray, margin: float):
    """The part of the frame within `margin` px of `pts` (x0, y0, x1, y1). A mask drawn there and blurred is
    the same as one drawn on the whole frame, as long as the margin covers the drawing's reach and the blur's."""
    h, w = shape[:2]
    m = int(np.ceil(margin)) + 2
    x0, y0 = np.floor(pts.min(0)).astype(int) - m
    x1, y1 = np.ceil(pts.max(0)).astype(int) + m + 1
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def jaw_hold(lm: Optional[np.ndarray], shape, scale: float, wf: float, width: float = 1.0) -> Optional[np.ndarray]:
    """1 off the jaw line, 0 on it (soft): the shadow line under the jaw and chin is the face's outline, not a
    neck line, and stays. lm in source px, scale = px of `shape` per source px, wf in px of `shape`."""
    if lm is None or not np.isfinite(lm[2:15, :2]).all():
        return None
    def make():
        pts = np.round(lm[2:15, :2] * scale).astype(np.int32)
        th = max(1, int(round(0.07 * wf * width)))
        sig = max(1.0, 0.025 * wf * width)
        x0, y0, x1, y1 = _window(shape, pts, th + 8 * sig + 4)
        out = np.ones(shape[:2], np.float32)
        if x1 <= x0 or y1 <= y0:
            return out
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.polylines(m, [pts - np.array([x0, y0], np.int32)], False, 255, th, cv2.LINE_AA)
        out[y0:y1, x0:x1] = 1.0 - cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), sig)
        return out
    return _cached("jaw" if width == 1.0 else "jaw%.3f" % width, lm, shape, scale, wf, make)



def under_jaw_hold(lm: Optional[np.ndarray], shape, scale: float, wf: float, band=(0.16, 0.30)) -> Optional[np.ndarray]:
    """1 away from the jaw, 0 on the strip of neck right under the jaw line (band: distance from the line, of the face width, where the hold
    fades out), and on the line itself. The jaw casts its shadow there: its dark bits are the outline's shade, not spots."""
    if lm is None or not np.isfinite(lm[2:15, :2]).all():
        return None
    def make():
        pts = np.round(lm[2:15, :2] * scale).astype(np.int32)
        far = int(band[1] * wf) + 4
        x0, y0, x1, y1 = _window(shape, pts, far)
        out = np.ones(shape[:2], np.float32)
        if x1 <= x0 or y1 <= y0:
            return out
        m = np.full((y1 - y0, x1 - x0), 255, np.uint8)
        cv2.polylines(m, [pts - np.array([x0, y0], np.int32)], False, 0, 2, cv2.LINE_8)
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5) / max(1.0, wf)
        face = np.zeros_like(m)
        hull = cv2.convexHull(np.round(lm[:27, :2] * scale).astype(np.int32) - np.array([x0, y0], np.int32))
        cv2.fillConvexPoly(face, hull, 1)
        a, b = float(band[0]), float(band[1])
        h = np.clip((dist - a) / max(1e-6, b - a), 0, 1)
        h = np.where(face > 0, np.clip(dist / max(1e-6, 0.07), 0, 1), h)   # inside the face: only the line itself
        out[y0:y1, x0:x1] = cv2.GaussianBlur(h.astype(np.float32), (0, 0), max(1.0, 0.01 * wf))
        return out
    return _cached("underjaw%.3f_%.3f" % (band[0], band[1]), lm, shape, scale, wf, make)

GLINT_LO, GLINT_HI = 0.22, 0.38   # a thin bright thing on the skin (a light hair, a chain's glint)
THING_MIN_LEN = 0.07        # of the face width: shorter than this is no "thing" lying on the skin
PAINT_DC = (0.018, 0.03)     # chroma off the skin's own (0..1 YCbCr units) at which a thin line is paint


def _chroma_off(Cb: np.ndarray, Cr: np.ndarray, shape, box, wf: float) -> Optional[np.ndarray]:
    """How far each pixel's colour is from the skin's colour around it (0..), inside box (y0, y1, x0, x1) of a
    frame of `shape`. Face paint, tattoos and drawn veins are blue, purple, red or black lines on skin; a
    crease or a pore is skin in shade and keeps the skin's colour."""
    if Cb is None or Cr is None:
        return None
    y0, y1, x0, x1 = box
    hh, ww = shape
    def at(c):
        if c.shape != (hh, ww):
            c = cv2.resize(c, (ww, hh), interpolation=cv2.INTER_LINEAR)
        return c[y0:y1, x0:x1].astype(np.float32)
    cb, cr = at(Cb), at(Cr)
    cb = cv2.GaussianBlur(cb, (0, 0), 1.0)
    cr = cv2.GaussianBlur(cr, (0, 0), 1.0)
    s = max(2.0, 0.06 * wf)
    return np.hypot(cb - cv2.GaussianBlur(cb, (0, 0), s), cr - cv2.GaussianBlur(cr, (0, 0), s))


def _things(Y: np.ndarray, m: np.ndarray, wf: float, Cb: Optional[np.ndarray] = None,
            Cr: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Thin things lying on the skin that are not skin (a necklace chain, a cord, a strap, a dark hair): 0..1.
    Much darker than the skin beside them, or glinting. The skin smoothing leaves them alone (it used to
    soften a chain on the chest, which no mask left out)."""
    r = _roi(m, int(0.1 * wf) + 4)
    if r is None:
        return None
    y0, y1, x0, x1 = r
    roi = cv2.GaussianBlur(Y[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.5)
    base = cv2.GaussianBlur(roi, (0, 0), max(2.0, 0.045 * wf)) + 0.02
    kn = max(3, int(round(0.03 * wf)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kn, kn))
    dk = cv2.morphologyEx(roi, cv2.MORPH_BLACKHAT, se) / base
    gl = cv2.morphologyEx(roi, cv2.MORPH_TOPHAT, se) / base
    kd = max(3, int(round(0.012 * wf)) | 1)
    t = np.maximum(_ss(LINE_DEEP_LO, LINE_DEEP_HI, dk), _ss(GLINT_LO, GLINT_HI, gl))
    # thin lines in a colour of their own (face paint, tattoos, drawn veins): left as they are
    try:
        dc = _chroma_off(Cb, Cr, Y.shape, r, wf)
        if dc is not None:
            # also bright ones (light hair over a pale cheek is a thin line whose brightness is the skin's but whose
            # colour is not; light paint): the tophat counts like the blackhat
            t = np.maximum(t, _ss(*PAINT_DC, dc) * np.maximum(_ss(0.02, 0.05, dk), _ss(0.02, 0.05, gl)))
    except Exception:
        pass
    if THING_MIN_LEN > 0:
        # a thing is long (a chain, a cord, a strand, a drawn line). Pores, the grain of the skin in a close-up and
        # the sparkle of a sweaty or powdered cheek are as dark or as bright against the skin but only a few
        # pixels across: taken for things they took 30 to 75 % of the face out of the smoothing (cut 069), in
        # patches that changed from frame to frame
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats((t > 0.3).astype(np.uint8), connectivity=8)
        if n_ > 1:
            ln_ = np.hypot(st_[:, cv2.CC_STAT_WIDTH], st_[:, cv2.CC_STAT_HEIGHT])
            keep_ = ln_ >= THING_MIN_LEN * wf
            keep_[0] = False
            t = t * keep_[lab_]
        else:
            t = t * 0.0
    t = cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd)))
    out = np.zeros(Y.shape, np.float32)
    out[y0:y1, x0:x1] = np.clip(cv2.GaussianBlur(t, (0, 0), max(1.0, 0.006 * wf)) * 1.4, 0, 1)
    return out


NASO_REACH = 0.12           # the same in the nasolabial stage. 2611 IWALY c029, c010 (2026-11-22, user): the groove down from the nose wing is
                            # the top of the nasolabial fold and has to be retouched; held as "nose" out to 0.07 of the face width it got a third
                            # of a per cent. Smaller = the fold is taken closer to the wing (the wing itself, inside the landmarks' hull, stays held)
NASO_WING_TOP = 1.0          # 0..1: the nasolabial band fades out above the nose wings' level (see wrinkle_masks); 0 = as before
NASO_WING_TOP_FROM = -0.01
NASO_WING_TOP_TO = 0.03
ALA_KEEP = 1.0              # share of the nose wing's own exclusion (_ala_mask) kept in the fold's band (1 = as before; the band is made at the
                            # preparation of the frame)
NASO_DEEP_NOSE = 1.0        # 2611 IWALY c010 f15, c001 f92 (2026-11-22, user: "콧구멍 사라지고 코라인이 덜 선명해진 오류", the nose wing retouched): the nasolabial stage lifted the nostril's
                            # shade on a turned face (the landmarks' hull missed it). 1 = what the skin smoothing holds as deep (compact, far darker than the skin) is held within NASO_DEEP_REACH of the nose
NASO_DEEP_REACH = 0.15
NOSE_SIDES = True          # 2611 IWALY c029 f4/f124, c010 f4/f15, c001 f92 (2026-11-22, user: "코 라인 밝아진 오류", "콧구멍 사라지고 코라인이 덜 선명해진 오류"): the nose's own
                            # outline (the shaded side wall from the inner eye corner down to the wing, the nostril's rim) was lifted by the nasolabial stage: the held hull
                            # was that of the bridge's middle line and the nose's base only (landmarks 27..35), so on a turned face its side wall lay outside it. True = the
                            # hull also takes the inner eye corners (39, 42) and the wings' outer points pushed out by NOSE_SIDES_WING of the base's width
NOSE_SIDES_WING = 0.35
NOSE_REACH = 0.07           # how far past the nose's outline the nose is held (0.14 held the top of the fold
                            # beside the nostril too, which a frown deepens)
EXT_GUARD = (0.03, 0.10)    # 2611 IWALY c010 (2026-11-22, own review of the user's frame 00:00:58:12): the fold stages worked up to the face's outer edge: on a face turned
                            # three quarters the band of the fold reaches the cheek's contour, where the skin falls off into the shade by the hair and the finder takes that
                            # shading for a fold, and the contour was lifted (+0.04..0.07 in a band along the hair). Within this distance of the exterior (hair, background:
                            # what the exclusion holds that is not a feature) the band fades out: from where (of the face width) .. to where fully in. None = off
EXT_OPEN = 0.03             # of the face width: what is thinner than this (a strand of hair across the cheek) is not the exterior (EXT_GUARD); 0 = every piece counts
EXT_OUTLINE = True          # 2611 IWALY c003 (2026-11-22, user, 00:00:39:17, the green mark at the jaw "mask error"): on a small face (67 px wide) against a beige wall the colour model takes the wall for
                            # skin (the exclusion is 0 on it, so there is no "exterior" to keep the band from), the band of the fold reached the wall beside the cheek and the fold stages lifted the
                            # wall's pixels next to the face's edge by up to 6.6 % of the brightness (a light strip along the whole cheek). The landmarks' own outline of the face (jaw line and
                            # forehead arc) lay within 2 px of the real edge there: the band is held to it as well (the same distances as EXT_GUARD, inside the outline). False = the parser's exterior only
FOLD_BASE = {"nasolabial": 0.45, "mouth_lines": 0.35}   # share of a fold's band filled where no fold is found (2611 IWALY c029/c010/c001, user: "팔자주름 제거 안 되어 있음": soft folds the finder misses)
SMALL_WF = (110.0, 200.0)   # face width (px) below which a fold band is softened as a whole
# 2611 IWALY c005 00:00:44:09, c006 00:00:45:07 (2026-11-23, user: "마스크 오류" beside the nose and at the mouth's corner on the faces of full shots, "팔자주름 안 지워져 있어";
# the user's retouch reference of c006 45:07): on a small face (130 to 190 px wide) the broad lift and the levelling of a fold's band (FOLD_BROAD, FOLD_LEVEL, NASO_FOLD: set
# for the soft folds of close-ups) lifted a patch two to three times as wide as the fold by up to 15 % (the reference lifts the fold's own shade by 4 to 7 %, the shading of the
# cheek beside the nose stays), and the chin's stages (CHIN_DIMPLE, FINAL_CHIN: a pebbled chin, seen on close-ups) took the shade under the lower lip for pits. On such a face
# the valley fill and the last pass take the shade at the mouth's corner as the reference does (c006 45:07, the face in the middle: +7.2 % against the reference's +7.3 %, no
# patch, an edge softer than the reference's), and the crease itself is healed by FOLD_HEAL (below). So these stages fade in with the size of the face: nothing below FOLD_SIZE[0], in full from FOLD_SIZE[1] (px of the picture; the size is the face's width or
# 1.3 times the distance from the top of the nose to the chin, whichever is larger: a face seen from the side is narrow, not small). None: at every size, as before.
FOLD_SIZE = (200.0, 330.0)


def _face_big(face, wf: float, scale: float = 1.0) -> float:
    """0..1: how far a face is large enough for the stages made for close-ups (FOLD_SIZE). face: the landmarks (source px, or None), wf: the face's width and scale: px per
    source px, both of the picture worked on."""
    if not FOLD_SIZE:
        return 1.0
    size = float(wf)
    try:
        if face is not None:
            L = np.asarray(face, np.float32)[:, :2] * float(scale)
            if L.shape[0] >= 28 and np.isfinite(L[[8, 27]]).all():
                size = max(size, 1.3 * float(np.linalg.norm(L[8] - L[27])))
    except Exception:
        pass
    return float(_ss(FOLD_SIZE[0], FOLD_SIZE[1], np.array(size)))


SMALL_FOLD = 0.45           # how much of the band, at the smallest
NOSE_SKIN = 1.0            # share of the skin smoothing left on the nose (v3: all of it; the narrow smoothing keeps its shape)
HOLD_DEEP = (0.30, 0.45)    # depth (relative to the skin) of a compact dark thing that is shape, not a flaw
HOLD_DEEP_K = 0.035         # of the face width: widest dark part held (0.08 took the eye sockets, the side of the nose
                            # and the upper lip of a face in hard light for "deep": the middle of the face was left out)
HOLD_EDGE = (0.35, 0.60)    # light/shade step across a twentieth of the face that is the light's edge
HOLD_OFF = (0.1, 0.16)
HOLD_MOLE = (0.15, 0.25)    # depth of a small dark spot that is a mole, kept
HOLD_MOLE_ALONE = 0.10      # of the face width: spots with two or more others this near are rough skin, not moles (0 = off)
PAINT_HUE = (40.0, 65.0)    # degrees of hue away from the skin at which colour is paint, not skin     # colour (per unit of brightness) away from the face's own skin: clothes, hair, props


FS_FOREHEAD = True



FOLD_TRUST = 1.0       # the stages made for close-ups that lift a wide area (broad lift, levelling) need the nose's landmarks to lie as a nose's do (_nose_plausible); where they do not (a head
                       # rolled on its side, a turned or covered face, 2611 IWALY c025 f89 / 01:36:10, user: "마스크 경계가 너무 잘 보여, 주변에 어두워진 라인") the band they work in is not where the
                       # crease is, and they lifted a crescent of the cheek by 10 %. This share of them is kept there (0 = off for such a face; the thin valley fill stays)
FOLD_TOTAL_CAP = (0.045, 0.03)  # (11/29: 0.08 was tried for the 1129 2nd feedback; the user's own work lifts the crease's line, not the band: FOLD_HEAL_BIG does that)   # most the nasolabial / mouth-line stages together may lift / darken the luma of one picture (display luma): the user's references change a crease by +2.4..5 % and its
                                # rim by -1.7..2.8 %, never by 10 %. Soft (c tanh(d / c)), so a plateau has no edge. None = off


def _naso_trust(face, wf: float, scale: float) -> float:
    """1 where the nose's landmarks lie as a nose's do (the nasolabial band is where the crease is), FOLD_TRUST where they do not."""
    try:
        if face is None:
            return 1.0
        L = np.asarray(face, np.float64)[:, :2] * float(scale)
        return 1.0 if _nose_plausible(L, wf) else float(np.clip(FOLD_TRUST, 0.0, 1.0))
    except Exception:
        return 1.0


FOLD_PRESENT = None    # (lo, hi) or None (= off): 2611 IWALY c027 (2026-11-23, user: "c027과 같은 컷들은 팔자주름이 없다고 인지하는게 맞아", the reference changes the nose and mouth area by 0.2 % only, ours lifted
                       # 1 % beside the nose): a face with no crease from the nose's wing to the mouth's corner gets no 팔자주름 work. The crease's depth (relative, across the line, read from the picture:
                       # the luma on the line against the mean of the two flanks) below lo: none of it; from hi: all of it


def _naso_presence(Y: np.ndarray, lm, wf: float) -> float:
    """0..1: how far a nasolabial crease is there (FOLD_PRESENT). Y: luma at the picture's resolution, lm: the landmarks at the same resolution, wf: the face's width. 1 where it cannot be judged."""
    if FOLD_PRESENT is None or lm is None:
        return 1.0
    try:
        L = np.asarray(lm, np.float64)[:, :2]
        if L.shape[0] < 68 or not np.isfinite(L[[31, 33, 35, 48, 54]]).all():
            return 1.0          # (the nose's landmarks are not asked to lie as a nose's do: on most big faces they do not, _nose_plausible)
        pad = int(0.35 * wf) + 4
        x0, x1 = max(0, int(L[27:55, 0].min()) - pad), min(Y.shape[1], int(L[27:55, 0].max()) + pad)
        y0, y1 = max(0, int(L[27:55, 1].min()) - pad), min(Y.shape[0], int(L[27:55, 1].max()) + pad)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return 1.0
        S = cv2.GaussianBlur(Y[y0:y1, x0:x1].astype(np.float32), (0, 0), max(1.0, 0.008 * wf))
        Lc = L - [x0, y0]

        def smp(px, py):
            return cv2.remap(S, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ts = np.linspace(0.25, 0.92, 14)
        vals = []
        for wing, corner in ((31, 48), (35, 54)):
            a, d = Lc[wing], Lc[corner] - Lc[wing]
            ln = float(np.linalg.norm(d))
            if ln < 0.08 * wf or ln > 0.6 * wf:
                continue
            d = d / ln
            n = np.array([-d[1], d[0]])
            if float(np.dot(Lc[33] - a, n)) > 0:
                n = -n
            px, py = a[0] + ts * ln * d[0], a[1] + ts * ln * d[1]
            g = 0.045 * wf
            best = None
            for o in (-0.01, 0.01, 0.03, 0.05, 0.07):
                c = smp(px + o * wf * n[0], py + o * wf * n[1])
                f1 = smp(px + (o * wf + g) * n[0], py + (o * wf + g) * n[1])
                f2 = smp(px + (o * wf - g) * n[0], py + (o * wf - g) * n[1])
                fm = 0.5 * (f1 + f2)
                rel = ((fm - c) / (fm + 0.02)).reshape(-1)
                best = rel if best is None else np.maximum(best, rel)
            vals.append(float(np.quantile(best, 0.6)))
        if not vals:
            return 1.0
        val = max(vals)
        pres = float(_ss(FOLD_PRESENT[0], FOLD_PRESENT[1], np.array(val)))
        import os as _os_p
        if _os_p.environ.get("IWALY_PRES_DEBUG"):
            print("PRES wf=%.0f sides=%s val=%.4f pres=%.3f" % (wf, [round(x, 4) for x in vals], val, pres), flush=True)
        return pres
    except Exception:
        return 1.0


def _naso_pres_job(job, Y: np.ndarray, wf: float, scale: float) -> float:
    """The job's crease presence, measured once per frame and kept on the job."""
    pj = getattr(job, "naso_pres", None)
    if pj is None:
        pj = 1.0
        if FOLD_PRESENT is not None and job.face is not None:
            pj = _naso_presence(Y, np.asarray(job.face, np.float64) * float(scale), wf)
        try:
            job.naso_pres = pj
        except Exception:
            pass
    return float(pj)


FOLD_VALLEY = None                 # (12/08: back to a cut's switch, the regression set changed with it on by default (R36: 12 cases, up to 7 levels); IWALY 1207 sets (0.12, 1.0, 0.002)) (12/08, IZNA IWALY 1207 JM_#4 / MAI_#1 / MAI_#2 / MAI_#3_1 / SEBI_#2, user: "볼에 마스크 모양이 선명하고 밝게") (size, share, slack):
                           # the nasolabial / mouth-line stages lift the luma no more than the valley that is there: share x (the closing of the
                           # picture by an ellipse size x the face width - the picture) + slack (luma). On a big face the band reached the cheek's
                           # own shading towards the face's edge (a slope with no far side, 148 -> 38 code values over 80 px) and flattened its
                           # shoulder: a bright plateau with a sharper drop after it, the band's shape. None = as before (1.38.1)


def _valley_cap(Y0: np.ndarray, Y1: np.ndarray, band: np.ndarray, wf: float) -> np.ndarray:
    """Y1 with its lift over Y0 held to the depth of the valley Y0 has there (FOLD_VALLEY): darkening and the change in a
    real crease are left as they are. Continuous: the cap is the closing's depth itself, the result the smaller of two smooth fields."""
    size, share, slack = FOLD_VALLEY
    k = max(5, int(round(float(size) * wf)) | 1)
    r = _roi(np.abs(Y1 - Y0) + band, k + 4)
    if r is None:
        return Y1
    y0, y1, x0, x1 = r
    a = np.ascontiguousarray(Y0[y0:y1, x0:x1], np.float32)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    pad = k // 2 + 1
    ap = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    depth = (cv2.morphologyEx(ap, cv2.MORPH_CLOSE, se)[pad:-pad, pad:-pad] - a).clip(0, None)
    cap = float(share) * depth + float(slack)
    d = Y1[y0:y1, x0:x1] - a
    out = Y1.copy()
    out[y0:y1, x0:x1] = a + np.where(d > 0, np.minimum(d, cap), d)
    return out


def _soft_cap(d: np.ndarray, up: float, dn: float) -> np.ndarray:
    """c tanh(d / c) on each side: slope 1 for small changes, never more than up above / dn below."""
    up, dn = max(1e-4, float(up)), max(1e-4, float(dn))
    return np.where(d >= 0, up * np.tanh(d / up), -dn * np.tanh(-d / dn)).astype(d.dtype)

def _fs_forehead(lm: np.ndarray, shape, scale: float, wf: float) -> Optional[np.ndarray]:
    """The band of forehead just above the brows (from a fifth of the face width above them down to the brows),
    inside the face outline and away from its edge, brows out. 0..1 at `shape`."""
    L = np.asarray(lm, np.float32)[:, :2] * scale
    if not np.isfinite(L[0:27]).all() or wf < 60:
        return None
    h, w = shape
    poly = SK.face_polygon(L)
    if poly is None:
        return None
    reg = np.zeros((h, w), np.uint8)
    cv2.fillPoly(reg, [np.round(poly).astype(np.int32)], 1)
    ke = max(3, int(0.10 * wf) | 1)
    reg = cv2.erode(reg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke, ke)))
    brow = L[17:27]
    xs = np.arange(w, dtype=np.float32)
    by = np.interp(xs, brow[:, 0], brow[:, 1], left=np.nan, right=np.nan)
    yy = np.arange(h, dtype=np.float32)[:, None]
    band = (yy < by[None, :] - 0.03 * wf) & (yy > by[None, :] - 0.22 * wf)
    band &= np.isfinite(by)[None, :]
    feat = SK._features_mask(L, (h, w)) > 0
    kf = max(3, int(0.04 * wf) | 1)
    feat = cv2.dilate(feat.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kf, kf))) > 0
    m = (reg > 0) & band & ~feat
    if not m.any():
        return None
    return np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, 0.02 * wf)), 0, 1)


# 2611 IWALY c001 (2026-11-22, user, 00:00:31:14): on a profile the eye's landmarks sit right but the eye is foreshortened, so the
# skin mask's hole (an ellipse of the eye's width) is smaller than the lashes, the lid lines and the corners are: the smoothing took the
# inner corner's dark crease and the lids' lines for skin flaws (the corner by 6 %). Inside a zone round each eye, every compact dark
# thing (clearly darker than the skin round it) is now held, whatever its contrast against the whole face.
EYE_HOLD = 1.0
EYE_ZONE = (1.1, 0.7, 0.26)      # of the eye's width: along the eye from its middle (past the corners), above it, below it (j2817i: was (0.80, 0.50, 0.24), see the note below)
EYE_DEPTH = (0.08, 0.16)          # depth against the skin level round it: from where it is held .. in full (j2817i: was (0.07, 0.16))
EYE_KERNEL = 0.34                 # of the eye's width: the widest dark part (a lash fan, a lid line, a corner) that is held
# 2611 IWALY c001 (2026-11-22, user, 00:00:31:14, again): on a profile the eye's two corner landmarks come together (11 px apart on a face 253 px wide,
# the eye itself 60 px wide): the zone above, and the kernel that picks the dark parts, were sized by that and covered a fifth of the eye, so the
# lash fan and the outer corner stayed inside the skin smoothing's mask and were lightened by up to 6 % of the picture's brightness. The eye is never
# taken narrower than this share of the face's width (a frontal eye is 0.19 to 0.22 of it).
EYE_MIN_W = 0.21
# the zone is held in full inside this share of its (elliptical) radius and fades out to its edge (0.375 = what it was: 1.6 - 1.6 r). A fade that begins
# at a third of the way out left the lash fan's tips and the lower lid's line (just outside the zone's full part) held by a tenth of what they are worth
# 2611 IWALY c001 (2026-11-22, the same frame, own check of the fix): the lash fan of a profile's eye reaches further than the zone above (two small hot spots at the eye's
# corner, up to 2.3 % of the brightness, were left): the zone is wider and higher (1.2 along the eye, 0.80 above, 0.45 below), held in full to 0.7 of its radius, and the dark
# parts are held from a smaller depth on (EYE_DEPTH). On the one-frame test the spots are gone (1.4 % at most) and the skin round the eye is as it was
EYE_FULL = 0.7


def _eye_structure(rb: np.ndarray, base: np.ndarray, lm: np.ndarray, scale: float, org, wf: float) -> Optional[np.ndarray]:
    """0..1 at rb's size (a piece of the picture starting at org = (x0, y0)): the dark structure of the eyes, found in the picture
    inside a zone round each eye from the landmarks (36-41, 42-47)."""
    h, w = rb.shape
    out = np.zeros((h, w), np.float32)
    P = np.asarray(lm, np.float32)[:, :2] * scale - np.array([org[0], org[1]], np.float32)
    if not np.isfinite(P[36:48]).all():
        return None
    dn0 = None
    if np.isfinite(P[[8, 27]]).all():
        dn0 = P[8] - P[27]
    # the line the eyes lie on (outer corner to outer corner), for an eye whose own corners have come together
    eye_line = None
    if np.isfinite(P[[36, 45]]).all() and float(np.hypot(*(P[45] - P[36]))) > 4.0:
        eye_line = (P[45] - P[36]) / float(np.hypot(*(P[45] - P[36])))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for idx in (range(36, 42), range(42, 48)):
        e = P[list(idx)]
        c = e.mean(0)
        ew = float(np.hypot(*(e[3] - e[0])))
        ew_min = EYE_MIN_W * float(wf)
        if ew >= 0.55 * ew_min:
            ax = (e[3] - e[0]) / max(ew, 1e-6)
        elif eye_line is not None:
            ax = eye_line                                   # corners together: the eyes' own line gives the direction
        else:
            continue
        ew = max(ew, ew_min)
        dn = np.array([-ax[1], ax[0]], np.float32)
        if dn0 is not None and float(dn @ dn0) < 0:
            dn = -dn
        u = (xx - c[0]) * ax[0] + (yy - c[1]) * ax[1]              # along the eye
        v = (xx - c[0]) * dn[0] + (yy - c[1]) * dn[1]              # down (towards the mouth)
        ru = EYE_ZONE[0] * ew
        rv = np.where(v < 0, EYE_ZONE[1], EYE_ZONE[2]) * ew
        zone = np.clip((1.0 - np.sqrt((u / ru) ** 2 + (v / rv) ** 2)) / max(1.0 - EYE_FULL, 1e-3), 0.0, 1.0)
        if not zone.any():
            continue
        k = max(5, int(round(EYE_KERNEL * ew)) | 1)
        bh = cv2.morphologyEx(rb, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        st = _ss(EYE_DEPTH[0], EYE_DEPTH[1], bh / base)
        out = np.maximum(out, zone * st)
    return out if out.any() else None


DET_BUMP_MAX = None         # 2611 IWALY c029 f4 (2026-11-22, user: "빨간색 같은 잡티는 아예 지워져야해"): a raised spot whose top catches the light was taken for a glint
DET_GLINT = None            # (detect.BUMP_MAX / detect.GLINT) and left; None = the detector's own values. (lo, hi) of the relative brightness over the skin


DET_RULE_BUMP = None        # True: detect.NET_KEEP_RULE_BUMP (the rule detector's bumps kept beside the learned detector's)


def _det_cfg():
    if DET_RULE_BUMP is not None:
        DT.NET_KEEP_RULE_BUMP = bool(DET_RULE_BUMP)
    if DET_BUMP_MAX is not None:
        DT.BUMP_MAX = tuple(DET_BUMP_MAX)
    if DET_GLINT is not None:
        DT.GLINT = tuple(DET_GLINT)


MOLE_KEEP = 1.0             # 2611 IWALY c029 f4 (2026-11-22, user: "점 연해졌는데 살려야함"): a small dark spot that is not redder than the skin round it (a mole,
                            # a beauty mark) is left to this share by the blemish fill (0 = off: as before; a pimple or its mark is redder and still goes)
MOLE_DEPTH = (0.10, 0.20)   # how much darker than the skin round it (relative) a spot must be to count as a mole
MOLE_RED = (0.005, 0.014)   # how much redder (Cr over the skin round it) a dark spot may be and still count as a mole: from the first to the second it fades out
MOLE_SIZE = 0.03            # of the face width: the largest mole


def _mole_like(Y, Cb, Cr, reg, wf):
    """0..1 at Y resolution: small dark round spots that are not redder than the skin round them (moles), inside reg. None: none."""
    r = _roi(reg, int(0.1 * wf) + 6)
    if r is None:
        return None
    y0, y1, x0, x1 = r
    hY, wY = Y.shape
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    rb = cv2.GaussianBlur(roi, (0, 0), 1.0)
    base = cv2.GaussianBlur(roi, (0, 0), max(2.0, 0.045 * wf)) + 0.02
    km = max(3, int(round(MOLE_SIZE * wf)) | 1)
    bh = cv2.morphologyEx(rb, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (km, km))) / base
    dep = _ss(MOLE_DEPTH[0], MOLE_DEPTH[1], bh)
    dep = dep * (cv2.GaussianBlur(dep, (0, 0), max(1.0, 0.012 * wf)) < 0.5)      # spots, not lines or patches
    if not (dep > 0.05).any():
        return None
    crf = Cr.astype(np.float32)
    if crf.shape != Y.shape:
        crf = cv2.resize(crf, (wY, hY), interpolation=cv2.INTER_LINEAR)
    cr = crf[y0:y1, x0:x1]
    crd = cv2.GaussianBlur(cr, (0, 0), 1.5) - cv2.GaussianBlur(cr, (0, 0), max(2.0, 0.045 * wf))
    notred = 1.0 - _ss(MOLE_RED[0], MOLE_RED[1], crd)
    m = dep * notred
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    out = np.zeros(Y.shape, np.float32)
    out[y0:y1, x0:x1] = np.clip(cv2.GaussianBlur(m, (0, 0), 1.0) * 1.3, 0, 1)
    return out


def _hold_maps(Y: np.ndarray, Cb: Optional[np.ndarray], Cr: Optional[np.ndarray], m: np.ndarray, wf: float,
               lm: Optional[np.ndarray], scale: float, parts: bool = False):
    """What no smoothing or line filler may touch, 0..1 each, at Y resolution:
    deep: compact dark parts much darker than the skin (nostrils, the mouth's corners, the hollow beside a
          neck tendon): the face's build. A soft or badly found face had its nostril smeared to grey.
    edge: a hard step from light to shade (a face lit from the side): smoothing or a fold filler softened the
          shadow's edge, and the shade looked painted over.
    off:  lit parts whose colour is not this face's skin (a jacket over the chin, a prop): the skin mask ran
          over them and they were smoothed. Measured per unit of brightness, only where it is bright enough
          to tell (shade loses its colour)."""
    r = _roi(m, int(0.1 * wf) + 4)
    if r is None:
        return (None, None, None) if parts else (None, None)
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    rb = cv2.GaussianBlur(roi, (0, 0), 1.5)
    base = cv2.GaussianBlur(roi, (0, 0), max(2.0, 0.045 * wf)) + 0.02
    kn = max(5, int(round(HOLD_DEEP_K * wf)) | 1)
    deep = _ss(*HOLD_DEEP, cv2.morphologyEx(rb, cv2.MORPH_BLACKHAT,
                                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kn, kn))) / base)
    # moles and beauty marks: small round dark spots, clearly darker than the skin (a pore is smaller and
    # fainter). Strong smoothing wiped them.
    km = max(3, int(round(0.03 * wf)) | 1)
    mole = _ss(*HOLD_MOLE, cv2.morphologyEx(rb, cv2.MORPH_BLACKHAT,
                                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (km, km))) / base)
    mole = mole * (cv2.GaussianBlur(mole, (0, 0), max(1.0, 0.012 * wf)) < 0.5)   # spots, not lines or patches
    if HOLD_MOLE_ALONE > 0:
        # a mole stands alone. The pits of rough skin in hard light are as dark and as round and come many together
        # (cut 069, under the eye and beside the nose): held as "moles" they stayed as dots in a smoothed cheek,
        # where the user's own retouch evens them out. Three or more spots within a tenth of the face are skin
        try:
            nb_, lab_, st_, cen_ = cv2.connectedComponentsWithStats((mole > 0.5).astype(np.uint8), 8)
            if nb_ > 1:
                imp = np.zeros(mole.shape, np.float32)
                cy_ = np.clip(np.round(cen_[1:, 1]).astype(int), 0, mole.shape[0] - 1)
                cx_ = np.clip(np.round(cen_[1:, 0]).astype(int), 0, mole.shape[1] - 1)
                np.add.at(imp, (cy_, cx_), 1.0)
                kq = max(5, int(round(HOLD_MOLE_ALONE * wf)) | 1)
                cnt = cv2.boxFilter(imp, -1, (kq, kq), normalize=False)
                crowd = np.zeros(nb_, bool)
                crowd[1:] = cnt[cy_, cx_] >= 2.5
                if crowd.any():
                    kc = max(3, int(round(0.012 * wf)) | 1)
                    cm = cv2.dilate(crowd[lab_].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
                    mole = mole * (1.0 - cm)
        except Exception:
            pass
    deep = np.maximum(deep, mole)
    if EYE_HOLD > 0 and lm is not None and np.isfinite(np.asarray(lm)[36:48, :2]).all():
        try:
            eh_ = _eye_structure(rb, base, lm, scale, (x0, y0), wf)
            if eh_ is not None:
                deep = np.maximum(deep, np.clip(EYE_HOLD, 0, 1) * eh_)
        except Exception:
            pass
    yb = cv2.GaussianBlur(roi, (0, 0), max(1.0, 0.01 * wf))
    g = np.hypot(cv2.Sobel(yb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(yb, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    edge = _ss(*HOLD_EDGE, g * (0.05 * wf) / np.maximum(cv2.GaussianBlur(yb, (0, 0), max(2.0, 0.03 * wf)), 0.03))
    off = np.zeros_like(roi)
    if Cb is not None and Cr is not None and lm is not None and np.isfinite(lm[27:36, :2]).all():
        hh, ww = Y.shape
        def at(c):
            if c.shape != (hh, ww):
                c = cv2.resize(c, (ww, hh), interpolation=cv2.INTER_LINEAR)
            return cv2.GaussianBlur(c[y0:y1, x0:x1].astype(np.float32), (0, 0), max(1.0, 0.006 * wf))
        cb, cr = at(Cb), at(Cr)
        nb, nr = cb / (yb + 0.03), cr / (yb + 0.03)
        # the face's own skin colour: from the inside of the face (well within its outline), and how much it
        # varies there. Under coloured stage light the lit and the shaded side differ in hue by more than paint
        # differs from skin under white light, so the limits follow the face's own spread (cut 069: a fixed
        # limit took two thirds of the face for "not skin").
        core = np.zeros(roi.shape, np.uint8)
        if np.isfinite(lm[0:27, :2]).all():
            cv2.fillConvexPoly(core, cv2.convexHull(np.round(lm[0:27, :2] * scale - np.array([x0, y0])).astype(np.int32)), 1)
            ke = max(3, int(round(0.24 * wf)) | 1)
            core = cv2.erode(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke, ke)))
        core = (core > 0) & (m[y0:y1, x0:x1] > 0.5)
        lit = core & (yb > 0.2)
        if lit.sum() > 30:
            r0 = np.median(nb[lit]), np.median(nr[lit])
            dist = np.hypot(nb - r0[0], nr - r0[1])
            lo = max(HOLD_OFF[0], float(np.percentile(dist[lit], 95)) + 0.03)
            off = _ss(lo, lo + (HOLD_OFF[1] - HOLD_OFF[0]), dist) * _ss(0.18, 0.28, yb)
        cc = np.hypot(cb, cr)
        col = core & (cc > 0.010)
        if col.sum() > 30:
            # a hue far from the skin's own, wherever there is colour enough to tell (face paint and tattoos
            # in purple or blue, also in shade and blurred by motion: wiped by the smoothing)
            ha = np.arctan2(cr, cb)
            h0 = np.angle(np.mean(np.exp(1j * ha[col])))
            dh = np.degrees(np.abs(np.angle(np.exp(1j * (ha - h0)))))
            lo = max(PAINT_HUE[0], float(np.percentile(dh[col], 95)) + 15.0)
            off = np.maximum(off, _ss(lo, lo + (PAINT_HUE[1] - PAINT_HUE[0]), dh) * _ss(0.010, 0.022, cc))
    kd = max(3, int(round(0.012 * wf)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))
    sg = max(1.0, 0.006 * wf)
    outs = []
    for a in ((deep, np.maximum(edge, off), off) if parts else (deep, np.maximum(edge, off))):
        o = np.zeros(Y.shape, np.float32)
        o[y0:y1, x0:x1] = np.clip(cv2.GaussianBlur(cv2.dilate(a.astype(np.float32), se), (0, 0), sg) * 1.3, 0, 1)
        outs.append(o)
    return tuple(outs) if parts else (outs[0], outs[1])


FOLD_EPS, FOLD_R = 0.005, 0.08


def neck_zone(lm: Optional[np.ndarray], shape, scale: float, wf: float) -> Optional[np.ndarray]:
    """1 on the neck proper (from the jaw down about half a face width), fading to 0 below it. A thin chain on
    the collarbone or the chest looks to every measure like a neck line (as faint, as thin, skin coloured
    through its links); what tells them apart is where they are. Neck lines are on the neck."""
    if lm is None or not np.isfinite(lm[0:17, :2]).all():
        return None
    def make():
        hull = cv2.convexHull(np.round(lm[:, :2] * scale).astype(np.int32))
        x0, y0, x1, y1 = _window(shape, hull.reshape(-1, 2), 1.0 * wf + 8)      # the chamfer paths need room
        out = np.zeros(shape[:2], np.float32)
        if x1 <= x0 or y1 <= y0:
            return out
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(m, hull - np.array([x0, y0], np.int32), 1)
        dist = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
        out[y0:y1, x0:x1] = 1.0 - _ss(0.34 * wf, 0.48 * wf, dist)
        return out
    return _cached("neckzone", lm, shape, scale, wf, make)


class _ArmpitDone(Exception):
    """the armpit stage ended early (the learned retouch in place of the rest of it)"""


_ARMPIT_LM_CACHE = {}


def _armpit_learned_model():
    """ARMPIT_LEARNED as a model dict (a path is read once), or None."""
    m = ARMPIT_LEARNED
    if m is None:
        return None
    if isinstance(m, dict):
        return m if m.get("kind") == "blur" else None
    try:
        key = str(m)
        if key not in _ARMPIT_LM_CACHE:
            import json as _json
            _ARMPIT_LM_CACHE[key] = _json.load(open(key, encoding="utf-8"))
        mm = _ARMPIT_LM_CACHE[key]
        return mm if mm.get("kind") == "blur" else None
    except Exception:
        return None


def _armpit_learned_apply(Y, Cb, Cr, mA, kA, wfA, model):
    """The learned armpit retouch (contour.learn.armpitfit.apply) on the luma and chroma planes, the mask and the face width taken to the chroma's size."""
    from ..learn import armpitfit as _AF
    if ARMPIT_LEARNED_EDGE is not None:
        # sharp edges (a finger's rim, the arm's outline) keep out of the blur: the luma's contrast over 0.01 face widths
        Yb_ = cv2.GaussianBlur(Y.astype(np.float32), (0, 0), max(0.6, 0.0045 * float(wfA)))
        g_ = np.hypot(cv2.Sobel(Yb_, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Yb_, cv2.CV_32F, 0, 1, ksize=3)) / 8.0 * (0.01 * float(wfA))
        e_ = _ss(float(ARMPIT_LEARNED_EDGE[0]), float(ARMPIT_LEARNED_EDGE[1]), g_)
        r_ = max(1, int(round(0.012 * float(wfA))))
        e_ = cv2.GaussianBlur(cv2.dilate(e_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1))), (0, 0), max(0.8, 0.6 * r_))
        mA = mA * (1.0 - np.clip(e_, 0.0, 1.0))
    hC, wC = Cb.shape[:2]
    mC = mA if mA.shape == (hC, wC) else cv2.resize(mA.astype(np.float32), (wC, hC), interpolation=cv2.INTER_AREA)
    wfC = wfA * float(wC) / float(Y.shape[1])
    Yo, (Cbo, Cro) = _AF.apply(Y, mA.astype(np.float32), model, float(wfA), float(kA), [Cb, Cr], mC, wfC)
    return Yo, Cbo, Cro


def _fold_flat(Y: np.ndarray, m: np.ndarray, wf: float, k: float, eps_mul: float = 1.0, r_mul: float = 1.0) -> np.ndarray:
    """The soft folds of a neck (rings across it, wider and fainter than a line): the faint light and dark
    bands between the size of the skin's texture and a twelfth of the face are taken out with an edge-keeping
    filter, so the strong shading of the neck's own build (tendons, the jaw's shadow) is an edge and stays, and
    the broad light and shade is given back. The skin's fine texture is not touched.
    eps_mul / r_mul: the edge threshold and the width of the edge-keeping filter, as multiples of FOLD_EPS / FOLD_R (the armpit's hollow is softer and wider than a neck's ring)."""
    r = _roi(m, int(0.25 * wf * max(1.0, float(r_mul))) + 4)
    if r is None or k < 1e-4:
        return Y
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    mm = m[y0:y1, x0:x1].astype(np.float32)
    loc = cv2.GaussianBlur(roi, (0, 0), max(2.0, 0.1 * wf))
    eps = FOLD_EPS * float(eps_mul) * np.clip(loc / 0.45, 0.15, 2.0) ** 2
    b1 = SK.guided_self(roi, max(1, int(round(0.008 * wf))), eps)
    b2 = SK.guided_self(b1, max(2, int(round(FOLD_R * float(r_mul) * wf))), eps)
    d = b2 - b1
    sig = max(3.0, 0.16 * wf)
    low = cv2.GaussianBlur(d * mm, (0, 0), sig) / np.maximum(cv2.GaussianBlur(mm, (0, 0), sig), 0.05)
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = roi + k * mm * (d - np.clip(low, -0.2, 0.2))
    return out


def _line_kernel(L: float, ang_deg: float) -> np.ndarray:
    """A one pixel wide line of length L px at ang_deg from the picture's vertical (x right, y down), as a kernel that sums to 1."""
    th = np.radians(float(ang_deg))
    ux, uy = float(np.sin(th)), float(np.cos(th))
    half = int(L / 2.0) + 2
    k = np.zeros((2 * half + 1, 2 * half + 1), np.float32)
    cv2.line(k, (int(round(half - ux * L / 2.0)), int(round(half - uy * L / 2.0))), (int(round(half + ux * L / 2.0)), int(round(half + uy * L / 2.0))), 1.0, 1)
    return k / max(float(k.sum()), 1.0)


def _armpit_line_hold(Y: np.ndarray, mA: np.ndarray, wA: float, wfA: float, axes, fp: float):
    """Where the arm's own line lies (0..1, ARMPIT_LINE_HOLD): a long thin dark valley that runs along a hanging upper arm. Looked for on the picture before the armpit stage, with the filler's own valley finder
    (what the filler would take out) kept to the valleys whose direction is the upper arm's (ARMPIT_LINE_TOL) and judged by its mean along the arm (ARMPIT_LINE_LEN): a crease is short or lies across the arm.
    axes: [(the upper arm's angle from the vertical in degrees, weight, zone centre x, y, radius)] in proxy px, fp: proxy px to this plane's px. Returns the map of the plane's size, or None."""
    r = _roi(mA, int(3 * wA) + 6)
    if r is None or not axes:
        return None
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    mm = mA[y0:y1, x0:x1].astype(np.float32)
    # the filler's valley score (_crease_lift)
    sig_s = max(0.5, 0.25 * wA)
    sig_l = max(2.0, 2.4 * wA)
    Ys = cv2.GaussianBlur(roi, (0, 0), sig_s)
    wsk = (mm > 0.05).astype(np.float32)
    b0 = _gm(Ys, wsk, sig_l)
    dev = Ys - b0
    tex = np.sqrt(np.maximum(_gm(dev * dev, wsk, sig_l), 0)) + 0.004
    w = wsk * np.exp(-(np.clip(-dev, 0, None) / tex) ** 2)
    tex = np.sqrt(np.maximum(_gm(dev * dev, w, sig_l), 0)) + 0.004
    base = _gm(Ys, w, sig_l)
    D = np.clip(base - Ys, 0, 0.25)
    Yh = cv2.GaussianBlur(roi, (0, 0), max(0.7, 0.6 * wA))
    Ixx = cv2.Sobel(Yh, cv2.CV_32F, 2, 0, ksize=3)
    Iyy = cv2.Sobel(Yh, cv2.CV_32F, 0, 2, ksize=3)
    Ixy = cv2.Sobel(Yh, cv2.CV_32F, 1, 1, ksize=3)
    tr = Ixx + Iyy
    disc_ = np.sqrt((Ixx - Iyy) ** 2 + 4 * Ixy * Ixy)
    l1 = 0.5 * (tr + disc_)
    l2 = 0.5 * (tr - disc_)
    line = np.where(l1 > 1e-6, 1 - _ss(0.25, 0.6, np.abs(l2) / np.maximum(l1, 1e-6)), 0.0).astype(np.float32)
    score = _ss(1.0, 2.6, D / tex) * _ss(0.004, 0.02, D) * line
    kn = max(3, int(round(1.6 * wA)) | 1)
    kw = max(kn + 4, int(round(6.0 * wA)) | 1)
    bn = cv2.morphologyEx(Ys, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kn, kn)))
    bw = cv2.morphologyEx(Ys, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kw)))
    tlo_, thi_ = (THIN_LO, THIN_HI) if ARMPIT_THIN is None else (float(ARMPIT_THIN[0]), float(ARMPIT_THIN[1]))
    score = score * _ss(tlo_, thi_, cv2.GaussianBlur(bn, (0, 0), sig_s * 2) / (cv2.GaussianBlur(bw, (0, 0), sig_s * 2) + 1e-4))
    if ARMPIT_FINE:
        try:
            fine = SK._strand_map(np.clip(roi, 0, 1) * 255.0, wA / 0.018, dark_only=True, gain=1.6)
            if fine is not None:
                score = np.maximum(score, fine)
        except Exception:
            pass
    score = score.astype(np.float32)
    # the direction of the valley: across it is the direction of the strongest curvature
    th = 0.5 * np.arctan2(2 * Ixy, Ixx - Iyy) + np.pi / 2.0
    ang = (np.degrees(np.arctan2(np.cos(th), np.sin(th))) + 90.0) % 180.0 - 90.0
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    H = np.zeros(roi.shape, np.float32)
    lo_, hi_ = float(ARMPIT_LINE_THR[0]), float(ARMPIT_LINE_THR[1])
    tol = float(ARMPIT_LINE_TOL)
    for ax_deg, gate, cx, cy, rad in axes:
        if gate <= 1e-3:
            continue
        dz = np.hypot(gx - cx * fp, gy - cy * fp) / max(1.0, rad * fp)
        disc = (1.0 - _ss(1.0, 1.35, dz)).astype(np.float32)
        da = np.abs(ang - float(ax_deg)) % 180.0
        da = np.minimum(da, 180.0 - da)
        sa = (score * (1.0 - _ss(tol, tol + 15.0, da)) * disc).astype(np.float32)
        if float(sa.max()) < 0.15:
            continue
        S2 = cv2.filter2D(sa, -1, _line_kernel(max(5.0, ARMPIT_LINE_LEN * wfA), ax_deg))
        core = (sa > 0.15).astype(np.float32)
        rd = max(1, int(round(0.5 * wA)))
        near = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rd + 1, 2 * rd + 1)))
        Hi = (_ss(lo_, hi_, S2) * near).astype(np.float32)
        if ARMPIT_LINE_EXT and ARMPIT_LINE_EXT > 0:
            # where the line gets too faint for the finder it goes on along the arm: a valley of the same direction next to a held part
            ke = (_line_kernel(max(5.0, ARMPIT_LINE_EXT * wfA), ax_deg) > 0).astype(np.uint8)
            He = cv2.dilate(Hi, ke) * (D > 0.004) * (1.0 - _ss(tol + 10.0, tol + 30.0, da)) * disc
            Hi = np.maximum(Hi, He.astype(np.float32))
        H = np.maximum(H, Hi * float(gate))
    if float(H.max()) < 1e-3:
        return None
    H = np.clip(cv2.GaussianBlur(H, (0, 0), max(0.8, 0.4 * wA)) * 1.4, 0, 1).astype(np.float32)
    out = np.zeros(Y.shape, np.float32)
    out[y0:y1, x0:x1] = H
    return out


ARMPIT_LONG_KEEP = 0.0     # 0 = off. 2611 IWALY c029 f69/f136/f159/f103, c010 f4/f22 (2026-11-22, user's deck: an arm's line "사라진 오류", "연해진", hair strands and the
                           # stray hairs on the back retouched, a garment's shadow line gone): the armpit stage's line lifter takes every thin valley in its zone for a crease. An
                           # armpit's creases are short; an arm's outline, a hair strand or a strap's shadow is a long straight line. Every thin dark line of the picture before the
                           # stage that is longer than ARMPIT_LONG_SPAN face widths and ARMPIT_LONG_ELONG times longer than wide is given back (its detail finer than the line's width)
ARMPIT_LONG_SPAN = 0.40
ARMPIT_LONG_ELONG = 5.0
ARMPIT_LONG_THR = 0.03     # how much darker than what lies round it (relative) a line must be to be looked at


def _armpit_long_lines(Y0: np.ndarray, m: np.ndarray, wA: float, wf: float) -> Optional[np.ndarray]:
    """0..1: the long straight thin dark lines of Y0 (hair strands, an arm's outline, a strap's shadow) inside m (> 0.05). None: none."""
    r = _roi(m, int(ARMPIT_LONG_SPAN * wf) + 8)
    if r is None:
        return None
    y0, y1, x0, x1 = r
    roi = Y0[y0:y1, x0:x1].astype(np.float32)
    mm = m[y0:y1, x0:x1] > 0.05
    if not mm.any():
        return None
    rb = cv2.GaussianBlur(roi, (0, 0), max(0.7, 0.3 * wA))
    k = max(3, int(round(3.0 * wA)) | 1)
    base = cv2.GaussianBlur(roi, (0, 0), max(2.0, 2.0 * wA)) + 0.02
    bh = cv2.morphologyEx(rb, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) / base
    cand = ((bh > ARMPIT_LONG_THR) & cv2.dilate(mm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)).astype(np.uint8)
    n, lab, st, _c = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros(n, bool)
    span_min = ARMPIT_LONG_SPAN * wf
    for i in range(1, n):
        if max(st[i, 2], st[i, 3]) < 0.5 * span_min or st[i, 4] < 8:
            continue
        ys, xs = np.nonzero(lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i)
        pts = np.c_[xs, ys].astype(np.float64)
        cv_ = np.cov((pts - pts.mean(0)).T)
        ev = np.linalg.eigvalsh(cv_)
        length = 4.0 * float(np.sqrt(max(ev[1], 1e-9)))
        width = 4.0 * float(np.sqrt(max(ev[0], 1e-9)))
        if length >= span_min and length >= ARMPIT_LONG_ELONG * max(width, 1.0):
            keep[i] = True
    if not keep.any():
        return None
    H = keep[lab].astype(np.uint8)
    kd = max(3, int(round(1.0 * wA)) | 1)
    H = cv2.dilate(H, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))).astype(np.float32)
    H = np.clip(cv2.GaussianBlur(H, (0, 0), max(1.0, 0.5 * wA)) * 1.3, 0, 1)
    out = np.zeros(Y0.shape, np.float32)
    out[y0:y1, x0:x1] = H
    return out


def _line_restore(Y: np.ndarray, Ysrc: np.ndarray, H: np.ndarray, sig: float) -> np.ndarray:
    """Y with the detail finer than sig of Ysrc given back where H (0..1) is: Y + H * (hp(Ysrc) - hp(Y)), hp = the picture minus its Gaussian blur of sig. The soft light and shade stays Y's."""
    r = _roi(H, int(3 * sig) + 2)
    if r is None:
        return Y
    y0, y1, x0, x1 = r
    a = Y[y0:y1, x0:x1].astype(np.float32)
    b = Ysrc[y0:y1, x0:x1].astype(np.float32)
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = a + H[y0:y1, x0:x1] * ((b - cv2.GaussianBlur(b, (0, 0), sig)) - (a - cv2.GaussianBlur(a, (0, 0), sig)))
    return out


# (12/18, ILLIT POP HOLIDAY c025 f336: "눈 밑 주름" left: the dark circles' fold fill lifts the under-eye shade to the cheek's level, not its fine
# lines) the thin lines inside the under-eye zone are filled as creases, by this share of the dark circles' amount; 0: off (as before).
# UNDER_EYE_LINE_W: of the face width, the line width looked for
UNDER_EYE_LINES = 0.0           # (off until it is made to find the under-eye arc: on c025 f336 the crease test finds no valley there, 0.25..1.5 levels)
UNDER_EYE_LINE_W = 0.010
FROWN_LINES = 1.0     # 0..1: thin frown lines between the brows and across the top of the nose (bunny lines)


def frown_zone(lm: Optional[np.ndarray], shape, scale: float, wf: float) -> Optional[np.ndarray]:
    """Between the brows and down the bridge to the middle of the nose, a little to either side: where a frown
    puts its lines (vertical between the brows, slanted across the top of the nose). The nose's own side
    shading is broad and the crease filler leaves broad shading alone, so it is not held here."""
    if lm is None or not np.isfinite(lm[17:36, :2]).all():
        return None
    def make():
        pts = np.vstack([lm[[19, 20, 21, 22, 23, 24], :2], lm[27:31, :2], lm[[39, 42], :2]]) * scale
        hull = cv2.convexHull(np.round(pts).astype(np.int32))
        k = max(3, int(round(0.08 * wf)) | 1)
        sig = max(1.0, 0.03 * wf)
        x0, y0, x1, y1 = _window(shape, hull.reshape(-1, 2), k + 6 * sig + 4)
        out = np.zeros(shape[:2], np.float32)
        if x1 <= x0 or y1 <= y0:
            return out
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(m, hull - np.array([x0, y0], np.int32), 255)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        out[y0:y1, x0:x1] = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), sig)
        return out
    return _cached("frown", lm, shape, scale, wf, make)



# (1.27.1, LNGSHOT BEEP BEEP BTv1 review 11/27: "이마 주름 제거" on c002, c018, c020, the short-haired member's forehead lines) the person's 이마주름 slider
# (forehead_lines): the thin horizontal lines of the forehead filled (_crease_lift) inside the skin mask, from FOREHEAD_ZONE[0] to FOREHEAD_ZONE[1] face
# widths above the brows, the brows themselves and the hairline kept out by the skin mask. The line's scale FOREHEAD_SIG of the face width.
FOREHEAD_ZONE = (0.03, 0.55)
FOREHEAD_SIG = 0.016
# (11/29, c022 f24: a blot on the forehead above the outer end of the brow was outside the zone, which ran only above the brows' own landmarks) the
# zone reaches FOREHEAD_ZONE_WIDE of the face width past the outer ends of the brows, along the brows' line (the skin mask still keeps the hair out).
# 0 = as before.
FOREHEAD_ZONE_WIDE = 0.10
# (11/29, the user on c002 f116 and c022 f24, "뾰루지 안 지워져 있어": the marks of old pimples on 률's forehead, brown blots a few per cent darker
# than the skin, 0.03 to 0.06 of the face wide: too shallow and too wide for the spot finder, and the darkest of them given back as a mole by the
# last pass) for a person with 이마 톤 경계 (forehead_tone), the forehead's blots are filled: the skin closed with a disc FOREHEAD_BLOT[0] of the face
# width (what is narrower and darker fills), only where that is no more than [1]..[2] of the brightness (the shade between patches of sun is far
# more and stays), away from the mask's border ([3]..[4] of the disc: the hairline's ramp), softly capped at [5]; at the value's strength. A blot's
# colour (brown, the old pimple's) goes to the skin's round it as far as its brightness is filled. In the
# same zone the last pass gives no mole back for such a person. None = off.
FOREHEAD_BLOT = (0.10, 0.08, 0.12, 0.03, 0.10, 0.06)
FOREHEAD_BLOT_FULL = 0.01         # (11/29) the blot fill and the forehead without moles given back are whole from 이마 톤 경계 1 on (the tone step itself goes with the value): a version with almost no tone matching keeps the forehead clean
# The forehead's lines are soft (a few % deep, as wide as 1 to 3 % of the face) and the thin-crease filler hardly takes them. Their filling: the skin
# levelled along the face's up only (a blur along up, FOREHEAD_ALONG of the face width, across it FOREHEAD_ACROSS; normalised by the mask so the brows and
# the hair do not run in), the difference to it taken out at the slider's strength, softly capped at FOREHEAD_CAP of white. Broad shading (a gradient
# over the forehead) is level along a line and stays.
FOREHEAD_ALONG = 0.035
FOREHEAD_ACROSS = 0.006
FOREHEAD_CAP = 0.05
FOREHEAD_FINE = 0.004    # of the face width: finer than this is the skin's grain, left as it is


# (client's 1st PV feedback 11/28, c018 ~ c022: "이마 통째로 지운 흔적") the levelling along up took the lines and, with them, the forehead's own
# texture between them, and drew the blur's columns: the lit forehead came out as a smooth, streaked patch. FOREHEAD_MODE "close": a line is a dark
# valley lying across the face's up; the skin is closed along up with a line FOREHEAD_CLOSE[0] of the face width long (a valley narrower than that is
# filled), the fill kept only where it runs across for FOREHEAD_CLOSE[1] of the face width (an opening along the across line: the pores, dots,
# stay), softly capped at FOREHEAD_CLOSE[2]. Nothing else of the forehead is touched. "level" = as before (1.27.1).
FOREHEAD_MODE = "close"
FOREHEAD_CLOSE = (0.045, 0.06, 0.06)


def _line_kernel(length: int, ang_deg: float) -> np.ndarray:
    """a flat line structuring element length px long at ang_deg (picture coordinates)"""
    n = max(3, int(length) | 1)
    k = np.zeros((n, n), np.uint8)
    c = n // 2
    t = np.radians(ang_deg)
    dx, dy = np.cos(t) * (n - 1) / 2.0, np.sin(t) * (n - 1) / 2.0
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return k


def _forehead_close(Y: np.ndarray, m: np.ndarray, lm, scale: float, wf: float, k: float) -> np.ndarray:
    """Y with the dark lines lying across the face's up inside the mask m filled (see FOREHEAD_MODE)"""
    L_, A_, cap = FOREHEAD_CLOSE
    lc = max(3, int(round(L_ * wf)))
    la = max(3, int(round(A_ * wf)))
    r = _roi(m, lc + la + 4)
    if r is None or k <= 1e-4:
        return Y
    y0, y1, x0, x1 = r
    Lm = np.asarray(lm[:, :2], np.float64) * scale
    up = Lm[27] - Lm[8]
    ang = float(np.degrees(np.arctan2(up[1], up[0])))
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    mc = np.clip(m[y0:y1, x0:x1], 0, 1).astype(np.float32)
    # outside the mask (the brows, the hair) the skin's own level, so the closing does not reach into them
    inn = (mc > 0.2).astype(np.uint8)
    if inn.sum() < 20:
        return Y
    fillv = cv2.inpaint(np.clip(yc * 255.0 / max(1e-6, float(yc.max())), 0, 255).astype(np.uint8), (1 - inn), 3, cv2.INPAINT_TELEA)
    ys = np.where(inn > 0, yc, fillv.astype(np.float32) * max(1e-6, float(yc.max())) / 255.0)
    ys = cv2.GaussianBlur(ys, (0, 0), max(0.5, 0.0025 * wf))
    f = cv2.morphologyEx(ys, cv2.MORPH_CLOSE, _line_kernel(lc, ang)) - ys
    f = np.maximum(f, 0.0)
    f = cv2.morphologyEx(f, cv2.MORPH_OPEN, _line_kernel(la, ang + 90.0))
    f = cv2.GaussianBlur(f, (0, 0), max(0.6, 0.003 * wf))
    f = cap * np.tanh(f / cap)
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = yc + float(k) * mc * f
    return out


# (client's 1st PV feedback 11/28, c002 and c018 ~ c022: "이마 화장 경계선", "얼굴 톤 뜨는 부분") a hard edge in the forehead's tone (where the
# foundation stops, a lit patch's rim) is softened into a ramp: where the tone's gradient at FOREHEAD_STEP[0] of the face width is FOREHEAD_STEP[2]
# (to FOREHEAD_STEP[3]) times its gradient at FOREHEAD_STEP[1], the tone at the fine scale is replaced by the tone at the wide one (brightness and
# colour; the texture finer than the fine scale stays). A smooth shading is as steep at both scales and stays. At the forehead slider's strength
# times FOREHEAD_STEP[4] (the person's 이마 톤 경계, forehead_tone, since 11/28 evening). None = off.
FOREHEAD_STEP = (0.012, 0.07, 1.7, 3.0, 0.8)
# (11/29, the user on the d18 tone files: "이마 보정 경계면이 보이고 이전 버전에서는 안 보였던 점이 보여", c018 f17, c022 f1) the softening worked on the
# forehead's own borders and on a patch of sun: the tone at the wide scale is measured on the mask only, so at the hairline (the skin's ramp up out
# of the hair) and above the brows it is one-sided, and the hairline came out lifted by 7 levels in a band right under it, the forehead above the
# brows taken down by 3, both ending where the mask ends; the rim of a patch of sun (a step of 20 to 40 levels) was taken down round it, with a dark
# dot where the rim turned. Now the softening keeps FOREHEAD_STEP_EDGE[0]..[1] of the wide scale away from the mask's border (none within [0], all
# from [1]), and leaves a step higher than FOREHEAD_STEP_HIGH[0]..[1] of the brightness alone (a foundation's line is a few per cent). None = off.
FOREHEAD_STEP_EDGE = (0.6, 1.5)
FOREHEAD_STEP_HIGH = (0.05, 0.09)


def _tone_step_soften(P: np.ndarray, w: np.ndarray, sel: np.ndarray, s1: float, s2: float) -> np.ndarray:
    """P (a plane) with its tone at s1 replaced by its tone at s2 where sel (0..1), both measured on the mask w only"""
    t1 = _gm(P, w, s1)
    t2 = _gm(P, w, s2)
    return P + sel * (t2 - t1)


def _forehead_step_sel(Y: np.ndarray, w: np.ndarray, wf: float) -> np.ndarray:
    """0..1: where the tone of Y inside w has a hard edge (see FOREHEAD_STEP)"""
    s1, s2 = max(1.0, FOREHEAD_STEP[0] * wf), max(2.0, FOREHEAD_STEP[1] * wf)
    t1 = _gm(Y, w, s1)
    t2 = _gm(Y, w, s2)
    g1 = np.hypot(cv2.Sobel(t1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(t1, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    g2 = np.hypot(cv2.Sobel(t2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(t2, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    # the edge's contrast over the fine scale: at least ~1 % of white across s1
    con = g1 * 2.0 * s1
    sel = _ss(FOREHEAD_STEP[2], FOREHEAD_STEP[3], g1 / np.maximum(g2, 1e-5)) * _ss(0.006, 0.02, con)
    if FOREHEAD_STEP_HIGH is not None:
        # (FOREHEAD_STEP_HIGH) a step this high, of the brightness there, is light and shade (a patch of sun), not a foundation's line
        rel = con / np.maximum(cv2.GaussianBlur(Y, (0, 0), s2), 0.02)
        hi = cv2.dilate(_ss(float(FOREHEAD_STEP_HIGH[0]), float(FOREHEAD_STEP_HIGH[1]), rel), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(s2) + 1,) * 2))
        sel = sel * (1.0 - hi)
    sel = cv2.dilate(sel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(s1) + 1,) * 2))
    sel = cv2.GaussianBlur(sel, (0, 0), s1)
    if FOREHEAD_STEP_EDGE is not None:
        # (FOREHEAD_STEP_EDGE) away from the mask's border, where the wide tone is one-sided
        dist = cv2.distanceTransform((w > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
        sel = sel * _ss(float(FOREHEAD_STEP_EDGE[0]) * s2, float(FOREHEAD_STEP_EDGE[1]) * s2, dist)
    return sel


def _forehead_blot(Y: np.ndarray, m: np.ndarray, wf: float, k: float, planes=None):
    """Y with the blots inside the mask m filled (see FOREHEAD_BLOT). planes: (Cb, Cr, cs) the colour planes and their scale to Y: then (Y, Cb, Cr)
    are returned, the blots' colour taken to the skin's round them."""
    D_, lo_, hi_, e0_, e1_, cap = (float(x_) for x_ in FOREHEAD_BLOT)
    kd = max(3, int(round(D_ * wf)) | 1)
    r = _roi(m, kd + 8)
    same = (lambda: Y) if planes is None else (lambda: (Y, planes[0], planes[1]))
    if r is None or k <= 1e-4:
        return same()
    y0, y1, x0, x1 = r
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    mc = np.clip(m[y0:y1, x0:x1], 0, 1).astype(np.float32)
    inn = (mc > 0.2).astype(np.uint8)
    if inn.sum() < 20:
        return same()
    top = max(1e-6, float(yc.max()))
    # outside the mask the skin's own level (the hair, the brows do not reach into the closing)
    fillv = cv2.inpaint(np.clip(yc * 255.0 / top, 0, 255).astype(np.uint8), (1 - inn), 3, cv2.INPAINT_TELEA).astype(np.float32) * top / 255.0
    sm = max(0.6, 0.004 * wf)
    ys = cv2.GaussianBlur(np.where(inn > 0, yc, fillv), (0, 0), sm)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))
    cl = cv2.morphologyEx(ys, cv2.MORPH_CLOSE, se)
    f = np.maximum(cl - ys, 0.0)
    f = f * (1.0 - _ss(lo_, hi_, cv2.dilate(f / np.maximum(cl, 0.02), se)))
    f = f * _ss(e0_ * kd, e1_ * kd, cv2.distanceTransform(inn, cv2.DIST_L2, 3))
    f = cv2.GaussianBlur(f, (0, 0), max(0.8, sm))
    f = cap * np.tanh(f / cap)
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = yc + float(k) * mc * f
    if planes is None:
        return out
    Cb, Cr, cs = planes
    wq = np.clip(f / 0.015, 0.0, 1.0) * float(k) * mc
    c0, c1, d0, d1 = int(y0 * cs), int(np.ceil(y1 * cs)), int(x0 * cs), int(np.ceil(x1 * cs))
    hc, wc = c1 - c0, d1 - d0
    if hc < 4 or wc < 4 or float(wq.max()) < 1e-3:
        return out, Cb, Cr
    wqc = cv2.resize(wq, (wc, hc), interpolation=cv2.INTER_LINEAR)
    wsk = cv2.resize(inn.astype(np.float32), (wc, hc), interpolation=cv2.INTER_AREA) * (1.0 - wqc)      # the skin round the blots
    res = []
    for P_ in (Cb, Cr):
        Pq = P_.astype(np.float32, copy=True)
        pc = Pq[c0:c1, d0:d1]
        ref = _gm(pc, wsk, max(1.5, 0.5 * kd * cs))
        Pq[c0:c1, d0:d1] = pc + wqc * (ref - pc)
        res.append(Pq)
    return out, res[0], res[1]


FOREHEAD_EVEN = (0.02, 0.06, 0.7, 0.7, 0.02, 0.12)      # (11/29; the v8 renders' (0.010, 0.08, 0.75, 0.7, 0.02, 0.20) left the forehead flat, its shading gone: c018) (s_mid, s_large, k_y, k_c, edge, cap): the forehead's blotches evened (None = off). The user's own work on our 1129
                          # renders (c002, c018, c020, c022, 률) and the client's PDF (1129 2nd: "이마 화상자국 / 뾰루지 / 주름 추가클린, 이마 화장라인(조금 갈색인
                          # 부분) 클린"): what lies between the scale s_mid and s_large (of the face's width) inside the forehead's skin is taken out, in the luma
                          # (k_y) and the colour (k_c): the burn's mark, the brownish band of the foundation under the hairline, the blotches of light, the lines;
                          # the grain below s_mid and the head's own shading above s_large stay. Both means are weighted by the skin (no hair, no brow in them);
                          # it fades in from the mask's edge over edge (of the face's width) and is held to cap (luma 0..1) either way.


FOREHEAD_HAIRLINE = (0.05, 0.08, 0.55, 0.75, 0.8, 0.25)   # (11/29, 1129 2nd PDF c002, c018, c020: "이마 화장라인(조금 갈색인 부분) 클린": the strip of skin right under the
                          # hairline lay outside the forehead's skin mask (brownish, the colour model doubts it) and kept its brown) (reach, sig, lo, hi, k): within
                          # reach (of the face width) of the forehead's skin, in the forehead's zone, where the picture is skin-like (its luma from lo to hi of the
                          # forehead's own level round it, sig of the face width; the hair is far darker) the strip's colour is taken to the forehead's (k) and its
                          # luma lifted by ky of the way to that level (a strip lifted all the way showed as a light rim under the hair); lighter only. None = off.


def _forehead_hairline(Y: np.ndarray, Cb: np.ndarray, Cr: np.ndarray, fz: np.ndarray, m: np.ndarray, wf: float, k: float, cs: float):
    """(Y, Cb, Cr) with the strip of skin under the hairline taken to the forehead's level and colour (see FOREHEAD_HAIRLINE)"""
    reach, sig, lo, hi, kk, ky = (float(x_) for x_ in FOREHEAD_HAIRLINE)
    k = float(k) * kk
    r = _roi(fz, int(3 * sig * wf) + 8)
    if r is None or k <= 1e-4:
        return Y, Cb, Cr
    y0, y1, x0, x1 = r
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    mc = np.clip(m[y0:y1, x0:x1], 0, 1).astype(np.float32)
    zc = np.clip(fz[y0:y1, x0:x1], 0, 1).astype(np.float32)
    core = (mc > 0.5).astype(np.uint8)
    if core.sum() < 50:
        return Y, Cb, Cr
    s_ = max(2.0, sig * wf)
    ref = _gm(yc, core.astype(np.float32), s_)
    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 3)
    w = zc * (1.0 - _ss(0.25, 0.65, mc)) * (1.0 - _ss(0.4 * reach * wf, reach * wf, dist)) * _ss(lo, hi, yc / np.maximum(ref, 1e-3))
    w = cv2.GaussianBlur(w, (0, 0), max(0.8, 0.004 * wf)) * k
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = yc + ky * w * np.maximum(ref - yc, 0.0)
    c0, c1, d0, d1 = int(y0 * cs), int(np.ceil(y1 * cs)), int(x0 * cs), int(np.ceil(x1 * cs))
    hc, wc = c1 - c0, d1 - d0
    if hc < 4 or wc < 4:
        return out, Cb, Cr
    wq = cv2.resize(w, (wc, hc), interpolation=cv2.INTER_LINEAR)
    cq = (cv2.resize(core.astype(np.float32), (wc, hc), interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
    res = []
    for P_ in (Cb, Cr):
        Pq = P_.astype(np.float32, copy=True)
        pc = Pq[c0:c1, d0:d1]
        rc = _gm(pc, cq, max(1.5, s_ * cs))
        Pq[c0:c1, d0:d1] = pc + wq * (rc - pc)
        res.append(Pq)
    return out, res[0], res[1]


FOREHEAD_EVEN_WIDE = (0.45, 0.70, 0.035, 0.07)   # (11/29, the user's own work on c020 f34: the sunlit patch of 률's forehead with its lines lay outside the
                          # forehead's skin mask (the colour model doubts the near-white skin, the hair's hold took the lines for strands) and kept its lines and
                          # blotches) (lo, hi, c0, c1): the evening's mask is the forehead's zone without the features (eyes, brows), without the hair's hold
                          # only where the picture is as dark as hair (luma under lo .. hi of the forehead's own level), and where the colour is the
                          # forehead's (a chroma distance from c0 to c1 fades it out: the sky, a cloth beside the temple). None = the forehead's skin mask.


FOREHEAD_THIN = None   # (0.03, 0.25, 0.40, 0.9) was in the v8 renders: farther from the user's own work on every forehead, no cleaner. (11/29, the user's own work on c020 f34: the thin lines across the sunlit patch, the shadows of strands of hair, all
                                          # painted out) (width, lo, hi, k): inside FOREHEAD_EVEN, dark lines narrower than width (of the face) filled at k, up to a relative
                                          # depth of lo .. hi. None = off.
FOREHEAD_EVEN_LINES = True      # the forehead's lines (이마주름) are levelled in that wider mask too (c020 f34: the lines across the sunlit patch stayed)
FOREHEAD_WHITE = None   # (0.005, 0.5, 0.05, 0.06, 0.02) took c018 f4's dot but not f5's (weaker, nearer the hairline): it would blink; lower thresholds took hairline patches on c022 and c002. Off until it holds over the frames. (11/29, PDF c018 f4 "이마 뾰루지": a whitehead's white top on 률's forehead by the hairline, 0.18 of white over the
                          # skin round it, stayed: the blemish fill takes dark and red spots, the whitehead fill (FINAL_WHITE) is off and took it for hair among the
                          # strands round it) (sigma, round, strength, rise, size): for a person with 이마 톤 경계, in the forehead's evening mask, a light dot that
                          # is round (both curvatures of the luma at sigma of the face width bend down, the weaker at least `round` of the stronger: a strand
                          # bends one way only), strong (the weaker curvature x sigma^2 over the local level, from 0.8 x to 1 x `strength`), `rise` of white above
                          # the skin round it, no wider than `size` of the face, alone (no other such dot within 0.06 of the face: the sun's dapples), on skin
                          # as light as the forehead's and 0.03 of the face inside the mask (not the hairline's light patches, a strand, the sky) is filled from
                          # the skin round it, luma and colour. None = off.


def _forehead_whites(Y, Cb, Cr, m, wf: float, k: float, cs: float):
    """(Y, Cb, Cr) with the round light dots (whiteheads' tops) inside the mask m filled from the skin round them (see FOREHEAD_WHITE)"""
    sig, rnd, stg, rise, size = (float(x_) for x_ in FOREHEAD_WHITE)
    r = _roi(m, int(0.05 * wf) + 8)
    if r is None or k <= 1e-4:
        return Y, Cb, Cr
    y0, y1, x0, x1 = r
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    mc = np.clip(m[y0:y1, x0:x1], 0, 1).astype(np.float32)
    s = max(0.8, sig * wf)
    g = cv2.GaussianBlur(yc, (0, 0), s)
    gxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) / 4.0
    gyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4.0
    gxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) / 4.0
    tr = 0.5 * (gxx + gyy)
    dt = np.sqrt((0.5 * (gxx - gyy)) ** 2 + gxy ** 2)
    l1, l2 = tr - dt, tr + dt                                     # l1 <= l2: a light dot has both below 0
    base = cv2.GaussianBlur(yc, (0, 0), max(4.0, 0.015 * wf)) + 0.02
    strength = np.maximum(-l2, 0.0) * s * s / base
    roundness = np.where(l1 < -1e-9, l2 / np.minimum(l1, -1e-9), 0.0)
    f = _ss(0.8 * stg, stg, strength) * _ss(0.8 * rnd, rnd, roundness) * (mc > 0.5)
    b = (f > 0.3).astype(np.uint8)
    if not b.any():
        return Y, Cb, Cr
    n_, lab_, st_, cen_ = cv2.connectedComponentsWithStats(b, connectivity=8)
    dmax = max(3.0, size * wf)
    rr = max(3, int(round(0.6 * dmax)))
    keep = np.zeros(n_, np.float32)
    lvl = float(np.median(yc[mc > 0.5])) if (mc > 0.5).sum() > 50 else float(np.median(yc))
    near_ = 0.06 * wf
    # well inside the forehead (c022 f20 / f24: light patches at the hairline, c018 f10 a sunlit strand, c020 f60 a speck of sky: all at the mask's edge)
    din_ = cv2.distanceTransform((mc > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
    for i in range(1, n_):
        bx, by, bw, bh, ar = (int(x_) for x_ in st_[i])
        if max(bw, bh) > dmax:
            continue
        # alone (c020 f34: the sun's dapples through the hair, a cluster of light dots, left rings where they were filled)
        if n_ > 2:
            dn_ = np.hypot(cen_[1:, 0] - cen_[i][0], cen_[1:, 1] - cen_[i][1])
            if int((dn_ < near_).sum()) > 1:
                continue
        cx_, cy_ = int(round(cen_[i][0])), int(round(cen_[i][1]))
        box_, sel_ = _comp(lab_, st_, i)
        if float(din_[box_][sel_].min()) < 0.03 * wf:
            continue
        q0, q1, p0, p1 = max(0, cy_ - 2 * rr), min(yc.shape[0], cy_ + 2 * rr + 1), max(0, cx_ - 2 * rr), min(yc.shape[1], cx_ + 2 * rr + 1)
        win = yc[q0:q1, p0:p1]
        yy_, xx_ = np.mgrid[q0:q1, p0:p1]
        dd_ = np.hypot(yy_ - cy_, xx_ - cx_)
        ring_ = (dd_ > rr) & (dd_ <= 2 * rr) & (mc[q0:q1, p0:p1] > 0.5)
        if ring_.sum() < 8:
            continue
        # on skin: the skin round it as light as the forehead's (a light speck in the hair at the mask's edge is no whitehead)
        if float(np.median(win[ring_])) < 0.7 * lvl:
            continue
        top_ = float(yc[box_][sel_].max())
        keep[i] = float(f[box_][sel_].max()) * float(_ss(0.7 * rise, rise, top_ - float(np.median(win[ring_]))))
    if not (keep > 1e-3).any():
        return Y, Cb, Cr
    # the dot with its soft rim (the core alone left a light ring)
    kd_ = max(3, int(round(0.014 * wf)) | 1)
    w = cv2.dilate(keep[lab_].astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd_, kd_)))
    w = np.clip(cv2.GaussianBlur(w, (0, 0), max(0.6, 0.003 * wf)) * 1.3, 0, 1) * float(k) * mc
    fill = _fill_from(yc, (w > 0.02).astype(np.float32), wf)
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = yc + w * (np.minimum(fill, yc) - yc)
    c0, c1, d0, d1 = int(y0 * cs), int(np.ceil(y1 * cs)), int(x0 * cs), int(np.ceil(x1 * cs))
    c1, d1 = min(c1, Cb.shape[0]), min(d1, Cb.shape[1])
    if c1 - c0 < 4 or d1 - d0 < 4:
        return out, Cb, Cr
    wc = cv2.resize(w, (d1 - d0, c1 - c0), interpolation=cv2.INTER_LINEAR)
    res = []
    for P_ in (Cb, Cr):
        Pq = P_.astype(np.float32, copy=True)
        pc = Pq[c0:c1, d0:d1]
        ref = _gm(pc, 1.0 - np.clip(wc * 3, 0, 1), max(1.0, 0.01 * wf * cs))
        Pq[c0:c1, d0:d1] = pc + wc * (ref - pc)
        res.append(Pq)
    return out, res[0], res[1]



def _forehead_even_mask(Y, Cb, Cr, fz, m, hold, lm, wf: float, cs: float):
    """The mask FOREHEAD_EVEN works in (see FOREHEAD_EVEN_WIDE): Y's resolution."""
    lo, hi, c0, c1 = (float(x_) for x_ in FOREHEAD_EVEN_WIDE)
    r = _roi(fz, int(0.1 * wf) + 8)
    if r is None:
        return m
    y0, y1, x0, x1 = r
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    zc = np.clip(fz[y0:y1, x0:x1], 0, 1).astype(np.float32)
    core = (np.clip(m[y0:y1, x0:x1], 0, 1) > 0.5).astype(np.float32)
    if core.sum() < 50:
        return m
    level = _gm(yc, core, max(3.0, 0.12 * wf))
    dark = 1.0 - _ss(lo, hi, yc / np.maximum(level, 1e-3))                 # as dark as hair
    hd = np.clip(hold[y0:y1, x0:x1], 0, 1) if hold is not None else 0.0
    fe = feature_exclusion(np.asarray(lm, np.float32)[:, :2], Y.shape)[y0:y1, x0:x1] if lm is not None else 0.0
    # the forehead's colour (Cb, Cr at Y's resolution, the core's mean)
    c0_, c1_, d0_, d1_ = int(y0 * cs), int(np.ceil(y1 * cs)), int(x0 * cs), int(np.ceil(x1 * cs))
    hcq, wcq = y1 - y0, x1 - x0
    cb = cv2.resize(Cb[c0_:c1_, d0_:d1_].astype(np.float32), (wcq, hcq), interpolation=cv2.INTER_LINEAR)
    cr = cv2.resize(Cr[c0_:c1_, d0_:d1_].astype(np.float32), (wcq, hcq), interpolation=cv2.INTER_LINEAR)
    sel = core > 0.5
    dist = np.hypot(cb - float(np.median(cb[sel])), cr - float(np.median(cr[sel])))
    col = 1.0 - _ss(c0, c1, dist)
    mw = zc * (1.0 - np.clip(fe, 0, 1)) * (1.0 - hd * dark) * (1.0 - dark * 0.9) * col
    mw = cv2.GaussianBlur(mw.astype(np.float32), (0, 0), max(0.8, 0.004 * wf))
    out = np.clip(m, 0, 1).astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], mw)
    return out


HAIR_SCALP = (0.95, 0.10, 0.25, 1.1, 0.10, 0.15, 0.9)   # (11/29, the user's own work on c084 f19..f34: a bare patch of scalp in the parting of dark hair, 0.7 of the face
                          # above the brows, painted to the hair) (잡티 from, D, dark, up, side, rel, k): for a person at 잡티 [0] and over, in the head above the
                          # brows (up to `up` of the face width, `side` past the face's sides), a light patch narrower than D (of the face) in hair (the hair round
                          # it under `dark` of the face's skin level) that stands out of it by more than `rel` of that level is taken to the hair round it (k),
                          # luma and colour, when it passes HAIR_SCALP_PATCH. None = off. (The first try, 11/29 night, took the bangs' shine, the background
                          # between strands and the forehead between the bangs: HAIR_SCALP_PATCH tells them apart.)
HAIR_SCALP_PATCH = (2.2, 0.00015, 0.46, 0.04, 0.96, 0.3, 0.12, -0.055, -0.025)   # (longest, least, brightest, bluest, ring, above, off_skin, greyest, warmest): a
                          # patch is scalp when it is round (its long axis under [0] of its short one: shine runs along a strand), at least [1] of the face width
                          # squared (specks), its brightest under [2] of the skin's level (skin between the strands is lighter), no bluer than the face's skin by [3]
                          # in Cb (the sky, blue light on hair), hair all round it ([4] of a ring round it as dark as hair, from [4] - 0.04), [5] of the face width
                          # above the brows, [6] off the face's skin, and its Cr below the face's skin's by [8] .. [7] (the scalp seen through dark hair is greyer
                          # than the face; the skin between strands is as warm as the face, a cyan sheen far cooler). Each is a soft gate: a patch passing a gate
                          # narrowly is filled less, so a patch coming and going over frames fades. Nor is it cooler than the hair round it (Cr). (c084's patch
                          # is dim on f27 and f30..f34 and its core small:
                          # [1] went down from 0.001 to 0.00015, and [2], [3], [7], [8] keep out what that let in on the dumped frames: a cyan sliver in 률's
                          # hair c002 f113, a blue streak c084 f19, the skin between strands c084 f27.)


def _hair_scalp(Y, Cb, Cr, lm, wf: float, cs: float, skin):
    """(Y, Cb, Cr) with the bare patches of scalp in the hair above the face filled (see HAIR_SCALP, HAIR_SCALP_PATCH)"""
    _, D, dark, up, side, rel, k = (float(x_) for x_ in HAIR_SCALP)
    el_max, a_min, pk_max, blue_max, ring_min, above_min, near = (float(x_) for x_ in HAIR_SCALP_PATCH[:7])
    grey_lo, grey_hi = (float(x_) for x_ in HAIR_SCALP_PATCH[7:9]) if len(HAIR_SCALP_PATCH) > 8 else (-1.0, 1.0)
    L = np.asarray(lm, np.float32)
    if L.shape[0] < 68 or not np.isfinite(L[[0, 16, 17, 26, 8, 27], :]).all() or skin is None:
        return Y, Cb, Cr
    h, w = Y.shape
    upv = L[27] - L[8]
    upv = upv / max(1e-6, float(np.hypot(*upv)))
    brow = L[17:27].mean(0)
    x0 = int(max(0, min(L[0, 0], L[16, 0]) - side * wf)); x1 = int(min(w, max(L[0, 0], L[16, 0]) + side * wf))
    ytop = brow + upv * up * wf
    y0 = int(max(0, min(ytop[1], brow[1]) - 0.05 * wf)); y1 = int(min(h, brow[1] - 0.02 * wf))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return Y, Cb, Cr
    sk = np.clip(skin, 0, 1).astype(np.float32)
    sel = sk > 0.6
    if sel.sum() < 200:
        return Y, Cb, Cr
    level = float(np.percentile(Y[sel], 60))
    if level <= 1e-3:
        return Y, Cb, Cr
    cH, cW = Cb.shape
    selc = cv2.resize(sel.astype(np.uint8), (cW, cH), interpolation=cv2.INTER_NEAREST) > 0
    if selc.sum() < 50:
        return Y, Cb, Cr
    cb_skin = float(np.median(Cb[selc]))
    cr_skin = float(np.median(Cr[selc]))
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    kd = max(3, int(round(D * wf)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))
    ys = cv2.GaussianBlur(yc, (0, 0), max(0.8, 0.004 * wf))
    op = cv2.morphologyEx(ys, cv2.MORPH_OPEN, se)                 # the hair's level without the light patches narrower than D
    f = _ss(rel * 0.8, rel * 1.2, (ys - op) / level) * (1.0 - _ss(dark * 0.8, dark, op / level))
    dist = cv2.distanceTransform((sk[y0:y1, x0:x1] < 0.5).astype(np.uint8), cv2.DIST_L2, 3)
    f = f * _ss(near * 0.7 * wf, near * wf, dist)
    b = (f > 0.3).astype(np.uint8)
    if not b.any():
        return Y, Cb, Cr
    n_, lab_, st_, cen_ = cv2.connectedComponentsWithStats(b, connectivity=8)
    rr = max(3, int(0.05 * wf))
    darkmap = (ys < 0.3 * level).astype(np.float32)
    gate = np.zeros(n_, np.float32)
    for i in range(1, n_):
        bx, by, bw, bh, ar = (int(x_) for x_ in st_[i])
        if max(bw, bh) > 1.2 * kd or ar < 6:
            continue
        box_, mb_ = _comp(lab_, st_, i)                      # (its pixels inside its box: by, bx, bh, bw)
        yy, xx = np.nonzero(mb_)
        yy, xx = yy + by, xx + bx
        cov = np.cov(np.vstack([xx, yy]).astype(np.float64)) if len(xx) > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(cov))
        el = float(np.sqrt(ev[1] / max(ev[0], 1e-6)))
        pk = float(yc[box_][mb_].max()) / level
        above = (float(brow[1]) - (y0 + float(yy.mean()))) / wf
        g = (1.0 - _ss(el_max, el_max * 1.25, el)) * _ss(a_min * 0.6, a_min, ar / wf ** 2) * (1.0 - _ss(pk_max, pk_max * 1.12, pk)) \
            * _ss(above_min * 0.7, above_min, above)
        if g <= 1e-3:
            continue
        p_ = rr + 4
        ry0, ry1, rx0, rx1 = max(0, by - p_), min(lab_.shape[0], by + bh + p_), max(0, bx - p_), min(lab_.shape[1], bx + bw + p_)
        cm_ = (lab_[ry0:ry1, rx0:rx1] == i).astype(np.uint8)
        ring = cv2.dilate(cm_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) - cv2.dilate(cm_, np.ones((5, 5), np.uint8))
        rd = float((darkmap[ry0:ry1, rx0:rx1] * ring).sum()) / max(1.0, float(ring.sum()))
        g *= _ss(ring_min - 0.04, ring_min, rd)
        if g <= 1e-3:
            continue
        # its colour: no bluer than the face's skin by blue_max
        c0_, c1_ = int((y0 + by) * cs), int(np.ceil((y0 + by + bh) * cs))
        d0_, d1_ = int((x0 + bx) * cs), int(np.ceil((x0 + bx + bw) * cs))
        mc_ = cv2.resize(mb_.astype(np.uint8), (max(1, d1_ - d0_), max(1, c1_ - c0_)), interpolation=cv2.INTER_NEAREST) > 0
        pcb = Cb[c0_:c1_, d0_:d1_]
        if pcb.shape != mc_.shape or not mc_.any():
            continue
        g *= 1.0 - _ss(blue_max, blue_max * 1.25, float(pcb[mc_].mean()) - cb_skin)
        pcr = Cr[c0_:c1_, d0_:d1_]
        if pcr.shape == mc_.shape:
            dcr_ = float(pcr[mc_].mean()) - cr_skin
            g *= _ss(grey_lo - 0.008, grey_lo, dcr_) * (1.0 - _ss(grey_hi, grey_hi + 0.008, dcr_))
            # ... and no cooler than the hair round it (bare scalp is a little warmer than the hair; a sliver of sky or a cyan sheen is cooler: c002 f110)
            q0_, q1_ = max(0, int((y0 + by - rr) * cs)), min(cH, int(np.ceil((y0 + by + bh + rr) * cs)))
            r0_, r1_ = max(0, int((x0 + bx - rr) * cs)), min(cW, int(np.ceil((x0 + bx + bw + rr) * cs)))
            if q1_ - q0_ >= 3 and r1_ - r0_ >= 3:
                g *= _ss(-0.002, 0.003, float(pcr[mc_].mean()) - float(np.median(Cr[q0_:q1_, r0_:r1_])))
        if g <= 1e-3:
            continue
        # (c084 f17: the forehead's skin between two strands of the bangs, the gap's top) a patch whose light runs on to the face's skin is skin
        lt_ = (ys > 0.6 * float(yc[box_][mb_].mean())).astype(np.uint8)
        nl_, ll_ = cv2.connectedComponents(lt_, connectivity=8)
        ids_ = np.unique(ll_[box_][mb_ & (lt_[box_] > 0)])
        ids_ = ids_[ids_ > 0]
        if ids_.size and bool((np.isin(ll_, ids_) & (sk[y0:y1, x0:x1] > 0.5)).any()):
            continue
        gate[i] = g
    if not (gate > 1e-3).any():
        return Y, Cb, Cr
    # the patch with its soft glow (it is out of focus: its light falls off over a few hundredths of the face; the core alone left a light ring)
    keep = cv2.dilate(gate[lab_].astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(0.03 * wf)) | 1,) * 2))
    wq = np.clip(cv2.GaussianBlur(keep, (0, 0), max(0.8, 0.008 * wf)) * 1.3, 0, 1) * float(k)
    # the hair's own level round it (a weighted mean of the hair outside it: the opening's level is the hair's darkest and left a dark ring)
    pm_ = cv2.dilate((keep > 1e-3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(0.03 * wf)) | 1,) * 2)).astype(np.float32)
    ref_y = _gm(ys, 1.0 - pm_, max(1.5, 0.5 * kd))
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = yc + wq * (np.minimum(ref_y, yc) - yc)
    c0, c1, d0, d1 = int(y0 * cs), int(np.ceil(y1 * cs)), int(x0 * cs), int(np.ceil(x1 * cs))
    c1, d1 = min(c1, cH), min(d1, cW)
    hc, wc = c1 - c0, d1 - d0
    if hc < 4 or wc < 4:
        return out, Cb, Cr
    # the colour taken all the way (a patch taken down in luma with a tenth of its blue left shows that blue on the dark hair)
    wqc = np.clip(cv2.resize(wq, (wc, hc), interpolation=cv2.INTER_LINEAR) / max(float(k), 1e-3), 0, 1)
    res = []
    for P_ in (Cb, Cr):
        Pq = P_.astype(np.float32, copy=True)
        pc = Pq[c0:c1, d0:d1]
        ref = _gm(pc, 1.0 - np.clip(wqc * 3, 0, 1), max(1.5, 0.6 * kd * cs))
        Pq[c0:c1, d0:d1] = pc + wqc * (ref - pc)
        res.append(Pq)
    return out, res[0], res[1]


def _forehead_even(Y: np.ndarray, m: np.ndarray, wf: float, k: float, planes=None):
    """Y (and Cb, Cr when planes = (Cb, Cr, cs)) with the forehead's blotches inside the mask m evened (see FOREHEAD_EVEN)."""
    s_mid, s_large, ky, kc, edge, cap = (float(x_) for x_ in FOREHEAD_EVEN)
    sm, sl = max(0.6, s_mid * wf), max(2.0, s_large * wf)
    r = _roi(m, int(3 * sl) + 4)
    same = (lambda: Y) if planes is None else (lambda: (Y, planes[0], planes[1]))
    if r is None or k <= 1e-4:
        return same()
    y0, y1, x0, x1 = r
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    mc = np.clip(m[y0:y1, x0:x1], 0, 1).astype(np.float32)
    inn = (mc > 0.2).astype(np.uint8)
    if inn.sum() < 50:
        return same()
    w = inn.astype(np.float32)
    fade = _ss(0.0, max(1.0, edge * wf), cv2.distanceTransform(inn, cv2.DIST_L2, 3)) * mc * float(k)
    mid = _gm(yc, w, sm)
    big = _gm(yc, w, sl)
    d = mid - big
    d = cap * np.tanh(d / max(cap, 1e-6))
    yn = yc - ky * fade * d
    if FOREHEAD_THIN is not None:
        # (FOREHEAD_THIN) the thin dark lines of any direction: a closing as wide as FOREHEAD_THIN[0] of the face fills what is narrower, as deep as the
        # skin's own marks (relative depth up to lo .. hi: a hair strand is far deeper and stays)
        D_, lo_, hi_, kt_ = (float(x_) for x_ in FOREHEAD_THIN)
        kd_ = max(3, int(round(D_ * wf)) | 1)
        se_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd_, kd_))
        ys_ = cv2.GaussianBlur(yn, (0, 0), max(0.6, 0.003 * wf))
        cl_ = cv2.morphologyEx(ys_, cv2.MORPH_CLOSE, se_)
        f_ = np.maximum(cl_ - ys_, 0.0)
        f_ = f_ * (1.0 - _ss(lo_, hi_, f_ / np.maximum(cl_, 0.02)))
        f_ = cv2.GaussianBlur(f_, (0, 0), max(0.6, 0.004 * wf))
        yn = yn + kt_ * fade * f_
        thin_ = np.clip(f_ / 0.01, 0.0, 1.0) * kt_ * fade               # where a line was filled (its colour goes too)
    else:
        thin_ = None
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = yn
    if planes is None:
        return out
    Cb, Cr, cs = planes
    c0, c1, d0, d1 = int(y0 * cs), int(np.ceil(y1 * cs)), int(x0 * cs), int(np.ceil(x1 * cs))
    hc, wc = c1 - c0, d1 - d0
    if hc < 4 or wc < 4 or kc <= 1e-4:
        return out, Cb, Cr
    wcq = (cv2.resize(w, (wc, hc), interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
    fc = cv2.resize(fade, (wc, hc), interpolation=cv2.INTER_LINEAR)
    tq = cv2.resize(thin_, (wc, hc), interpolation=cv2.INTER_LINEAR) if thin_ is not None else None
    res = []
    for P_ in (Cb, Cr):
        Pq = P_.astype(np.float32, copy=True)
        pc = Pq[c0:c1, d0:d1]
        dc = _gm(pc, wcq, max(0.6, sm * cs)) - _gm(pc, wcq, max(2.0, sl * cs))
        pn = pc - kc * fc * dc
        if tq is not None:
            pn = pn + tq * (_gm(pn, wcq * (1.0 - tq), max(1.0, 0.02 * wf * cs)) - pn)
        Pq[c0:c1, d0:d1] = pn
        res.append(Pq)
    return out, res[0], res[1]


FOREHEAD_FEATHER = 0.08   # (11/29 night, the user on c020 v8 f48, f68: "이마 보정이 페더값 있는 부드럽게 적용된게 아니라 너무 헤어라인이 경계선처럼
                          # 보이게 보정이 되었고 마스크 라인이 보여": the forehead's stages (the tone's step, the blots, the hairline's strip, the evening, the
                          # lines) each change the skin right up to the edge of its mask and stop there, so the hairline came out as a light rim under the
                          # hair and the temples and the band above the brows as lines; the user's own work of 1100AM on c018 took those rims away by hand)
                          # of the face width: all the forehead's change together fades in from the edge of where it was made (its masks, and any change
                          # outside them) over this, smoothly. None = off.
NECK_FEATHER = None       # (11/29 night, the user on c023 v8 f8: "턱선이 사라졌고 마스크 오류": the hand over the chin put the jaw's landmarks on the thumb,
                          # so the jaw's hold (jaw_hold, jaw_under) lay there too, and the neck mask took in the chin's underside below the hand: the neck's
                          # stages (the folds, the rings, the top-hat) lifted the jaw's shadow by up to 14 levels, the jaw line went, and their change stopped
                          # at the mask's top, a line) of the face width: the neck's change fades in from the neck mask's edge over this, with NECK_TOP_HOLD and
                          # NECK_DEEP_HOLD. None = off: on other necks (c030, c044, c024) it took 15 .. 45 % of the neck lines' change with it, so it is set for
                          # a cut whose chin a hand covers (LNGSHOT c023: 0.08).
NECK_TOP_HOLD = (0.08, 0.30)   # (the same note: the shadow line under the chin lay 0.03 .. 0.15 of the face inside the neck mask's top; (0.03, 0.18) left 6 of
                          # the 14 levels, (0.08, 0.30) 3) of the face width: from the neck mask's edge on the face's side (towards the nose; not the landmarks'
                          # jaw, which a hand can hide) the neck's change fades in from [0] to [1], as NECK_UNDER_CHIN does below a jaw line the landmarks
                          # place well. Only with NECK_FEATHER. None = off.
NECK_DEEP_HOLD = (0.12, 0.12, 0.20)   # (the same note) (size, lo, hi): a dark line or band as deep as the jaw's shadow under the chin (its depth under the
                          # closing as wide as `size` of the face, over the level there, from lo to hi) keeps its depth: the neck's stages lift soft creases
                          # (a few per cent deep), not the face's outline, a strand or a cast shadow (c023 f8: 0.3 deep, lifted by 14 levels). Only with
                          # NECK_FEATHER. None = off.


def _feather_change(before, after, region, wf: float, feather: float, toward=None, reach=None, deep=None):
    """(Y, Cb, Cr): `after`'s change from `before` faded in from the edge of where it was made (region, 0..1 at Y's resolution, with any change that
    ran outside it) over `feather` of the face width (see FOREHEAD_FEATHER, NECK_FEATHER). toward: a point (x, y) at Y's resolution (the face's
    middle) and reach (lo, hi) of the face width: from the region's edge on that side the change fades in from lo to hi too (NECK_TOP_HOLD).
    deep: (size, lo, hi): where `before` has a dark line that deep, the change that lifts it is held (NECK_DEEP_HOLD)."""
    Y0, Cb0, Cr0 = before
    Y1, Cb1, Cr1 = after
    if feather is None or feather <= 0 or region is None:
        return after
    hY, wY = Y1.shape[:2]
    hC, wC = Cb1.shape[:2]
    dY = Y1.astype(np.float32) - Y0.astype(np.float32)
    dC = np.abs(Cb1.astype(np.float32) - Cb0) + np.abs(Cr1.astype(np.float32) - Cr0)
    dCy = cv2.resize(dC, (wY, hY), interpolation=cv2.INTER_LINEAR) if (hC, wC) != (hY, wY) else dC
    ch = (np.abs(dY) + dCy) > (0.25 / 255.0)
    if not ch.any():
        return after
    fw = max(2.0, float(feather) * wf)
    inside = (np.clip(region, 0, 1) > 0.15) | ch
    r = _roi(inside.astype(np.float32), int(fw) + 8)
    if r is None:
        return after
    y0, y1, x0, x1 = r
    ins = inside[y0:y1, x0:x1].astype(np.uint8)
    kc = max(3, int(round(0.02 * wf)) | 1)
    ins = cv2.morphologyEx(ins, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    cnt, _ = cv2.findContours(ins, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    fill = np.zeros_like(ins)
    cv2.drawContours(fill, cnt, -1, 1, -1)                      # a quiet patch inside it is inside
    dist = cv2.distanceTransform(fill, cv2.DIST_L2, 5)
    fade = _ss(0.0, fw, dist).astype(np.float32)
    if toward is not None and reach is not None and fill.any():
        # the edge facing the point: pixels of the region whose neighbour a step towards the point is outside it
        ys_, xs_ = np.nonzero(fill)
        u = np.array([float(toward[0]) - x0 - float(xs_.mean()), float(toward[1]) - y0 - float(ys_.mean())], np.float64)
        nu = float(np.hypot(*u))
        if nu > 1e-6:
            u /= nu
            st = max(2.0, 0.01 * wf)
            Mt = np.float32([[1, 0, u[0] * st], [0, 1, u[1] * st]])
            nb = cv2.warpAffine(fill, Mt, (fill.shape[1], fill.shape[0]), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
            top = (fill > 0) & (nb == 0)
            if top.any():
                dt = cv2.distanceTransform((~top).astype(np.uint8), cv2.DIST_L2, 5)
                fade = fade * _ss(float(reach[0]) * wf, float(reach[1]) * wf, dt).astype(np.float32)
    fade = cv2.GaussianBlur(fade, (0, 0), max(0.8, 0.15 * fw)) * fill
    if deep is not None:
        sz_, lo_, hi_ = (float(x_) for x_ in deep)
        kd_ = max(3, int(round(sz_ * wf)) | 1)
        y0c_ = Y0[y0:y1, x0:x1].astype(np.float32)
        ys_ = cv2.GaussianBlur(y0c_, (0, 0), max(0.6, 0.003 * wf))
        cl_ = cv2.morphologyEx(ys_, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd_, kd_)))
        rel_ = (cl_ - ys_) / np.maximum(cl_, 0.02)
        dh_ = cv2.dilate(_ss(lo_, hi_, rel_).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(0.01 * wf)) | 1,) * 2))
        dh_ = cv2.GaussianBlur(dh_, (0, 0), max(0.8, 0.006 * wf))
        lift_ = dY[y0:y1, x0:x1] > 0                                     # only the lifting of the dark line is held
        fade = np.where(lift_, fade * (1.0 - np.clip(dh_, 0, 1)), fade).astype(np.float32)
    Y = Y1.astype(np.float32, copy=True)
    Y[y0:y1, x0:x1] = Y0[y0:y1, x0:x1] + fade * dY[y0:y1, x0:x1]
    c0, c1, d0, d1 = int(y0 * hC / hY), int(np.ceil(y1 * hC / hY)), int(x0 * wC / wY), int(np.ceil(x1 * wC / wY))
    c1, d1 = min(c1, hC), min(d1, wC)
    if c1 - c0 < 2 or d1 - d0 < 2:
        return Y, Cb1, Cr1
    fc = cv2.resize(fade, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
    res = []
    for P0, P1 in ((Cb0, Cb1), (Cr0, Cr1)):
        Pq = P1.astype(np.float32, copy=True)
        Pq[c0:c1, d0:d1] = P0[c0:c1, d0:d1] + fc * (P1[c0:c1, d0:d1].astype(np.float32) - P0[c0:c1, d0:d1])
        res.append(Pq)
    return Y, res[0], res[1]


def _forehead_level(Y: np.ndarray, m: np.ndarray, lm, scale: float, wf: float, k: float) -> np.ndarray:
    """Y with the horizontal lines inside the mask m levelled along the face's up (see FOREHEAD_ALONG)"""
    r = _roi(m, int(4 * FOREHEAD_ALONG * wf) + 4)
    if r is None or k <= 1e-4:
        return Y
    y0, y1, x0, x1 = r
    L = np.asarray(lm[:, :2], np.float64) * scale
    up = L[27] - L[8]
    ang = float(np.degrees(np.arctan2(up[1], up[0])))      # the direction of up in the picture
    sa, sc = max(1.0, FOREHEAD_ALONG * wf), max(0.6, FOREHEAD_ACROSS * wf)
    n = int(2 * round(3 * sa) + 1)
    ker = np.zeros((n, n), np.float32)
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) - c
    t = np.radians(ang)
    a_ = xx * np.cos(t) + yy * np.sin(t)                    # along up
    b_ = -xx * np.sin(t) + yy * np.cos(t)                   # across
    ker = np.exp(-0.5 * ((a_ / sa) ** 2 + (b_ / sc) ** 2)).astype(np.float32)
    ker /= float(ker.sum())
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    mc = np.clip(m[y0:y1, x0:x1], 0, 1).astype(np.float32)
    w_ = (mc > 0.2).astype(np.float32)
    num = cv2.filter2D(yc * w_, -1, ker, borderType=cv2.BORDER_REFLECT)
    den = cv2.filter2D(w_, -1, ker, borderType=cv2.BORDER_REFLECT)
    B = num / np.maximum(den, 1e-3)
    d = B - yc
    # the grain and the finest texture stay (only what is as wide as a line is taken): the difference without what is finer than FOREHEAD_FINE
    d = cv2.GaussianBlur(d, (0, 0), max(0.6, FOREHEAD_FINE * wf))
    cap = float(FOREHEAD_CAP)
    d = cap * np.tanh(d / cap)
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = yc + float(k) * mc * np.clip(den / 0.5, 0, 1) * d
    return out


# (1.27.1, the same review: "콧대 오돌토돌 피부결" c026, "오돌토돌 피부결" c027, "입가 옆 피부결" c030, "목 오돌토돌" c025, c046, c087) the person's
# 오돌토돌 정리 slider (texture_level): the skin's relief between the grain and TEXTURE_WIDE of the face width levelled on the face's skin and the neck
# (the features, the hair and the hold maps kept out), capped softly at TEXTURE_CAP of white. Wider than the skin smoothing's bands, narrower than the
# face's modelling.
TEXTURE_WIDE = 0.05       # (v2 review) the widest bump taken out (the grey closing's and opening's size), of the face width
TEXTURE_SMOOTH = 0.008
TEXTURE_FINE = 0.004
TEXTURE_CAP = 0.04
TEXTURE_NOSE_HL = 0.04      # (12/18, ILLIT POP HOLIDAY review: the nose's highlight pressed flat, c020 c022 c025 c048; 오돌토돌 정리 70 took it, 0 did not)
                            # of the face width round the nose's landmarks (27..35): there 오돌토돌 정리 fills pits only, never lowers a highlight. None = off
TEXTURE_EDGE_FREE = 0.04   # (12/18, ILLIT c019) inside the face's outline (eroded by this, of the face width) the light's edge does not keep the skin out of the levelling (see the stage); 0 = off
TEXTURE_FINE_PX = 1.5      # px: the fine cut of the texture levelling is at most the grain's size (None = TEXTURE_FINE of the face width, as before)


def _bump_base(yc: np.ndarray, D: int, smooth: float) -> np.ndarray:
    """the skin with its bumps narrower than D px taken out: the middle of its grey closing (pits filled) and opening (knobs taken down), smoothed.
    A step (an outline, a feature's edge) and shading wider than D are as they were, unlike a blur's."""
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (D, D))
    B = 0.5 * (cv2.morphologyEx(yc, cv2.MORPH_CLOSE, se) + cv2.morphologyEx(yc, cv2.MORPH_OPEN, se))
    return cv2.GaussianBlur(B, (0, 0), max(1.0, smooth))


NECK_TOPHAT = (0.06, 0.004, 0.12)   # (widest line, the grain kept finer than this, the most it lifts: luma) of the face width; None = off
NECK_TOPHAT_COH = (0.15, 0.40)       # the line's coherence: from here the lift starts, to here it is whole
NECK_TOPHAT_DEEP = (0.10, 0.16)      # a line darker than this (luma) is a strand of hair or a chain: the lift fades out to nothing


def _neck_tophat(Y: np.ndarray, m: np.ndarray, wf: float, k: float) -> np.ndarray:
    r = _roi(m, int(NECK_TOPHAT[0] * wf) + int(0.03 * wf) + 8)
    if r is None:
        return Y
    y0, y1, x0, x1 = r
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    mc = np.clip(m[y0:y1, x0:x1], 0, 1).astype(np.float32)
    n = max(3, int(round(NECK_TOPHAT[0] * wf)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    bt = cv2.morphologyEx(yc, cv2.MORPH_CLOSE, se) - yc
    bt = cv2.GaussianBlur(bt, (0, 0), max(0.6, NECK_TOPHAT[1] * wf))
    s = max(1.0, 0.01 * wf)
    gx = cv2.Sobel(bt, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(bt, cv2.CV_32F, 0, 1, ksize=3)
    Jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2 * s)
    Jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2 * s)
    Jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2 * s)
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / np.maximum(Jxx + Jyy, 1e-12)
    w = np.clip((coh - NECK_TOPHAT_COH[0]) / max(1e-6, NECK_TOPHAT_COH[1] - NECK_TOPHAT_COH[0]), 0, 1)
    deep = cv2.dilate(bt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    w = w * np.clip((NECK_TOPHAT_DEEP[1] - deep) / max(1e-6, NECK_TOPHAT_DEEP[1] - NECK_TOPHAT_DEEP[0]), 0, 1)
    cap = float(NECK_TOPHAT[2])
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = yc + float(k) * mc * w * cap * np.tanh(bt / cap)
    return out


MOUTH_SPOTS = (0.13, 0.018, 0.005, 0.015, 0.08)   # (BTv3 QC, c034 f4, c044 f26, c046 f15: a pimple right beside the mouth's corner was left) the corners' zone (radius, of
# the face width), the widest spot filled there (of the face width), the depth (relative to the skin) from which a dip is filled, to which it is whole, the
# most it is lifted (luma); None = off. The spot finder leaves the corner alone (a fold's end, the lips' edge, the skin mask's edge all meet there)


MOUTH_SPOTS_TOP = 0.9        # (client's 1st PV feedback 11/28, c046 "우측 입끝 뾰루지": a whitehead at the corner stayed at half) a raised pimple's light top taken down by this share
MOUTH_SPOTS_K = 1.0          # the corners' pimples are filled at this more than the blemish slider (40 % left half of one: a pimple there is no mole)


# (client's 1st PV feedback 11/28, c046 "오율 입술 각질") the person's 입술 각질 slider (lip_flakes): on the lips (the outer lips' polygon less the mouth's
# opening, LIP_FLAKES[0] of the face width in from both), the small light flakes (narrower than LIP_FLAKES[1] of the face width) taken down to the
# lip around them, their paleness (the red they lack) filled back; the lips' fine vertical lines (dark), their sheen (broad) and their edges stay.
# The most taken: LIP_FLAKES[2] of white.
LIP_FLAKES = (0.006, 0.016, 0.08)
LIP_OPEN_MARGIN = 0.02            # (11/28 check) of the face width: an open mouth's opening is kept this far out of the lip flakes' zone (0 = LIP_FLAKES[0])
LIP_FLAKES_TOP = (0.15, 0.02)     # (11/28 check) of white: a light spot standing out of the lip by more than [0] is no flake (the teeth): it and its rim stay; nor is a
                                  # speck lighter by [1] that runs on out of the zone (teeth, skin) (None = off)
LIP_FLAKES_RUNOUT = (0.7, 0.05, 0.004)   # (11/29 PDF c046 f8 "입술각질": the dry patch at the lower lip's end, 85 % of it in the zone, touched the zone's eroded edge by
                                  # the opening and was left whole, as were the flakes along the lips' rims) a speck that runs out of the zone is still a flake when
                                  # [0] of it is inside the zone and no more than [1] of it is off the lips themselves (the outer lips less the opening grown by [2] of
                                  # the face width): it is taken whole, over the lips (from [0] - 0.15 and to 2 x [1], in part). None = any speck that runs out is
                                  # left (as before)
LIP_FLAKES_GLINT = 0.35           # (11/29 night, client's PDF on c046 01:41~01:42 "오율 입술 튼 부분 클리닝", on v8 f15: the chapped bump by the lower lip's right
                                  # end shone 0.24 of white over the lip round it, so LIP_FLAKES_TOP took it for a tooth and left it, and LIP_FLAKES[2] could have
                                  # taken a third of it at most) of white: a light speck that lies on the lips themselves (LIP_FLAKES_RUNOUT's shares) and no wider
                                  # than twice LIP_FLAKES[1] is a flake however light: it is taken down to the lip round it (the lip's opening, up to this much),
                                  # from 0.6 x LIP_FLAKES_TOP[0] of white over the lip to LIP_FLAKES_TOP[0], and its paleness filled. None = such a speck is left as
                                  # a tooth (as before)
NECK_TONE = (0.03, 0.4, 0.03)     # 목 톤 맞춤: the most moved in the colour planes, the share of the brightness difference taken, its most (of white)


def lip_band(lm: Optional[np.ndarray], shape, wf: float) -> Optional[np.ndarray]:
    """0..1: the lips (the outer lips' polygon less the opening grown by LIP_FLAKES_RUNOUT[2] of the face width), not eroded (see LIP_FLAKES_RUNOUT)"""
    if LIP_FLAKES_RUNOUT is None or lm is None or len(lm) < 68 or not np.isfinite(lm[48:68, :2]).all():
        return None
    L = np.asarray(lm, np.float32)[:, :2]
    o = np.zeros(shape, np.uint8)
    _poly(o, L[48:60])
    i = np.zeros(shape, np.uint8)
    _poly(i, L[60:68])
    d = max(1, int(round(float(LIP_FLAKES_RUNOUT[2]) * wf)))
    b = (o > 0) & (cv2.dilate(i, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))) == 0)
    return b.astype(np.float32)


def lip_zone(lm: Optional[np.ndarray], shape, wf: float) -> Optional[np.ndarray]:
    """0..1: the lips themselves (outer lips less the opening), LIP_FLAKES[0] of the face width in from their edges. lm in the pixels of shape."""
    if lm is None or len(lm) < 68 or not np.isfinite(lm[48:68, :2]).all():
        return None
    L = np.asarray(lm, np.float32)[:, :2]
    o = np.zeros(shape, np.uint8)
    _poly(o, L[48:60])
    i = np.zeros(shape, np.uint8)
    _poly(i, L[60:68])
    d = max(1, int(round(LIP_FLAKES[0] * wf)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    di = d
    if LIP_OPEN_MARGIN and float(np.hypot(*(L[66] - L[62]))) > 0.01 * wf:
        # (the check of the 1128 files, c046 f5: the mouth open, the inner lips' points a few pixels into the teeth: the teeth's top edge inside the zone
        # was taken for a row of light flakes and darkened) an open mouth's opening is kept out by LIP_OPEN_MARGIN of the face width
        di = max(d, int(round(LIP_OPEN_MARGIN * wf)))
    sei = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * di + 1, 2 * di + 1))
    z = (cv2.erode(o, se) > 0) & (cv2.dilate(i, sei) == 0)
    return cv2.GaussianBlur(z.astype(np.float32), (0, 0), max(0.8, 0.004 * wf))


def _lip_flakes(Y, Cr, zY, zC, wf: float, cs: float, k: float, band=None):
    """Y, Cr with the lips' light flakes inside zY (Y's grid) / zC (Cr's grid) taken down at k (see LIP_FLAKES); band: lip_band on Y's grid (or None)"""
    n = max(3, int(round(LIP_FLAKES[1] * wf)) | 1)
    r = _roi(zY, n + 6)
    if r is None or k <= 1e-4:
        return Y, Cr
    y0, y1, x0, x1 = r
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    wt0 = yc - cv2.morphologyEx(yc, cv2.MORPH_OPEN, se)
    wt = cv2.GaussianBlur(wt0, (0, 0), max(0.6, 0.002 * wf))
    zq = np.clip(zY[y0:y1, x0:x1], 0, 1).astype(np.float32)
    zwide = None
    gm = None                                                           # (LIP_FLAKES_GLINT) the glints taken whole, 0..1
    if LIP_FLAKES_TOP is not None:
        # (the check of the 1128 files, c046 f5 / f8: the teeth's tips and the gaps between them by the lips' inner edge stood out of the lip by a third of
        # white and were darkened as flakes) a flake is a little lighter than the lip; what stands out far more (the teeth) is left alone, with its rim
        big = (wt0 > float(LIP_FLAKES_TOP[0])).astype(np.float32)
        if len(LIP_FLAKES_TOP) > 1:
            # ... and a light speck that runs on out of the zone (the teeth past the inner edge, the skin past the outer one: c046 f10) is no flake on the lip
            cand = (wt0 > float(LIP_FLAKES_TOP[1])).astype(np.uint8)
            n_, lab_, st_, _cn = cv2.connectedComponentsWithStats(cand, connectivity=8)
            if n_ > 1 and LIP_FLAKES_GLINT is not None and LIP_FLAKES_RUNOUT is not None and band is not None:
                # (LIP_FLAKES_GLINT) a light speck on the lips themselves, however light, is a flake (a tooth runs off them): no tooth, taken whole
                try:
                    zg_ = zq > 0.5
                    bg_ = band[y0:y1, x0:x1] > 0.5
                    tg_ = np.maximum(st_[:, 4], 1).astype(np.float32)
                    ig_ = np.bincount(lab_[(cand > 0) & zg_], minlength=n_).astype(np.float32)
                    og_ = np.bincount(lab_[(cand > 0) & ~bg_], minlength=n_).astype(np.float32)
                    pg_ = np.zeros(n_, np.float32)
                    np.maximum.at(pg_, lab_[cand > 0], wt0[cand > 0])
                    t0_ = float(LIP_FLAKES_TOP[0])
                    r0g_, r1g_ = float(LIP_FLAKES_RUNOUT[0]), float(LIP_FLAKES_RUNOUT[1])
                    on_ = (_ss(r0g_ - 0.15, r0g_, ig_ / tg_) * (1.0 - _ss(r1g_, 2.0 * r1g_, og_ / tg_)) * _ss(0.6 * t0_, t0_, pg_)).astype(np.float32)
                    on_ = on_ * (tg_ <= float(2 * n) ** 2)
                    on_[0] = 0.0
                    if (on_ > 1e-3).any():
                        big = big * (1.0 - on_[lab_])
                        kg_ = max(3, int(round(0.004 * wf)) | 1)
                        gm = cv2.dilate(on_[lab_].astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg_, kg_)))
                        gm = np.clip(cv2.GaussianBlur(gm * bg_.astype(np.float32), (0, 0), max(0.6, 0.002 * wf)), 0, 1)
                except Exception:
                    import traceback
                    traceback.print_exc()
                    gm = None
            if n_ > 1:
                zin_ = zq > 0.5
                out_ = (cand > 0) & ~zin_
                hit_ = np.unique(lab_[out_])
                hit_ = hit_[hit_ > 0]
                if hit_.size:
                    left_ = np.zeros(n_, np.float32)
                    left_[hit_] = 1.0                                       # the share of each speck left alone
                    if LIP_FLAKES_RUNOUT is not None and band is not None:
                        # (LIP_FLAKES_RUNOUT) ... unless it is mostly inside and stays on the lips: then it is taken whole, over the lips. Soft: a speck
                        # passing narrowly is taken in part, so one coming and going over the frames fades in and out
                        bq_ = band[y0:y1, x0:x1] > 0.5
                        tot_ = np.maximum(st_[:, 4], 1).astype(np.float32)
                        ins_ = np.bincount(lab_[(cand > 0) & zin_], minlength=n_).astype(np.float32)
                        offl_ = np.bincount(lab_[(cand > 0) & ~bq_], minlength=n_).astype(np.float32)
                        r0_, r1_ = float(LIP_FLAKES_RUNOUT[0]), float(LIP_FLAKES_RUNOUT[1])
                        kv_ = _ss(r0_ - 0.15, r0_, ins_ / tot_) * (1.0 - _ss(r1_, 2.0 * r1_, offl_ / tot_)) * left_
                        if (kv_ > 1e-3).any():
                            kw_ = max(3, int(round(0.004 * wf)) | 1)
                            ext_ = cv2.dilate(kv_[lab_].astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw_, kw_)))
                            ext_ = cv2.GaussianBlur(ext_ * bq_.astype(np.float32), (0, 0), max(0.6, 0.002 * wf))
                            zwide = np.maximum(zq, ext_)
                            left_ = left_ * (1.0 - kv_)
                    # a speck left whole goes with the teeth (it and its rim stay); one taken in part keeps that part of its own darkening
                    part_ = np.where((left_ > 1e-3) & (left_ < 1.0 - 1e-3), left_, 0.0).astype(np.float32)
                    big = np.maximum(big, (left_ >= 1.0 - 1e-3).astype(np.float32)[lab_])
                    if (part_ > 0).any():
                        kp_ = max(3, int(round(0.008 * wf)) | 1)
                        pm_ = cv2.dilate(part_[lab_], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kp_, kp_)))
                        wt = wt * (1.0 - np.clip(cv2.GaussianBlur(pm_, (0, 0), max(0.6, 0.002 * wf)), 0, 1))
        if big.any():
            kb = max(3, int(round(0.008 * wf)) | 1)
            big = cv2.dilate(big, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb)))
            wt = wt * (1.0 - np.clip(cv2.GaussianBlur(big, (0, 0), max(0.6, 0.002 * wf)) * 1.5, 0, 1))
    cap = float(LIP_FLAKES[2])
    if gm is not None:
        zwide = np.maximum(zq if zwide is None else zwide, gm)
    if zwide is not None:
        zq = zwide
        zC = zC.astype(np.float32, copy=True)
        c0w, c1w, d0w, d1w = int(y0 * cs), int(np.ceil(y1 * cs)), int(x0 * cs), int(np.ceil(x1 * cs))
        c1w, d1w = min(c1w, zC.shape[0]), min(d1w, zC.shape[1])
        if c1w - c0w >= 2 and d1w - d0w >= 2:
            zC[c0w:c1w, d0w:d1w] = np.maximum(zC[c0w:c1w, d0w:d1w], cv2.resize(zq, (d1w - d0w, c1w - c0w), interpolation=cv2.INTER_AREA))
    Yo = Y.astype(np.float32, copy=True)
    take = zq * cap * np.tanh(wt / cap)
    if gm is not None:
        take = take * (1.0 - gm) + gm * np.clip(wt0, 0.0, float(LIP_FLAKES_GLINT))
    Yo[y0:y1, x0:x1] = yc - float(k) * take
    rc = _roi(zC, max(3, int(n * cs)) + 4)
    Co = Cr
    if rc is not None:
        c0, c1, d0, d1 = rc
        cc = Cr[c0:c1, d0:d1].astype(np.float32)
        nc = max(3, int(round(LIP_FLAKES[1] * wf * cs)) | 1)
        bt = cv2.morphologyEx(cc, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (nc, nc))) - cc
        bt = cv2.GaussianBlur(bt, (0, 0), max(0.6, 0.002 * wf * cs))
        Co = Cr.astype(np.float32, copy=True)
        Co[c0:c1, d0:d1] = cc + float(k) * np.clip(zC[c0:c1, d0:d1], 0, 1) * np.minimum(bt, 0.05)
    return Yo, Co


def mouth_corner_zone(lm: Optional[np.ndarray], shape, wf: float) -> Optional[np.ndarray]:
    """0..1: round the mouth's two corners (MOUTH_SPOTS[0] of the face width), the lips themselves out. lm in the pixels of shape."""
    if MOUTH_SPOTS is None or lm is None or len(lm) < 68 or not np.isfinite(lm[48:68, :2]).all():
        return None
    L = np.asarray(lm, np.float32)[:, :2]
    z = np.zeros(shape, np.uint8)
    rr = max(2, int(MOUTH_SPOTS[0] * wf))
    for i in (48, 54):
        cv2.circle(z, (int(round(L[i, 0])), int(round(L[i, 1]))), rr, 1, -1)
    lip = np.zeros(shape, np.uint8)
    _poly(lip, L[48:60])
    d = max(1, int(0.008 * wf))
    lip = cv2.dilate(lip, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
    # the mouth's line runs on a little past each corner (the corner's own shade): kept
    ax = L[54] - L[48]
    ax = ax / max(float(np.hypot(*ax)), 1e-6)
    th = max(1, int(round(0.014 * wf)))
    for i, sg in ((48, -1.0), (54, 1.0)):
        a = L[i]; b = L[i] + sg * ax * 0.05 * wf
        cv2.line(lip, (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1]))), 1, th)
    z = (z > 0) & (lip == 0)
    return cv2.GaussianBlur(z.astype(np.float32), (0, 0), max(1.0, 0.006 * wf))


def _mouth_spots(Y: np.ndarray, zone: np.ndarray, wf: float, k: float) -> np.ndarray:
    """Y with the small dark dips round the mouth's corners (narrower than MOUTH_SPOTS[1] of the face width) lifted at k"""
    n = max(3, int(round(MOUTH_SPOTS[1] * wf)) | 1)
    r = _roi(zone, n + 8)
    if r is None or k <= 1e-4:
        return Y
    y0, y1, x0, x1 = r
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    zc = np.clip(zone[y0:y1, x0:x1], 0, 1).astype(np.float32)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    bt = cv2.morphologyEx(yc, cv2.MORPH_CLOSE, se) - yc
    bt = cv2.GaussianBlur(bt, (0, 0), max(0.6, 0.003 * wf))
    rel = bt / np.maximum(cv2.GaussianBlur(yc, (0, 0), max(1.0, 0.03 * wf)), 0.05)
    w = np.clip((rel - MOUTH_SPOTS[2]) / max(1e-6, MOUTH_SPOTS[3] - MOUTH_SPOTS[2]), 0, 1)
    w = cv2.GaussianBlur(cv2.dilate(w, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))), (0, 0), 1.0)
    cap = float(MOUTH_SPOTS[4])
    # a raised pimple (a light top in a dark ring): its top, narrower than the same size, taken down too (by half: the skin's own sheen stays)
    wt = yc - cv2.morphologyEx(yc, cv2.MORPH_OPEN, se)
    wt = cv2.GaussianBlur(wt, (0, 0), max(0.6, 0.003 * wf))
    relt = wt / np.maximum(cv2.GaussianBlur(yc, (0, 0), max(1.0, 0.03 * wf)), 0.05)
    ww = np.clip((relt - 2 * MOUTH_SPOTS[2]) / max(1e-6, 2 * (MOUTH_SPOTS[3] - MOUTH_SPOTS[2])), 0, 1)
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = yc + float(k) * zc * (w * np.minimum(bt, cap) - MOUTH_SPOTS_TOP * ww * np.minimum(wt, cap))
    return out


# (12/10, ZB1_KJW_LIVE 016 / 023, the user: "코 아래 오돌토돌한 것도 안 지워져 있는 것 같은데") the skin between the nose and the upper lip (the
# philtrum and the upper lip's skin) is held by nearly every stage: the part layer's hold round the nose (0.13 of the face width) and the lips (0.10)
# against the spot fill, the feature exclusion's lips and nose wings against the texture levelling, the feathered narrow band and a shaved upper
# lip's other colour against the smoothing (016 f45: smoothing mask 0.10, levelling mask 0.29 on that skin); its small raised bumps and pits stayed.
# UNDER_NOSE: that zone (from the nose's base, landmarks 31-35, down to the lip's top 48-54, out to the mouth's corners, grown by "grow" of the face
# width) without the nose above the base and the lip's red (grown by "nose" and "lip") and inside the skin as a whole (the part layer's, else the
# skin mask), feathered by "feather"; there the relief narrower than "D" of the face width is levelled as the texture levelling does it (the middle
# of the grey closing and opening; "whole": the knobs taken down by the opening and the pits filled by the closing, both whole, not halved), the grain
# finer than "fine" px kept, the change at most "cap" of white, by the 요철 slider times "k".
# A cut's switch: None = off.
UNDER_NOSE = None
UNDER_NOSE_ON = dict(whole=True, D=0.02, fine=0.8, cap=0.05, k=1.0, grow=0.02, nose=0.012, lip=0.006, feather=0.015, smooth=0.004)


def _under_nose_cfg() -> dict:
    c = dict(UNDER_NOSE_ON)
    if isinstance(UNDER_NOSE, dict):
        c.update(UNDER_NOSE)
    return c


def under_nose_zone(L: np.ndarray, shape, wf: float, c: Optional[dict] = None) -> Optional[np.ndarray]:
    """0..1 (UNDER_NOSE): the skin between the nose's base and the upper lip's top (L: the 68 landmarks in the plane's px)."""
    c = c or _under_nose_cfg()
    L = np.asarray(L, np.float32)[:, :2]
    idx = [27, 28, 29, 30, 31, 32, 33, 34, 35, 48, 49, 50, 51, 52, 53, 54, 60, 61, 62, 63, 64]
    if not np.isfinite(L[idx]).all() or wf <= 4:
        return None
    h, w = shape
    pad = int((float(c["grow"]) + 3.0 * float(c["feather"]) + 0.05) * wf) + 4
    pts = L[idx]
    x0, y0 = np.floor(pts.min(0)).astype(int) - pad
    x1, y1 = np.ceil(pts.max(0)).astype(int) + pad
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    o = np.array([x0, y0], np.float32)
    P = lambda ii: np.round(L[ii] - o).astype(np.int32)
    zone = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(zone, [P([31, 32, 33, 34, 35, 54, 53, 52, 51, 50, 49, 48])], 255)
    zone = _grow(zone, float(c["grow"]) * wf)
    nose = np.zeros_like(zone)
    cv2.fillConvexPoly(nose, cv2.convexHull(P([27, 28, 29, 30, 31, 32, 33, 34, 35])), 255)
    # (the base's line itself is the nostrils' lower rim: the nose is taken down to it)
    nose = _grow(nose, float(c["nose"]) * wf)
    lip = np.zeros_like(zone)
    cv2.fillPoly(lip, [P([48, 49, 50, 51, 52, 53, 54, 64, 63, 62, 61, 60])], 255)
    lip = _grow(lip, float(c["lip"]) * wf)
    # below the mouth's line nothing (the lower lip, the chin: other stages)
    a, b = L[48], L[54]
    if np.hypot(*(b - a)) > 1:
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        n_ = np.array([-(b - a)[1], (b - a)[0]], np.float32)
        n_ = n_ / max(1e-6, float(np.hypot(*n_)))
        if float(np.dot(L[33] - a, n_)) < 0:
            n_ = -n_
        above = ((xx - a[0]) * n_[0] + (yy - a[1]) * n_[1]) > -0.01 * wf
        zone = zone * above.astype(np.uint8)
    z = (zone > 0) & (nose == 0) & (lip == 0)
    zf = cv2.GaussianBlur(z.astype(np.float32), (0, 0), max(1.0, float(c["feather"]) * wf))
    zf = np.minimum(zf, cv2.GaussianBlur((nose == 0).astype(np.float32) * (lip == 0), (0, 0), max(1.0, 0.5 * float(c["feather"]) * wf)))
    out = np.zeros(shape, np.float32)
    out[y0:y1, x0:x1] = np.clip(zf * 1.15, 0, 1)
    return out


def _under_nose(Y: np.ndarray, job, shape, y_per_src: float, wf: float, k: float, M) -> np.ndarray:
    """UNDER_NOSE on Y (see under_nose_zone)."""
    c = _under_nose_cfg()
    L = np.asarray(job.face, np.float32)[:, :2] * y_per_src
    z = under_nose_zone(L, shape, wf, c)
    if z is None:
        return Y
    sk = None
    if job.masks.get("p_out") is not None:
        sk = np.clip(M(job.masks["p_out"], shape).astype(np.float32), 0, 1)
        sk = _feather_in(sk, float(c["feather"]) * wf)
    elif job.masks.get("skin") is not None:
        sk = np.clip(M(job.masks["skin"], shape).astype(np.float32), 0, 1)
    if sk is not None:
        z = z * sk
    kk = float(k) * float(c["k"])
    if float(z.max()) < 0.02 or kk <= 1e-4:
        return Y
    D = max(3, int(round(float(c["D"]) * wf)) | 1)
    r = _roi(z, D + int(3 * float(c["smooth"]) * wf) + 8)
    if r is None:
        return Y
    y0, y1, x0, x1 = r
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    B = _bump_base(yc, D, float(c["smooth"]) * wf)
    fpx = min(TEXTURE_FINE * wf, float(c["fine"]) / _pxs())
    # (the middle of the closing and the opening takes half of a knob or a pit: the knobs taken by the opening and the pits by the closing, "whole")
    d = cv2.GaussianBlur((2.0 if c.get("whole", True) else 1.0) * (B - yc), (0, 0), max(0.6 / _pxs(), fpx))
    d = float(c["cap"]) * np.tanh(d / float(c["cap"]))
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = yc + min(kk, 1.0) * np.clip(z[y0:y1, x0:x1], 0, 1) * d
    job._un_zone = z            # (PART_MASKS' takeback keeps what was done here: the layer's skin leaves the band by the lips and the nose out)
    return out


def _level(Y: np.ndarray, m: np.ndarray, wf: float, k: float, wide: float, fine: float, cap: float, hold_bright: Optional[np.ndarray] = None) -> np.ndarray:
    """Y with its bumps between fine and wide (of the face width) inside the mask m taken out at k (v2 review: by the grey closing and opening, not a
    blur: a blur levelled the face's own shading too and left the skin flat, c087)"""
    D = max(3, int(round(wide * wf)) | 1)
    r = _roi(m, D + int(3 * TEXTURE_SMOOTH * wf) + 8)
    if r is None or k <= 1e-4:
        return Y
    y0, y1, x0, x1 = r
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    mc = np.clip(m[y0:y1, x0:x1], 0, 1).astype(np.float32)
    B = _bump_base(yc, D, TEXTURE_SMOOTH * wf)
    # (client's 1st PV feedback 11/28, c023 f0 ~ 2 "화장한 부분에 색이 조금 깨집니다": the made-up chin's fine streaks, 3 px on a face 880 px wide,
    # were finer than the fine cut there, 0.004 of the face, and stayed) the fine cut is the film's grain, no wider than TEXTURE_FINE_PX
    fpx = fine * wf if TEXTURE_FINE_PX is None else min(fine * wf, float(TEXTURE_FINE_PX) / _pxs())     # (_pxs: the full size's px, APPLY_SCALE_WF)
    d = cv2.GaussianBlur(B - yc, (0, 0), max(0.6 / _pxs(), fpx))
    d = float(cap) * np.tanh(d / float(cap))
    if hold_bright is not None:
        # (TEXTURE_NOSE_HL) there, only pits are filled: what stands brighter than its base (a highlight) is not taken down
        hb = np.clip(hold_bright[y0:y1, x0:x1], 0, 1).astype(np.float32)
        d = d * (1.0 - hb) + np.maximum(d, 0.0) * hb
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = yc + float(k) * mc * d
    return out

def forehead_zone(lm: Optional[np.ndarray], shape, scale: float, wf: float) -> Optional[np.ndarray]:
    """0..1: the band above the brows (FOREHEAD_ZONE), following the head's tilt (the brows' line moved along the face's up)"""
    if lm is None or not np.isfinite(lm[[8, 17, 21, 22, 26, 27], :2]).all():
        return None

    def make():
        L = np.asarray(lm[:, :2], np.float64) * scale
        up = L[27] - L[8]
        up = up / max(1e-6, float(np.hypot(*up)))
        br = L[17:27]
        if FOREHEAD_ZONE_WIDE and FOREHEAD_ZONE_WIDE > 1e-4:
            # (FOREHEAD_ZONE_WIDE) on past the brows' outer ends, along their line (across the face's up); the points in their order along it (a
            # hand at the face can leave them out of order: c022 f24)
            ax_ = np.array([-up[1], up[0]])
            if float(np.dot(br[-1] - br[0], ax_)) < 0:
                ax_ = -ax_
            br = br[np.argsort(br @ ax_)]
            br = np.vstack([br[0] - ax_ * (FOREHEAD_ZONE_WIDE * wf), br, br[-1] + ax_ * (FOREHEAD_ZONE_WIDE * wf)])
        poly = np.vstack([br + up * (FOREHEAD_ZONE[0] * wf), (br + up * (FOREHEAD_ZONE[1] * wf))[::-1]])
        poly = np.round(poly).astype(np.int32)
        sig = max(1.0, 0.03 * wf)
        x0, y0, x1, y1 = _window(shape, poly.reshape(-1, 2), 6 * sig + 4)
        out = np.zeros(shape[:2], np.float32)
        if x1 <= x0 or y1 <= y0:
            return out
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [poly - np.array([x0, y0], np.int32)], 255)
        out[y0:y1, x0:x1] = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), sig)
        return out
    return _cached("forehead", lm, shape, scale, wf, make)

# 2611 IWALY c001 (2026-11-22, user, 00:00:31:14: the red circle on the eye, "mask error"): on a three-quarter view the brow and nose landmarks sit on the eye, so the frown zone
# (their hull) lay over the eye's outer half and its lash fan, and the thin-line filler took every lash for a crease and lifted it by up to 7 % of the picture's brightness (the
# skin smoothing itself never more than 2 %). The ground round an eye is no ground of the thin-line fillers: LASH_REACH of the face width from the eye's own hole in the skin
# mask (the hole that holds the eye landmarks' centre), held in full to 0.6 of that and fading out at the reach. 0 = off.
LASH_REACH = 0.12
LASH_HOLE_MAX = 0.45      # a hole wider or higher than this share of the face width is no single eye (it has run into the hair or the background): there is no lash ground then


def _lash_zone(ex: Optional[np.ndarray], lm: Optional[np.ndarray], shape, scale: float, wf: float) -> Optional[np.ndarray]:
    """0..1 at shape: the ground within LASH_REACH of the face width from each eye's own hole in ex (1 = not skin: the parser's eyes, brows, lips, hair, plus the features' polygons),
    where the thin-line fillers leave every dark strand alone (a lash is a thin dark line on the skin too). The eye's hole is the one that holds the centre of its landmarks 36-41 /
    42-47 (or lies within a twelfth of the face of it); None where there is no such hole or ex is not there."""
    if LASH_REACH <= 0 or ex is None or lm is None or not wf > 8:
        return None
    P_ = np.asarray(lm, np.float32)[:, :2] * scale
    if not np.isfinite(P_[36:48]).all():
        return None
    h, w = int(shape[0]), int(shape[1])
    reach = LASH_REACH * wf
    R = int(round(0.5 * LASH_HOLE_MAX * wf + reach + 0.05 * wf))
    out = None
    for idx in (range(36, 42), range(42, 48)):
        c = P_[list(idx)].mean(0)
        cx, cy = int(round(float(c[0]))), int(round(float(c[1])))
        if not (0 <= cx < w and 0 <= cy < h):
            continue
        x0, x1 = max(0, cx - R), min(w, cx + R + 1)
        y0, y1 = max(0, cy - R), min(h, cy + R + 1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        hole = (np.asarray(ex[y0:y1, x0:x1], np.float32) > 0.5).astype(np.uint8)
        if not hole.any():
            continue
        nl, lab = cv2.connectedComponents(hole, connectivity=8)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        near = (hole > 0) & (((xx - cx) ** 2 + (yy - cy) ** 2) <= (0.08 * wf) ** 2)
        if not near.any():
            continue
        labs, cnt = np.unique(lab[near], return_counts=True)
        comp = lab == int(labs[int(np.argmax(cnt))])
        ys, xs = np.nonzero(comp)
        if (xs.max() - xs.min() + 1) > LASH_HOLE_MAX * wf or (ys.max() - ys.min() + 1) > LASH_HOLE_MAX * wf:
            continue
        if xs.min() <= 0 or ys.min() <= 0 or xs.max() >= comp.shape[1] - 1 or ys.max() >= comp.shape[0] - 1:
            continue
        dist = cv2.distanceTransform((~comp).astype(np.uint8), cv2.DIST_L2, 3)
        z = (1.0 - _ss(0.6 * reach, reach, dist)).astype(np.float32)
        if out is None:
            out = np.zeros((h, w), np.float32)
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], z)
    return out


SKIN_THINGS_OFF_FACE = True
SKIN_EDGE_FREE = True


def _face_zone(lm: Optional[np.ndarray], shape, scale: float, wf: float) -> Optional[np.ndarray]:
    """1 inside the face outline (jaw line and forehead arc), soft edged, at this resolution."""
    if lm is None or not np.isfinite(lm[0:27, :2]).all():
        return None

    def make():
        poly = SK.face_polygon(np.asarray(lm, np.float32), SK.FOREHEAD_PARSED)
        if poly is None:
            return None
        z = np.zeros(shape, np.uint8)
        cv2.fillPoly(z, [np.round(poly * scale).astype(np.int32)], 255)
        return cv2.GaussianBlur(z.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.02 * wf))
    return _cached("facezone", lm, shape, scale, wf, make)


def nose_hold(lm: Optional[np.ndarray], shape, scale: float, wf: float, reach: Optional[float] = None) -> Optional[np.ndarray]:
    """1 off the nose, 0 on it (soft): the lines down the sides of the nose are its shape. No line filler may
    lift them (on a soft or motion-blurred face they are all that is left of the nose). reach: how far past the
    nose's outline it is held, of the face width (default NOSE_REACH)."""
    if lm is None or not np.isfinite(lm[27:36, :2]).all():
        return None
    rch = NOSE_REACH if reach is None else float(reach)

    def make():
        pts = np.array(lm[27:36, :2], np.float64)
        if NOSE_SIDES and lm.shape[0] >= 48 and np.isfinite(lm[[39, 42], :2]).all():
            base_w = float(np.linalg.norm(lm[35, :2] - lm[31, :2]))
            c_ = 0.5 * (lm[31, :2] + lm[35, :2])
            wing = []
            for i_ in (31, 35):
                d_ = lm[i_, :2] - c_
                n_ = float(np.linalg.norm(d_))
                if n_ > 1e-6:
                    wing.append(lm[i_, :2] + d_ / n_ * NOSE_SIDES_WING * base_w)
            pts = np.vstack([pts, lm[[39, 42], :2]] + ([np.array(wing)] if wing else []))
        hull = cv2.convexHull(np.round(pts * scale).astype(np.int32))
        k = max(3, int(round(rch * wf)) | 1)
        sig = max(1.0, 0.02 * wf)
        x0, y0, x1, y1 = _window(shape, hull.reshape(-1, 2), k + 8 * sig + 4)
        out = np.ones(shape[:2], np.float32)
        if x1 <= x0 or y1 <= y0:
            return out
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(m, hull - np.array([x0, y0], np.int32), 255)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        out[y0:y1, x0:x1] = 1.0 - cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), sig)
        return out
    return _cached(("nose" if reach is None else f"nose{rch:.4f}") + ("s%.3f" % NOSE_SIDES_WING if NOSE_SIDES else ""), lm, shape, scale, wf, make)


def _exterior_guard(exY: np.ndarray, lm: Optional[np.ndarray], shape, y_per_src: float, wf: float, band: np.ndarray) -> Optional[np.ndarray]:
    """0 at the face's outer edge, 1 from EXT_GUARD[1] of the face width in (soft), at this resolution, for what a fold's band may work on. The exterior is what the exclusion
    (exY: features and what is not skin) holds that is not a feature (feature_exclusion: eyes, lips, nostrils): hair, the background, a hand. None where there is no exterior
    near the band (or it cannot be made)."""
    if not EXT_GUARD or exY is None or lm is None:
        return None
    try:
        g0, g1 = float(EXT_GUARD[0]), float(EXT_GUARD[1])
        r = _roi(band, int(g1 * wf) + 6)
        if r is None:
            return None
        y0, y1, x0, x1 = r
        lmc = np.array(lm, np.float32, copy=True)
        if not np.isfinite(lmc[:, :2]).all():
            return None
        lmc[:, :2] = lmc[:, :2] * float(y_per_src) - np.array([x0, y0], np.float32)
        fx = feature_exclusion(lmc, (y1 - y0, x1 - x0))
        nonf = np.clip(np.clip(exY[y0:y1, x0:x1].astype(np.float32), 0, 1) - fx, 0.0, 1.0)
        ext = nonf > 0.5
        if EXT_OPEN > 0 and bool(ext.any()):
            ko = max(3, int(round(EXT_OPEN * wf)) | 1)
            ext = cv2.morphologyEx(ext.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))) > 0
        if not bool(ext.any()):
            return None
        d = cv2.distanceTransform((~ext).astype(np.uint8), cv2.DIST_L2, 3)
        out = np.ones(shape[:2], np.float32)
        out[y0:y1, x0:x1] = _ss(g0 * wf, g1 * wf, d)
        return out
    except Exception:
        return None


def _outline_guard(lm: Optional[np.ndarray], shape, y_per_src: float, wf: float, band: np.ndarray) -> Optional[np.ndarray]:
    """0 outside the face's outline from the landmarks (jaw line and forehead arc) and at it, 1 from EXT_GUARD[1] of the face width inside, at this resolution, for what a fold's band may work on:
    the parser's exterior (_exterior_guard) is blind where the background has the skin's colour (a beige wall). None where it cannot be made (EXT_OUTLINE off, no landmarks)."""
    if not EXT_GUARD or not EXT_OUTLINE or lm is None or not wf > 8:
        return None
    try:
        g0, g1 = float(EXT_GUARD[0]), float(EXT_GUARD[1])
        fz = _face_zone(lm, shape, y_per_src, wf)
        if fz is None:
            return None
        r = _roi(band, int(g1 * wf) + 6)
        if r is None:
            return None
        y0, y1, x0, x1 = r
        inside = (np.asarray(fz)[y0:y1, x0:x1] > 0.5).astype(np.uint8)
        if not bool(inside.any()):
            return None
        d = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
        out = np.ones(shape[:2], np.float32)
        out[y0:y1, x0:x1] = _ss(g0 * wf, g1 * wf, d)
        return out
    except Exception:
        return None


def neck_dir(mY: np.ndarray, lm: Optional[np.ndarray], scale: float):
    """The direction the neck runs in, from the chin to the middle of the neck mask (so a tilted head, whose
    face points one way while the neck goes another, is followed); the face's own axis when that fails."""
    try:
        if lm is not None and np.isfinite(lm[8, :2]).all():
            ys, xs = np.nonzero(mY > 0.3)
            if len(xs) > 50:
                v = np.array([xs.mean(), ys.mean()]) - lm[8, :2] * scale
                n = float(np.hypot(*v))
                if n > 4:
                    return (float(v[0] / n), float(v[1] / n))
    except Exception:
        pass
    return neck_axis(lm)


# (12/18, ILLIT POP HOLIDAY: hair retouched on 14 cuts' necks and the fringe's tips flickering between the brows, "진짜 심각한거야") the line stages
# (neck lines, frown lines, the forehead's, the face's fine lines) find faint lines with the hair strands' own finder, on the ground that "a hair
# over the skin is not in the mask"; a single strand lying on the skin is in it, and was lifted (c008 f18: a strand's tip between the brows
# 17.7 levels, 4.2 without the frown stage). CREASE_HAIR: a dark line that runs into the hair is a strand and is not lifted: the hair is what is
# darker than [1] of the skin's level and at least [2] line widths thick, looked for [0] line widths round the stage's area; a line counts when
# any part of it lies within [3] line widths of that hair. None = off (as before 12/18)
CREASE_HAIR = (10.0, 0.78, 1.0, 0.8)
# (12/18, ILLIT c038 f37: a soft strand hanging down the neck, joined to no hair the test can see, lifted 10 levels by the neck lines' filler) a
# neck's crease runs across the neck, or slanted on a turned neck; a hair hanging over it runs along the neck. NECK_ALONG: the neck lines' filler
# leaves a thin line that runs within this of the neck's axis (|cos| between the line's across-direction and the axis: none of it below [0], all
# from [1]; 0.3 is about 17 degrees off the axis, 0.5 is 30). None = off (as before 12/18)
NECK_ALONG = (0.30, 0.50)
# a mass of hair has strands in it: at least this share of it differs from its own blur over 1.5 line widths by more than CREASE_HAIR_TEX[1] of the
# skin's level (a shade, the jaw's or a collar's, is smooth inside and is no hair; lips, nostrils, brows and eyes are left out by feat_dark)
CREASE_HAIR_TEX = (0.10, 0.025)


def feat_dark(lm: Optional[np.ndarray], shape, scale: float, wf: float) -> Optional[np.ndarray]:
    """uint8 1 on the brows and the eyes (grown): dark masses that are not the hair (a frown line runs from a brow, a fine line from the eye)."""
    if lm is None:
        return None
    L = np.asarray(lm, np.float32)[:, :2] * scale
    if not np.isfinite(L[17:48]).all():
        return None
    out = np.zeros(shape, np.uint8)
    for a, b in ((17, 22), (22, 27), (36, 42), (42, 48), (48, 60), (31, 36)):
        cv2.fillConvexPoly(out, np.round(cv2.convexHull(L[a:b])).astype(np.int32), 1)
    k = max(3, int(round(0.05 * wf)) | 1)          # (wf: in the plane's px, as the zones take it)
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def _hair_joined(Y: np.ndarray, mY: np.ndarray, r, width: float, feat: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """0..1 on r's piece: the thin dark lines that run into the hair (CREASE_HAIR). feat: the brows and eyes (feat_dark), not hair."""
    y0, y1, x0, x1 = r
    P = int(round(float(CREASE_HAIR[0]) * width))
    H, W = Y.shape
    a0, a1, b0, b1 = max(0, y0 - P), min(H, y1 + P), max(0, x0 - P), min(W, x1 + P)
    Yw = np.clip(Y[a0:a1, b0:b1].astype(np.float32), 0, None)
    mw = mY[a0:a1, b0:b1]
    sel = mw > 0.5
    if sel.sum() < 100:
        return None
    lvl = float(np.median(Yw[sel]))
    if lvl <= 1e-4:
        return None
    Ys = cv2.GaussianBlur(Yw, (0, 0), max(0.5, 0.25 * width))
    dark = (Ys < float(CREASE_HAIR[1]) * lvl).astype(np.uint8)
    kt = max(3, int(round(float(CREASE_HAIR[2]) * width)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kt, kt))
    mass = cv2.morphologyEx(dark, cv2.MORPH_OPEN, se)
    if feat is not None and feat.shape == Y.shape:
        mass = mass * (1 - feat[a0:a1, b0:b1])
    if not mass.any():
        return None
    if CREASE_HAIR_TEX is not None:
        hf_ = (np.abs(Ys - cv2.GaussianBlur(Ys, (0, 0), max(1.0, 1.5 * width))) > float(CREASE_HAIR_TEX[1]) * lvl).astype(np.float32)
        nm_, lm_, stm_, _ = cv2.connectedComponentsWithStats(mass, connectivity=8)
        if nm_ > 1:
            sh_ = np.bincount(lm_.ravel(), weights=hf_.ravel(), minlength=nm_) / np.maximum(stm_[:, cv2.CC_STAT_AREA], 1)
            okm_ = sh_ >= float(CREASE_HAIR_TEX[0])
            okm_[0] = False
            mass = okm_[lm_].astype(np.uint8)
        if not mass.any():
            return None
    kn_ = max(3, int(round(1.6 * width)) | 1)
    bn = cv2.morphologyEx(Ys, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kn_, kn_)))
    line = (bn > 0.035 * lvl)
    try:
        st_ = SK._strand_map(np.clip(Yw / max(lvl * 1.6, 1e-3), 0, 1) * 255.0, width / 0.018, dark_only=True, gain=1.6)
        if st_ is not None and st_.shape == line.shape:
            line = line | (st_ > 0.25)
    except Exception:
        pass
    line = line & (mass == 0)
    if feat is not None and feat.shape == Y.shape:
        line = line & (feat[a0:a1, b0:b1] == 0)       # (a lash, a brow's hair, the lips' line are no strand)
    line = line.astype(np.uint8)
    if not line.any():
        return None
    kr = max(1, int(round(float(CREASE_HAIR[3]) * width)))
    near = cv2.dilate(mass, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kr + 1, 2 * kr + 1)))
    # a soft strand answers in pieces: pieces less than half a line width apart are one line
    kb_ = max(3, int(round(0.5 * width)) | 1)
    n_, lab_ = cv2.connectedComponents(cv2.dilate(line, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb_, kb_))), connectivity=8)
    lab_ = lab_ * line
    if n_ <= 1:
        return None
    hit = np.unique(lab_[(line > 0) & (near > 0)])
    hit = hit[hit > 0]
    if not len(hit):
        return None
    hj = np.isin(lab_, hit).astype(np.float32)
    rd = max(1, int(round(0.4 * width)))
    hj = cv2.dilate(hj, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rd + 1, 2 * rd + 1)))
    hj = np.clip(cv2.GaussianBlur(hj, (0, 0), max(0.6, 0.3 * width)) * 1.5, 0, 1)
    return hj[y0 - a0:y1 - a0, x0 - b0:x1 - b0]


def _crease_lift(Y, Cb, Cr, mY, k: float, width: float, axis=None, hold: Optional[np.ndarray] = None,
                 fine_lines: bool = True, extra: Optional[np.ndarray] = None, gain: float = 1.0, thin_rng=None, band: float = 0.0,
                 feat: Optional[np.ndarray] = None, hair_check: bool = False, along=None):
    """Fill thin dark creases (neck lines): a dark valley, curved strongly across and hardly along, darker than
    the skin around it by more than its texture. Only the crease's shading is lifted; broad shading stays.
    gain: this many times the fill, held to the valley's depth against the skin beside it (and to what is held as a thing): a valley is filled up to its skin's level at most.
    thin_rng: (lo, hi) in place of THIN_LO, THIN_HI: how thin against its own surroundings a valley must be to count as a crease (a valley that lies in a broad shade is thin to a lesser degree)
    band: (0..1) a crease is a dark valley with a light lip beside it, and filling the valley leaves the lip as a line: round the lines found (CREASE_BAND_THR), CREASE_BAND_HW of the line width on either
    side, the soft level of the picture is replaced by what the skin round that band holds, at this share; the grain finer than a pixel stays

    axis: the direction the neck runs in. A neck line lies across the neck; the shading of the neck's own
    build (the tendons and the hollow between them, the edge of the jaw's shadow) runs along it, and was lifted
    as if it were a crease, which made the neck's shading lighter than the original. With an axis only valleys
    lying across it are taken. hold: 0 where nothing may be lifted (the jaw line)."""
    r = _roi(mY, int(3 * width) + 6)
    if r is None or k < 1e-4:
        return Y, Cb, Cr
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    mm = mY[y0:y1, x0:x1].astype(np.float32)
    sig_s = max(0.5, 0.25 * width)
    sig_l = max(2.0, 2.4 * width)
    Ys = cv2.GaussianBlur(roi, (0, 0), sig_s)
    wsk = (mm > 0.05).astype(np.float32)
    b0 = _gm(Ys, wsk, sig_l)
    dev = Ys - b0
    tex = np.sqrt(np.maximum(_gm(dev * dev, wsk, sig_l), 0)) + 0.004
    w = wsk * np.exp(-(np.clip(-dev, 0, None) / tex) ** 2)
    # texture of the skin itself, without the creases
    tex = np.sqrt(np.maximum(_gm(dev * dev, w, sig_l), 0)) + 0.004
    base = _gm(Ys, w, sig_l)
    D = np.clip(base - Ys, 0, 0.25)
    Yh = cv2.GaussianBlur(roi, (0, 0), max(0.7, 0.6 * width))
    Ixx = cv2.Sobel(Yh, cv2.CV_32F, 2, 0, ksize=3)
    Iyy = cv2.Sobel(Yh, cv2.CV_32F, 0, 2, ksize=3)
    Ixy = cv2.Sobel(Yh, cv2.CV_32F, 1, 1, ksize=3)
    tr = Ixx + Iyy
    disc = np.sqrt((Ixx - Iyy) ** 2 + 4 * Ixy * Ixy)
    l1 = 0.5 * (tr + disc)
    l2 = 0.5 * (tr - disc)
    line = np.where(l1 > 1e-6, 1 - _ss(0.25, 0.6, np.abs(l2) / np.maximum(l1, 1e-6)), 0.0).astype(np.float32)
    score = _ss(1.0, 2.6, D / tex) * _ss(0.004, 0.02, D) * line
    # thin only: a neck line is all there under a narrow black-hat; the shading of the neck's own build (the
    # tendons, the hollow between them, the shadow under the jaw) keeps growing as the kernel widens
    kn = max(3, int(round(1.6 * width)) | 1)
    kw = max(kn + 4, int(round(6.0 * width)) | 1)
    bn = cv2.morphologyEx(Ys, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kn, kn)))
    bw = cv2.morphologyEx(Ys, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kw)))
    tlo_, thi_ = (THIN_LO, THIN_HI) if thin_rng is None else (float(thin_rng[0]), float(thin_rng[1]))
    thin = _ss(tlo_, thi_, cv2.GaussianBlur(bn, (0, 0), sig_s * 2) / (cv2.GaussianBlur(bw, (0, 0), sig_s * 2) + 1e-4))
    score = score * thin
    if axis is not None:
        # the direction of strongest curvature is across the valley: for a fold lying across the neck that is
        # along the neck. The neck's own shading (tendons, the hollow between them) lies the other way
        phi = 0.5 * np.arctan2(2 * Ixy, Ixx - Iyy)
        along = np.abs(np.cos(phi) * axis[0] + np.sin(phi) * axis[1])
        score = score * _ss(0.6, 0.85, cv2.GaussianBlur(along, (0, 0), max(1.0, 0.5 * width)))
    # faint long lines: in grain they are below the skin's own texture at any one point and only show along
    # their length, so they are found by the line finder that also finds hair strands (dark lines only). A
    # hair over the neck is not in the mask (the skin mask leaves it out), so only neck lines are lifted here
    fine = None
    try:
        if fine_lines:
                fine = SK._strand_map(np.clip(roi, 0, 1) * 255.0, width / 0.018, dark_only=True, gain=1.6)
    except Exception:
        fine = None
    if fine is not None:
        score = np.maximum(score, fine)
    if extra is not None:
        # lines found by detect.py: several widths, any direction, held steady through time (1.19). They are filled
        # like the fine lines: from the picture itself, and kept off chains, cords, hair and paint by the test below
        ex = extra[y0:y1, x0:x1].astype(np.float32)
        score = np.maximum(score, ex)
        fine = ex if fine is None else np.maximum(fine, ex)
    if hold is not None:
        score = score * hold[y0:y1, x0:x1]
    if along is not None and along[0] is not None:
        # a thin line running along `along[0]` (the neck's axis) is a hanging hair, not a crease (NECK_ALONG)
        try:
            ax_, lo_, hi_ = along
            phi_ = 0.5 * np.arctan2(2 * Ixy, Ixx - Iyy)          # the direction of strongest curvature: across the line
            ca_ = np.abs(np.cos(phi_) * float(ax_[0]) + np.sin(phi_) * float(ax_[1]))
            acr_ = _ss(float(lo_), float(hi_), cv2.GaussianBlur(ca_.astype(np.float32), (0, 0), max(1.0, 0.5 * width)))
            score = score * acr_
            if fine is not None:
                fine = fine * acr_
        except Exception:
            import traceback
            traceback.print_exc()
    hj_ = None
    if CREASE_HAIR is not None and hair_check:
        try:
            hj_ = _hair_joined(Y, mY, (y0, y1, x0, x1), width, feat)
        except Exception:
            import traceback
            traceback.print_exc()
            hj_ = None
        if hj_ is not None:
            score = score * (1.0 - hj_)
            if fine is not None:
                fine = fine * (1.0 - hj_)
    rd = max(1, int(round(0.4 * width)))
    score = cv2.dilate(score, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rd + 1, 2 * rd + 1)))
    sp = np.clip(cv2.GaussianBlur(score, (0, 0), max(0.6, 0.3 * width)) * 1.3, 0, 1) * mm
    Yo = Y.astype(np.float32, copy=True)
    lift = sp * D
    rs = cv2.GaussianBlur(roi, (0, 0), 0.8)
    D2 = np.clip(base - rs, 0, 0.25)
    if fine is not None:
        # a line a couple of pixels wide is filled from the picture itself, not from its blurred copy
        fs = cv2.dilate(fine, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        fs = np.clip(cv2.GaussianBlur(fs, (0, 0), max(0.6, 0.2 * width)) * 2.2, 0, 1) * np.clip(mm * 1.5, 0, 1)
        if hold is not None:
            fs = fs * hold[y0:y1, x0:x1]
        lift = np.maximum(lift, fs * D2)
    # a necklace chain, a cord, a strap, a hair is a thin dark line on the skin too. What tells it from a skin
    # line: it is far darker than the skin beside it, it glints (beads, links), or it has lost the skin's
    # colour (a crease is skin in shade and keeps it; a chain or a black cord is grey). None of these is lifted
    kd = max(3, int(round(1.2 * width)) | 1)
    sed = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))
    seg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * kd, 3 * kd))
    rq = cv2.GaussianBlur(roi, (0, 0), 1.5)                 # grain alone reaches a fifth of the brightness at 0.8
    deep = cv2.dilate(np.clip(base - rq, 0, 1) / (base + 0.02), sed)
    glint = cv2.dilate(cv2.morphologyEx(rq, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kn, kn)))
                       / (base + 0.02), seg)
    thing = np.maximum(_ss(LINE_DEEP_LO, LINE_DEEP_HI, deep), _ss(0.3, 0.5, glint))
    try:
        if Cb is not None and Cr is not None:
            hh, ww = Y.shape
            cm = np.hypot(cv2.resize(Cb, (ww, hh), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1] if Cb.shape != Y.shape else Cb[y0:y1, x0:x1],
                          cv2.resize(Cr, (ww, hh), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1] if Cr.shape != Y.shape else Cr[y0:y1, x0:x1])
            cm = cv2.GaussianBlur(cm.astype(np.float32), (0, 0), 1.5)
            cref = _gm(cm, w, sig_l) + 1e-4
            grey = cv2.dilate(np.clip(1.0 - cm / cref, 0, 1), sed)
            thing = np.maximum(thing, _ss(0.5, 0.75, grey) * _ss(0.015, 0.03, cref))
        dc = _chroma_off(Cb, Cr, Y.shape, (y0, y1, x0, x1), width / 0.018)
        if dc is not None:
            thing = np.maximum(thing, cv2.dilate(_ss(*PAINT_DC, dc), sed))      # paint, tattoo, drawn lines
    except Exception:
        pass
    free = 1.0 - np.clip(cv2.GaussianBlur(thing, (0, 0), max(1.0, 0.5 * width)) * 1.5, 0, 1)
    lift = lift * free
    if gain is not None and abs(float(gain) - 1.0) > 1e-3:
        lift = np.minimum(float(gain) * lift, np.maximum(D, D2) * free)
    Yo[y0:y1, x0:x1] = roi + k * lift
    if band and band > 1e-4:
        crease_ = (sp if fine is None else np.maximum(sp, fs)) * free
        core_ = (crease_ > CREASE_BAND_THR).astype(np.float32)
        if float(core_.max()) > 0:
            Ycur = Yo[y0:y1, x0:x1]
            hw_ = max(2, int(round(CREASE_BAND_HW * width)))
            bm_ = cv2.dilate(core_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * hw_ + 1, 2 * hw_ + 1)))
            b_ = np.clip(cv2.GaussianBlur(bm_, (0, 0), max(1.0, 0.5 * width)) * 1.3, 0, 1) * mm
            wgt_ = (1.0 - np.clip(cv2.GaussianBlur(bm_, (0, 0), 1.0), 0, 1)) * wsk
            si_ = max(2.0, CREASE_BAND_SIG * width)
            den_ = cv2.GaussianBlur(wgt_, (0, 0), si_)
            lpi_ = cv2.GaussianBlur(Ycur * wgt_, (0, 0), si_) / np.maximum(den_, 1e-4)
            conf_ = np.clip(den_ / 0.25, 0, 1)
            lpy_ = cv2.GaussianBlur(Ycur, (0, 0), 1.0)
            Yo[y0:y1, x0:x1] = Ycur + float(band) * b_ * conf_ * (lpi_ - lpy_)
    return Yo, Cb, Cr


REDNESS_KEEP_MEAN = True
# 2611 cut 024 (user 2026-11-17 21:57: at 강하게 the blush on the cheeks was gone). The red excess was measured
# against one reference for the whole face, so a broad cheek colour (blush, a flush that is part of the look) was
# taken as a red patch and pulled to the face's colour. Now the reference follows the colour of the skin around each
# point over REDNESS_BROAD of the face width: patches smaller than that (spots, blotches, the redness of a pimple)
# are evened out, a colour spread wider than that stays.
REDNESS_BROAD = 0.07
GRAIN_KEEP = True        # the skin smoothing gives the original's finest band (film grain, sensor noise) back
GRAIN_SIGMA = 1.2        # that band, in pixels of a 1080-line picture (scaled with the plane's height)


def _keep_fine(before: np.ndarray, after: np.ndarray, m: np.ndarray, rows: Optional[int] = None) -> np.ndarray:
    """after with the finest detail band of before inside m: whatever the smoothing took of the grain is put back,
    so every strength keeps the footage's own grain. The band follows the plane's size (about a pixel at 1080);
    rows: the plane's height when before and after are a piece of it."""
    if before.shape != after.shape or m is None or m.shape != after.shape:
        return after
    sg = float(np.clip(GRAIN_SIGMA * (rows or _ph(after.shape[0])) / 1080.0, 0.8 / _pxs(), 2.4 / _pxs()))   # (_pxs: the bounds in the full size's px, APPLY_SCALE_WF)
    fb = before - cv2.GaussianBlur(before, (0, 0), sg)
    fa = after - cv2.GaussianBlur(after, (0, 0), sg)
    # all of it wherever the smoothing reached (scaled by the mask, the partly smoothed edges kept less grain)
    return after + np.clip(m * 4.0, 0, 1) * (fb - fa)


# (1.27, LNGSHOT BEEP BEEP 11/27, the user: "피부 보정 Bananas 때처럼", "납품본의 피부를 기준으로 맞춰") 질감 유지 below its default thins the skin's finest
# texture too. The stage above leaves everything finer than GRAIN_SIGMA exactly as the original has it (the user of 11/14: the grain stays) and takes
# down what stands out at the pores' size and above; the delivered hand retouch of LNGSHOT BANANAS does something else as well: fitted band by band at
# the picture's own pixels on 22 faces 300 to 1650 px wide (j2912b4: the slope of after on before per band, on the skin and beside it), it takes about a
# sixth off every band finer than about 3 px of a 2160-line picture, evenly over the skin (0.83 to 0.86 of the band left; what is not skin 0.99), less of
# the wider ones (0.92 left at 4 px, 0.95 at 5.6, 0.97 at 8, all of it from 16 px on). DIAP's 표준 left 96 % of that band, the hand 71 to 87 % (the
# sheets of 11/27). Linear and without a threshold (nothing that can switch from frame to frame), inside the stage's own mask (the features, strands,
# paint and what is held are out of it), of the original's bands (so the grain given back and what is taken here do not add up twice).
# FINE_THIN: the share of the finest bands taken at 질감 유지 FINE_THIN_KEEP[1] and 피부 at the reference (skin.FS_REF); nothing from FINE_THIN_KEEP[0]
# up (the slider's default: every project as it was), more below FINE_THIN_KEEP[1] in line, up to FINE_THIN_MAX times. 0 = off.
FINE_THIN = 0.16
FINE_THIN_KEEP = (0.45, 0.15)
FINE_THIN_MAX = 1.5
FINE_THIN_MIX = ((2.8, 0.45), (4.0, 0.20), (5.6, 0.15), (8.0, 0.10), (11.3, 0.10))    # (sigma in px of a 2160-line picture, weight): the mix of blurs that is left of the bands
# the hand took less of a small face (the same fit: faces under 600 px 0.91 to 0.94 of the band left, 600 to 900 px 0.83 to 0.86, 1650 px 0.85; of the faces
# of 300 to 440 px half were not thinned at all): the share grows with the face's width (px of a 2160-line picture) from nothing at the first to all of it at
# the second. A face in a full shot keeps what little fine detail it has
FINE_THIN_WF = (150.0, 600.0)


def fine_thin_amount(keep: float, strength: float, wf: Optional[float] = None) -> float:
    """The share of the finest bands taken for a 질감 유지 (0..1), a 피부 value (0..1) and a face width (px of a 2160-line picture; None: a large
    face): 0 at the slider's default and above."""
    if FINE_THIN <= 0:
        return 0.0
    k0, k1 = FINE_THIN_KEEP
    a = float(np.clip((k0 - float(keep)) / max(1e-6, k0 - k1), 0.0, FINE_THIN_MAX))
    if wf is not None and FINE_THIN_WF is not None:
        a *= float(np.clip((float(wf) - FINE_THIN_WF[0]) / max(1e-6, FINE_THIN_WF[1] - FINE_THIN_WF[0]), 0.0, 1.0))
    return float(FINE_THIN * a * np.clip(float(strength) / max(1e-6, getattr(SK, "FS_REF", 0.70)), 0.0, 1.5))


def _thin_fine(before: np.ndarray, after: np.ndarray, m: np.ndarray, amount: float, rows: Optional[int] = None) -> np.ndarray:
    """after with the finest texture of before thinned by `amount` inside m (FINE_THIN: the bands below a few pixels, the widths following the
    picture's height; rows: the plane's height when before and after are a piece of it)."""
    if amount < 1e-4 or before.shape != after.shape or m is None or m.shape != after.shape:
        return after
    sc = float(rows or _ph(after.shape[0])) / 2160.0
    r = _roi(m, int(3 * FINE_THIN_MIX[-1][0] * sc) + 3)
    if r is None:
        return after
    y0, y1, x0, x1 = r
    b = np.ascontiguousarray(before[y0:y1, x0:x1], np.float32)
    mix = np.zeros_like(b)
    for sg, w in FINE_THIN_MIX:
        mix += float(w) * cv2.GaussianBlur(b, (0, 0), max(0.5, float(sg) * sc))
    out = after.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] -= float(amount) * np.clip(m[y0:y1, x0:x1], 0.0, 1.0) * (b - mix)
    return out


# (11/30, LNGSHOT WANNA GO teaser, the client: "우진이 볼이 발그스레한데 좀 덜어낼 수 있을까요?", "오율 코 끝이 빨개서 빨간 느낌 덜어낼 수 있을까요?")
# REDNESS_BROAD keeps a colour spread wider than a spot (the user of 11/17: the blush is part of the look), so a flushed cheek and a red nose tip stayed
# at any 홍조. 홍조 넓게 ("redness_wide", a person's share 0..1) lowers the reference from the patch's surroundings to the face's own skin colour
# (REDNESS_WIDE_PCT), so a broad red is evened out as well, and (as it is the face's colour that is asked to change) the face is no longer held to its
# old mean colour by the same share. The ceiling of the change grows to REDNESS_WIDE_CAP.
REDNESS_WIDE_CAP = 0.16
REDNESS_WIDE_PCT = 50       # the face's own skin colour a broad red is taken down to: this percentile of the smoothed Cr on the face (what is redder
                            # than the face's middle goes, what is not stays: the face does not turn sallow)
# the nose keeps its shape in the last pass (FINAL_NOSE gives back every stage's change there, its colour whole), which took a red nose tip's evening back:
# with 홍조 넓게, this share of what the redness stage did to the colour on the nose stays (its light is still given back; nothing else of the nose moves)
REDNESS_WIDE_NOSE = 1.0


def _redness(Cb, Cr, Y, mC, mY, k: float, wf: float, cs: float, kw: float = 0.0):
    """Bring red patches (cheeks, around the nose) back to the face's own skin colour. kw (홍조 넓게): how far a broad red (a flushed cheek, a red nose
    tip) is taken down too."""
    r = _roi(mC, 4)
    if r is None or k < 1e-4:
        return Y, Cb, Cr
    c0, c1, d0, d1 = r
    mm = mC[c0:c1, d0:d1].astype(np.float32)
    sel = mm > 0.5
    if sel.sum() < 30:
        return Y, Cb, Cr
    cr = Cr[c0:c1, d0:d1].astype(np.float32)
    cb = Cb[c0:c1, d0:d1].astype(np.float32)
    sg = max(0.8, 0.008 * wf * cs)
    crs = cv2.GaussianBlur(cr, (0, 0), sg)
    cbs = cv2.GaussianBlur(cb, (0, 0), sg)
    cr_ref = float(np.percentile(crs[sel], 35))
    low = sel & (crs <= cr_ref)
    cb_ref = float(np.median(cbs[low])) if low.sum() > 10 else float(np.median(cbs[sel]))
    kw = float(np.clip(kw, 0.0, 1.0))
    cap = 0.12 + kw * (REDNESS_WIDE_CAP - 0.12)
    if REDNESS_BROAD > 0:
        broad = _gm(crs, mm, max(2.0, REDNESS_BROAD * wf * cs))
        ref = np.maximum(broad, cr_ref)
        if kw > 1e-4:
            cr_mid = float(np.percentile(crs[sel], REDNESS_WIDE_PCT))
            ref = ref - kw * np.clip(ref - cr_mid, 0, None)
        ex = np.clip(crs - ref, 0, cap)
    else:
        ex = np.clip(crs - cr_ref, 0, cap)
    on = _ss(0.0, 0.025, ex)
    Cro, Cbo = Cr.astype(np.float32, copy=True), Cb.astype(np.float32, copy=True)
    dcr = -k * 0.85 * mm * ex
    dcb = k * 0.5 * mm * on * np.clip(cb_ref - cbs, 0, 0.06)
    if REDNESS_KEEP_MEAN:
        # the face keeps its own average colour: only the patches are evened out (cut 009, user 16:46: at 강하게 the
        # skin read paler and cooler, the redness step alone took dE 0.6-0.7 off the face's mean colour)
        wsum = float((mm * mm).sum()) + 1e-6
        dcr = dcr - (1.0 - kw) * mm * (float((dcr * mm).sum()) / wsum)
        dcb = dcb - (1.0 - kw) * mm * (float((dcb * mm).sum()) / wsum)
    Cro[c0:c1, d0:d1] = cr + dcr
    Cbo[c0:c1, d0:d1] = cb + dcb
    # red patches also read a little dark
    exY = cv2.resize(ex * mm, (0, 0), fx=Y.shape[1] / Cr.shape[1], fy=Y.shape[0] / Cr.shape[0],
                     interpolation=cv2.INTER_LINEAR) if Cr.shape != Y.shape else ex * mm
    yy0, yx0 = int(c0 * Y.shape[0] / Cr.shape[0]), int(d0 * Y.shape[1] / Cr.shape[1])
    Yo = Y.astype(np.float32, copy=True)
    hh, ww = min(exY.shape[0], Y.shape[0] - yy0), min(exY.shape[1], Y.shape[1] - yx0)
    Yo[yy0:yy0 + hh, yx0:yx0 + ww] += k * 0.25 * exY[:hh, :ww]
    return Yo, Cbo, Cro


BODY_FINE = 0.0048         # of the size (BodyInfo.ref): what is finer than this is the fine texture 결 보존 gives back
BODY_HOLD = True           # things lying on the skin, moles and ink are left out of the body smoothing


BODY_INSET = 0.05          # of the size: the smoothing stays this far inside the skin's edge (a limb's outline, a hem)
                           # and away from whatever is held (about 2.5 times its widest band)


def body_inner(m: np.ndarray, ref: float) -> np.ndarray:
    """m kept away from its own edge by BODY_INSET. The smoothing thins bands of detail up to 2 % of the size wide;
    at the outline of an arm or a leg (skin against the background, against cloth) those bands hold the edge itself,
    and thinning them there softened the body's outline. The rim left out is where the skin turns away from the
    camera."""
    r_ = _roi(m, 2)
    if r_ is None:
        return m
    y0, y1, x0, x1 = r_
    re_ = max(2, int(round(BODY_INSET * ref)))
    roi = m[y0:y1, x0:x1]
    core = cv2.erode((roi > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * re_ + 1, 2 * re_ + 1)),
                     borderType=cv2.BORDER_CONSTANT, borderValue=1)
    soft = np.clip(cv2.GaussianBlur(core.astype(np.float32), (0, 0), max(1.0, 0.5 * re_)) * 1.25, 0, 1)
    out = np.zeros_like(m)
    out[y0:y1, x0:x1] = np.minimum(roi, soft)
    return out


def body_hold(Y, Cb, Cr, mY, ref: float) -> Optional[np.ndarray]:
    """What on the body is not skin texture and stays as it is under the smoothing (0..1 at Y's size): straps,
    chains, cords and hair lying on the skin, lace, glints (thin, far darker or brighter than the skin, or of
    another colour); moles and other compact dark marks; ink and paint (another hue); hard edges."""
    hY, wY = Y.shape
    out = None
    th_ = _things(Y, mY, ref, Cb, Cr)
    if th_ is not None:
        out = th_
    hd_ = _hold_maps(Y, None, None, mY, ref, None, 1.0)[0]
    if hd_ is not None:
        out = hd_ if out is None else np.maximum(out, hd_)
    cbY = Cb if Cb.shape == Y.shape else cv2.resize(Cb, (wY, hY), interpolation=cv2.INTER_LINEAR)
    crY = Cr if Cr.shape == Y.shape else cv2.resize(Cr, (wY, hY), interpolation=cv2.INTER_LINEAR)
    pr_ = DT.protect(Y, cbY, crY, mY, ref)
    out = pr_ if out is None else np.maximum(out, pr_)
    return out


BODY_PIECE = True          # the body smoothing is made on the area's own piece of the planes, with room for the widest
                           # of its filters round it: the same numbers. False: on the whole planes (1.23's first
                           # build: a second of a thread for each person on each frame of a 4K export, j2796)


def _body_window(mY: np.ndarray, shape_c, pad: int, full_area: Optional[float] = None):
    """The piece of the planes the body smoothing needs: (y0, y1, x0, x1) on the luma plane, on the chroma planes'
    own lines. None: nearly the whole plane, or planes whose sizes do not divide."""
    hY, wY = mY.shape
    hC, wC = shape_c
    if hC < 1 or wC < 1 or hY % hC or wY % wC:
        return None
    fy, fx = hY // hC, wY // wC
    r_ = _roi(mY, pad)
    if r_ is None:
        return None
    y0, y1, x0, x1 = r_
    y0, x0 = y0 // fy * fy, x0 // fx * fx
    y1, x1 = min(hY, -(-y1 // fy) * fy), min(wY, -(-x1 // fx) * fx)
    if (y1 - y0) * (x1 - x0) > 0.85 * (full_area if full_area else hY * wY):    # (full_area: the whole picture's, on a person's piece of it)
        return None
    return y0, y1, x0, x1


def _body_smooth(Y, Cb, Cr, mY, job, y_per_src: float, cs: float, src: Optional[dict] = None):
    """The skin smoothing of the face (skin.smooth_channel: the texture's bands thinned, nothing wider than a few
    pores changed, the picture's grain given back) on the body's area mY, its bands following the body's size.
    Light and shade, the body's outline and whatever lies on the skin are wider than the bands or held (body_hold).
    job.body_keep (결 보존) gives the finest band (pores, fine hair) back by that share.

    Every filter of it looks no further than a tenth of the body's size from the area, so it is made on the area's
    own piece of the planes (_body_window) and laid back: an arm in a 4K frame is a twentieth of the plane."""
    hY, wY = Y.shape
    k = float(np.clip(job.v.get("body_skin", 0.0), 0, 1))
    ref = float(job.body["ref"]) * y_per_src
    if k < 1e-4 or ref < 4 or float(mY.max()) < 0.01:
        return Y, Cb, Cr
    win = None
    if BODY_PIECE and mY.shape == Y.shape and Cb.shape == Cr.shape:
        r = int(max(1, round(0.022 * ref)))
        rc = max(1, int(round(r * cs)))
        up = max(hY // max(Cb.shape[0], 1), wY // max(Cb.shape[1], 1), 1)
        # the widest reach of what follows (detect.protect, _things, _hold_maps: a tenth of the size; the bands; the
        # fine band given back; the colour's radius on its own plane; the grain's band), and the one line of a piece
        # a chroma plane enlarged to the luma's size does not have right at the piece's edge
        pad = max(int(0.1 * ref) + 6, 3 * r + 4, int(3 * max(1.0, BODY_FINE * ref)) + 2, (3 * rc + 4) * up, 12) + 2
        fa_ = None
        if getattr(_PLANE, "h", None) and getattr(_PLANE, "w", None):
            fa_ = float(_PLANE.h) * float(_PLANE.w)
        win = _body_window(mY, Cb.shape, pad, fa_)
    if win is None:
        got = _body_smooth_on(Y, Cb, Cr, mY, job, k, ref, cs, src, _ph(hY))       # (_ph: the whole plane's rows also on a person's piece)
        return (Y, Cb, Cr) if got is None else got
    y0, y1, x0, x1 = win
    fy, fx = hY // Cb.shape[0], wY // Cb.shape[1]
    yw = (slice(y0, y1), slice(x0, x1))
    cw = (slice(y0 // fy, y1 // fy), slice(x0 // fx, x1 // fx))
    piece = was = None
    if src is not None and src["Y"].shape == Y.shape:
        # the piece's own views: what is added to dY is added to the plane itself
        piece = {n: src[n][yw] for n in ("Y", "dY", "Jy", "Jcb", "Jcr")}
        was = piece["Y"]
    got = _body_smooth_on(np.ascontiguousarray(Y[yw]), np.ascontiguousarray(Cb[cw]), np.ascontiguousarray(Cr[cw]),
                          np.ascontiguousarray(mY[yw]), job, k, ref, cs, piece, _ph(hY))
    if got is None:
        return Y, Cb, Cr
    Y, Cb, Cr = Y.copy(), Cb.copy(), Cr.copy()
    Y[yw], Cb[cw], Cr[cw] = got
    if piece is not None and piece["Y"] is not was:
        sy_ = src["Y"].copy()               # (a new plane, as before: the one handed in stays as it was)
        sy_[yw] = piece["Y"]
        src["Y"] = sy_
    return Y, Cb, Cr


def _body_smooth_on(Y, Cb, Cr, mY, job, k: float, ref: float, cs: float, src: Optional[dict], rows: int):
    """_body_smooth on the planes given (whole, or the area's piece of them; rows: the whole luma plane's height).
    None: nothing to do."""
    hY, wY = Y.shape
    hC, wC = Cb.shape
    if BODY_HOLD:
        hold = body_hold(Y, Cb, Cr, mY, ref)
        if hold is not None:
            mY = mY * (1.0 - np.clip(hold, 0, 1))
    # away from the skin's own edge and from what is held: the bands (and the colour smoothing's radius) reach that far
    mY = body_inner(mY, ref)
    if float(mY.max()) < 0.01:
        return None
    mC = mY if (hC, wC) == (hY, wY) else cv2.resize(mY, (wC, hC), interpolation=cv2.INTER_AREA)
    r = int(max(1, round(0.022 * ref)))
    if hasattr(SK, "_TLS"):
        SK._TLS.wf = float(ref)
        SK._TLS.sq = 1.0
        SK._TLS.shape = None
        SK._TLS.rim = None
        SK._TLS.pitm = None
    sig_f = max(1.0, BODY_FINE * ref)
    keep = float(np.clip(getattr(job, "body_keep", 0.6), 0, 1))

    def smooth(P):
        P1 = SK.smooth_channel(P, mY, k, keep, r, relative=True)
        if GRAIN_KEEP:
            P1 = _keep_fine(P, P1, mY, rows)
        if keep > 1e-3:
            d_ = P - P1                                   # what was taken: its finest part comes back
            r_ = _roi(mY, int(3 * sig_f) + 2)
            if r_ is not None:
                y0, y1, x0, x1 = r_
                dd = d_[y0:y1, x0:x1]
                P1 = P1.copy()
                P1[y0:y1, x0:x1] += keep * (dd - cv2.GaussianBlur(dd, (0, 0), sig_f))
        return P1
    if src is not None and src["Y"].shape == Y.shape:
        Ys0 = src["Y"]
        Ys1 = smooth(Ys0)
        dS = Ys1 - Ys0
        src["Y"] = Ys1
        src["dY"] += dS
        Y = Y + src["Jy"] * dS
        if Cb.shape == dS.shape:
            Cb = Cb + src["Jcb"] * dS
            Cr = Cr + src["Jcr"] * dS
    else:
        Y = smooth(Y)
    rc = max(1, int(round(r * cs)))
    Cb = SK.smooth_channel(Cb, mC, k * SKIN_CHROMA, 0.0, rc, eps=0.0004)
    Cr = SK.smooth_channel(Cr, mC, k * SKIN_CHROMA, 0.0, rc, eps=0.0004)
    return Y, Cb, Cr


def _target_chroma(rgb, hue_deg: float = 0.0):
    r, g, b = rgb
    y = _K[0] * r + _K[1] * g + _K[2] * b
    cb, cr = (b - y) / 1.8556, (r - y) / 1.5748
    a = np.radians(hue_deg)
    return cb * np.cos(a) - cr * np.sin(a), cb * np.sin(a) + cr * np.cos(a)


def _grain(shape, size_px: float, seed: int) -> np.ndarray:
    h, w = shape
    s = max(0.5, size_px)
    gh, gw = max(2, int(np.ceil(h / s)) + 2), max(2, int(np.ceil(w / s)) + 2)
    rng = np.random.default_rng(seed)
    n = rng.standard_normal((gh, gw)).astype(np.float32)
    if s > 1.01:
        n = cv2.resize(n, (int(round(gw * s)), int(round(gh * s))), interpolation=cv2.INTER_CUBIC)[:h, :w]
        n /= max(float(n.std()), 1e-6)
    else:
        n = n[:h, :w]
    if n.shape != (h, w):
        n = cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR)
    return n


# --------------------------------------------------------------------------- the last pass (2611 IWALY, user 2026-11-23: "콧구멍, 코라인, 볼록잡티, 점, 팔라인, 자갈턱 무조건 해결")
# After every stage: what the user does not want changed is given back from the picture as it came in, whatever stage changed it.
FINAL_NOSE = 1.0           # 0..1: the nose (its bridge, side walls, wings and nostrils) keeps its shape: the change of every stage there wider than the skin's
                           # texture (FINAL_NOSE_SIG of the face width) is taken back; the texture's thinning stays
FINAL_NOSE_WING = 0.34     # the wings' outer points pushed out by this share of the nose base's width
FINAL_NOSE_PAD = 0.018     # the nose's area grown by this share of the face width (soft over the same)
FINAL_NOSE_SIG = 0.022
FINAL_NOSE_HF = 0.05      # of the change finer than FINAL_NOSE_SIG, the part beyond this (display luma) is taken back too: an edge of the
                           # nose (a wing's crease) the retouch smoothed comes back whole, so no light seam is left beside it (c029 f4)
FINAL_MOLE = 1.0           # 0..1: small dark round spots that are not redder than the skin round them (moles), found on the picture as it came in, are given back
FINAL_MOLE_DEPTH = (0.09, 0.14)   # a candidate from the first, kept when its darkest point is past the second (relative to the skin round it)
FINAL_MOLE_RED = 0.012     # its median Cr over the skin round it at most this (redder: a pimple's mark, which goes)
FINAL_MOLE_AGREE = 2.0     # > 0: a mole is one through the shot. Each frame's detection carries what it takes for moles ("mole", asked
                           # FINAL_MOLE_VOTE of the depth), steadied with the other score maps (what the frames beside lack is taken down); the
                           # frame's own moles are kept as far as that map agrees (x this, clipped). 12/13 LNGSHOT BEEP c038, the user: "f58에서
                           # 흉터 하나가 나오는": a spot beside the marked one was cleaned on f56, f57, f59 and f60 and given back as a mole on f58
                           # alone (9.5 levels deep there against 0.5..1.4). 0/None: each frame decides alone, as before.
FINAL_MOLE_VOTE = 0.6      # x FINAL_MOLE_DEPTH: the depth the detection's own picture (smaller, 8 bit) asks of a mole for its say
FINAL_MOLE_ALONE = 0.06    # of the face width: at most one other candidate this near (pits of rough skin come many together)
FINAL_MOLE_SIZE = 0.03
FINAL_MOLE_K = None        # (11/29) of the face width: the black top-hat's size the moles are measured with (None = FINAL_MOLE_SIZE). A mole wider than it measures
                           # shallower than it is: c038 f9's, 0.04 of the face wide, 0.18 at 0.03 and 0.31 at 0.045, a pimple's mark of 0.025 0.20 and 0.21
FINAL_MOLE_CAP = None      # (11/29, LNGSHOT 1100AM: the user took c038 f9's mole beside the mouth from 28 levels deep to 19 and kept it, and took pimples' marks the
                           # mole model takes for moles, c038 f56 17 -> 7, f13 23 -> 8, off whole) a mole found on the picture as it came in is not given back whole: what
                           # every stage together lightened it by is softly capped at about this (display luma, c tanh(d / c)), its colour given back in the share
                           # the cap took back. None = given back whole (as before)
FINAL_BUMP = 0.0           # 0..1: a raised spot (a small bright top with a dark side) on the face's skin is filled from the skin round it
FINAL_BUMP_SIZE = 0.035    # of the face width: the largest bump
FINAL_BUMP_LIGHT = (0.045, 0.065)    # relative brightness of its top over the skin round it (candidate, kept)
FINAL_BUMP_TOP = 0.028     # of the face width: the largest bright top
FINAL_BUMP_SHADE = 0.03    # its darker side: at least this much darker than the skin round it (relative), within the top's size
FINAL_BUMP_ALONE = 0.025
FINAL_BUMP_BUSY = 0.38      # share of a ring round it that may hold other light or dark marks
FINAL_BUMP_MAXLIGHT = 0.30         # brighter than this: a glint, left
FINAL_LONG = 0.0           # 0..1: long straight thin dark lines (an arm's outline, hair strands, a strap's shadow) inside an armpit zone or on the body's skin are given back in full
FINAL_LONG_SPAN = 0.30
FINAL_LONG_ELONG = 4.0
FINAL_LONG_THR = 0.025
FINAL_NASO = 0.0           # 0..1: the nasolabial folds (팔자주름) and the shade at the mouth's corners: in a zone made from the landmarks alone (the nose wing to the mouth's
                           # corner and on below it, FINAL_NASO_W of the face width wide), what is darker than its surroundings at the fold's scale (FINAL_NASO_BAND) is lifted;
                           # hair strands (far darker, thin) and the nose / the lips are left. Works where the skin mask or the fold finder missed the fold (a turned, tilted, blurred face)
FINAL_NASO_W = 0.10
FINAL_NASO_SKIN = float(__import__('os').environ.get('IWALY_FINAL_NASO_SKIN', '1'))   # 0..1: the last pass's fold work only where the skin mask is skin (0 = the zone from the landmarks alone, as before)
FINAL_NASO_DEEP = (0.13, 0.20)   # see _final_naso
FINAL_NASO_NOSE_GAP = 0.04  # of the face width: the zone stays this far from the nose (soft)
FINAL_NASO_BAND = (0.004, 0.06)
FINAL_NASO_EDGE = 0.10     # of the face width: the zone stays this far inside the landmarks' outline of the face
FINAL_NASO_MAXDARK = 0.18  # darker than this (relative to the local level) at the fine scale: a strand or a feature, left
FINAL_CHIN = 0.0           # 0..1: a pebbled chin: the pits and bumps between FINAL_CHIN_BAND of the face width taken out on the chin (the broad shape and the finest texture stay)
FINAL_CHIN_BAND = (0.006, 0.035)
FINAL_CHIN_LIGHT = 0.015     # see _final_chin (None: both sides alike)
FINAL_CHIN_LIGHT_MAX = 0.03


def _nose_points_ok(L: np.ndarray, wf: float) -> np.ndarray:
    """bool per landmark index: the nose's points (27..35) and the inner eye corners (39, 42) that lie where a nose's would (near the nose tip, 30): on a turned
    face the far side's points are put anywhere (c001 f92: the nose base points under the far eye)"""
    ok = np.zeros(len(L), bool)
    t = L[30]
    for i in range(27, 36):
        ok[i] = float(np.linalg.norm(L[i] - t)) <= 0.30 * wf
    for i in (39, 42):
        ok[i] = float(np.linalg.norm(L[i] - t)) <= 0.45 * wf
    return ok


# (1.27, LNGSHOT BEEP BEEP 11/27, the user: "코 뾰루지" in the list of what is to go) a pimple on the nose stayed: the blemish stage fills a red spot there
# as anywhere on the skin, and the nose's give-back above (FINAL_NOSE) then took the fill back whole (the colour all of it, the light all but the finest),
# as it takes back whatever a stage does to the nose. A red spot the blemish stage filled (detect's "red": compact, redder than the skin round it both
# ways; the folds from the wings are not looked at) is now left out of the give-back, with the reach of its fill; inside the nostrils' own area nothing
# is left out (a nostril's dark red inside is the nose's, and stays). Dark spots on the nose stay as they were (a nostril, a shade and a mole look alike
# there). 0 = as before 1.27.
NOSE_PIMPLE = 1.0


# (12/12, test001 against beep_c087_crease f34) the skin smoothing's light-edge keeping is released (skin.FS_EDGE_NOSE) only round the nostrils:
# the lit rim under the openings, the base of the wings and the strip below them, an ellipse of these radii (of the nostrils' span) about the
# nostrils' centre, soft. The bridge and the tip are not in it: a cast shadow crossing them keeps its edge as anywhere on the face. The edges
# in this area are the nose's own (known from the landmarks), which no strength of the edge can tell from a cast shadow's. None = the whole
# nose hold, as the first form
NOSE_RIM = (0.85, 0.50)


def _nose_rim(lm: Optional[np.ndarray], shape, scale: float, wf: float) -> Optional[np.ndarray]:
    """0..1: the area round the nostrils where the skin smoothing may take the bump-sized bands at a light edge. lm: (68, 2+) of the source."""
    try:
        if NOSE_RIM is None or lm is None or not np.isfinite(lm[27:36, :2]).all():
            return None
        L = np.asarray(lm[:, :2], np.float64) * float(scale)
        ns = L[31:36]
        nw = float(np.hypot(*(ns[-1] - ns[0])))
        if nw < 2:
            return None
        up = L[27] - L[33]
        up = up / max(float(np.hypot(*up)), 1e-6)
        c = ns.mean(0) - up * 0.05 * nw
        ang = float(np.degrees(np.arctan2(ns[-1][1] - ns[0][1], ns[-1][0] - ns[0][0])))
        m = np.zeros(shape, np.uint8)
        cv2.ellipse(m, (int(round(c[0])), int(round(c[1]))), (max(1, int(round(nw * NOSE_RIM[0]))), max(1, int(round(nw * NOSE_RIM[1])))),
                    ang, 0, 360, 255, -1)
        return cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), max(0.8, 0.012 * wf))
    except Exception:
        return None


def _nostril_zone(L: np.ndarray, shape, wf: float) -> Optional[np.ndarray]:
    """0..1: the nostrils' own area (the ellipse skin._features_mask leaves out, grown by 0.02 of the face width, soft). L: (68, 2) px of shape."""
    try:
        ns = np.asarray(L[31:36], np.float64)
        if not np.isfinite(ns).all() or not np.isfinite(L[[27, 33]]).all():
            return None
        nw = float(np.hypot(*(ns[-1] - ns[0])))
        if nw < 2:
            return None
        up = np.asarray(L[27], np.float64) - np.asarray(L[33], np.float64)
        up = up / max(float(np.hypot(*up)), 1e-6)
        c = ns.mean(0) + up * 0.08 * nw
        ang = float(np.degrees(np.arctan2(ns[-1][1] - ns[0][1], ns[-1][0] - ns[0][0])))
        g = 0.02 * wf
        m = np.zeros(shape, np.uint8)
        cv2.ellipse(m, (int(round(c[0])), int(round(c[1]))), (max(1, int(round(nw * SK.NOSTRIL_RX + g))), max(1, int(round(nw * SK.NOSTRIL_RY + g)))),
                    ang, 0, 360, 255, -1)
        return cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), max(0.8, 0.008 * wf))
    except Exception:
        return None


NOSE_SHADE = None   # (11/29 night, client's PDF on c047 01:44~01:45 "코에 음영진 부분도 살짝 피부 톤 맞게 자연스럽게 펴주세요": the side wall of the nose turned
                    # from the sun stood darker than its bridge and the cheek beside it; the engine keeps the nose's shape (FINAL_NOSE), so nothing evened
                    # it) (k, size, sigma, min_face): after the last pass, on the nose's bridge and side walls (_nose_wall: from below the eyes' inner
                    # corners down to above the wings, which with the nostrils, the crease by the cheek and the shade under the tip stay as they are), the
                    # broad shade (the light round it closed over shades narrower than `size` of the face width, less the light there, smoothed by
                    # `sigma` of the face width) lifted by k, and its colour moved by k towards that of the lit skin round it. Shades wider than `size`
                    # (a cap's shadow over the eyes) and the nose's fine lines stay. Only faces at least `min_face` of the picture's height wide. None = off.


def _nose_wall(L: np.ndarray, shape, wf: float) -> Optional[np.ndarray]:
    """0..1 (NOSE_SHADE): the nose's bridge and side walls, from a little below the top of the bridge (landmark 28) and half-way out to the eyes'
    inner corners, down to 0.15 of the face width above the nose's base (none from 0.07 above it: the tip's underside, the wings, the nostrils
    and the shade under the tip out), soft over 0.02 of the face width. L: (68, 2) px of shape."""
    if L is None or len(L) < 48 or not np.isfinite(L[[27, 28, 29, 30, 31, 32, 33, 34, 35, 39, 42]]).all():
        return None
    L = np.asarray(L, np.float64)
    u = L[33] - L[27]
    nu = float(np.hypot(*u))
    if nu < 2:
        return None
    u = u / nu
    P = np.vstack([L[28:31], L[28] + 0.5 * (L[39] - L[28]), L[28] + 0.5 * (L[42] - L[28]), L[31:36]])
    pad = max(2, int(round(0.012 * wf)))
    sm = max(1.0, 0.02 * wf)
    x0, y0 = int(max(0, P[:, 0].min() - 3 * pad - 3 * sm)), int(max(0, P[:, 1].min() - 3 * pad - 3 * sm))
    x1, y1 = int(min(shape[1], P[:, 0].max() + 3 * pad + 3 * sm)), int(min(shape[0], P[:, 1].max() + 3 * pad + 3 * sm))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(P - [x0, y0]).astype(np.int32)), 255)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))
    m = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), sm)      # soft: no edge to the lift
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    tb = (xx - L[33, 0]) * u[0] + (yy - L[33, 1]) * u[1]                # along the nose, from its base (+ below)
    tt = (xx - L[28, 0]) * u[0] + (yy - L[28, 1]) * u[1]                # from landmark 28 (- above)
    f = (1.0 - _ss(-0.15 * wf, -0.07 * wf, tb)) * _ss(-0.01 * wf, 0.04 * wf, tt)
    out = np.zeros(shape, np.float32)
    out[y0:y1, x0:x1] = np.clip(m * f, 0, 1).astype(np.float32)
    return out


def _nose_shade_pass(Y, Cb, Cr, rf, y_per_src):
    """(NOSE_SHADE) Y, Cb, Cr with each face's nose shade lifted (see NOSE_SHADE)"""
    if NOSE_SHADE is None:
        return Y, Cb, Cr
    k, size, sig = (float(x_) for x_ in NOSE_SHADE[:3])
    mf = float(NOSE_SHADE[3]) if len(NOSE_SHADE) > 3 else 0.0
    if k <= 1e-4:
        return Y, Cb, Cr
    hY, wY = Y.shape[:2]
    hC, wC = Cb.shape[:2]
    for job in rf.jobs:
        try:
            if job.face is None or job.wf_src <= 0:
                continue
            wf = job.wf_src * y_per_src
            if wf < mf * hY:
                continue
            lmY = np.asarray(job.face, np.float32)[:, :2] * y_per_src
            w = _nose_wall(lmY, (hY, wY), wf)
            if w is None:
                continue
            s = max(1.0, sig * wf)
            kz = max(3, int(round(size * wf)) | 1)
            r = _roi(w, kz + int(3 * s) + 4)
            if r is None:
                continue
            y0, y1, x0, x1 = r
            yc = Y[y0:y1, x0:x1].astype(np.float32)
            yb = cv2.GaussianBlur(yc, (0, 0), max(0.8, 0.25 * s))            # the grain out
            cl = cv2.morphologyEx(yb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kz, kz)))
            sh = cv2.GaussianBlur(np.maximum(cl - yb, 0.0), (0, 0), s)       # broad: a fine line is lifted by a part of its depth only
            wq = w[y0:y1, x0:x1]
            Y = Y.astype(np.float32, copy=True)
            Y[y0:y1, x0:x1] = yc + k * wq * sh
            # the colour: towards the lit skin's round it (the colour weighed by how little shade there is), by k where there is shade
            c0, c1 = int(y0 * hC / hY), min(hC, int(np.ceil(y1 * hC / hY)))
            d0, d1 = int(x0 * wC / wY), min(wC, int(np.ceil(x1 * wC / wY)))
            if c1 - c0 < 3 or d1 - d0 < 3:
                continue
            shc = cv2.resize(sh, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
            wc = cv2.resize(wq, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
            sc = max(1.0, s * (d1 - d0) / max(1, x1 - x0))
            lit = 1.0 - _ss(0.0, 0.03, shc).astype(np.float32)
            gs = max(1.0, 0.5 * size * wf * (d1 - d0) / max(1, x1 - x0))
            den = cv2.GaussianBlur(lit, (0, 0), gs) + 1e-4
            sel = (k * wc * _ss(0.0, 0.04, shc)).astype(np.float32)
            out = []
            for P in (Cb, Cr):
                pc = P[c0:c1, d0:d1].astype(np.float32)
                pb = cv2.GaussianBlur(pc, (0, 0), sc)
                ref = cv2.GaussianBlur(pb * lit, (0, 0), gs) / den
                Pn = P.astype(np.float32, copy=True)
                Pn[c0:c1, d0:d1] = pc + sel * (ref - pb)
                out.append(Pn)
            Cb, Cr = out
        except Exception:
            import traceback
            traceback.print_exc()
    return Y, Cb, Cr


def _nose_give_back(Y: np.ndarray, Y0: np.ndarray, w: np.ndarray, s: float) -> np.ndarray:
    """Y less w times the change wider than the texture (blur of sigma s) and the part of the finer change beyond FINAL_NOSE_HF."""
    d = Y - Y0
    lp = cv2.GaussianBlur(d, (0, 0), s)
    hf = d - lp
    t = float(FINAL_NOSE_HF)
    back = lp + (hf - np.clip(hf, -t, t)) if t >= 0 else lp
    return Y - w * back


def _nose_area(lm: np.ndarray, shape, wf: float, wing: Optional[float] = None, pad: Optional[float] = None) -> Optional[np.ndarray]:
    """0..1: the nose with its side walls (inner eye corners to the wings), its wings and nostrils, grown by FINAL_NOSE_PAD (lm in px of shape)."""
    if lm is None or lm.shape[0] < 48 or not np.isfinite(lm[[27, 28, 29, 30, 31, 32, 33, 34, 35, 39, 42], :2]).all():
        return None
    L = np.asarray(lm[:, :2], np.float64)
    ok = _nose_points_ok(L, wf)
    pts = [L[[i for i in range(27, 36) if ok[i]]]] + [L[[i for i in (39, 42) if ok[i]]]]
    base = [i for i in (31, 32, 33, 34, 35) if ok[i]]
    if len(base) >= 2:
        c = L[base].mean(0)
        bw = max(float(np.linalg.norm(L[base[-1]] - L[base[0]])), 0.12 * wf)
        for i in (31, 35):
            if ok[i]:
                d = L[i] - c
                n = float(np.linalg.norm(d))
                if n > 1e-6:
                    pts.append((L[i] + d / n * (FINAL_NOSE_WING if wing is None else float(wing)) * bw)[None])
        # the nostrils' lower rim: a little below the base
        dn = c - L[27] if ok[27] else c - L[30]
        nd = float(np.linalg.norm(dn))
        if nd > 1e-6:
            pts.append((L[base] + dn / nd * 0.12 * bw))
    P = np.vstack([p_ for p_ in pts if len(p_)])
    if len(P) < 3:
        return None
    pad = max(2, int(round((FINAL_NOSE_PAD if pad is None else float(pad)) * wf)))
    x0, y0 = int(max(0, P[:, 0].min() - 3 * pad)), int(max(0, P[:, 1].min() - 3 * pad))
    x1, y1 = int(min(shape[1], P[:, 0].max() + 3 * pad)), int(min(shape[0], P[:, 1].max() + 3 * pad))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(P - [x0, y0]).astype(np.int32)), 255)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))
    out = np.zeros(shape, np.float32)
    out[y0:y1, x0:x1] = np.clip(cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.6 * pad)), 0, 1)
    return out


def _feature_holes(lm: np.ndarray, shape, wf: float) -> np.ndarray:
    """bool: the eyes, brows, lips and nostrils (their landmarks' hulls) grown by 0.03 face widths: not skin spots."""
    m = np.zeros(shape, np.uint8)
    e = np.zeros(shape, np.uint8)
    L = np.round(np.asarray(lm)[:, :2]).astype(np.int32)
    for idx in (range(48, 60), range(17, 22), range(22, 27), range(31, 36)):
        cv2.fillConvexPoly(m, cv2.convexHull(L[list(idx)]), 255)
    for idx in (range(36, 42), range(42, 48)):
        cv2.fillConvexPoly(e, cv2.convexHull(L[list(idx)]), 255)
    k = max(3, int(0.06 * wf) | 1)
    ke = max(3, int(0.16 * wf) | 1)          # the eyes with their lashes, lids and catchlights
    return (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0) | (cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke, ke))) > 0)


FOLD_YAW = (0.7, 0.85)        # (lo, hi) or None (off). 2611 IWALY INT_c002 f38..f45 (11/24, user: 코끝 하이라이트 깜빡, 입술 위 보정): a face turned away (towards a profile) has its fold and
                      # mouth landmarks squeezed and wrong from frame to frame; the fold stages and the raised-spot fill flickered on and off there. Their strength falls from 1 at a
                      # turn of `lo` to 0 at `hi` (the turn: |left - right| / (left + right) of the nose tip's distances to the face's outline at the nose's height)
FINAL_WHITE = 0.0       # 0..1: tiny light dots (whiteheads, milia) on the face's skin filled from the skin round them (INT_c005 f82, 11/24). 0 = off
FINAL_WHITE_K = 0.009   # of the face width: the dot's size scale (top-hat)
FINAL_WHITE_THR = 0.025 # brighter than the local level by this share
FINAL_WHITE_BUSY = 0.06 # share of the window round a dot that may light up too (more: hair, texture, a glint row: left)
FINAL_BUMP_NOSE = 0.0   # 0..1: the raised-spot fill kept off the nose (its bridge's highlight is no bump; ENDING: it blinked). 0 = as before
BUMP_NOSTRIL = 0.16      # (1.27.1) of the face width: the nostrils' hull grown by this is no ground of the bump fill (0 = off)
BUMP_LIFT_CAP = 0.02     # (1.27.1) most the bump fill lightens a point, softly (luma 0..1; None = no cap)
BLEMISH_JAW_BAND = (0.16, 0.30)  # of the face width under the jaw line: the dark spots held there (the jaw's cast shadow), fading out
BLEMISH_JAW_HOLD = True  # (1.27.1, c024 f3 p2) the dark spots of the blemish removal kept off the strip of neck the jaw shades (under_jaw_hold)
# (1.26.2, 2611 LNGSHOT QA 11/26, 4K 1:1: 046 t12 and 054 t18 a beanie's knit right above the brows, 054 t18 the cheek's outline against the hair,
# 021 t13 and 046 t12 the jaw's edge: with 요철 at 100 the raised-spot fill took the knit's ridges and the light side of an outline for bumps; it looked
# inside the face's outline from the landmarks (the hull of the jaw and the brows) as well as the skin mask) the raised spots are looked for on the skin
# mask only, FINAL_BUMP_EDGE of the face width inside its edge (a bump's whole size on skin: an outline, a hat's edge, hair over the skin and the
# features' holes are edges). None: inside the skin mask or the landmarks' outline, as before.
FINAL_BUMP_EDGE = 0.03
FINAL_BUMP_LIPS = 0.1   # of the face width (0 = off, as before): how far round the lips the raised-spot fill stays off (the mouth's corner and the lip's highlight are no bumps)


def face_turn(lm) -> float:
    """0 (frontal) .. 1 (profile): the nose tip's distances to the outline points 2 and 14 (68-point landmarks), |a - b| / (a + b). 0 when the points are missing."""
    try:
        L = np.asarray(lm, np.float64)[:, :2]
        if L.shape[0] < 68 or not np.isfinite(L[[2, 14, 30]]).all():
            return 0.0
        a, b = float(np.hypot(*(L[30] - L[2]))), float(np.hypot(*(L[30] - L[14])))
        return abs(a - b) / max(a + b, 1e-6)
    except Exception:
        return 0.0


def yaw_gate(lm, turn: Optional[float] = None) -> float:
    """1 .. 0 with the face's turn (FOLD_YAW; turn: the turn held steady over frames, Job.turn), 1 when off"""
    if FOLD_YAW is None or lm is None:
        return 1.0
    if __import__("os").environ.get("IWALY_YAW_LOG"):
        print("face_turn", round(face_turn(lm), 3), flush=True)
    lo, hi = float(FOLD_YAW[0]), float(FOLD_YAW[1])
    tu = face_turn(lm) if turn is None else float(turn)
    return float(1.0 - np.clip((tu - lo) / max(hi - lo, 1e-3), 0.0, 1.0))


def _alone(cen: np.ndarray, ids: list, wf: float, iso: float) -> list:
    """the ids whose centre has at most one other spot candidate (cen[1:]) within iso face widths: rough skin's pits come many together"""
    allc = cen[1:]
    out = []
    for i in ids:
        d = np.hypot(*(allc - cen[i]).T)
        if int((d < iso * wf).sum()) - 1 <= 1:
            out.append(i)
    return out


def _final_moles(Y0: np.ndarray, Cr0: np.ndarray, region: np.ndarray, wf: float, lm: Optional[np.ndarray] = None,
                 depth: Optional[Tuple[float, float]] = None) -> Optional[np.ndarray]:
    """0..1: moles on the picture as it came in (Y0, Cr0 at Y's size), inside region (> 0.5): small, round, alone, FINAL_MOLE_DEPTH darker than the skin round them,
    not redder than it (a pimple's mark is)."""
    dp0, dp1 = FINAL_MOLE_DEPTH if depth is None else depth
    r = _roi(region, int(0.05 * wf) + 6)
    if r is None:
        return None
    y0, y1, x0, x1 = r
    roi = Y0[y0:y1, x0:x1].astype(np.float32)
    rb = cv2.GaussianBlur(roi, (0, 0), 0.8)
    base = cv2.GaussianBlur(roi, (0, 0), max(2.0, 0.03 * wf)) + 0.02
    km = max(3, int(round((FINAL_MOLE_SIZE if FINAL_MOLE_K is None else FINAL_MOLE_K) * wf)) | 1)
    bh = cv2.morphologyEx(rb, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (km, km))) / base
    cand = (bh > dp0) & (region[y0:y1, x0:x1] > 0.5)
    if lm is not None:
        lmr = np.asarray(lm, np.float32)[:, :2] - [x0, y0]
        cand &= ~_feature_holes(lmr, roi.shape, wf)
    n, lab, st, cen = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    cr = Cr0[y0:y1, x0:x1].astype(np.float32)
    crd = cv2.GaussianBlur(cr, (0, 0), 1.2) - cv2.GaussianBlur(cr, (0, 0), max(2.0, 0.03 * wf))
    ok = []
    for i in range(1, n):
        w_, h_, a_ = st[i, 2], st[i, 3], st[i, 4]
        if max(w_, h_) > FINAL_MOLE_SIZE * wf or a_ < 3 or max(w_, h_) > 2.5 * max(1, min(w_, h_)):
            continue
        box, sel = _comp(lab, st, i)
        if float(bh[box][sel].max()) < dp1 or float(np.median(crd[box][sel])) > FINAL_MOLE_RED:
            continue
        ok.append(i)
    keep = _alone(cen, ok, wf, FINAL_MOLE_ALONE)
    if not keep:
        return None
    m = np.isin(lab, keep).astype(np.uint8)
    k = max(3, int(round(0.008 * wf)) | 1)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
    out = np.zeros(Y0.shape, np.float32)
    out[y0:y1, x0:x1] = np.clip(cv2.GaussianBlur(m, (0, 0), max(0.8, 0.003 * wf)) * 1.3, 0, 1)
    return out


def _final_bumps(Y0: np.ndarray, region: np.ndarray, wf: float, lm: Optional[np.ndarray] = None, Ycur: Optional[np.ndarray] = None):
    """(mask 0..1, fill) of raised spots on Y0 inside region (> 0.5): a small top FINAL_BUMP_LIGHT brighter than the skin round it (not a glint), alone, with a darker side
    within its own size. The fill is the skin round it (inpainted). None: none."""
    r = _roi(region, int(FINAL_BUMP_SIZE * wf) + 6)
    if r is None:
        return None
    y0, y1, x0, x1 = r
    roi = Y0[y0:y1, x0:x1].astype(np.float32)
    rb = cv2.GaussianBlur(roi, (0, 0), 0.8)
    base = cv2.GaussianBlur(roi, (0, 0), max(2.0, 0.03 * wf)) + 0.02
    kb = max(3, int(round(FINAL_BUMP_SIZE * wf)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb))
    th = cv2.morphologyEx(rb, cv2.MORPH_TOPHAT, se) / base
    bh = cv2.morphologyEx(rb, cv2.MORPH_BLACKHAT, se) / base
    reg_ = region[y0:y1, x0:x1] > 0.5
    if FINAL_BUMP_EDGE is not None and FINAL_BUMP_EDGE > 1e-4:
        ke_ = max(3, int(round(FINAL_BUMP_EDGE * wf)) * 2 + 1)
        reg_ = cv2.erode(reg_.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke_, ke_))) > 0
    cand = (th > FINAL_BUMP_LIGHT[0]) & reg_
    if lm is not None:
        lmr = np.asarray(lm, np.float32)[:, :2] - [x0, y0]
        cand &= ~_feature_holes(lmr, roi.shape, wf)
        if FINAL_BUMP_LIPS > 0.03 and np.isfinite(lmr[48:60]).all():
            lp_ = np.zeros(roi.shape, np.uint8)
            cv2.fillConvexPoly(lp_, cv2.convexHull(np.round(lmr[48:60]).astype(np.int32)), 255)
            kl_ = max(3, int(FINAL_BUMP_LIPS * wf) | 1)
            cand &= ~(cv2.dilate(lp_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kl_, kl_))) > 0)
    n, lab, st, cen = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    ok = []
    for i in range(1, n):
        w_, h_, a_ = st[i, 2], st[i, 3], st[i, 4]
        if max(w_, h_) > FINAL_BUMP_TOP * wf or a_ < 3:
            continue
        box, sel = _comp(lab, st, i)
        tmax = float(th[box][sel].max())
        if tmax < FINAL_BUMP_LIGHT[1] or tmax > FINAL_BUMP_MAXLIGHT:
            continue
        cx, cy = cen[i]
        rr = int(max(w_, h_)) + 3
        win = bh[max(0, int(cy) - rr):int(cy) + rr + 1, max(0, int(cx) - rr):int(cx) + rr + 1]
        if win.size == 0 or float(win.max()) < FINAL_BUMP_SHADE:
            continue
        # calm skin round it (hair, lashes, a hand's edge are busy): few other light or dark marks in a ring of three times its size
        R = 3 * rr
        ring_t = th[max(0, int(cy) - R):int(cy) + R + 1, max(0, int(cx) - R):int(cx) + R + 1]
        ring_b = bh[max(0, int(cy) - R):int(cy) + R + 1, max(0, int(cx) - R):int(cx) + R + 1]
        busy = float(((ring_t > 0.5 * FINAL_BUMP_LIGHT[0]) | (ring_b > 0.5 * FINAL_BUMP_LIGHT[0])).mean())
        if busy > FINAL_BUMP_BUSY:
            continue
        ok.append(i)
    keep = _alone(cen, ok, wf, FINAL_BUMP_ALONE)
    if not keep:
        return None
    m = np.isin(lab, keep).astype(np.uint8)
    k = max(3, int(round(0.4 * FINAL_BUMP_SIZE * wf)) | 1)
    # the bump's own shade (its darker side) next to the top goes with it
    near = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    m = np.maximum(m, (near > 0) & (bh > 0.4 * FINAL_BUMP_SHADE)).astype(np.uint8)
    md = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, k // 2 | 1), max(3, k // 2 | 1))))
    src_ = roi if Ycur is None else Ycur[y0:y1, x0:x1].astype(np.float32)      # filled from the picture as it is now (the skin round it is retouched)
    fill = cv2.inpaint(np.clip(src_ * 65535.0, 0, 65535).astype(np.uint16), md, max(3, k), cv2.INPAINT_TELEA).astype(np.float32) / 65535.0
    ms = np.clip(cv2.GaussianBlur(md.astype(np.float32), (0, 0), max(0.8, 0.2 * k)) * 1.4, 0, 1)
    M_ = np.zeros(Y0.shape, np.float32)
    F_ = (Y0 if Ycur is None else Ycur).astype(np.float32, copy=True)
    M_[y0:y1, x0:x1] = ms
    F_[y0:y1, x0:x1] = fill
    return M_, F_


def _final_whiteheads(Y0: np.ndarray, region: np.ndarray, wf: float, lm: np.ndarray, shape):
    """(mask 0..1, None) of tiny light dots (whiteheads, milia; INT_c005 f82) on Y0 inside region: a small top-hat (FINAL_WHITE_K of the face width) above FINAL_WHITE_THR of
    the local level, a few pixels across, off the nose, the eyes, the brows and the lips."""
    r = _roi(region, int(0.05 * wf) + 6)
    if r is None:
        return None
    y0, y1, x0, x1 = r
    roi = Y0[y0:y1, x0:x1].astype(np.float32)
    kb = max(5, int(round(FINAL_WHITE_K * wf)) | 1)
    rb = cv2.GaussianBlur(roi, (0, 0), 0.7)
    base = cv2.GaussianBlur(roi, (0, 0), max(4.0, 0.015 * wf)) + 0.02
    th = cv2.morphologyEx(rb, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb))) / base
    reg = region[y0:y1, x0:x1] > 0.5
    reg = cv2.erode(reg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb))) > 0
    lmr = np.asarray(lm, np.float32)[:, :2] - [x0, y0]
    reg &= ~_feature_holes(lmr, roi.shape, wf)
    if np.isfinite(lmr[48:60]).all():
        lp_ = np.zeros(roi.shape, np.uint8)
        cv2.fillConvexPoly(lp_, cv2.convexHull(np.round(lmr[48:60]).astype(np.int32)), 255)
        k_ = max(3, int(0.05 * wf) | 1)
        reg &= ~(cv2.dilate(lp_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_, k_))) > 0)
    na_ = _nose_area(np.asarray(lm, np.float32)[:, :2], shape, wf)
    if na_ is not None:
        reg &= ~(na_[y0:y1, x0:x1] > 0.2)
    cand = (th > FINAL_WHITE_THR) & reg
    n, lab, st, cen = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    # alone on calm skin: few other light marks in a window of 6 dot sizes (hair strands over the cheek light up in rows)
    busy = cv2.blur((th > 0.6 * FINAL_WHITE_THR).astype(np.float32), (6 * kb + 1, 6 * kb + 1))
    keep = [i for i in range(1, n) if st[i, 4] <= kb * kb // 2 and max(st[i, 2], st[i, 3]) <= kb
            and busy[int(cen[i][1]), int(cen[i][0])] < FINAL_WHITE_BUSY]
    if not keep:
        return None
    m = np.isin(lab, keep).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    ms = np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8) * 1.5, 0, 1)
    M_ = np.zeros(Y0.shape, np.float32)
    M_[y0:y1, x0:x1] = ms
    return M_, None


def _fill_from(Y: np.ndarray, m: np.ndarray, wf: float) -> np.ndarray:
    """Y with the marked dots filled from the skin round them (inpainted)"""
    r = _roi(m, 8)
    out = Y.astype(np.float32, copy=True)
    if r is None:
        return out
    y0, y1, x0, x1 = r
    md = (m[y0:y1, x0:x1] > 0.05).astype(np.uint8)
    fill = cv2.inpaint(np.clip(Y[y0:y1, x0:x1] * 65535.0, 0, 65535).astype(np.uint16), md, 3, cv2.INPAINT_TELEA).astype(np.float32) / 65535.0
    out[y0:y1, x0:x1] = fill
    return out


def _final_long_lines(Y0: np.ndarray, region: np.ndarray, wf: float) -> Optional[np.ndarray]:
    """0..1: long straight thin dark lines of Y0 inside region (> 0.05)."""
    r = _roi(region, int(FINAL_LONG_SPAN * wf) + 8)
    if r is None:
        return None
    y0, y1, x0, x1 = r
    roi = Y0[y0:y1, x0:x1].astype(np.float32)
    w = max(1.5, ARMPIT_W * wf)
    rb = cv2.GaussianBlur(roi, (0, 0), max(0.7, 0.3 * w))
    k = max(3, int(round(3.0 * w)) | 1)
    base = cv2.GaussianBlur(roi, (0, 0), max(2.0, 2.0 * w)) + 0.02
    bh = cv2.morphologyEx(rb, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) / base
    cand = ((bh > FINAL_LONG_THR) & (region[y0:y1, x0:x1] > 0.05)).astype(np.uint8)
    n, lab, st, _c = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros(n, bool)
    span_min = FINAL_LONG_SPAN * wf
    for i in range(1, n):
        if max(st[i, 2], st[i, 3]) < 0.5 * span_min or st[i, 4] < 8:
            continue
        ys, xs = np.nonzero(lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i)
        pts = np.c_[xs, ys].astype(np.float64)
        ev = np.linalg.eigvalsh(np.cov((pts - pts.mean(0)).T))
        length, width = 4.0 * float(np.sqrt(max(ev[1], 1e-9))), 4.0 * float(np.sqrt(max(ev[0], 1e-9)))
        if length >= span_min and length >= FINAL_LONG_ELONG * max(width, 1.0):
            keep[i] = True
    if not keep.any():
        return None
    H = keep[lab].astype(np.uint8)
    kd = max(3, int(round(2.0 * w)) | 1)
    H = cv2.dilate(H, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))).astype(np.float32)
    out = np.zeros(Y0.shape, np.float32)
    out[y0:y1, x0:x1] = np.clip(cv2.GaussianBlur(H, (0, 0), max(1.0, 0.7 * w)) * 1.3, 0, 1)
    return out


def _final_chin(Y: np.ndarray, lm: np.ndarray, skin: np.ndarray, wf: float, k: float, share: float = 0.0) -> np.ndarray:
    """The pits and bumps of a pebbled chin taken out: the band FINAL_CHIN_BAND of the luma, on the chin's zone of the skin. share: of the pebbled
    way (_pebble_share)."""
    w_ = _chin_weight(Y, lm, skin, wf, int(0.1 * wf) + 8, float(k), False, share)
    if w_ is None:
        return Y
    (y0, y1, x0, x1), m, roi = w_
    s0, s1 = max(0.8, FINAL_CHIN_BAND[0] * wf), max(2.0, FINAL_CHIN_BAND[1] * wf)
    band = cv2.GaussianBlur(roi, (0, 0), s0) - cv2.GaussianBlur(roi, (0, 0), s1)
    if FINAL_CHIN_LIGHT is not None:
        # the light side (bumps, a sheen) only up to a scale of FINAL_CHIN_LIGHT of the face width and FINAL_CHIN_LIGHT_MAX deep: the chin's broad
        # highlight is its shape (c010 f0); the pits (the dark side) go whole
        s2 = max(s0 + 0.5, FINAL_CHIN_LIGHT * wf)
        b2 = cv2.GaussianBlur(roi, (0, 0), s0) - cv2.GaussianBlur(roi, (0, 0), s2)
        band = np.where(band > 0, np.clip(np.minimum(band, np.maximum(b2, 0.0)), 0.0, FINAL_CHIN_LIGHT_MAX), band)
    out = Y.astype(np.float32, copy=True)
    if share > 1e-4 and CHIN_PEBBLE_CAP is not None and CHIN_PEBBLE_CAP > 1e-5:
        # (the pebbled way) what is taken from a point is bounded, softly
        cap = float(CHIN_PEBBLE_CAP)
        corr = m * band
        out[y0:y1, x0:x1] = roi - (corr + float(np.clip(share, 0, 1)) * (cap * np.tanh(corr / cap) - corr))
    else:
        out[y0:y1, x0:x1] = roi - m * band
    return out



# (1.27.1, LNGSHOT BEEP BEEP BTv1 review: c030 f7, c034 f10, c044, c087: "턱 주름 보정", the pebbles still there with 자갈턱 넓게 at 100) for a person with
# 자갈턱 넓게, after the chin's own stages the chin's pebbles levelled: the pits filled and the knobs between them taken down to the middle of the skin's
# grey closing and opening (round, CHIN_LEVEL_MORPH of the face width: what is narrower goes, the chin's own roundness and its outline, steps wider
# than that, stay), smoothed (CHIN_LEVEL_SMOOTH), what is finer than the grain (CHIN_LEVEL_FINE) left, capped softly at CHIN_LEVEL_CAP of white.
# (v2 review, c030 f7: the pebbles sit on the chin's lower rim, where the skin mask fades out before the outline: the levelling went by the skin mask
# and left them) the zone is the skin mask and, on a band inside the face's outline (CHIN_LEVEL_RIM of the face width), the face itself.
CHIN_LEVEL_ON = True      # (v2 review, c087 f38, c044 f5, c034 f44, c046 f13: the chin flattened, its colour patchy) the chin's extra levelling off
CHIN_LEVEL_MORPH = 0.07
CHIN_PEBBLE_FINAL = True   # 자갈턱 넓게 also widens the chin's own last stage (_final_chin's pebbled way)
CHIN_LEVEL_SMOOTH = 0.012
CHIN_LEVEL_FINE = 0.004
CHIN_LEVEL_CAP = 0.10
CHIN_LEVEL_KEEP = (0.04, 0.0)     # (off the lower lip, off the outline) of the face width: the levelling reaches the chin's edge
CHIN_LEVEL_RIM = (0.14, 0.0)      # of the face width: the band inside the outline taken as skin, and how far out past the outline (1128 check: 0.015 -> 0, see below)
# (1128 check, c084 f11..25, c030 f10..11 / f45: the levelling worked on the chin's outline itself, the shade under the jaw lifted and the lit rim above it
# taken down by 15 to 30 levels, the place of that following the landmarks from frame to frame: the outline flickered; a fingertip at the chin was
# levelled as well) the levelling fades out over CHIN_LEVEL_EDGE_IN of the face width inside the outline, and the rim is made with the frame's masks
# (CHIN_RIM_MASK: job.masks["chinrim"]) without the hand cover and CHIN_RIM_COVER_MARGIN round it
CHIN_LEVEL_EDGE_IN = 0.03
CHIN_RIM_MASK = True
CHIN_RIM_COVER_MARGIN = 0.035


def _chin_rim(shape, lm: np.ndarray, wf: float) -> Optional[np.ndarray]:
    """0..1: a band along the inside of the face's outline (the jaw, 0..16), CHIN_LEVEL_RIM[0] of the face width deep, CHIN_LEVEL_RIM[1] past it"""
    if lm is None or not np.isfinite(lm[0:27, :2]).all():
        return None
    L = np.round(np.asarray(lm[:27, :2], np.float64)).astype(np.int32)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(L), 255)
    o = max(1, int(round(CHIN_LEVEL_RIM[1] * wf)))
    i = max(1, int(round(CHIN_LEVEL_RIM[0] * wf)))
    out_ = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * o + 1, 2 * o + 1)))
    in_ = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * i + 1, 2 * i + 1)))
    band = ((out_ > 0) & (in_ == 0)).astype(np.float32)
    return cv2.GaussianBlur(band, (0, 0), max(1.0, 0.01 * wf))


def _outline_inner(shape, lm: np.ndarray, wf: float, frac: float, box=None) -> Optional[np.ndarray]:
    """0..1 on box (y0, y1, x0, x1; the whole picture when None): 1 inside the face's outline (landmarks 0..26), fading to nothing at it over about
    2 x frac of the face width (eroded by frac, blurred by half that)."""
    if lm is None or not np.isfinite(lm[0:27, :2]).all():
        return None
    y0, y1, x0, x1 = box if box is not None else (0, shape[0], 0, shape[1])
    e = max(1, int(round(frac * wf)))
    sg = max(1.0, 0.5 * e)
    g = e + int(4 * sg) + 4
    Y0, Y1, X0, X1 = max(0, y0 - g), min(shape[0], y1 + g), max(0, x0 - g), min(shape[1], x1 + g)
    hull = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.round(np.asarray(lm[0:27, :2], np.float64) - [X0, Y0]).astype(np.int32)), 255)
    inner = cv2.erode(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
    inner = cv2.GaussianBlur(inner.astype(np.float32) / 255.0, (0, 0), sg)
    return inner[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]


def _chin_rim_mask(shape, lm: np.ndarray, cover: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """(CHIN_RIM_MASK) the chin level's rim (_chin_rim) without the hand cover and CHIN_RIM_COVER_MARGIN of the face width round it, lm in px of shape."""
    if lm is None or not np.isfinite(lm[0:17, :2]).all():
        return None
    wf = float(np.hypot(*(lm[16, :2] - lm[0, :2])))
    r_ = _chin_rim(shape, lm, wf)
    if r_ is None:
        return None
    if cover is not None and tuple(np.asarray(cover).shape[:2]) == tuple(shape[:2]):
        c = (np.asarray(cover, np.float32) > 0.15).astype(np.uint8)
        if c.any():
            rr = max(1, int(round(CHIN_RIM_COVER_MARGIN * wf)))
            c = cv2.dilate(c, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1)))
            g = cv2.GaussianBlur(c.astype(np.float32), (0, 0), max(1.0, 0.4 * rr))
            r_ = r_ * (1.0 - np.clip(g * 1.25, 0.0, 1.0))
    return r_.astype(np.float32)


def _chin_level(Y: np.ndarray, lm: np.ndarray, skin: np.ndarray, wf: float, k: float, rim=None) -> np.ndarray:
    """rim: the rim made with the frame's masks (CHIN_RIM_MASK, in px of Y; 0.0 for none); None: made here from the landmarks alone."""
    if k <= 1e-4 or lm is None:
        return Y
    z = chin_zone(Y.shape, lm, wf, pebble=True, keep=CHIN_LEVEL_KEEP)
    if z is None:
        return Y
    sk = np.clip(skin, 0, 1) if skin is not None else np.zeros(Y.shape[:2], np.float32)
    if CHIN_LEVEL_RIM is not None:
        rim_ = _chin_rim(Y.shape, lm, wf) if rim is None else rim
        if rim_ is not None:
            sk = np.maximum(sk, rim_)
    m = z * sk
    D = max(3, int(round(CHIN_LEVEL_MORPH * wf)) | 1)
    r = _roi(m, D + int(3 * CHIN_LEVEL_SMOOTH * wf) + 8)
    if r is None:
        return Y
    y0, y1, x0, x1 = r
    yc = Y[y0:y1, x0:x1].astype(np.float32)
    mc = m[y0:y1, x0:x1].astype(np.float32)
    if CHIN_LEVEL_EDGE_IN is not None and CHIN_LEVEL_EDGE_IN > 1e-4:
        inn_ = _outline_inner(Y.shape, lm, wf, float(CHIN_LEVEL_EDGE_IN), (y0, y1, x0, x1))
        if inn_ is not None:
            mc = mc * inn_
    B = _bump_base(yc, D, CHIN_LEVEL_SMOOTH * wf)
    d = cv2.GaussianBlur(B - yc, (0, 0), max(0.6, CHIN_LEVEL_FINE * wf))
    cap = float(CHIN_LEVEL_CAP)
    d = cap * np.tanh(d / cap)
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = yc + float(k) * mc * d
    return out


NASO_EMPTY_BAND = (0.08, 1.0)   # (11/29, 1129 2nd, c024: both hands laid on the cheeks; the hands' cover took more than FOLD_COVER_SHARE of the band and so all of it,
                                # 팔자 was not touched at any value, and the user lifted both folds by hand beside the fingers) (share, gate): when the person's nasolabial band
                                # holds less than share of what the landmarks' fold zone (_naso_zone) holds, the band is the zone itself, on the face's skin only (the skin
                                # mask, blurred; the hands are no face skin) and gate strong. None = off.


SKINX_WIDE = (0.6, 0.95)        # (11/29, 1129 2nd: "뾰루지 추가클린" on c025, c026, c030, c034, c038, c084, and the user's own work on c038 f45: a spot in the middle of a
                                # shaded cheek was in no blemish mask, the colour model doubts shade) from 잡티 [0] (to [1] in full) the blemish mask is widened by the
                                # face's skin mask without the features (eyes, brows, lips, nostrils): the spots are looked for and filled there too. None = off.
NASO_EMPTY_HEAL_FREE = True     # with NASO_EMPTY_BAND: the crease's heal (FOLD_HEAL) is not held near the band (the band is the landmarks' guess there)


def _naso_empty_band(job, shape, scale: float, wf: float, M) -> Optional[np.ndarray]:
    """The nasolabial band a covered face lost, from the landmarks (see NASO_EMPTY_BAND); None when the band is there or nothing can be made."""
    lmY = np.asarray(job.face, np.float32)[:, :2] * float(scale)
    z = _naso_zone(lmY, shape, wf)
    if z is None or float(z.max()) < 0.05:
        return None
    have = M(job.masks["naso"], shape) if "naso" in job.masks else None
    if have is not None and float(have.sum()) >= float(NASO_EMPTY_BAND[0]) * float(z.sum()):
        return None
    if len(NASO_EMPTY_BAND) > 2 and not NASO_EMPTY_BAND[2]:
        g = 1.0
    else:
        sk = M(job.masks["skin"], shape).astype(np.float32)
        g = np.clip(cv2.GaussianBlur((sk > 0.5).astype(np.float32), (0, 0), max(1.0, 0.015 * wf)) * 1.2, 0.0, 1.0)
        g = cv2.erode(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    nb = (z * g * float(NASO_EMPTY_BAND[1])).astype(np.float32)
    if have is not None:
        nb = np.maximum(nb, have.astype(np.float32))
    return nb if float(nb.max()) > 0.05 else None


def _naso_zone(lm: np.ndarray, shape, wf: float) -> Optional[np.ndarray]:
    """0..1: both nasolabial folds and the mouth's corners, from the landmarks (px of shape): a thick line from beside each nose wing to the mouth's corner
    and on a little below it, without the nose (with its wings) and the lips."""
    if lm is None or lm.shape[0] < 68 or not np.isfinite(lm[[27, 31, 33, 35, 48, 54, 51, 57, 8], :2]).all():
        return None
    L = np.asarray(lm[:, :2], np.float64)
    okn = _nose_points_ok(L, wf)
    bw = float(np.linalg.norm(L[35] - L[31])) if (okn[31] and okn[35]) else 0.15 * wf
    c = L[33] if okn[33] else L[30]
    down = L[8] - L[27]
    down = down / max(float(np.linalg.norm(down)), 1e-6)
    w = max(3, int(round(FINAL_NASO_W * wf)))
    m = np.zeros(shape, np.uint8)
    ok = okn
    for wing, corner in ((31, 48), (35, 54)):
        if not ok[wing] or float(np.linalg.norm(L[corner] - L[wing])) > 0.6 * wf:
            continue
        d = L[wing] - c
        d = d / max(float(np.linalg.norm(d)), 1e-6)
        a = L[wing] + d * 0.55 * bw - down * 0.10 * bw      # beside the wing, a little above its base
        b = L[corner] + d * 0.15 * bw                         # the mouth's corner, a little outside
        e = b + down * 0.35 * bw                              # and on below it
        for p0, p1 in ((a, b), (b, e)):
            cv2.line(m, tuple(int(round(v)) for v in p0), tuple(int(round(v)) for v in p1), 255, w, cv2.LINE_AA)
    # without the nose and the lips
    nose = _nose_area(lm, shape, wf)
    lips = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(lips, cv2.convexHull(np.round(L[48:60]).astype(np.int32)), 255)
    kl = max(3, int(round(0.04 * wf)) | 1)
    lips = cv2.dilate(lips, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kl, kl)))
    out = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.25 * w))
    out = out * (1.0 - cv2.GaussianBlur(lips.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.01 * wf)))
    # inside the face's outline only, away from it (the cheek's contour against hair or the background is shade, not a fold)
    if np.isfinite(L[0:17]).all():
        hull = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.round(np.vstack([L[0:17], L[17:27]])).astype(np.int32)), 255)
        ke = max(3, int(round(FINAL_NASO_EDGE * wf)) | 1)
        hull = cv2.erode(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke, ke)))
        out = out * cv2.GaussianBlur(hull.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.3 * ke))
    if nose is not None:
        # kept clear of the nose by a soft gap: the wing's crease right beside it is the nose's shape, and lifting it up to the nose's edge leaves a
        # light seam along the wing (c029 f4)
        g = int(round(FINAL_NASO_NOSE_GAP * wf))
        if g > 0:
            nb = cv2.dilate((nose > 0.02).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))).astype(np.float32)
            nose = np.maximum(nose, cv2.GaussianBlur(nb, (0, 0), max(1.0, 0.5 * g)))
        out = out * (1.0 - nose)
    return np.clip(out, 0, 1).astype(np.float32)


def _final_naso(Y: np.ndarray, Y0: np.ndarray, lm: np.ndarray, wf: float, k: float) -> np.ndarray:
    """The folds' dark band lifted inside _naso_zone (see FINAL_NASO)."""
    z = _naso_zone(lm, Y.shape, wf)
    if z is None:
        return Y
    r = _roi(z, int(FINAL_NASO_BAND[1] * wf * 3) + 8)
    if r is None:
        return Y
    y0, y1, x0, x1 = r
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    s0, s1 = max(0.8, FINAL_NASO_BAND[0] * wf), max(3.0, FINAL_NASO_BAND[1] * wf)
    lo = cv2.GaussianBlur(roi, (0, 0), s1)
    band = cv2.GaussianBlur(roi, (0, 0), s0) - lo
    # strands and features: far darker than the level at the fine scale, on the picture as it came in
    r0 = Y0[y0:y1, x0:x1].astype(np.float32)
    fine = (cv2.GaussianBlur(r0, (0, 0), max(2.0, 0.02 * wf)) - cv2.GaussianBlur(r0, (0, 0), 0.8)) / (cv2.GaussianBlur(r0, (0, 0), max(2.0, 0.02 * wf)) + 0.02)
    keep = _ss(FINAL_NASO_MAXDARK, 1.6 * FINAL_NASO_MAXDARK, fine)
    # hard edges (the lips' outline, a nostril's rim, the jaw against the neck): a step of a fifth of the level within a fold's width is shape, not a fold
    rq = cv2.GaussianBlur(r0, (0, 0), 1.0)
    gx_, gy_ = cv2.Sobel(rq, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(rq, cv2.CV_32F, 0, 1, ksize=3)
    step = np.hypot(gx_, gy_) / 8.0 * max(2.0, 0.02 * wf) / (cv2.GaussianBlur(r0, (0, 0), max(2.0, 0.02 * wf)) + 0.02)
    keep = np.maximum(keep, _ss(0.20, 0.35, step))
    # a band far darker than its surroundings is a thing lying on the face (a hair strand across the mouth's corner: c029 f66), not a fold's shade:
    # deeper than FINAL_NASO_DEEP of the local level it is left, with a margin of a fold's width round it
    rel = np.maximum(-band, 0.0) / (lo + 0.02)
    deep = _ss(FINAL_NASO_DEEP[0], FINAL_NASO_DEEP[1], rel)
    kd = max(3, int(round(0.03 * wf)) | 1)
    deep = cv2.dilate(deep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd)))
    keep = np.maximum(keep, cv2.GaussianBlur(deep, (0, 0), max(1.0, 0.01 * wf)))
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = z[y0:y1, x0:x1] * (1.0 - keep) * float(k)
    out = Y.astype(np.float32, copy=True)
    out[y0:y1, x0:x1] = roi - m * np.minimum(band, 0.0)
    return out


# 2611 IWALY c005 00:00:44:09, c006 00:00:45:07 (2026-11-23, user: "팔자주름 안 지워져 있어", "이 부분이 지워져야 하는거야. 팔자 페더 조심하고", with a retouch reference of each): on the
# small faces of full shots (115 to 190 px wide) the fold is a crease from beside the nose's wing down to the mouth's corner: a dark groove with a light rim on the mouth's side
# (c005: 0.66 -> 0.535 within 6 px). The references heal exactly that, over its whole length and nothing else: the groove up by 2.4 to 5 %, the rim beside it down by 1.7 to
# 2.8 %, a soft ramp left, nothing changed 6 to 8 px to either side (measured: what a blur of 0.03 face widths makes of the crease, r 0.86 to 0.92 with the references). Two
# thirds of that change lie inside what the fold's stages leave alone (the exclusion round the lips and the nostrils, the nose's area of FINAL_NOSE), so the engine never
# touched the crease and lifted the cheek's shading outside it instead (the patch). FOLD_HEAL: on a small face (the share 1 - _face_big, times the person's 팔자주름 value), in a
# corridor made from the landmarks (FOLD_HEAL_ZONE: along the line from the nose's wing to the mouth's corner, on the cheek's side of it) and near the fold's band, the scales
# between FOLD_HEAL_SIG of the face width are evened out, lighter and darker alike, luma and colour; the nose (its landmarks' hull, FOLD_HEAL_HOLD[0] past it), the lips, dark features
# (a nostril, a strand) and hard edges are neither changed nor part of the level. The change is nought where there is no crease, so the corridor's own edge does not show.
# A face whose nose landmarks do not lie as a nose's (_nose_plausible: c006 45:07, the face in the middle, lying on its side) is left to the other stages. 0 = off.
FOLD_HEAL = 1.0
FOLD_HEAL_SIG = (0.007, 0.030)                       # fine .. broad scale (of the face width)
FOLD_HEAL_CAP = (0.14, 0.01, 0.03)                   # most lift / most darkening of the luma, most change of a colour plane (11/29, the user's own work on c087 f21: the crease up
                                                     # by as much as 22 levels, nothing darkened beside it; (0.06, 0.045, 0.02) before)
FOLD_HEAL_ZONE = ((-0.30, 1.12), (-0.005, 0.125))    # along the wing -> corner line (0 the wing, 1 the corner) / out from it towards the cheek (of the face width)
FOLD_HEAL_FEATHER = 0.03                             # the corridor's soft edge (of the face width)
FOLD_HEAL_GROW = 0.05                                # only this near the fold's band (of the face width)
FOLD_HEAL_HOLD = (0.012, 0.012)                      # the nose is held this far past its outline, the lips this far past theirs (of the face width)
FOLD_HEAL_EDGE = 0.04                                # and the corridor stays this far inside the landmarks' outline of the face
FOLD_HEAL_GAIN = 1.67                                # (11/29) the heal's strength per 팔자주름 value (clipped at 1): 1.67 = whole from 60 on
FOLD_HEAL_BIG = 1.0                                  # (11/29, 1129 2nd: the user healed the creases of big faces by hand, c024 f6, c087 f21) the share of the heal a big face keeps (0 = as before)
FOLD_HEAL_KEEP_DARK = None                           # (11/29, LNGSHOT 1100AM: the user healed c087's and c023's creases whole, a sharp line 0.12..0.26 darker than the skin round it at
                                                     # the fine scale and with an edge of 0.2..0.65, which the heal kept as a strand or a hard edge) the heal leaves what is darker than
FOLD_HEAL_KEEP_EDGE = (0.20, 0.35)                   # this (relative, rising to 1.6 times it; None = FINAL_NASO_MAXDARK) or has an edge from [0] to [1] (relative gradient)
FOLD_HEAL_NOSE_GUARD = None                          # (11/29, with the guards above loosened: c023 f15..f25's and c030's nose wings had their outlines lifted, by up to 23 levels; the
                                                     # user's own work keeps them) (wing, pad): on the nose and its wings (_nose_area with these, see FINAL_NOSE_WING / _PAD) the guards
                                                     # keep their first values. None = off
FOLD_HEAL_DEEP = None                                # (11/29, with the guards above loosened: c023 f13's nostril, seen from below, lay outside the nose landmarks' hull and its rim was
                                                     # lifted by 32 levels) (lo, hi, k, grow): what is darker than the skin round it by lo .. hi (relative, a black top-hat k of the face
                                                     # width wide; a nostril 0.6..0.97, the creases 0.29..0.44) is held, with grow of the face width round it. None = off


def _nose_plausible(L: np.ndarray, wf: float) -> bool:
    """The nose's landmarks lie as a nose's do: a bridge (27 -> 30) of a fair length, the base (33) on beyond the tip, the wings (31, 35) apart."""
    if L.shape[0] < 36 or not np.isfinite(L[[27, 30, 31, 33, 35], :2]).all():
        return False
    br = L[30, :2] - L[27, :2]
    return bool(float(np.linalg.norm(br)) >= 0.16 * wf and float(np.dot(L[33, :2] - L[30, :2], br)) > 0 and float(np.linalg.norm(L[35, :2] - L[31, :2])) >= 0.06 * wf)


def _fold_heal(Y: np.ndarray, Cb: np.ndarray, Cr: np.ndarray, Y0: np.ndarray, band: np.ndarray, lm: np.ndarray, wf: float, k: float):
    """The nasolabial crease healed (see FOLD_HEAL). Y0: the luma as it came in (the guards are read from it), band: the fold's band and lm: the landmarks, both at Y's
    resolution. Returns Y, Cb, Cr."""
    if k < 1e-4 or lm is None or lm.shape[0] < 68:
        return Y, Cb, Cr
    L = np.asarray(lm[:, :2], np.float64)
    if not np.isfinite(L[[31, 33, 35, 48, 54]]).all() or not _nose_plausible(L, wf):
        return Y, Cb, Cr
    s0, s1 = max(0.8, FOLD_HEAL_SIG[0] * wf), max(1.5, FOLD_HEAL_SIG[1] * wf)
    r = _roi(band, int(FOLD_HEAL_GROW * wf + 3 * s1) + 6)
    if r is None:
        return Y, Cb, Cr
    y0, y1, x0, x1 = r
    r0 = Y0[y0:y1, x0:x1].astype(np.float32)
    shp = r0.shape
    L = L - [x0, y0]
    # the corridor: along the line from each wing to its mouth corner, on the cheek's side of it, soft
    (t0, t1), (o0, o1) = FOLD_HEAL_ZONE
    fz = max(1.0, FOLD_HEAL_FEATHER * wf)
    yy, xx = np.mgrid[0:shp[0], 0:shp[1]]
    z = np.zeros(shp, np.float32)
    for wing, corner in ((31, 48), (35, 54)):
        a, d = L[wing], L[corner] - L[wing]
        ln = float(np.linalg.norm(d))
        if ln < 0.08 * wf or ln > 0.6 * wf:
            continue
        d = d / ln
        n = np.array([-d[1], d[0]])
        if float(np.dot(L[33] - a, n)) > 0:
            n = -n                                          # out, away from the middle of the nose's base
        tt = ((xx - a[0]) * d[0] + (yy - a[1]) * d[1]) / ln
        ss = ((xx - a[0]) * n[0] + (yy - a[1]) * n[1]) / wf
        ft, fs = fz / ln, fz / wf
        zz = np.clip((tt - t0) / ft + 0.5, 0, 1) * np.clip((t1 - tt) / ft + 0.5, 0, 1) * np.clip((ss - o0) / fs + 0.5, 0, 1) * np.clip((o1 - ss) / fs + 0.5, 0, 1)
        z = np.maximum(z, zz.astype(np.float32))
    if float(z.max()) < 1e-3:
        return Y, Cb, Cr
    z = cv2.GaussianBlur(z, (0, 0), 0.6 * fz)
    # near the fold's band only, and inside the face's outline
    g = max(3, int(round(FOLD_HEAL_GROW * wf)) * 2 + 1)
    b = cv2.dilate(np.clip(band[y0:y1, x0:x1].astype(np.float32) * 2.0, 0, 1), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g)))
    z = z * cv2.GaussianBlur(b, (0, 0), max(1.0, 0.02 * wf))
    if FOLD_HEAL_EDGE > 0 and np.isfinite(L[0:27]).all():
        hl = np.zeros(shp, np.uint8)
        cv2.fillConvexPoly(hl, cv2.convexHull(np.round(L[0:27]).astype(np.int32)), 255)
        ke = max(3, int(round(FOLD_HEAL_EDGE * wf)) * 2 + 1)
        hl = cv2.erode(hl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke, ke)))
        z = z * cv2.GaussianBlur(hl.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.5 * FOLD_HEAL_EDGE * wf))
    # what is no skin to heal: the lips and the nose (tight), dark features (a nostril, a strand of hair) and hard edges, read from the picture as it came in
    hold = np.zeros(shp, np.uint8)
    if np.isfinite(L[48:60]).all():
        cv2.fillConvexPoly(hold, cv2.convexHull(np.round(L[48:60]).astype(np.int32)), 255)
        kl = max(3, int(round(FOLD_HEAL_HOLD[1] * wf)) * 2 + 1)
        hold = cv2.dilate(hold, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kl, kl)))
    hold = hold.astype(np.float32) / 255.0
    # the nose: its own landmarks' hull (27..35), a little grown and soft. Not nose_hold: with NOSE_SIDES that reaches out past the wings by a third of the nose's width, over
    # the top of the crease (c005 44:09: the crease's upper third lay under it and stayed)
    nz = np.zeros(shp, np.uint8)
    cv2.fillConvexPoly(nz, cv2.convexHull(np.round(L[27:36]).astype(np.int32)), 255)
    kn = max(3, int(round(FOLD_HEAL_HOLD[0] * wf)) | 1)
    nz = cv2.dilate(nz, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kn, kn)))
    hold = np.maximum(hold, cv2.GaussianBlur(nz.astype(np.float32) / 255.0, (0, 0), max(1.0, 0.02 * wf)))
    f0 = cv2.GaussianBlur(r0, (0, 0), max(2.0, 0.02 * wf))
    kd_ = float(FINAL_NASO_MAXDARK if FOLD_HEAL_KEEP_DARK is None else FOLD_HEAL_KEEP_DARK)
    keep = _ss(kd_, 1.6 * kd_, (f0 - cv2.GaussianBlur(r0, (0, 0), 0.8)) / (f0 + 0.02))
    rq = cv2.GaussianBlur(r0, (0, 0), 1.0)
    gx_, gy_ = cv2.Sobel(rq, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(rq, cv2.CV_32F, 0, 1, ksize=3)
    eg_ = np.hypot(gx_, gy_) / 8.0 * max(2.0, 0.02 * wf) / (f0 + 0.02)
    keep = np.maximum(keep, _ss(float(FOLD_HEAL_KEEP_EDGE[0]), float(FOLD_HEAL_KEEP_EDGE[1]), eg_))
    if FOLD_HEAL_NOSE_GUARD is not None:
        # (FOLD_HEAL_NOSE_GUARD) on the nose and round its wings the guards stay at their first values: a wing's outline is a sharp dark line too
        try:
            na_ = _nose_area(np.asarray(L, np.float32), shp, wf, wing=float(FOLD_HEAL_NOSE_GUARD[0]), pad=float(FOLD_HEAL_NOSE_GUARD[1]))
            if na_ is not None:
                k0_ = np.maximum(_ss(FINAL_NASO_MAXDARK, 1.6 * FINAL_NASO_MAXDARK, (f0 - cv2.GaussianBlur(r0, (0, 0), 0.8)) / (f0 + 0.02)), _ss(0.20, 0.35, eg_))
                keep = np.maximum(keep, k0_ * np.clip(na_, 0, 1))
        except Exception:
            import traceback
            traceback.print_exc()
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if FOLD_HEAL_DEEP is not None:
        lo_, hi_, kk_, gr_ = (float(v_) for v_ in FOLD_HEAL_DEEP)
        rb_ = cv2.GaussianBlur(r0, (0, 0), 1.5)
        kq_ = max(5, int(round(kk_ * wf)) | 1)
        dp_ = _ss(lo_, hi_, cv2.morphologyEx(rb_, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kq_, kq_)))
                  / (cv2.GaussianBlur(r0, (0, 0), max(2.0, 0.045 * wf)) + 0.02))
        kg_ = max(3, int(round(gr_ * wf)) * 2 + 1)
        dp_ = cv2.GaussianBlur(cv2.dilate(dp_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg_, kg_))), (0, 0), max(0.8, 0.25 * gr_ * wf))
        keep = np.maximum(keep, dp_)
    keep = np.clip(np.maximum(keep, hold), 0, 1).astype(np.float32)
    w = 1.0 - keep
    m = float(k) * z * (1.0 - np.clip(cv2.GaussianBlur(keep, (0, 0), max(0.8, 0.008 * wf)) * 1.5, 0, 1))
    if float(m.max()) < 1e-3:
        return Y, Cb, Cr
    roi = Y[y0:y1, x0:x1].astype(np.float32)
    Y = Y.astype(np.float32, copy=True)
    Y[y0:y1, x0:x1] = roi + m * np.clip(_masked_blur(roi, w, s1, s1) - _masked_blur(roi, w, s0, s0), -FOLD_HEAL_CAP[1], FOLD_HEAL_CAP[0])
    # the colour with it (the references' heal moves it as a blur of the same scale does)
    cs = Cb.shape[1] / float(Y.shape[1])
    c0, c1, d0, d1 = int(np.floor(y0 * cs)), int(np.ceil(y1 * cs)), int(np.floor(x0 * cs)), int(np.ceil(x1 * cs))
    c1, d1 = min(c1, Cb.shape[0]), min(d1, Cb.shape[1])
    if c1 - c0 >= 4 and d1 - d0 >= 4:
        if (c1 - c0, d1 - d0) == shp:
            mC, wC_ = m, w
        else:
            mC = cv2.resize(m, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
            wC_ = cv2.resize(w, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
        cc = float(FOLD_HEAL_CAP[2])
        Cb = Cb.astype(np.float32, copy=True)
        Cr = Cr.astype(np.float32, copy=True)
        for C_ in (Cb, Cr):
            rc = C_[c0:c1, d0:d1].astype(np.float32)
            C_[c0:c1, d0:d1] = rc + mC * np.clip(_masked_blur(rc, wC_, s1 * cs, s1 * cs) - _masked_blur(rc, wC_, max(0.6, s0 * cs), max(0.6, s0 * cs)), -cc, cc)
    return Y, Cb, Cr


# (11/28, LNGSHOT BEEP BEEP c046 f5: one thin strand of hair hanging across the neck, 12 levels darker than the skin beside it, was lifted by 10.7 of them
# for a frame: 6 by 목주름 (its line filler and its top-hat, which take every thin dark line of the neck for a crease), the rest by the neck's bumps, the
# texture levelling and the smoothing. The masks cannot hold it: a strand that moves is steadied away. A neck's creases run across it; a thin dark line
# that runs along the face's own axis (within NECK_STRAND[1] degrees), is long (NECK_STRAND[0] of the face width, NECK_STRAND[2] times longer than wide)
# and comes out of something dark (the hair it hangs from, a collar: NECK_STRAND_DARK) with the same skin on both its sides (NECK_STRAND_SIDES) is a strand or
# a cord: its fine detail is given back at the end (the soft light and shade stays the retouch's). None = off.
# (12/18, ILLIT c038 f37: a soft lock hanging down the neck from light brown hair, curved, 26 % darker than the neck: found by none of the bounds below
# and lifted 10 levels; "목 보정이 머리카락 지움" on 14 cuts) the bounds loosened ((0.15, 35, 5, 0.03), (0.45, 0.05) before) and a strand found is given
# back whole (NECK_STRAND_FULL), not its fine detail only: a soft strand's darkness is broad and the broad steps had taken it
NECK_STRAND = (0.10, 55.0, 3.0, 0.02)     # (length, angle to the axis, times longer than wide, how much darker than what lies round it: relative)
NECK_STRAND_DARK = (0.65, 0.08)           # darker than [0] of the neck's own brightness within [1] of the face width of the line; None: not asked for
NECK_STRAND_FULL = True
NECK_STRAND_SIDES = 1.2                   # a thing lying on the skin has the same skin on both sides: the two sides differ by at most this many times the line's own
                                          # depth. A fold of the neck or its contour stands between two differently lit sides (c044 f26's line from the ear to the
                                          # collarbone: 1.9, a jaw's edge 2.6, c030 f71's fold 1.3; c046 f5's strand 0.8, hair tips and a necklace 0.3 to 1.0). None: not asked for
NECK_STRAND_SIG = 0.03                    # of the face width: the detail finer than this is given back along the line (0.012 left the strand at 7 of its 12 levels, 0.03 at 10)


def _neck_strands(Y0: np.ndarray, m: np.ndarray, axis, wf: float) -> Optional[np.ndarray]:
    """0..1: the thin dark lines of Y0 inside the neck's mask m that run along axis (a unit vector, picture coordinates) and hang from something
    dark: strands of hair, cords. None: none."""
    if NECK_STRAND is None or axis is None or wf <= 1:
        return None
    span, ang, elong, thr = NECK_STRAND
    r = _roi(m, int(span * wf) + 8)
    if r is None:
        return None
    y0, y1, x0, x1 = r
    roi = Y0[y0:y1, x0:x1].astype(np.float32)
    mm = m[y0:y1, x0:x1] > 0.3
    if int(mm.sum()) < 16:
        return None
    w = max(1.5, 0.008 * wf)
    # where a line is looked at: the neck's mask down to its faint rim (the strand of c046 f5 came out of the hair where the mask is 0.1 to 0.4,
    # and was lifted there too)
    kz = max(3, int(round(0.02 * wf)) | 1)
    zone = cv2.dilate((m[y0:y1, x0:x1] > 0.05).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kz, kz))).astype(bool)
    rb = cv2.GaussianBlur(roi, (0, 0), max(0.7, 0.3 * w))
    k = max(3, int(round(3.0 * w)) | 1)
    base = cv2.GaussianBlur(roi, (0, 0), max(2.0, 2.0 * w)) + 0.02
    bh = cv2.morphologyEx(rb, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) / base
    # which way a line runs where it is: across its own gradient (the structure tensor at the line's width)
    gx = cv2.Sobel(rb, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(rb, cv2.CV_32F, 0, 1, ksize=3)
    sg = max(1.0, 1.2 * w)
    jxx, jyy, jxy = (cv2.GaussianBlur(a_, (0, 0), sg) for a_ in (gx * gx, gy * gy, gx * gy))
    phi = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)                       # the gradient's direction
    along = np.abs(-np.sin(phi) * float(axis[0]) + np.cos(phi) * float(axis[1]))      # |line direction . axis|
    coh = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2) / (jxx + jyy + 1e-9)
    cmin = float(np.cos(np.deg2rad(ang)))
    cand = ((bh > thr) & (along >= cmin) & (coh > 0.3) & zone).astype(np.uint8)
    n, lab, st, _c = cv2.connectedComponentsWithStats(cand, connectivity=8)
    if n <= 1:
        return None
    dark = None
    if NECK_STRAND_DARK is not None:
        med = float(np.median(roi[mm]))
        dk_ = (roi < NECK_STRAND_DARK[0] * med).astype(np.uint8)
        kr = max(3, int(round(2.0 * NECK_STRAND_DARK[1] * wf)) | 1)
        dark = cv2.dilate(dk_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kr, kr))).astype(bool)
    keep = np.zeros(n, bool)
    span_min = span * wf
    for i in range(1, n):
        if max(st[i, 2], st[i, 3]) < 0.5 * span_min or st[i, 4] < 8:
            continue
        sub = lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i
        ys, xs = np.nonzero(sub)
        pts = np.c_[xs, ys].astype(np.float64)
        ev, evec = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
        length, width = 4.0 * float(np.sqrt(max(ev[1], 1e-9))), 4.0 * float(np.sqrt(max(ev[0], 1e-9)))
        if length < span_min or length < elong * max(width, 1.0):
            continue
        if abs(float(evec[0, 1]) * float(axis[0]) + float(evec[1, 1]) * float(axis[1])) < cmin:
            continue
        if dark is not None and not (dark[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] & sub).any():
            continue
        if NECK_STRAND_SIDES is not None:
            # the skin either side of the line (2 to 5 line widths off its darkest point, every 3 px along it) against the line's own depth
            d_ = evec[:, 1]
            nrm = np.array([-d_[1], d_[0]])
            pp = pts + np.array([st[i, 0], st[i, 1]], np.float64)
            tt = (pp - pp.mean(0)) @ d_
            Ls, Rs, Cs = [], [], []
            hh, ww = roi.shape
            for a_ in np.arange(tt.min() + 2.0, tt.max() - 2.0, 3.0):
                sel = np.abs(tt - a_) < 1.5
                if int(sel.sum()) < 2:
                    continue
                q = pp[sel]
                vals = rb[q[:, 1].astype(int), q[:, 0].astype(int)]
                c_ = q[int(vals.argmin())]
                side = []
                for sg_ in (-1.0, 1.0):
                    v_ = []
                    for o_ in np.arange(2.0 * w, 5.0 * w, 1.0):
                        xi, yi = int(round(c_[0] + sg_ * nrm[0] * o_)), int(round(c_[1] + sg_ * nrm[1] * o_))
                        if 0 <= yi < hh and 0 <= xi < ww:
                            v_.append(float(rb[yi, xi]))
                    side.append(float(np.mean(v_)) if v_ else np.nan)
                Ls.append(side[0]); Rs.append(side[1]); Cs.append(float(vals.min()))
            Ls, Rs, Cs = np.array(Ls), np.array(Rs), np.array(Cs)
            ok_ = np.isfinite(Ls) & np.isfinite(Rs)
            if int(ok_.sum()) < 4:
                continue
            mid = 0.5 * (Ls[ok_] + Rs[ok_]) + 1e-6
            depth = float(np.median((mid - Cs[ok_]) / mid))
            differ = float(np.median(np.abs(Ls[ok_] - Rs[ok_]) / mid))
            if depth <= 1e-4 or differ > NECK_STRAND_SIDES * depth:
                continue
        keep[i] = True
    if not keep.any():
        return None
    H = keep[lab].astype(np.uint8)
    kd = max(3, int(round(2.0 * w)) | 1)
    H = cv2.dilate(H, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))).astype(np.float32)
    out = np.zeros(Y0.shape, np.float32)
    out[y0:y1, x0:x1] = np.clip(cv2.GaussianBlur(H, (0, 0), max(1.0, 0.7 * w)) * 1.3, 0, 1)
    return out


# (12/02, MG SUNRISE feedback slides 7/9/12/14 "블러가 머리카락", 10 "입 안·치아", 13 "눈"): on heads thrown back against a backlit sky the landmarks
# slid (brows on the eyes, the jaw's end on the ear) and the parser saw nothing, so the skin mask took the fringe, the side hair and the temples, and the
# smoothing and the texture levelling wiped their strands. The masks cannot be trusted there; the skin's own colour can: hair (and the eyes' whites, the
# teeth, stubble) lies off the skin's hue towards neutral, less saturated and darker than the skin. HAIR_GATE takes back every change of the face's
# retouch where a pixel's colour is unlike the face's own skin (the most saturated of three colour clusters of the sure skin), feathered.
# (hue from, to: degrees off the skin's hue towards neutral; saturation ratio from, to (a pixel's / the skin's, falling); brightness ratio from, to
# (falling: a lit highlight that lost its colour stays skin); colour blur, feather (of the face width); share taken back). None = off.
# (12/18, ILLIT POP HOLIDAY review: hair retouched in 14 of 29 cuts) on by default with the values MG SUNRISE rendered with
HAIR_GATE_ON = (4.0, 12.0, 0.95, 0.75, 1.10, 0.95, 0.006, 0.008, 1.0)
HAIR_GATE = HAIR_GATE_ON   # (12/18 default: ILLIT's long hair over the necks was lifted without it. The chin cases' lines were taken back by
                           # HAIR_GATE_EDGES alone, which stays off: c034 vs m46 0.77 with the gate and strands, 6.8 with the edges too)
HAIR_GATE_GROW = 0.012      # of the face width: the gate grown over the skin beside the hair before it is feathered (the smoothing bled the strands' edge
                            # into the skin beside them: 008 f110's temple kept a line along the hair's edge)
HAIR_GATE_STRANDS = 0.03    # (12/18 default, see HAIR_GATE) of the face width: thin strands (skin._strand_map) this near the hair the gate found are given back too (a strand lying on
# (12/18, ILLIT POP HOLIDAY c020 f35: a soft, out-of-focus lock lying over the jaw, 6..8 px wide, lightened 10 levels by the smoothing, the texture
# levelling and the spots together: no colour gate sees it, it has the skin's hue) HAIR_GATE_JOINED: line widths, of the face width: a dark line of
# about that width that runs into a mass of hair (CREASE_HAIR's test, the brows and eyes not counted as hair) is given back whole. () = off
HAIR_GATE_JOINED = (0.006, 0.012)
                            # the cheek has the skin's colour round it). None = off
HAIR_GATE_FOREHEAD = None   # (from, to) of the face width above the brows' middle (along the chin -> nose bridge axis): the face's retouch is taken back
                            # from [0] to wholly at [1] (MG SUNRISE: the fringe lies on the forehead in nearly every shot and, lit from behind, has the skin's
                            # colour; 011 f0's fringe strands were smoothed). Only with HAIR_GATE. None = off
# (12/18) the edge rule is what keeps ILLIT's long strands over the necks (c025 f255, c027 f23: lifted again without it); on the regression set it
# took the lines of the chins and under the lips back (c034 6.8 off m46, c046 3.3, prep_046 0.7). HAIR_GATE_EDGES_CHIN: of the face width, how far
# round the lower face (the jaw from 4 to 12, the nose's base, the mouth) the rule is left out; None: everywhere (as before 12/18)
HAIR_GATE_EDGES_CHIN = 0.04
# (12/18, root fix) the edge rule could not tell a strand from a crease: both are oriented lines far stronger than the skin's texture. A strand runs
# into the hair (what the colour gate takes for hair, or out of the skin); a crease begins and ends in the skin. (threshold of the rule's 0..1,
# of the face width: gaps bridged). None: every line, as before
HAIR_GATE_EDGES_LINKED = (0.3, 0.004, 0.02, 0.25)   # (.., of the face width: the spread over which outside the skin the lines are counted; their share that makes hair)
HAIR_GATE_EDGES = (2.0, 3.5, 0.35, 0.6)   # (12/18 root fix: a default again, with HAIR_GATE_EDGES_LINKED. Before it: not a default: even with HAIR_GATE_EDGES_CHIN it moved c034 4.9, c046 2.0, wannago_t000 1.6 off m46; a project
                            # whose strands need it sets (2.0, 3.5, 0.35, 0.6), as ILLIT POP HOLIDAY does) (energy from, to; coherence from, to): oriented fine structure far stronger than the face's own skin texture (lit strands of hair,
                            # the face's outline, the eyes' and lips' edges: "굴곡이나 얼굴 선이 뭉개지고", slide 2) is given back too; never on the fold bands
                            # (naso, mouthl), which the fold stages are asked to soften. Only with HAIR_GATE. None = off
HAIR_GATE_MIN_SAT = 0.06     # a skin with less colour than this (chroma / luma) cannot be told from hair by colour: no gate


def _skin_ref(Y: np.ndarray, Cb: np.ndarray, Cr: np.ndarray, skin: np.ndarray, wf: float, sb: float = 0.006):
    """The face's own skin colour: (u, v, ratio maps (Cb/Y, Cr/Y, blurred), Yb, (u0, v0) of the most saturated of three colour clusters of the sure
    skin, its brightness y0); None: too little sure skin or too little colour."""
    s = max(1.0, sb * wf)
    Yb = cv2.GaussianBlur(Y, (0, 0), s)
    den = np.maximum(Yb, 0.03)
    u = cv2.GaussianBlur(Cb, (0, 0), s) / den
    v = cv2.GaussianBlur(Cr, (0, 0), s) / den
    sel = (skin > 0.85 * max(float(skin.max()), 1e-3)) & (Yb > 0.04)        # (the sure skin: the mask's own top, a soft or feathered mask never reaches 0.9)
    n = int(sel.sum())
    if n < 300:
        return None
    step = max(1, n // 20000)
    X = np.stack([u[sel], v[sel]], 1)[::step].astype(np.float32)
    Ys = Yb[sel][::step]
    cv2.setRNGSeed(12345)
    _c, lab, cen = cv2.kmeans(X, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4), 3, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel()
    cnt = np.bincount(lab, minlength=3) / max(1, len(lab))
    ok = [i for i in range(3) if cnt[i] >= 0.15] or [int(np.argmax(cnt))]
    i = max(ok, key=lambda i_: float(np.hypot(*cen[i_])))
    u0, v0 = float(cen[i][0]), float(cen[i][1])
    if float(np.hypot(u0, v0)) < HAIR_GATE_MIN_SAT:
        return None
    y0 = float(np.median(Ys[lab == i])) if (lab == i).any() else float(np.median(Ys))
    return u, v, Yb, (u0, v0), y0


def _hair_gate_map(Y: np.ndarray, Cb: np.ndarray, Cr: np.ndarray, skin: np.ndarray, wf: float) -> Optional[np.ndarray]:
    """0..1 at Cb's size: how unlike the face's own skin a pixel's colour is (HAIR_GATE), not yet feathered. Y at Cb's size. None: cannot tell."""
    h0, h1, s0, s1, q0, q1, sb, _fe, _k = HAIR_GATE
    rr = _skin_ref(Y, Cb, Cr, skin, wf, sb)
    if rr is None:
        return None
    u, v, Yb, (u0, v0), y0 = rr
    n0 = float(np.hypot(u0, v0))
    th0 = float(np.degrees(np.arctan2(v0, u0)))
    dth = (th0 - np.degrees(np.arctan2(v, u)) + 180.0) % 360.0 - 180.0
    r = np.hypot(u, v) / n0
    q = Yb / max(y0, 1e-3)
    return (_ss(h0, h1, dth) * (1.0 - _ss(s1, s0, r)) * (1.0 - _ss(q1, q0, q))).astype(np.float32)


# (12/02, MG SUNRISE feedback slide 26 "갑자기 목 보정이 사라졌습니다 .. 절반만 먹여집니다", 011: the neck's mask came and went with the face's turn: none on
# f52 (turn 0.92), the lower half on f65, the band from the landmarks and the parser's neck both off on a profile in the evening light) NECK_APPLY: the
# neck is also found on every frame at the apply: below the jaw (its landmarks 3..13, from [1] of the face width under the jaw's line to [0] under it),
# where the colour is the face's own skin's (the hue within [2] degrees, the saturation [3] to [4] times, not darker than [5] of the skin) feathered by
# [6]; added to the neck's and the skin's masks. Only for faces the size of NECK_SMALL_WF and up. None = off.
NECK_APPLY = None
NECK_APPLY_ON = (0.95, 0.04, 18.0, 0.6, 1.7, 0.45, 0.04)


def _neck_apply_mask(Y: np.ndarray, Cb: np.ndarray, Cr: np.ndarray, skin: np.ndarray, lm: np.ndarray, wf: float) -> Optional[np.ndarray]:
    """0..1 at Y's size (Cb, Cr at Y's size too): the neck below the jaw by the face's own skin colour (NECK_APPLY); None: not found."""
    reach, gap, dh, r0, r1, dark, fe = NECK_APPLY
    L = np.asarray(lm, np.float32)[:, :2]
    if not np.isfinite(L[[3, 8, 13, 27]]).all():
        return None
    up = L[27] - L[8]
    up = up / max(1e-6, float(np.hypot(*up)))
    dn = -up
    jaw = L[3:14]
    pts = np.vstack([jaw + dn * gap * wf, jaw + dn * reach * wf])
    h, w = Y.shape
    x0, y0 = np.floor(pts.min(0) - 0.1 * wf).astype(int)
    x1, y1 = np.ceil(pts.max(0) + 0.1 * wf).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    reg = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(reg, cv2.convexHull(np.round(pts - [x0, y0]).astype(np.int32)), 1)
    # below the jaw's line only: the distance from the face (the jaw's points and, above them, the face up to the brows)
    face_ = np.vstack([L[3:14], L[13] + up * 1.2 * wf, L[3] + up * 1.2 * wf])
    fm_ = np.zeros(reg.shape, np.uint8)
    cv2.fillPoly(fm_, [np.round(face_ - [x0, y0]).astype(np.int32)], 1)
    dmin = cv2.distanceTransform((1 - fm_).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    rr = _skin_ref(Y, Cb, Cr, skin, wf)
    if rr is None:
        return None
    u, v, Yb, (u0, v0), yref = rr
    n0 = float(np.hypot(u0, v0))
    th0 = float(np.degrees(np.arctan2(v0, u0)))
    uu, vv, yb = u[y0:y1, x0:x1], v[y0:y1, x0:x1], Yb[y0:y1, x0:x1]
    dth = np.abs((th0 - np.degrees(np.arctan2(vv, uu)) + 180.0) % 360.0 - 180.0)
    r = np.hypot(uu, vv) / n0
    like = (1.0 - _ss(0.6 * dh, dh, dth)) * _ss(r0 * 0.8, r0, r) * (1.0 - _ss(r1, r1 * 1.2, r)) * _ss(dark * 0.8, dark, yb / max(yref, 1e-3))
    m = reg.astype(np.float32) * like * _ss(0.0, 0.03 * wf, dmin)
    # the neck is one piece joined to the jaw: the parts that run on from the band right under it
    seed = (m > 0.5) & (dmin < 0.25 * wf)
    if int(seed.sum()) < 50:
        return None
    n_, lab = cv2.connectedComponents((m > 0.3).astype(np.uint8), connectivity=8)
    keep = np.unique(lab[seed])
    keep = keep[keep > 0]
    m = m * np.isin(lab, keep)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, 0.5 * fe * wf))
    m = _feather_in(np.clip(m * 1.2, 0, 1).astype(np.float32), fe * wf)
    out = np.zeros((h, w), np.float32)
    out[y0:y1, x0:x1] = m
    return out


# (12/03, MG SUNRISE second feedback, 29 slides on BTv2: the retouch on hair (2, 4, 11), on collars and the tee's folds (1, 3), on the lips' slit (5), a
# nostril (6, 22), a hand (8), a dog's nose (13), clothes and the background (28); a bright rim along the jaw and the nose's outline (7, 9, 19, 28); the
# jaw's line and the neck's own line lifted (13, 26); the neck and the nape not retouched or the retouch coming and going (16, 17, 23, 27, 28, 29); the
# masks' straight edges seen (19, 26). One cause under all of them: the skin's and the neck's masks are drawn from the landmarks (a polygon, a band under
# the jaw) and a colour model, and on heads in profile or thrown back against an evening sky the landmarks slide and a lit collar or fringe has the skin's
# colour. HAIR_GATE and NECK_APPLY (colour again) did not hold there.) PART_MASKS: where the cut has a part layer (track.partlayer: SAM 3.1's finder asked
# for skin, face, hair, clothing, hand, lips, nose, ear, eye, eyebrow round each face), the skin's and the neck's masks are made from it:
#   the skin = the part "skin" joined to this face, without hair, clothing, hands, lips and the ear (grown by "non" of the face width), eyes and
#   eyebrows (grown by "feat"); its edge fades in from inside over "edge" (the silhouette's rim is out of every stage);
#   the neck = that skin outside the part "face"; a band of "jaw" either side of the face's border (the jaw's line, the neck's own contour) is out of the
#   neck's stages, and so is a cast shadow on the neck ("shade": the ear's, the jaw's on a sunlit neck: the line stage lifted it whole);
#   on the nose (the part "nose" grown by "nose_grow": the nostrils, the tip's highlight) no fold is lifted and the smoothing is held to "nose_smooth"
#   of itself; no spot is filled on the nose and within "hold_nose" of it, nor within "hold_lips" of the lips or "hold_ear" of the ear (the shade
#   pockets at the nose's wing, the mouth's corner and under the ear's lobe are dark blobs to the spot finder: slides 22, 26);
#   the chin's stages (chin lines, the chin's level), the fold bands and the under-eye band keep "rim" away from the silhouette (the edge of the
#   skin as a whole): they took the jaw's rim against the sky, a dog's nose against the cheek for a crease and lifted it (slides 7, 9, 13, 19);
#   the fold bands (naso, mouthl) and the under-eye band stay where the landmarks put them, inside that skin only;
#   at the end every change outside that skin is given back ("takeback": lips, teeth and eye-white stages keep theirs);
#   HAIR_GATE's colour and forehead gates are not used on such a face ("hair_gate" 1: they are); its gate of fine oriented structure is, on the
#   face; on the neck (whose lines the neck's stages are asked to take: slides 16, 23) only by "neck_edges" (energy from, to; coherence from, to:
#   what is far stronger than a neck line, a cast shadow's edge, a collar's).
# A frame or a person the layer does not hold is worked as before. None = off (nothing reads the layer).
PART_MASKS = None
PART_MASKS_ON = dict(non=0.012, feat=0.02, edge=0.03, jaw=0.03, nose_grow=0.03, nose_smooth=0.5, hold_nose=0.13, hold_lips=0.10, hold_ear=0.10, rim=0.07, trust=1.0, hair_gate=0, neck_edges=(5.0, 8.0, 0.5, 0.75), shade=(0.80, 0.90, 0.02, 0.15), takeback=1.0, neck_rim=0.0, line_level=(0.004, 0.12), under_face=(0.05, 0.30))
_PART_DEF = dict(PART_MASKS_ON, own=0.02)


def _part_cfg() -> dict:
    c = dict(_PART_DEF)
    if isinstance(PART_MASKS, dict):
        c.update(PART_MASKS)
    return c


def _grow(m: np.ndarray, r: float) -> np.ndarray:
    k = int(round(r))
    if k < 1:
        return m
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))


def part_masks(P: dict, lm: Optional[np.ndarray], shape, seed=None) -> Optional[dict]:
    """The masks PART_MASKS works from, at the parts' own resolution (P: track.partlayer.spread; lm: the face's landmarks in the same px; seed:
    (cx, cy, size) of a face found without landmarks, in place of them): p_ok (this face's retouchable skin), p_face, p_nose, p_hold (no spot is
    filled there). None: the layer holds no skin joined to this face."""
    c = _part_cfg()
    L = None
    if lm is not None:
        L = np.asarray(lm, np.float32)[:, :2]
        if not np.isfinite(L[[0, 8, 16, 27]]).all():
            return None
        wf = max(float(np.hypot(*(L[16] - L[0]))), 1.2 * float(np.hypot(*(L[8] - L[27]))))
    elif seed is not None:
        wf = float(seed[2])
    else:
        return None
    skin = P["skin"] > 0.3
    rows = np.flatnonzero(skin.any(1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(skin.any(0))
    pad = int(0.1 * wf) + 4
    y0, y1 = max(0, int(rows[0]) - pad), min(shape[0], int(rows[-1]) + 1 + pad)
    x0, x1 = max(0, int(cols[0]) - pad), min(shape[1], int(cols[-1]) + 1 + pad)
    # (the finder's shares are soft, 0.85 to 1 inside a part: a part counts wholly from 0.65 and not at all under 0.35)
    g = lambda n: _ss(0.35, 0.65, np.ascontiguousarray(P[n][y0:y1, x0:x1])).astype(np.float32) if n in P else np.zeros((y1 - y0, x1 - x0), np.float32)
    ext = _grow(np.maximum.reduce([g("hair"), g("clothing"), g("hand")]), c["non"] * wf)        # what lies round the skin
    non = np.maximum(ext, _grow(np.maximum(g("lips"), g("ear")), c["non"] * wf))
    feat = _grow(np.maximum(g("eye"), g("eyebrow")), c["feat"] * wf)
    if L is not None:
        try:
            # the eyes, brows and lips where the landmarks put them too (the finder misses an eyebrow in a face lit from behind)
            Lr = np.array(lm, np.float32, copy=True)
            Lr[:, :2] -= np.array([x0, y0], np.float32)
            feat = np.maximum(feat, np.clip(feature_exclusion(Lr, feat.shape), 0, 1).astype(np.float32))
        except Exception:
            pass
    ok = g("skin") * (1.0 - non) * (1.0 - feat)
    ins = np.ascontiguousarray(P["inside"][y0:y1, x0:x1]).astype(np.float32) if "inside" in P else None       # (the crop's edge is no skin's edge: faded)
    # this face's own skin: the pieces that lie on the face the landmarks describe (another face, a hand away from it are not)
    n_, lab = cv2.connectedComponents((ok > 0.5).astype(np.uint8), connectivity=8)
    if n_ <= 1:
        return None
    hull = np.zeros(ok.shape, np.uint8)
    if L is not None:
        pts = L[np.isfinite(L).all(1)] - np.array([x0, y0], np.float32)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
    else:
        cv2.circle(hull, (int(round(seed[0] - x0)), int(round(seed[1] - y0))), max(2, int(round(0.35 * wf))), 1, -1)
    cnt = np.bincount(lab[hull > 0], minlength=n_).astype(np.float64)
    cnt[0] = 0
    # (a face found without landmarks: its middle is skin, or it is no face of a person: a dog's head beside its owner's cheek)
    if cnt.max() < max(16.0, (c["own"] if L is not None else 0.3) * float(hull.sum())):
        return None
    keep = np.flatnonzero(cnt >= max(16.0, 0.1 * cnt.max()))
    own = _grow(np.isin(lab, keep).astype(np.uint8), max(2.0, 0.01 * wf)).astype(np.float32)
    ok = (ok * own).astype(np.float32)
    if ins is not None:
        ok = ok * ins
    out = {}
    hold = np.maximum.reduce([_grow(g("nose"), c["hold_nose"] * wf), _grow(g("lips"), c["hold_lips"] * wf), _grow(g("ear"), c["hold_ear"] * wf)])
    out_ = (g("skin") * (1.0 - ext) * own).astype(np.float32)          # the skin as a whole (the eyes, the lips and the ear in it): its edge is the silhouette
    if ins is not None:
        out_ = out_ * ins
    for name, a in (("p_ok", ok), ("p_face", g("face") * own), ("p_nose", g("nose") * own), ("p_hold", hold * own), ("p_out", out_)):
        m = np.zeros(shape, np.float32)
        m[y0:y1, x0:x1] = a
        out[name] = m
    return out


# (12/03, MG SUNRISE second feedback slides 14, 15: cut 009 f74..f108, the face in profile under a dog's head: the tracker has no landmarks there, so
# nothing was retouched: "여드름 제거 안됨", "전체 보정 누락처럼 보임") PART_FREE: on a frame where a person has no face landmarks and the part layer holds a
# face found for them without landmarks (track.partlayer.build(free=True)), the skin found there is worked with the stages that need no landmarks: the
# values named here (the person's own sliders; the others count as 0 on such a frame). Only with PART_MASKS. None = off.
PART_FREE = None
PART_FREE_ON = ("skin", "blemish", "texture_level", "bumps", "neck_bumps", "redness")


def _free_values(v: dict) -> dict:
    keys = PART_FREE if isinstance(PART_FREE, (tuple, list)) else PART_FREE_ON
    return {k_: (float(x_) if k_ in keys else 0.0) for k_, x_ in v.items()}


# (12/03, MG SUNRISE 011 f60..f76: a pale thing out of focus behind the collar, a white dog, was skin to the part layer and touched the neck's skin
# under the jaw: the neck's line steps lifted it 7 levels for a few frames) PART_NOT: where the part layer's skin is not this face's, drawn by hand
# on frames: {"<frame>": [[[x, y], ...], ...]} polygons in source px (a cut's own constant); the skin inside them (feathered over PART_NOT_FEATHER
# of the picture's width) is left out of PART_MASKS' skin. None = off.
PART_NOT = None
PART_NOT_FEATHER = 0.004


def _part_not(pk: dict, shape, t: int, sx: float, sy: float) -> dict:
    """part_masks' result with the skin inside the frame's PART_NOT polygons taken out (sx, sy: px of `shape` per source px)."""
    polys = PART_NOT.get(str(int(t))) if isinstance(PART_NOT, dict) else None
    if not polys or not pk:
        return pk
    try:
        m = np.zeros(shape, np.uint8)
        for q in polys:
            pts = np.round(np.asarray(q, np.float32).reshape(-1, 2) * np.array([sx, sy], np.float32)).astype(np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(m, [pts], 1)
        if not m.any():
            return pk
        keep = 1.0 - np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, PART_NOT_FEATHER * shape[1])) * 2.0, 0.0, 1.0)
        out = dict(pk)
        for n in ("p_ok", "p_out"):
            if n in out:
                out[n] = (out[n] * keep).astype(np.float32)
        return out
    except Exception:
        import traceback
        traceback.print_exc()
        return pk


def _free_job(cut, tracker, person, p: int, t: int, px):
    """A person's job on a frame without landmarks, from the part layer's free face (PART_FREE); None when there is none."""
    from ..track import partlayer as PLY_
    g = PLY_.get_free(tracker, person.id, t)
    if g is None:
        return None
    box, m, f = g
    shape = (px.h, px.w)
    pk = part_masks(PLY_.spread(box, m, shape), None, shape, seed=f)
    if not pk:
        return None
    pk = _part_not(pk, shape, t, float(px.sx), float(px.sy))
    pp = cut.params_for(person.id)
    v = _free_values({k: pp.amount(k, t) / 100.0 for k in RETOUCH_KEYS})
    if not any(abs(x) > 1e-4 for x in v.values()):
        return None
    wf_src = float(f[2]) / max(float(px.sx), 1e-6)
    sc = 7.5 * wf_src
    keep = float(np.clip(pp.skin_detail / 100.0, 0, 1))
    scope = pp.skin_scope if "neck" in str(pp.skin_scope) else str(pp.skin_scope) + ",neck"
    job = Job(p, person.id, v, keep, scope, float(pp.grain_size), None, 1.0, sc,
              blemish_size=float(np.clip(getattr(pp, "blemish_size", 50.0) / 100.0, 0, 1)))
    job.wf_src = wf_src
    job.free = True
    if v.get("skin", 0) > 1e-4:
        job.skin = SK.SkinJob(p, float(np.clip(v["skin"], 0, 1)), keep, scope, None, 1.0, sc, None)
    job.masks = dict(pk)
    job.masks["skin"] = pk["p_ok"].copy()
    if v.get("blemish", 0) > 1e-4:
        job.masks["skinx"] = pk["p_ok"].copy()
    return job


def _free_dedupe(jobs: list) -> list:
    """(PART_FREE) a face found without landmarks whose skin is mostly another job's skin (the same face given to two people, a dog's head taken for
    a face beside its owner's) is dropped: one face, one job."""
    keep = []
    for j in jobs:
        if getattr(j, "free", False) and j.masks.get("p_ok") is not None:
            a = np.asarray(j.masks["p_ok"]) > 0.5
            na = int(a.sum())
            dup = False
            for k in keep:
                b = k.masks.get("p_ok")
                if b is not None and np.asarray(b).shape == a.shape and na > 0 and int((a & (np.asarray(b) > 0.5)).sum()) > 0.3 * na:
                    dup = True
                    break
            if dup or na == 0:
                continue
        keep.append(j)
    # (a landmark face's job after a free one that covers it: the free one goes)
    out = []
    for i, j in enumerate(keep):
        if getattr(j, "free", False):
            a = np.asarray(j.masks["p_ok"]) > 0.5
            na = int(a.sum())
            if any(k is not j and not getattr(k, "free", False) and k.masks.get("p_ok") is not None and np.asarray(k.masks["p_ok"]).shape == a.shape
                   and int((a & (np.asarray(k.masks["p_ok"]) > 0.5)).sum()) > 0.3 * na for k in keep):
                continue
        out.append(j)
    return out


def _part_apply(job, M, hY: int, wY: int, wf: float, Y: Optional[np.ndarray] = None) -> bool:
    """PART_MASKS at the apply: the job's masks made from the part layer's (p_ok, p_face, p_nose). True when done."""
    c = _part_cfg()
    ok = np.clip(M(job.masks["p_ok"], (hY, wY)).astype(np.float32), 0, 1)
    if float(ok.max()) < 0.5:
        return False
    face = np.clip(M(job.masks["p_face"], (hY, wY)).astype(np.float32), 0, 1) if "p_face" in job.masks else np.zeros_like(ok)
    nose = np.clip(M(job.masks["p_nose"], (hY, wY)).astype(np.float32), 0, 1) if "p_nose" in job.masks else np.zeros_like(ok)
    okf = _feather_in(ok, c["edge"] * wf)
    fz = _ss(0.35, 0.65, cv2.GaussianBlur(face, (0, 0), max(1.0, 0.01 * wf)))
    nz = np.clip(cv2.GaussianBlur(_grow(nose, c["nose_grow"] * wf), (0, 0), max(1.0, 0.012 * wf)) * 1.2, 0, 1)
    old = None
    for nm_ in ("skin", "skinx", "neck", "naso", "mouthl", "dark"):
        if job.masks.get(nm_) is not None:
            o_ = np.clip(M(job.masks[nm_], (hY, wY)).astype(np.float32), 0, 1)
            old = o_ if old is None else np.maximum(old, o_)
    scope = str(getattr(job, "scope", "") or "")
    with_neck = ("neck" in scope) or ("neck" in job.masks)
    # (the layer found this face's skin on the picture itself: the tracks' doubt about the face (face_w) counts by 1 - "trust" only)
    fw_ = float(np.clip(getattr(job, "face_w", 1.0) or 0.0, 0.0, 1.0))
    sk = (okf if with_neck else okf * fz) * (fw_ + (1.0 - fw_) * float(np.clip(c["trust"], 0.0, 1.0)))
    if "skin" in job.masks:
        job.masks["skin"] = (sk * (1.0 - (1.0 - float(c["nose_smooth"])) * nz)).astype(np.float32)
    if "skinx" in job.masks:
        hz = np.clip(M(job.masks["p_hold"], (hY, wY)).astype(np.float32), 0, 1) if "p_hold" in job.masks else nz
        hz = np.clip(cv2.GaussianBlur(np.maximum(hz, nz), (0, 0), max(1.0, 0.01 * wf)) * 1.2, 0, 1)
        job.masks["skinx"] = (sk * (1.0 - hz)).astype(np.float32)
    if with_neck and (float(job.v.get("neck_lines", 0)) + float(job.v.get("neck_bumps", 0)) + float(job.v.get("neck_tone", 0)) > 1e-4 or "neck" in job.masks):
        # the neck: the skin outside the face; the face's border (the jaw's line) and a band either side of it stay as they are
        fb = cv2.GaussianBlur(face, (0, 0), max(1.0, 0.5 * c["jaw"] * wf))
        band = _ss(0.08, 0.5, fb)               # 0 well outside the face .. 1 from its border in
        nk_ = okf * (1.0 - band)
        sh_ = c.get("shade")
        if sh_ and Y is not None and Y.shape == (hY, wY):
            # a cast shadow on the neck (the ear's, the jaw's on a sunlit neck) is a dark valley to the neck's line stage, which lifted it whole
            # (017 f262: the ear's shadow 9 levels up): what is darker than the skin round it ("shade": to [0] .. from [1] of the level within
            # [3] of the face width, seen at [2]) is out of the neck's stages; a neck line is too thin to be that dark at [2]
            try:
                r_ = _roi(nk_, int(float(sh_[3]) * wf) + 4)
                if r_ is not None:
                    a0, a1, b0, b1 = r_
                    Yr = np.clip(Y[a0:a1, b0:b1].astype(np.float32), 0, None)
                    wr = (ok[a0:a1, b0:b1] > 0.5).astype(np.float32)
                    near_ = cv2.GaussianBlur(Yr * wr, (0, 0), max(1.0, float(sh_[2]) * wf)) / np.maximum(cv2.GaussianBlur(wr, (0, 0), max(1.0, float(sh_[2]) * wf)), 1e-3)
                    wide_ = cv2.GaussianBlur(Yr * wr, (0, 0), max(2.0, float(sh_[3]) * wf)) / np.maximum(cv2.GaussianBlur(wr, (0, 0), max(2.0, float(sh_[3]) * wf)), 1e-3)
                    dk_ = (1.0 - _ss(float(sh_[0]), float(sh_[1]), near_ / np.maximum(wide_, 1e-4))) * wr
                    dk_ = cv2.GaussianBlur(_grow(dk_.astype(np.float32), 0.015 * wf), (0, 0), max(1.0, 0.01 * wf))
                    nk_ = nk_.copy()
                    nk_[a0:a1, b0:b1] *= 1.0 - np.clip(dk_ * 1.3, 0, 1)
            except Exception:
                import traceback
                traceback.print_exc()
        job.masks["neck"] = _feather_in(nk_.astype(np.float32), 0.5 * c["edge"] * wf)
    # well inside the skin as a whole (the folds' and the chin's stages took the silhouette's own shade, a dog's nose against the cheek for a crease)
    outm = np.clip(M(job.masks["p_out"], (hY, wY)).astype(np.float32), 0, 1) if "p_out" in job.masks else ok
    deep = _feather_in(outm, 2.0 * c["rim"] * wf)
    for nm_ in ("naso", "mouthl"):
        if job.masks.get(nm_) is not None:
            job.masks[nm_] = (M(job.masks[nm_], (hY, wY)).astype(np.float32) * okf * deep * (1.0 - nz)).astype(np.float32)
    for nm_ in ("dark",):
        if job.masks.get(nm_) is not None:
            job.masks[nm_] = (M(job.masks[nm_], (hY, wY)).astype(np.float32) * okf * deep).astype(np.float32)
    for nm_ in ("tone", "hot", "blush", "shade", "hilite"):
        if job.masks.get(nm_) is not None:
            job.masks[nm_] = (M(job.masks[nm_], (hY, wY)).astype(np.float32) * okf).astype(np.float32)
    job._part_ok = ok
    job._part_old = old
    job._part_deep = deep
    # (12/03, 009 f21: the dark gap between a lit lock of hair and the lit nape, a hair's width outside the hair the layer found, was filled as a
    # neck line, 16 levels; 014 f3: the collar's shade on the neck) the neck's LINE steps keep "neck_rim" face widths inside the skin as a whole
    # (its edge: hair, cloth, a hand, the air); the neck's skin texture steps go to the edge as before
    nr_ = float(c.get("neck_rim") or 0.0)
    job._part_nrim = _feather_in(outm, 2.0 * nr_ * wf) if nr_ > 1e-4 else None
    uf_ = c.get("under_face")
    if uf_ and float(face.max()) > 0.5:
        # (004 f74, 007 f279: the shade under the jaw, a dark wedge below the face's border, was lifted 4 levels by the neck's line steps; the
        # landmarks' jaw line, which those steps keep off, lies elsewhere on such a face) the lines' steps come in below the face's border:
        # none within "under_face"[0] face widths of the face the layer found, all from [1]
        try:
            r_ = _roi(ok, 4)
            if r_ is not None:
                a0, a1, b0, b1 = r_
                dist = cv2.distanceTransform((face[a0:a1, b0:b1] < 0.5).astype(np.uint8), cv2.DIST_L2, 3) / max(wf, 1.0)
                u_ = np.ones((hY, wY), np.float32)
                u_[a0:a1, b0:b1] = _ss(float(uf_[0]), float(uf_[1]), dist)
                job._part_nrim = u_ if job._part_nrim is None else (job._part_nrim * u_).astype(np.float32)
        except Exception:
            import traceback
            traceback.print_exc()
    return True


def _part_takeback(Y, Cb, Cr, Y0, Cb0, Cr0, rf, M, src=None, dY0=None):
    """PART_MASKS: every change outside the faces' own skin given back (round the jobs that have the layer's masks)."""
    hY, wY = Y.shape
    c = _part_cfg()
    k = float(c.get("takeback", 1.0))
    reg = keep = None
    for j in rf.jobs:
        ok = getattr(j, "_part_ok", None)
        wf = float(getattr(j, "_part_wf", 0.0))
        own = None
        for nm_ in ("lips", "teeth", "eyew", "eyew2"):
            if j.masks.get(nm_) is not None:
                o_ = np.clip(M(j.masks[nm_], (hY, wY)).astype(np.float32), 0, 1)
                own = o_ if own is None else np.maximum(own, o_)
        if ok is None or ok.shape != (hY, wY) or wf <= 0:
            for nm_ in ("skin", "skinx", "neck"):          # (a job worked as before keeps what it did)
                if j.masks.get(nm_) is not None:
                    o_ = np.clip(M(j.masks[nm_], (hY, wY)).astype(np.float32), 0, 1)
                    own = o_ if own is None else np.maximum(own, o_)
        else:
            old = getattr(j, "_part_old", None)
            r_ = ok if old is None else np.maximum(ok, old)
            r_ = cv2.GaussianBlur(_grow((r_ > 0.02).astype(np.float32), 0.08 * wf), (0, 0), max(1.0, 0.03 * wf))
            reg = r_ if reg is None else np.maximum(reg, r_)
            o_ = np.clip(cv2.GaussianBlur(ok, (0, 0), max(0.8, 0.006 * wf)), 0, 1)
            own = o_ if own is None else np.maximum(own, o_)
        un_ = getattr(j, "_un_zone", None)
        if un_ is not None and un_.shape == (hY, wY):
            own = un_ if own is None else np.maximum(own, un_)          # (UNDER_NOSE's zone)
        if own is not None:
            keep = own if keep is None else np.maximum(keep, own)
    if reg is None or k <= 0:
        return Y, Cb, Cr
    for j in rf.jobs:
        # (12/03) what a stage set by hand for this person did on skin the layer leaves out (the nose's wings, above the lip: RED_SPOTS,
        # SKIN_HUE / SKIN_CAST on the nose or the lip, TONE_MARKS, FACE_MARK_OLD_SKIN) stays
        ke_ = getattr(j, "_keep_extra", None)
        if ke_ is not None and ke_.shape == (hY, wY):
            keep = ke_ if keep is None else np.maximum(keep, ke_)
    T = np.clip(reg * 1.5, 0, 1) * (1.0 - (keep if keep is not None else 0.0)) * k
    Y = Y + T * (Y0 - Y)
    Tc = M(T, Cb.shape)
    Cb = Cb + Tc * (Cb0 - Cb)
    Cr = Cr + Tc * (Cr0 - Cr)
    if src is not None and dY0 is not None and "dY" in src and src["dY"].shape == T.shape and dY0.shape == T.shape:
        src["dY"] = src["dY"] + T * (dY0 - src["dY"])
    return Y, Cb, Cr


def _edge_gate(Y: np.ndarray, skin: np.ndarray, wf: float, rng=None) -> Optional[np.ndarray]:
    """0..1: oriented fine structure much stronger than the skin's own texture (HAIR_GATE_EDGES; rng: its four values); None: cannot tell."""
    e0, e1, k0, k1 = HAIR_GATE_EDGES if rng is None else rng
    s1 = max(0.8, 0.006 * wf)
    hp = (Y - cv2.GaussianBlur(Y, (0, 0), s1 * 2.5)) / (cv2.GaussianBlur(Y, (0, 0), max(2.0, 0.03 * wf)) + 0.02)
    gx = cv2.Sobel(hp, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=3)
    si = max(1.5, 0.015 * wf)
    jxx, jyy, jxy = (cv2.GaussianBlur(a_, (0, 0), si) for a_ in (gx * gx, gy * gy, gx * gy))
    tr = jxx + jyy + 1e-9
    coh = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2) / tr
    E = np.sqrt(tr)
    sel = skin > 0.85 * max(float(skin.max()), 1e-3)
    if int(sel.sum()) < 100:
        return None
    ref = float(np.median(E[sel]))
    if ref <= 1e-9:
        return None
    return (_ss(e0, e1, E / ref) * _ss(k0, k1, coh)).astype(np.float32)


def _edges_linked(eg: np.ndarray, g: np.ndarray, skin: np.ndarray, wf: float) -> np.ndarray:
    """(HAIR_GATE_EDGES_LINKED) the edge rule's structure kept only where it runs on, unbroken, into hair: into what the colour gate took for
    hair (g) or out of the face's skin altogether. A strand comes from the hair; a crease (the chin's, under the lip, the neck's) begins and ends
    in the skin."""
    on = (eg > HAIR_GATE_EDGES_LINKED[0]).astype(np.uint8)
    if not on.any():
        return eg
    kb = max(1, int(round(HAIR_GATE_EDGES_LINKED[1] * wf)))
    on = cv2.dilate(on, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kb + 1, 2 * kb + 1)))     # a strand's dashes are one
    # hair outside the skin is many lines close together; a shadow's edge running out of the face (the jaw's onto the neck, beep c034) is one
    dens = cv2.GaussianBlur((eg > HAIR_GATE_EDGES_LINKED[0]).astype(np.float32), (0, 0), max(1.0, HAIR_GATE_EDGES_LINKED[2] * wf))
    seed = ((g > 0.5) | ((skin < 0.05) & (dens > HAIR_GATE_EDGES_LINKED[3]))).astype(np.uint8)
    n_, lab = cv2.connectedComponents(on, connectivity=8)
    if n_ <= 1:
        return eg
    hit = np.unique(lab[(seed > 0) & (on > 0)])
    keep = np.isin(lab, hit[hit > 0]).astype(np.float32)
    keep = cv2.GaussianBlur(keep, (0, 0), max(1.0, 0.004 * wf))
    return (eg * np.clip(keep, 0, 1)).astype(np.float32)


def _hair_gate_pass(Y, Cb, Cr, Y0, Cb0, Cr0, rf, y_per_src, M, marks=None, src=None, dY0=None):
    """HAIR_GATE: every face's retouch given back where the colour is not its skin's (see the constant)."""
    hY, wY = Y.shape
    hC, wC = Cb.shape
    fe, kk = HAIR_GATE[7], float(HAIR_GATE[8])
    G = None
    for job in rf.jobs:
        if job.face is None or "skin" not in job.masks or job.wf_src <= 0:
            continue
        wf = float(job.wf_src) * y_per_src
        mC = M(job.masks["skin"], (hC, wC))
        r = _roi(mC, int(0.15 * wf * wC / wY) + 8)
        if r is None:
            continue
        c0, c1, d0, d1 = r
        Ys = cv2.resize(Y0, (wC, hC), interpolation=cv2.INTER_AREA) if (hC, wC) != (hY, wY) else Y0
        # (PART_MASKS) a face whose skin the part layer gave: the hair is out of its masks already, and the colour's gate took the neck's shaded side
        # and the forehead for hair (slide 23: the neck retouched on its lit side only); only the gate of the fine oriented structure is kept
        parts_ = getattr(job, "_part_ok", None) is not None and not bool(_part_cfg().get("hair_gate", 0))
        if parts_:
            g = np.zeros((c1 - c0, d1 - d0), np.float32)
        else:
            g = _hair_gate_map(Ys[c0:c1, d0:d1].astype(np.float32), Cb0[c0:c1, d0:d1].astype(np.float32), Cr0[c0:c1, d0:d1].astype(np.float32),
                               mC[c0:c1, d0:d1], wf * wC / wY)
        if g is None:
            continue
        if HAIR_GATE_EDGES is not None:
            try:
                eg_ = _edge_gate(Ys[c0:c1, d0:d1].astype(np.float32), mC[c0:c1, d0:d1], wf * wC / wY)
                if eg_ is not None and HAIR_GATE_EDGES_CHIN is not None and job.face is not None:
                    # (HAIR_GATE_EDGES_CHIN) the chin's and the mouth's lines are no strands
                    Lc_ = np.asarray(job.face, np.float64)[:, :2] * (y_per_src * wC / wY) - [d0, c0]
                    ix_ = list(range(4, 13)) + list(range(31, 36)) + list(range(48, 60))
                    if Lc_.shape[0] >= 68 and np.isfinite(Lc_[ix_]).all():
                        cz_ = np.zeros(eg_.shape, np.uint8)
                        cv2.fillConvexPoly(cz_, np.round(cv2.convexHull(Lc_[ix_].astype(np.float32))).astype(np.int32), 1)
                        wcz_ = float(HAIR_GATE_EDGES_CHIN) * wf * wC / wY
                        kcz_ = max(3, int(round(2 * wcz_)) | 1)
                        cz_ = cv2.GaussianBlur(cv2.dilate(cz_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kcz_, kcz_))).astype(np.float32), (0, 0), max(1.0, 0.5 * wcz_))
                        eg_ = eg_ * (1.0 - np.clip(cz_, 0, 1))
                if eg_ is not None and HAIR_GATE_EDGES_LINKED:
                    eg_ = _edges_linked(eg_, g, mC[c0:c1, d0:d1], wf * wC / wY)
                if eg_ is not None:
                    for fk_ in ("naso", "mouthl"):
                        if fk_ in job.masks:
                            fz_ = M(job.masks[fk_], (hC, wC))[c0:c1, d0:d1].astype(np.float32)
                            fz_ = cv2.GaussianBlur(cv2.dilate(fz_, np.ones((5, 5), np.uint8)), (0, 0), 2.0)
                            eg_ = eg_ * (1.0 - np.clip(fz_ * 2.0, 0, 1))
                    if parts_ and job.masks.get("p_face") is not None:
                        # (on the neck the lines are what the neck's stages are asked to take: there the structure's gate holds only what is
                        # far stronger than a neck line: a cast shadow's edge, a collar's ("neck_edges"))
                        pf_ = np.clip(M(job.masks["p_face"], (hC, wC))[c0:c1, d0:d1].astype(np.float32), 0, 1)
                        pf_ = np.clip(cv2.GaussianBlur(pf_, (0, 0), max(1.0, 0.02 * wf * wC / wY)) * 1.5 - 0.25, 0, 1)
                        en_ = None
                        if _part_cfg().get("neck_edges"):
                            en_ = _edge_gate(Ys[c0:c1, d0:d1].astype(np.float32), mC[c0:c1, d0:d1], wf * wC / wY, tuple(_part_cfg()["neck_edges"]))
                        eg_ = eg_ * pf_ if en_ is None else np.maximum(eg_ * pf_, en_ * (1.0 - pf_))
                    g = np.maximum(g, eg_)
            except Exception:
                import traceback
                traceback.print_exc()
        gj_ = None
        if HAIR_GATE_JOINED and CREASE_HAIR is not None and job.face is not None:
            try:
                wfc_ = wf * wC / wY
                fd_ = feat_dark(job.face, (hC, wC), y_per_src * wC / wY, wfc_)
                for sw_ in HAIR_GATE_JOINED:
                    hj_ = _hair_joined(Ys, mC, (c0, c1, d0, d1), max(1.5, float(sw_) * wfc_), fd_)
                    if hj_ is not None and hj_.shape == g.shape:
                        hj_ = hj_ * (mC[c0:c1, d0:d1] > 0.05)
                        gj_ = hj_ if gj_ is None else np.maximum(gj_, hj_)
            except Exception:
                import traceback
                traceback.print_exc()
        if HAIR_GATE_STRANDS:
            try:
                wfc = wf * wC / wY
                Yr = np.clip(Ys[c0:c1, d0:d1].astype(np.float32), 0, 1) * 255.0
                st_ = SK._strand_map(Yr, wfc)
                rn = max(1, int(round(float(HAIR_GATE_STRANDS) * wfc)))
                near = cv2.dilate((g > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rn + 1, 2 * rn + 1))).astype(np.float32)
                if st_ is not None and st_.shape == g.shape:
                    g = np.maximum(g, st_.astype(np.float32) * near * (mC[c0:c1, d0:d1] > 0.05))
            except Exception:
                import traceback
                traceback.print_exc()
        if HAIR_GATE_GROW:
            rg = max(1, int(round(float(HAIR_GATE_GROW) * wf * wC / wY)))
            g = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rg + 1, 2 * rg + 1)))
        g = cv2.GaussianBlur(g, (0, 0), max(1.0, fe * wf * wC / wY))
        if gj_ is not None:
            g = np.maximum(g, gj_)          # (a strand is thinner than the gate's feather: given back at its own soft edge)
        full = np.zeros((hC, wC), np.float32)
        full[c0:c1, d0:d1] = g
        if HAIR_GATE_FOREHEAD is not None and not parts_:
            try:
                L_ = np.asarray(job.face, np.float32)[:, :2] * y_per_src * (wC / wY)
                if np.isfinite(L_[[8, 27]]).all() and np.isfinite(L_[17:27]).all():
                    up_ = L_[27] - L_[8]
                    up_ = up_ / max(1e-6, float(np.hypot(*up_)))
                    cb_ = L_[17:27].mean(0)
                    wfc_ = wf * wC / wY
                    yy_, xx_ = np.mgrid[c0:c1, d0:d1].astype(np.float32)
                    dd_ = ((xx_ - cb_[0]) * up_[0] + (yy_ - cb_[1]) * up_[1]) / max(wfc_, 1.0)
                    a_, b_ = HAIR_GATE_FOREHEAD
                    full[c0:c1, d0:d1] = np.maximum(full[c0:c1, d0:d1], _ss(float(a_), float(b_), dd_))
            except Exception:
                import traceback
                traceback.print_exc()
        if "teeth" in job.masks and float(job.v.get("teeth", 0.0)) > 1e-4:
            full *= 1.0 - np.clip(M(job.masks["teeth"], (hC, wC)), 0, 1)
        G = full if G is None else np.maximum(G, full)
    if G is None:
        return Y, Cb, Cr
    G = np.clip(G * kk, 0, 1)
    gY = cv2.resize(G, (wY, hY), interpolation=cv2.INTER_LINEAR) if (hC, wC) != (hY, wY) else G
    gL = gY
    if marks:
        for m_ in marks.values():
            if m_ is not None and m_.shape == gY.shape:
                gY = gY * (1.0 - np.clip(m_, 0, 1))
        G = cv2.resize(gY, (wC, hC), interpolation=cv2.INTER_AREA) if (hC, wC) != (hY, wY) else gY
        # (12/02 SUNRISE 017 f255: a mark on the jaw's shadow edge kept the smoothing round it, which drew the shade 5 levels into the skin
        # above the spot) a mark lifts only: what it holds off the gate is the brightness raised, not the smoothing's darkening
        gY = np.where(Y > Y0, gY, gL)
    Y = Y + gY * (Y0 - Y)
    Cb = Cb + G * (Cb0 - Cb)
    Cr = Cr + G * (Cr0 - Cr)
    if src is not None and dY0 is not None and "dY" in src and src["dY"].shape == gY.shape:
        src["dY"] = src["dY"] + gY * (dY0 - src["dY"])
    return Y, Cb, Cr


# (12/03, LNGSHOT WANNA GO main, the client's notes on a shoot without make-up: "목쪽에 파랗게 올라오는 부분 잡기" (003: under the jaw and down the
# front of the neck), "수염난 느낌 없애기" (008: the upper lip)) a shaved beard's skin is greyer than the person's skin: on 003 the cheek holds Cb/Y
# -0.12 and Cr/Y +0.15 at any brightness, the chin's front and the neck's front strip -0.06 / +0.07 (half the colour at the cheek's own brightness),
# under the chin -0.04 / +0.04; nothing of the retouch looks at that (the redness stage takes colour down, the neck's tone match moves the whole neck
# by a little). SKIN_CAST: {"<pid>" | "*": {} | {"k", "zone", "cap", "ref", "dark", "soft"}} (a cut's own constant; SKIN_CAST_ON: the values not
# given). Inside the zones ("neck": the neck's mask, "jaw": the face's skin below the mouth's line, "lip": between the nose and the upper lip,
# "face": all of the person's skin), on the person's own skin, a pixel less coloured along the skin's own hue than the face's skin is at that
# brightness (the colour per brightness of the face's skin outside the zones, between its brightness percentiles `ref`) gets `k` of what is missing, at most `cap` (of
# the colour planes' range). The brightness is not touched (a shade stays a shade), skin as coloured as it should be or more (a lip, a red nose) is
# left alone, and so is what is darker than `dark` (a nostril, a strand, a stubble's dot). None = off.
SKIN_CAST = None
SKIN_CAST_ON = dict(k=0.7, zone=("neck", "jaw"), cap=0.04, ref=(20.0, 80.0), dark=(0.05, 0.12), soft=0.05, bright=(1.05, 1.3), edge=(0.01, 0.04))
# (008, a face blurred by its own movement: along its edge the skin is mixed with the bright sky behind, greyer than skin for another reason, and
# took the colour as a band) `bright`: nothing from this many times the brightness of the face's lit skin (its 90th percentile) on, all of it below
# the first; `edge`: the stage comes in over this distance from the skin's edge (shares of the face's width)
# ("코쪽이 특히 조금 빨갛게 올라옵니다" (003): the nose's tip holds no more red than the cheek, Cr +13 against +12 of 255 at a higher brightness, the
# redness stage finds no excess; it is its hue that is redder, 61 degrees against the cheek's 54 (atan2(Cr, -Cb)): pink where the skin is orange)
# SKIN_HUE: {"<pid>" | "*": {} | {"k", "zone", "tol", "cap", "to", ...}}: inside the zones (SKIN_CAST's, and "nose") a pixel redder in hue than the
# face's skin outside the zones (or than `to`, a hue in degrees; or than the skin's own turned `by` degrees) by more than `tol` degrees is turned back by `k` of that, at most `cap`; its
# brightness and how coloured it is along the skin's hue stay. None = off.
SKIN_HUE = None
SKIN_HUE_ON = dict(k=0.7, zone=("nose",), tol=3.0, cap=0.03, ref=(20.0, 80.0), dark=(0.05, 0.12), soft=0.05, bright=None, edge=(0.01, 0.04), to=None, by=0.0)
# (013: "우진이 얼굴이 전체적으로 붉은 느낌이라": his face's hue is 64 degrees where the three beside him hold 56 to 59, the whole face, so nothing of his own
# skin says what it should be) `by`: the hue the skin is taken to is this many degrees off the person's own (below 0: towards yellow), with the zone "face"
# (the same notes, and "핏줄 같은 부분 자연스럽게", "코 수술 자국 처럼 보여서 자연스럽게 잡기" (109), "광대 자연스럽게" (096)) TONE_MARKS: a patch of
# tone evened by hand: {"<pid>": [mark, ...]} (a cut's own constant), a mark = an ellipse on the face's landmarks (tone_mark_make: its centre
# anchored as a face mark's, tri / bary; rx, ry: the radii as shares of the face's width; ang: degrees against the face's own across axis) in
# which the brightness (y: 0..1) and the colour (c: 0..1) are taken to the smooth surface the person's skin round the ellipse gives (a membrane
# through it, solved on a coarse grid: what is finer than the grid, the pores and the grain, stays). lean +1: the brightness only up (a shade, a
# vein), -1: only down (a light). t0, t1: the frames it is on. Only on the person's own skin; a mark with "on": "lip" ("upper_lip", "lower_lip":
# that lip alone) lies on the lips instead (021 "입술 튼부분 자연스럽게 잡기": a pale peeled patch on the upper lip, many times a flake's width:
# 입술 각질 leaves it), its skin the lips themselves. "cover": (lo, hi): the mark is on only as far as its ellipse is the person's skin (the
# share of it; 096: hands and a sleeve sweep before the face, and a mark half under them evened the hand's edge into the cheek).
# "cover_layer": (lo, hi): the same, the share counted on the part layer's skin alone (with PART_MASKS; 096 f5: a sleeve over the whole
# mark was all "skin" to the masks before the layer's, and the mark evened the sleeve's stripes). "like": levels
# (True: 10): the skin round the ellipse is only what is coloured as the skin in it, and what in it is another thing's colour is left (074: a
# scab right under a cap's brim, whose teal the membrane took for skin). None = off.
TONE_MARKS = None
TONE_MARK_GRID = 6.0          # the membrane's grid: this many cells across the ellipse's smaller radius
TONE_MARK_SOFT = 0.4          # an ellipse's edge: soft over this share of its radii beyond it (a mark's own "soft" over it)


def _job_skin(job, M, hY: int, wY: int) -> Optional[np.ndarray]:
    """0..1 at Y's size: the person's own skin on this frame (the part layer's when the job has it, else the skin's and the neck's masks)."""
    ok = getattr(job, "_part_ok", None)
    if ok is not None and getattr(ok, "shape", None) == (hY, wY):
        return np.clip(ok, 0.0, 1.0).astype(np.float32)
    out = None
    for nm_ in ("skin", "skinx", "neck"):
        if job.masks.get(nm_) is not None:
            m_ = np.clip(M(job.masks[nm_], (hY, wY)).astype(np.float32), 0.0, 1.0)
            out = m_ if out is None else np.maximum(out, m_)
    return out


def _face_axes(L) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The face's own axes from its landmarks: (across, down), unit vectors (down: the nose's root to the chin, which holds on a profile too);
    None when those landmarks are not there."""
    try:
        if not np.isfinite(L[[8, 27]]).all():
            return None
        d = (L[8] - L[27]).astype(np.float64)
        n = float(np.hypot(*d))
        if n < 4.0:
            return None
        d /= n
        return np.array([d[1], -d[0]], np.float32), d.astype(np.float32)
    except Exception:
        return None


def _person_cfg(const, base: dict, pid) -> Optional[dict]:
    """A per-person constant's values ({"<pid>" | "*": {} | {...}}) for a person, over `base`; None: not for this person."""
    if not isinstance(const, dict):
        return None
    e = const.get(str(int(pid)), const.get("*"))
    if e is None or e is False:
        return None
    c = dict(base)
    if isinstance(e, dict):
        c.update(e)
    return c


def _skin_zone(job, zones, L, wf: float, M, hY: int, wY: int, r, soft: float) -> Optional[np.ndarray]:
    """0..1 on the piece r = (y0, y1, x0, x1) of Y: the zones of SKIN_CAST / SKIN_HUE / RED_SPOTS ("face" | "all", "neck", "jaw", "lip", "nose", "glabella", "root"); None: none
    of them can be laid (no such mask, no landmarks)."""
    y0, y1, x0, x1 = r
    zones = (zones,) if isinstance(zones, str) else tuple(zones or ())
    z = None

    def add(m_):
        nonlocal z
        z = m_ if z is None else np.maximum(z, m_)
    if "face" in zones or "all" in zones:
        add(np.ones((y1 - y0, x1 - x0), np.float32))
    if "neck" in zones and job.masks.get("neck") is not None:
        add(np.clip(M(job.masks["neck"], (hY, wY))[y0:y1, x0:x1].astype(np.float32), 0.0, 1.0))
    sf = max(1.0, float(soft) * wf)
    if "nose" in zones:
        # (024, a face seen from below and soft: the part finder's nose is two crescents round the tip, the ridge its pimples sit on is not in
        # it) the part's nose and the landmarks' nose, both where both are there
        if job.masks.get("p_nose") is not None:
            n_ = np.clip(M(job.masks["p_nose"], (hY, wY))[y0:y1, x0:x1].astype(np.float32), 0.0, 1.0)
            if float(n_.max()) > 0.5:
                add(np.clip(cv2.GaussianBlur(_grow(n_, 0.6 * sf), (0, 0), max(1.0, 0.5 * sf)), 0.0, 1.0))
        if L is not None and np.isfinite(L[27:36]).all():
            n_ = np.zeros((y1 - y0, x1 - x0), np.float32)
            pts_ = L[27:36]
            if np.isfinite(L[[39, 42]]).all():
                # (a face seen from below: the landmarks' nose is short, its root well under the eyes) up to between the eyes' inner corners
                pts_ = np.vstack([pts_, 0.5 * (L[39] + L[42])[None]])
            hull = cv2.convexHull((pts_ - np.array([x0, y0], np.float32)).astype(np.float32))
            cv2.fillConvexPoly(n_, np.round(hull).astype(np.int32), 1.0)
            add(np.clip(cv2.GaussianBlur(_grow(n_, 1.2 * sf), (0, 0), max(1.0, 0.6 * sf)), 0.0, 1.0))
    if "glabella" in zones and L is not None and np.isfinite(L[[21, 22, 27, 39, 42]]).all():
        # between the brows: their inner ends, the nose's root, between the eyes' inner corners
        n_ = np.zeros((y1 - y0, x1 - x0), np.float32)
        pts_ = np.vstack([L[[21, 22, 27]], 0.5 * (L[39] + L[42])[None], (0.5 * (L[21] + L[22]) + 0.35 * (0.5 * (L[21] + L[22]) - L[27]))[None]])
        hull = cv2.convexHull((pts_ - np.array([x0, y0], np.float32)).astype(np.float32))
        cv2.fillConvexPoly(n_, np.round(hull).astype(np.int32), 1.0)
        add(np.clip(cv2.GaussianBlur(_grow(n_, 0.8 * sf), (0, 0), max(1.0, 0.6 * sf)), 0.0, 1.0))
    if "root" in zones and L is not None and np.isfinite(L[[21, 22, 28, 39, 42]]).all():
        # the nose's root and the hollows either side of it: from the brows' inner ends down to the eyes' inner corners (037, 060: a red
        # patch beside the root, "the pimple between the brows", is no spot at this size: a matter of colour)
        n_ = np.zeros((y1 - y0, x1 - x0), np.float32)
        pts_ = np.vstack([L[[21, 22, 42, 28, 39]]])
        hull = cv2.convexHull((pts_ - np.array([x0, y0], np.float32)).astype(np.float32))
        cv2.fillConvexPoly(n_, np.round(hull).astype(np.int32), 1.0)
        add(np.clip(cv2.GaussianBlur(_grow(n_, 0.4 * sf), (0, 0), max(1.0, 0.6 * sf)), 0.0, 1.0))
    ax = _face_axes(L) if L is not None else None
    if ax is not None and ("jaw" in zones or "lip" in zones):
        u, d = ax
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        pd = (xx - L[27, 0]) * d[0] + (yy - L[27, 1]) * d[1]
        if "jaw" in zones and np.isfinite(L[[62, 66]]).all():
            m0 = float(((L[62] + L[66]) * 0.5 - L[27]) @ d)
            add(_ss(m0, m0 + sf, pd))
        if "lip" in zones and np.isfinite(L[[33, 51, 48, 54]]).all():
            pu = (xx - L[27, 0]) * u[0] + (yy - L[27, 1]) * u[1]
            a_, b_ = float((L[33] - L[27]) @ d), float((L[51] - L[27]) @ d)
            # across: from one corner of the mouth to the other as they lie on this frame (a face turned away is short on its far side: a
            # band as wide either side of the lip's middle ran out onto the far cheek's edge, 008)
            c48, c54 = float((L[48] - L[27]) @ u), float((L[54] - L[27]) @ u)
            lo_, hi_ = min(c48, c54) - 0.02 * wf, max(c48, c54) + 0.02 * wf
            add(_ss(a_ - 0.2 * sf, a_ + 0.8 * sf, pd) * (1.0 - _ss(b_ - 0.5 * sf, b_ + 0.5 * sf, pd)) * _ss(lo_ - sf, lo_, pu) * (1.0 - _ss(hi_, hi_ + sf, pu)))
    return z


def _keep_extra(job, shape, r, w) -> None:
    """Marks the piece r = (y0, y1, x0, x1) of Y with w (0..1) as worked by a hand-set stage: PART_MASKS' takeback leaves it."""
    ke = getattr(job, "_keep_extra", None)
    if ke is None or ke.shape != tuple(shape):
        ke = np.zeros(shape, np.float32)
    y0, y1, x0, x1 = r
    ke[y0:y1, x0:x1] = np.maximum(ke[y0:y1, x0:x1], np.clip(w, 0.0, 1.0))
    job._keep_extra = ke


# (12/03, WANNA GO main: "코 여드름 자연스럽게 잡기", one member's nose on sixteen shots: a dark scab on the ridge, red dots on the wings. With
# PART_MASKS the blemish stage keeps off the nose; a face mark's fill is held too tight for a scab this strong (its dark core counts as a
# nostril's gap, 024 f0) and on a face seen from below the landmarks do not hold a mark's place) RED_SPOTS: {"<pid>" | "*": {} | {...}}: in
# the zones (the nose) a spot is (a) what is redder than the skin on every side of it (its colour across the skin's hue, what an opening at
# `reach` / 2 spot sizes takes away: `red` 8-bit levels) and (b), on the nose's ridge only (the band `ridge` x the face's width either side of the line from between the
# eyes to the tip), what is darker than the skin on every side by `scab` levels (a closing; 024 f0: the scab is 12 levels down and no redder in itself); and is
# no larger than `size` x the face's width. Its brightness is lifted to the skin's round it (never darkened, at most `cap`; off the ridge by
# `lift_red` of that: a red dot on a wing is a matter of colour, and the wing's own shade stays) and its colour taken to it, the grain kept,
# the edge feathered. What is far darker than the skin round (a nostril: under `far` of it) with a margin (the rims),
# and a long thin run (a crease: `long`), are left. `at`: {"<frame>": [[x, y, r], ...]} (the picture's px): a spot known to be within r of
# that place on that frame (a pimple held through a shot's blurred frames): there a spot is what stands out by `at_k` of what a found one
# must, and the place stands for the zone and the ridge; `at_side`: a held place on the face's outline against something darker (a brim):
# what is nearer that dark in brightness than the skin is left; `find`: False: none is looked for elsewhere. None = off.
RED_SPOTS = None
RED_SPOTS_ON = dict(k=1.0, zone=("nose",), soft=0.06, size=0.035, reach=2.5, red=(1.2, 2.5), scab=(4.0, 8.0), low=0.2, core=0.6, ridge=0.07, ridge_up=0.08, lift=1.0, lift_red=0.5,
                    cap=0.08, far=(0.55, 0.7), far_margin=0.03, long=(2.2, 3.0), min=0.006, ref=(20.0, 80.0), dark=(0.05, 0.12), feather=0.3, min_face=0.0,
                    outline=None, at=None, at_k=0.5, at_side=None, find=True)
_RED_DBG = None


def _red_spots_pass(Y, Cb, Cr, rf, y_per_src: float, M):
    """RED_SPOTS: see the constant."""
    hY, wY = Y.shape
    hC, wC = Cb.shape
    same = (hC, wC) == (hY, wY)
    for job in rf.jobs:
        c = _person_cfg(RED_SPOTS, RED_SPOTS_ON, job.pid)
        if c is None or float(c.get("k", 0)) <= 0 or job.wf_src <= 0:
            continue
        if float(job.wf_src) < float(c.get("min_face", 0.0) or 0.0):
            continue                # (a face this small, source px: a pimple is a pixel or two there, and the grain's flecks are as large)
        ok = _job_skin(job, M, hY, wY)
        fm = job.masks.get("p_face") if job.masks.get("p_face") is not None else job.masks.get("skin")
        if ok is None or fm is None:
            continue
        wf = float(job.wf_src) * y_per_src
        L = np.asarray(job.face, np.float32)[:, :2] * y_per_src if job.face is not None else None
        r0 = _roi(ok, 4)
        if r0 is None:
            continue
        a0, a1, b0, b1 = r0
        z0 = _skin_zone(job, c.get("zone"), L, wf, M, hY, wY, r0, float(c.get("soft", 0.06)))
        if z0 is None or float(z0.max()) < 0.05:
            continue
        s_ = max(2.0, float(c.get("size", 0.035)) * wf)                 # a spot's size, px
        # the skin's hue: the face's skin outside the zones, between its brightness percentiles
        fz = np.clip(M(fm, (hY, wY))[a0:a1, b0:b1].astype(np.float32), 0.0, 1.0) * ok[a0:a1, b0:b1]
        Ya = Y[a0:a1, b0:b1]
        if same:
            cba, cra = Cb[a0:a1, b0:b1], Cr[a0:a1, b0:b1]
        else:
            e0, e1 = int(a0 * hC / hY), min(hC, int(np.ceil(a1 * hC / hY)))
            f0, f1 = int(b0 * wC / wY), min(wC, int(np.ceil(b1 * wC / wY)))
            if e1 - e0 < 2 or f1 - f0 < 2:
                continue
            cba = cv2.resize(Cb[e0:e1, f0:f1], (b1 - b0, a1 - a0), interpolation=cv2.INTER_LINEAR)
            cra = cv2.resize(Cr[e0:e1, f0:f1], (b1 - b0, a1 - a0), interpolation=cv2.INTER_LINEAR)
        sel = (fz > 0.9) & (Ya > 0.06) & (z0 < 0.05)
        if int(sel.sum()) < 150:
            sel = (fz > 0.9) & (Ya > 0.06)
        if int(sel.sum()) < 150:
            continue
        lo, hi = c.get("ref", (20.0, 80.0))
        q0, q1 = np.percentile(Ya[sel], [float(lo), float(hi)])
        band = sel & (Ya >= q0) & (Ya <= q1)
        if int(band.sum()) < 80:
            continue
        rcb, rcr = float(np.median(cba[band] / Ya[band])), float(np.median(cra[band] / Ya[band]))
        nr = float(np.hypot(rcb, rcr))
        if nr < 0.03:
            continue
        hb, hr = rcb / nr, rcr / nr
        qb, qr = hr, -hb                                                # across the skin's hue, towards red
        # the zone's own box
        zr = _roi(z0, int(3 * s_ * float(c.get("reach", 2.5))) + 4)
        if zr is None:
            continue
        y0, y1, x0, x1 = zr
        zc = z0[y0:y1, x0:x1]
        okz = ok[a0:a1, b0:b1][y0:y1, x0:x1]
        old = getattr(job, "_part_old", None)
        if old is not None and old.shape == (hY, wY):
            okz = np.maximum(okz, np.minimum(np.clip(old[a0:a1, b0:b1][y0:y1, x0:x1].astype(np.float32) * 1.4, 0.0, 1.0), zc))
        Yz = Ya[y0:y1, x0:x1]
        ok0_ = okz                      # (the skin as the masks have it, before `outline` adds what looks like skin)
        sg = max(0.8, 0.004 * wf)
        Ys = cv2.GaussianBlur(Yz, (0, 0), sg)
        cbs = cv2.GaussianBlur(np.ascontiguousarray(cba[y0:y1, x0:x1]), (0, 0), sg)
        crs = cv2.GaussianBlur(np.ascontiguousarray(cra[y0:y1, x0:x1]), (0, 0), sg)
        dk = c.get("dark", (0.05, 0.12))
        # what is far darker than the skin round it (a nostril, a deep crease)
        Yb = cv2.GaussianBlur(Yz, (0, 0), max(2.0, 0.05 * wf))
        fr = c.get("far", (0.55, 0.7))
        far0 = 1.0 - _ss(float(fr[0]), float(fr[1]), Ys / np.maximum(Yb, 1e-3))
        ol_ = c.get("outline")
        fbig_ = None
        if ol_:
            # (094, 100, 109: the pimple on the nose's ridge seen from the side lies on the face's very outline, against a cap's brim or the sky:
            # the masks of the skin fade out before it, and the brim's dark kept it out with the margin meant for a nostril) `outline` (the
            # share of skin round a "far too dark" piece from which it is the face's own, a nostril, a crease; True: 0.7): in the zone the
            # skin is also what looks like the person's skin, not far darker than what is round it and coloured as the skin is or more (a
            # sky, a wall, a brim are not), and a far too dark piece with less skin than that round it (the dark of something else at the
            # face's outline), or one that runs out of the zone's box, is left out itself but takes no margin round it
            al_s = cbs * hb + crs * hr
            col_ = _ss(0.4, 0.7, al_s / np.maximum(Ys * nr, 1e-4))
            like = (1.0 - far0) * col_
            okz = np.maximum(okz, np.clip(zc * 1.5, 0.0, 1.0) * like)
            in_ = float(0.7 if ol_ is True else ol_)
            fb_ = (far0 > 0.5).astype(np.uint8)
            nf_, labf, stf, _ = cv2.connectedComponentsWithStats(fb_, connectivity=8)
            fbig_ = np.zeros(nf_, bool)
            hz_, wz_ = far0.shape
            kr2_ = max(2, int(round(0.02 * wf)))
            se2_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kr2_ + 1, 2 * kr2_ + 1))
            for i_ in range(1, nf_):
                x_, y_, w_, h_, a_ = stf[i_]
                if x_ <= 0 or y_ <= 0 or x_ + w_ >= wz_ or y_ + h_ >= hz_:
                    fbig_[i_] = True
                    continue
                u0, u1, v0, v1 = max(0, y_ - kr2_ - 1), min(hz_, y_ + h_ + kr2_ + 1), max(0, x_ - kr2_ - 1), min(wz_, x_ + w_ + kr2_ + 1)
                ci_ = (labf[u0:u1, v0:v1] == i_).astype(np.uint8)
                rg_ = (cv2.dilate(ci_, se2_) > 0) & (fb_[u0:u1, v0:v1] == 0)
                fbig_[i_] = int(rg_.sum()) < 8 or float(col_[u0:u1, v0:v1][rg_].mean()) < in_
            # (with its own soft fringe: what is nearly as dark right beside it)
            kr3_ = max(2, int(round(0.01 * wf)))
            fbig_ = cv2.dilate(fbig_[labf].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kr3_ + 1, 2 * kr3_ + 1))) > 0
        wv = _ss(0.3, 0.9, okz) * _ss(float(dk[0]), float(dk[1]), Ys)
        # a spot stands out of the skin round it on every side: what a closing (the dark) or an opening (the red) at the spot's size takes
        # away. The slope of a shade (the nose's dark side, 008 f0) is not that, however steep
        q = cbs * qb + crs * qr
        kr_ = max(2, int(round(0.5 * float(c.get("reach", 2.5)) * 0.5 * s_)))
        se_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kr_ + 1, 2 * kr_ + 1))
        rq = (q - cv2.morphologyEx(q, cv2.MORPH_OPEN, se_)) * 224.0             # redder than the skin round it, 8-bit levels
        ov = c.get("red", (1.2, 2.5))
        sp = _ss(float(ov[0]), float(ov[1]), rq)
        rg = float(c.get("ridge", 0.07) or 0.0)
        sc_ = c.get("scab")
        rd_ = None
        rY_ = None
        if sc_ and rg > 0 and L is not None and np.isfinite(L[[30, 39, 42]]).all():
            # the ridge: from between the eyes' inner corners to the tip
            o_ = np.array([b0 + x0, a0 + y0], np.float32)
            p0_, p1_ = 0.5 * (L[39] + L[42]) - o_, L[30] - o_
            ax_ = p1_ - p0_
            ln_ = float(np.hypot(*ax_))
            if ln_ > 4.0:
                ax_ = ax_ / ln_
                gy_, gx_ = np.mgrid[0:y1 - y0, 0:x1 - x0].astype(np.float32)
                al_ = (gx_ - p0_[0]) * ax_[0] + (gy_ - p0_[1]) * ax_[1]
                la_ = np.abs(-(gx_ - p0_[0]) * ax_[1] + (gy_ - p0_[1]) * ax_[0])
                up_ = float(c.get("ridge_up", 0.08))          # where the ridge starts, x its length from between the eyes (below 0: up between the brows)
                rd_ = _ss(up_ * ln_, (up_ + 0.12) * ln_, al_) * (1.0 - _ss(ln_ - 0.03 * wf, ln_ + 0.02 * wf, al_)) * (1.0 - _ss(rg * wf, 1.4 * rg * wf, la_))
                rY_ = (cv2.morphologyEx(Ys, cv2.MORPH_CLOSE, se_) - Ys) * 219.0   # darker than the skin round it, levels
                sp = np.maximum(sp, _ss(float(sc_[0]), float(sc_[1]), rY_) * rd_)
        sp = sp * np.clip(zc * 1.5, 0.0, 1.0) * wv
        # what is far darker than the skin round it and a margin round it: left
        fg_ = max(1, int(round(float(c.get("far_margin", 0.012)) * wf)))
        far = far0 if fbig_ is None else np.where(fbig_, 0.0, far0).astype(np.float32)
        far = np.clip(cv2.GaussianBlur(cv2.dilate(far, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * fg_ + 1, 2 * fg_ + 1))), (0, 0), max(1.0, 0.5 * fg_)) * 1.3,
                      0.0, 1.0)
        if fbig_ is not None:
            far = np.maximum(far, far0)
        sp = sp * (1.0 - far)
        # (024 f13: the ridge's pimple, half of it under the full threshold, was lifted in its core only and stayed as a dot) a spot is taken
        # whole: every piece that is a little over (`low`) and has a core well over (`core`)
        lo_t, hi_t = float(c.get("low", 0.2)), float(c.get("core", 0.6))
        # (094: the pimple on the nose's outline was found on 41 frames of 48: on the 7 where the head moves fastest its red is smeared, the
        # landmarks' ridge and the nose's zone slide off it, and it was back for those frames) `at`: {"<frame>": [[x, y, r], ...]} (the
        # picture's own px): a spot known to be within r of that place on that frame (held through a shot from the frames it is found on).
        # There the spot is what is redder or darker than the skin round it by `at_k` (0.5) of what a found one must be, whatever its size
        # and shape; the place itself stands for the zone and the ridge (the full lift). `find`: False: no spot is looked for elsewhere
        hd_, Kh_, hold_, gs_ = None, None, None, None
        at_ = c.get("at")
        if isinstance(at_, dict):
            pl_ = at_.get(str(int(rf.t)))
            if pl_:
                hd_ = np.zeros(sp.shape, np.uint8)
                pxy_ = getattr(rf, "piece_xy", (0, 0))          # (the planes are a person's piece of the picture: APPLY_ROI)
                hc_ = []
                for e_ in pl_:
                    cx_, cy_ = int(round(float(e_[0]) * y_per_src - pxy_[0] - (b0 + x0))), int(round(float(e_[1]) * y_per_src - pxy_[1] - (a0 + y0)))
                    cv2.circle(hd_, (cx_, cy_), max(1, int(round(float(e_[2]) * y_per_src))), 1, -1)
                    hc_.append((cx_, cy_))
                if not hd_.any():
                    hd_ = None
        if hd_ is not None:
            hk_ = float(c.get("at_k", 0.5))
            sph_ = _ss(float(ov[0]) * hk_, float(ov[1]) * hk_, rq)
            if sc_:
                rYh_ = rY_ if rY_ is not None else (cv2.morphologyEx(Ys, cv2.MORPH_CLOSE, se_) - Ys) * 219.0
                sph_ = np.maximum(sph_, _ss(float(sc_[0]) * hk_, float(sc_[1]) * hk_, rYh_))
            Kh_ = (hd_ > 0) & (sph_ * wv * (1.0 - far) > lo_t)
            as_ = c.get("at_side")
            if as_:
                # (094: the place lies on the nose's outline against a cap's brim: half its disc is the brim, as dark again as the pimple and
                # coloured near enough the skin to pass for it with `outline`: lifted, it was a pale patch on the brim, and the fill's level
                # was half the brim's) `at_side`: what round a held place (1.5 spot sizes) is nearer in brightness to the dark there (the
                # 10th percentile) than to the skin (the 85th) is the other thing: out of the spot, of its lift, and of the skin the fill
                # is taken from. Nothing where the place has no such dark beside it (the two levels less than 0.08 apart)
                gs_ = np.ones(sp.shape, np.float32)
                sa_, sb_ = (0.3, 0.45) if as_ is True else (float(as_[0]), float(as_[1]))     # (between the dark, 0, and the skin, 1)
                rr_ = max(4, int(round(1.5 * s_)))
                hz_, wz_ = sp.shape
                for cx_, cy_ in hc_:
                    u0, u1, v0, v1 = max(0, cy_ - rr_), min(hz_, cy_ + rr_ + 1), max(0, cx_ - rr_), min(wz_, cx_ + rr_ + 1)
                    if u1 - u0 < 4 or v1 - v0 < 4:
                        continue
                    bk_ = Ys[u0:u1, v0:v1]
                    pl0_, ph0_ = (float(v_) for v_ in np.percentile(bk_, [10.0, 85.0]))
                    if ph0_ - pl0_ <= 0.08:
                        continue
                    gy_, gx_ = np.mgrid[u0:u1, v0:v1].astype(np.float32)
                    fa_ = np.clip((rr_ - np.hypot(gx_ - cx_, gy_ - cy_)) / max(1.0, 0.3 * rr_), 0.0, 1.0)
                    gs_[u0:u1, v0:v1] = np.minimum(gs_[u0:u1, v0:v1], 1.0 - fa_ * (1.0 - _ss(pl0_ + sa_ * (ph0_ - pl0_), pl0_ + sb_ * (ph0_ - pl0_), bk_)))
                Kh_ = Kh_ & (gs_ > 0.5)
                wv = wv * gs_
            hf_ = max(1.0, 0.3 * s_)
            hold_ = np.clip(cv2.GaussianBlur(cv2.dilate(hd_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(hf_) + 1, 2 * int(hf_) + 1))).astype(np.float32),
                                             (0, 0), hf_) * 1.5, 0.0, 1.0)
            if not Kh_.any():
                Kh_, hold_ = None, None
        if c.get("find", True) is False:
            sp = np.zeros_like(sp)
        n_, lab, st, _ = cv2.connectedComponentsWithStats((sp > lo_t).astype(np.uint8), connectivity=8)
        if n_ <= 1 and Kh_ is None:
            continue
        mx_ = np.zeros(n_, np.float32)
        np.maximum.at(mx_, lab.ravel(), sp.ravel())
        lg = c.get("long", (2.2, 3.0))
        amin = (float(c.get("min", 0.006)) * wf) ** 2
        keep = np.zeros(n_, bool)
        for i in range(1, n_):
            if mx_[i] < hi_t or st[i, cv2.CC_STAT_AREA] < max(4.0, amin):
                continue
            if st[i, cv2.CC_STAT_AREA] >= 12:
                ys_, xs_ = _comp_yx(lab, st, i)
                (_, _), (w2, h2), _ = cv2.minAreaRect(np.column_stack([xs_, ys_]).astype(np.float32))
                if max(w2, h2) > float(lg[0]) * s_:
                    continue                                            # (a red area, a long run: no spot)
                if max(w2, h2) > float(lg[1]) * max(1.0, min(w2, h2)) and max(w2, h2) > 1.2 * s_:
                    continue                                            # (long and thin: a crease, a rim)
            keep[i] = True
        K = keep[lab]
        if Kh_ is not None:
            K = K | Kh_
        if not K.any():
            continue
        g_ = max(1, int(round(0.3 * s_)))
        Kg = cv2.dilate(K.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g_ + 1, 2 * g_ + 1)))
        fe = max(1.0, float(c.get("feather", 0.3)) * s_)
        W = np.clip(cv2.GaussianBlur(Kg.astype(np.float32), (0, 0), fe) * 1.5, 0.0, 1.0)
        zw_ = np.clip(zc * 1.5, 0.0, 1.0)
        if hold_ is not None:
            zw_ = np.maximum(zw_, hold_)
        W = float(np.clip(c.get("k", 1.0), 0.0, 1.0)) * W * zw_ * _ss(0.3, 0.9, okz) * (1.0 - far)
        if gs_ is not None:
            W = W * gs_
        # the skin round the spots (the spots themselves and what is far too dark out of it)
        g2 = max(1, int(round(0.5 * s_)))
        wb = wv * (1.0 - cv2.dilate(K.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g2 + 1, 2 * g2 + 1))).astype(np.float32)) * (1.0 - far)
        sf_ = max(2.0, 0.8 * s_)
        den = cv2.GaussianBlur(wb, (0, 0), sf_)
        fill = lambda P_: cv2.GaussianBlur(P_ * wb, (0, 0), sf_) / np.maximum(den, 1e-3)
        W = W * _ss(0.02, 0.1, den)
        if float(W.max()) < 0.02:
            continue
        dY = np.clip(fill(Ys) - Ys, 0.0, float(c.get("cap", 0.08))) * float(c.get("lift", 1.0))
        lr_ = float(np.clip(c.get("lift_red", 0.5), 0.0, 1.0))
        lf_ = (lr_ if rd_ is None else rd_ + (1.0 - rd_) * lr_)
        if hold_ is not None:
            lf_ = np.maximum(lf_, hold_)
        dY = dY * lf_
        dCb = np.clip(fill(cbs) - cbs, -0.08, 0.08)
        dCr = np.clip(fill(crs) - crs, -0.08, 0.08)
        Y[a0 + y0:a0 + y1, b0 + x0:b0 + x1] = Yz + W * dY
        if same:
            Cb[a0 + y0:a0 + y1, b0 + x0:b0 + x1] += W * dCb
            Cr[a0 + y0:a0 + y1, b0 + x0:b0 + x1] += W * dCr
        else:
            g0, g1 = int((a0 + y0) * hC / hY), min(hC, int(np.ceil((a0 + y1) * hC / hY)))
            h0, h1 = int((b0 + x0) * wC / wY), min(wC, int(np.ceil((b0 + x1) * wC / wY)))
            if g1 - g0 >= 2 and h1 - h0 >= 2:
                Cb[g0:g1, h0:h1] += cv2.resize(W * dCb, (h1 - h0, g1 - g0), interpolation=cv2.INTER_AREA)
                Cr[g0:g1, h0:h1] += cv2.resize(W * dCr, (h1 - h0, g1 - g0), interpolation=cv2.INTER_AREA)
        _keep_extra(job, (hY, wY), (a0 + y0, a0 + y1, b0 + x0, b0 + x1), W)
        if _RED_DBG is not None:
            _RED_DBG.setdefault(int(job.pid), []).append(dict(r=(a0 + y0, a0 + y1, b0 + x0, b0 + x1), sp=sp, K=K, W=W, rq=rq, far=far, dY=dY, n=int(keep.sum()), Ys=Ys, Yb=Yb, crs=crs, zc=zc, okz=okz, far0=far0,
                                                              ok0=ok0_, rY=rY_, rd=rd_, piece=getattr(rf, "piece_xy", (0, 0))))
    return Y, Cb, Cr


_CAST_DBG = None


def _skin_cast_pass(Y, Cb, Cr, rf, y_per_src: float, M):
    """SKIN_CAST and SKIN_HUE: see the constants."""
    hY, wY = Y.shape
    hC, wC = Cb.shape
    same = (hC, wC) == (hY, wY)
    for job in rf.jobs:
        cc = _person_cfg(SKIN_CAST, SKIN_CAST_ON, job.pid)
        ch = _person_cfg(SKIN_HUE, SKIN_HUE_ON, job.pid)
        if (cc is None and ch is None) or job.wf_src <= 0:
            continue
        ok = _job_skin(job, M, hY, wY)
        fm = job.masks.get("p_face") if job.masks.get("p_face") is not None else job.masks.get("skin")
        if ok is None or fm is None:
            continue
        wf = float(job.wf_src) * y_per_src
        r = _roi(ok, 4)
        if r is None:
            continue
        y0, y1, x0, x1 = r
        okr = ok[y0:y1, x0:x1]
        L = np.asarray(job.face, np.float32)[:, :2] * y_per_src if job.face is not None else None
        if same:
            c0, c1, d0, d1 = y0, y1, x0, x1
            Yc, okc = Y[y0:y1, x0:x1], okr
        else:
            c0, c1 = int(y0 * hC / hY), min(hC, int(np.ceil(y1 * hC / hY)))
            d0, d1 = int(x0 * wC / wY), min(wC, int(np.ceil(x1 * wC / wY)))
            if c1 - c0 < 2 or d1 - d0 < 2:
                continue
            Yc = cv2.resize(Y[y0:y1, x0:x1], (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
            okc = cv2.resize(okr, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
        fc = np.clip(M(fm, (hC, wC))[c0:c1, d0:d1].astype(np.float32), 0.0, 1.0) * okc
        sel = (fc > 0.9) & (Yc > 0.06)
        if int(sel.sum()) < 150:
            continue
        wfc = wf * (wC / float(wY))
        dist = None
        for c, hue in ((cc, False), (ch, True)):
            if c is None or float(c.get("k", 0)) <= 0:
                continue
            z = _skin_zone(job, c.get("zone"), L, wf, M, hY, wY, r, float(c.get("soft", 0.05)))
            if z is None:
                continue
            zc = z if same else cv2.resize(z, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA)
            okz, dz = okc, None
            zs_ = c.get("zone")
            zall_ = (zs_,) if isinstance(zs_, str) else tuple(zs_ or ())
            zs_ = tuple(z_ for z_ in zall_ if z_ in ("nose", "lip"))
            if zs_ and getattr(job, "_part_old", None) is not None:
                # (024: the part layer's retouchable skin leaves the nostrils and the nose's wings out, and seen from below that is the tip and
                # the ridge the pimples sit on; 008: on a blurred face the nose's and the lips' margins meet and the skin above the lip is
                # out) on the nose and above the lip the skin is also what the masks held before the layer's (the wings in, softly; the eyes,
                # the brows and the lips out)
                zn = _skin_zone(job, zs_, L, wf, M, hY, wY, r, float(c.get("soft", 0.05)))
                if zn is not None:
                    tn = np.clip(job._part_old[y0:y1, x0:x1].astype(np.float32) * 1.4, 0.0, 1.0)
                    nz = np.minimum(tn, zn)
                    okz = np.maximum(okc, nz if same else cv2.resize(nz, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA))
                    _keep_extra(job, (hY, wY), (y0, y1, x0, x1), nz * float(np.clip(c.get("k", 0.7), 0.0, 1.0)))
            if "root" in zall_ and L is not None and np.isfinite(L[36:48]).all():
                # (037, 060: the red patch beside the nose's root lies in the hollow between the brow's inner end and the eye's inner corner,
                # which the masks keep out with the brows and the eyes) beside the root the skin is all of the zone but the eyes' own openings
                # with a small margin (a brow's hairs are dark and not red: the colour's turn does nothing to them)
                zn = _skin_zone(job, ("root",), L, wf, M, hY, wY, r, float(c.get("soft", 0.05)))
                if zn is not None:
                    ey_ = np.zeros((y1 - y0, x1 - x0), np.float32)
                    for a_, b_ in ((36, 42), (42, 48)):
                        hl_ = cv2.convexHull((L[a_:b_] - np.array([x0, y0], np.float32)).astype(np.float32))
                        cv2.fillConvexPoly(ey_, np.round(hl_).astype(np.int32), 1.0)
                    ey_ = np.clip(cv2.GaussianBlur(_grow(ey_, max(1.0, 0.03 * wf)), (0, 0), max(1.0, 0.012 * wf)), 0.0, 1.0)
                    nz = zn * (1.0 - ey_)
                    okz = np.maximum(okz, nz if same else cv2.resize(nz, (d1 - d0, c1 - c0), interpolation=cv2.INTER_AREA))
                    _keep_extra(job, (hY, wY), (y0, y1, x0, x1), nz * float(np.clip(c.get("k", 0.7), 0.0, 1.0)))
            cb, cr = Cb[c0:c1, d0:d1], Cr[c0:c1, d0:d1]
            # the skin's own colour for its brightness: the face's skin outside the zones, between its brightness percentiles `ref`
            out_ = sel & (zc < 0.05)               # (the zones' own grey or red is not what the skin is measured by)
            if int(out_.sum()) < 150:
                out_ = sel
            lo, hi = c.get("ref", (20.0, 80.0))
            q0, q1 = np.percentile(Yc[out_], [float(lo), float(hi)])
            band = out_ & (Yc >= q0) & (Yc <= q1)
            if int(band.sum()) < 80:
                continue
            rcb = float(np.median(cb[band] / Yc[band]))
            rcr = float(np.median(cr[band] / Yc[band]))
            nr = float(np.hypot(rcb, rcr))
            if nr < 0.03:
                continue                           # (a face without colour of its own: nothing to go by)
            hb, hr = rcb / nr, rcr / nr
            if hue and (c.get("to") is not None or c.get("by")):
                # (the hue asked for, degrees, atan2(Cr, -Cb): `to` a hue, `by` so many degrees off the skin's own, below 0 towards yellow)
                a_ = np.radians(float(c["to"])) if c.get("to") is not None else float(np.arctan2(hr, -hb)) + np.radians(float(c["by"]))
                hb, hr = -float(np.cos(a_)), float(np.sin(a_))
            dk = c.get("dark", (0.05, 0.12))
            w = float(np.clip(c.get("k", 0.7), 0.0, 1.0)) * np.clip(zc, 0.0, 1.0) * _ss(0.3, 0.9, okz) * _ss(float(dk[0]), float(dk[1]), Yc)
            br = c.get("bright")
            if br is not None:
                q9 = float(np.percentile(Yc[sel], 90.0))
                w = w * (1.0 - _ss(float(br[0]) * q9, float(br[1]) * q9, Yc))
            eg = c.get("edge")
            if eg is not None and float(eg[1]) > 0:
                if okz is not okc:
                    dz = cv2.distanceTransform((okz > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
                elif dist is None:
                    dist = cv2.distanceTransform((okc > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
                w = w * _ss(float(eg[0]) * wfc, float(eg[1]) * wfc, dz if dz is not None else dist)
            if _CAST_DBG is not None:
                _CAST_DBG.setdefault(int(job.pid), []).append(dict(hue=hue, r=(c0, c1, d0, d1), z=zc, ok=okz, w=w, ok0=okc,
                                                                   old=None if getattr(job, "_part_old", None) is None else job._part_old[y0:y1, x0:x1]))
            along = cb * hb + cr * hr
            if not hue:
                da = np.clip(Yc * nr - along, 0.0, float(c.get("cap", 0.04)))
                Cb[c0:c1, d0:d1] = cb + w * da * hb
                Cr[c0:c1, d0:d1] = cr + w * da * hr
            else:
                # across the skin's hue, towards red (Cb and Cr both up): what is over the tolerance goes
                qb, qr = hr, -hb
                over = cb * qb + cr * qr
                tol = float(np.tan(np.radians(float(c.get("tol", 3.0)))))
                do = np.clip(over - tol * np.maximum(along, 0.0), 0.0, float(c.get("cap", 0.03)))
                Cb[c0:c1, d0:d1] = cb - w * do * qb
                Cr[c0:c1, d0:d1] = cr - w * do * qr
    return Y, Cb, Cr


def _tone_membrane(P: np.ndarray, hole: np.ndarray, valid: np.ndarray, cell: float) -> Optional[np.ndarray]:
    """What a membrane through `hole` (bool) from the `valid` (bool) values round it would add to P's own smooth values: solved on a grid of `cell`
    px (what is not valid and not in the hole is no neighbour), laid back smoothly. None: nothing round the hole to go by."""
    h, w = P.shape
    s = max(1.0, float(cell))
    wc, hc = max(4, int(round(w / s))), max(4, int(round(h / s)))
    vf, hf = valid.astype(np.float32), hole.astype(np.float32)
    kn = np.maximum(vf, hf)
    Wk = cv2.resize(kn, (wc, hc), interpolation=cv2.INTER_AREA)
    Pc = cv2.resize(P.astype(np.float32) * kn, (wc, hc), interpolation=cv2.INTER_AREA) / np.maximum(Wk, 1e-6)
    Hc = cv2.resize(hf, (wc, hc), interpolation=cv2.INTER_AREA) > 0.25
    Vc = (cv2.resize(vf, (wc, hc), interpolation=cv2.INTER_AREA) > 0.5) & ~Hc
    if not Hc.any() or int(Vc.sum()) < 4:
        return None
    ring = cv2.dilate(Hc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & Vc
    if int(ring.sum()) < 3:
        return None
    Hm = Pc.copy()
    Hm[Hc] = float(Pc[ring].mean())
    wgt = (Vc | Hc).astype(np.float32)
    for _ in range(int(min(1200, max(150, 40 * float(Hc.sum()) ** 0.5)))):
        num = np.zeros_like(Hm)
        den = np.zeros_like(Hm)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            num += np.roll(Hm * wgt, (dy, dx), (0, 1))
            den += np.roll(wgt, (dy, dx), (0, 1))
        Hm = np.where(Hc & (den > 0), num / np.maximum(den, 1e-6), Hm)
    dc = np.where(Hc, Hm - Pc, 0.0).astype(np.float32)
    return cv2.GaussianBlur(cv2.resize(dc, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), max(1.0, 0.6 * s))


def _tone_patch(Y, Cb, Cr, cx: float, cy: float, rx: float, ry: float, ang: float, ok: np.ndarray, ky: float, kc: float, lean: int = 0,
                soft: float = TONE_MARK_SOFT, like=None):
    """One TONE_MARKS ellipse (centre and radii in Y's px, ang: radians) laid on the planes in place. ok: the person's skin, 0..1 at Y's size.
    like: see TONE_MARKS ("like")."""
    hY, wY = Y.shape
    hC, wC = Cb.shape
    rx, ry = max(2.0, float(rx)), max(2.0, float(ry))
    R = int(np.ceil(max(rx, ry) * (1.0 + soft) * 2.2)) + 8
    x0, x1 = max(0, int(cx) - R), min(wY, int(cx) + R + 1)
    y0, y1 = max(0, int(cy) - R), min(hY, int(cy) + R + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    ca, sa = float(np.cos(ang)), float(np.sin(ang))
    uu = (xx - cx) * ca + (yy - cy) * sa
    vv = -(xx - cx) * sa + (yy - cy) * ca
    dd = np.sqrt((uu / rx) ** 2 + (vv / ry) ** 2)
    va = ok[y0:y1, x0:x1]
    m = (1.0 - _ss(1.0, 1.0 + soft, dd)) * va
    hole = (dd <= 1.0 + 0.5 * soft) & (va > 0.3)
    val = (va > 0.6) & (dd > 1.0 + 0.5 * soft)
    if like:
        # (074: the scab lies on the nose right under a cap's brim, whose soft edge the skin's masks hold: the membrane took the brim's teal
        # for skin round the ellipse and laid it on the nose) "like": 8-bit levels of colour (True: 10): the skin round the ellipse is only
        # what is coloured as the skin in it (its median) within that; and in the ellipse what is less red or bluer than that skin by more
        # (a brim, hair: no spot of the skin's, which is redder) is left as it is
        try:
            if (hC, wC) == (hY, wY):
                cbp, crp = Cb[y0:y1, x0:x1], Cr[y0:y1, x0:x1]
            else:
                e0, e1 = int(y0 * hC / hY), min(hC, int(np.ceil(y1 * hC / hY)))
                f0, f1 = int(x0 * wC / wY), min(wC, int(np.ceil(x1 * wC / wY)))
                cbp = cv2.resize(Cb[e0:e1, f0:f1], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                crp = cv2.resize(Cr[e0:e1, f0:f1], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
            cbp = cv2.GaussianBlur(np.ascontiguousarray(cbp, np.float32), (0, 0), 1.2)
            crp = cv2.GaussianBlur(np.ascontiguousarray(crp, np.float32), (0, 0), 1.2)
            core = (dd <= 1.0) & (va > 0.6)
            if int(core.sum()) >= 16:
                tl = (10.0 if like is True else float(like)) / 224.0
                db, dr = cbp - float(np.median(cbp[core])), crp - float(np.median(crp[core]))
                val = val & (np.maximum(np.abs(db), np.abs(dr)) <= tl)
                oth = np.maximum(-dr, db)
                m = m * (1.0 - _ss(tl, 1.6 * tl, oth))
                hole = hole & (oth <= 1.6 * tl)
        except Exception:
            pass
    if not hole.any() or int(val.sum()) < 16:
        return
    cell = max(2.0, min(rx, ry) / max(2.0, float(TONE_MARK_GRID)))
    if ky > 0:
        dl = _tone_membrane(Y[y0:y1, x0:x1], hole, val, cell)
        if dl is not None:
            if lean > 0:
                dl = np.maximum(dl, 0.0)
            elif lean < 0:
                dl = np.minimum(dl, 0.0)
            Y[y0:y1, x0:x1] += float(ky) * m * dl
    if kc > 0:
        if (hC, wC) == (hY, wY):
            c0, c1, d0, d1, mc, hc_, vc_, cellc = y0, y1, x0, x1, m, hole, val, cell
        else:
            c0, c1 = int(y0 * hC / hY), min(hC, int(np.ceil(y1 * hC / hY)))
            d0, d1 = int(x0 * wC / wY), min(wC, int(np.ceil(x1 * wC / wY)))
            if c1 - c0 < 4 or d1 - d0 < 4:
                return
            sz = (d1 - d0, c1 - c0)
            mc = cv2.resize(m, sz, interpolation=cv2.INTER_AREA)
            hc_ = cv2.resize(hole.astype(np.float32), sz, interpolation=cv2.INTER_AREA) > 0.5
            vc_ = cv2.resize(val.astype(np.float32), sz, interpolation=cv2.INTER_AREA) > 0.5
            cellc = max(1.5, cell * wC / wY)
        for Cx in (Cb, Cr):
            dl = _tone_membrane(Cx[c0:c1, d0:d1], hc_, vc_, cellc)
            if dl is not None:
                Cx[c0:c1, d0:d1] += float(kc) * mc * dl


def tone_mark_make(L, x: float, y: float, rx_px: float, ry_px: float, ang_deg: float = 0.0, y_k: float = 0.5, c_k: float = 0.8, lean: int = 0,
                   t0: int = 0, t1: int = -1, soft: Optional[float] = None, mid: str = "") -> Optional[dict]:
    """A TONE_MARKS mark for an ellipse at (x, y) with radii rx_px, ry_px (source px) turned ang_deg (degrees, the picture's own: 0 = along x) on a
    face whose landmarks on this frame are L: anchored as a face mark is, the radii and the angle kept against the face's width and its own axes."""
    m = face_mark_make(L, x, y, max(float(rx_px), float(ry_px)), mid=mid)
    Lq = np.asarray(L, np.float32)[:, :2]
    ax = _face_axes(Lq)
    if m is None or ax is None:
        return None
    wf = float(np.hypot(*(Lq[16] - Lq[0])))
    u, _ = ax
    m.pop("r", None)
    m.update(kind="tone", rx=float(rx_px) / wf, ry=float(ry_px) / wf, ang=float(ang_deg) - float(np.degrees(np.arctan2(u[1], u[0]))),
             y=float(y_k), c=float(c_k), lean=int(lean), t0=int(t0), t1=int(t1))
    if soft is not None:
        m["soft"] = float(soft)
    return m


def tone_mark_place(L, m: dict) -> Optional[Tuple[float, float, float, float, float]]:
    """Where a TONE_MARKS mark lies on a frame whose landmarks are L ((68, 2+), any px): (x, y, rx, ry, angle in radians); None when its landmarks
    are not there."""
    try:
        Lq = np.asarray(L, np.float32)[:, :2]
        P = Lq[[int(i) for i in m["tri"]]]
        ax = _face_axes(Lq)
        if ax is None or not np.isfinite(P).all() or not np.isfinite(Lq[[0, 16]]).all():
            return None
        c = (np.asarray(m["bary"], np.float32)[:, None] * P).sum(0)
        wf = float(np.hypot(*(Lq[16] - Lq[0])))
        u, _ = ax
        return float(c[0]), float(c[1]), float(m["rx"]) * wf, float(m["ry"]) * wf, float(np.arctan2(u[1], u[0]) + np.radians(float(m.get("ang", 0.0))))
    except Exception:
        return None


def _lips_only(L, shape, wf: float, Y=None, Cb=None, Cr=None, which: str = "lip") -> Optional[np.ndarray]:
    """0..1 at `shape`: the lips themselves, softly edged, for a TONE_MARKS mark with "on": "lip" (both), "upper_lip" or "lower_lip" (the outer
    lips' polygon on its side of the mouth's own line, through the middles of the inner landmarks). With the planes given (Y at `shape`, zero
    centred Cb / Cr at any size), what is in that polygon and no lip is taken out by what it looks like: the mouth's opening (far darker than
    the lips) and the teeth (far less coloured for their brightness), since the inner landmarks sit a few px off the lips' real edge and the
    marked patch is often right on it. None when the lips' landmarks are not there."""
    try:
        if L is None or len(L) < 68 or not np.isfinite(np.asarray(L, np.float32)[48:68, :2]).all():
            return None
        Lq = np.asarray(L, np.float32)[:, :2]
        hY, wY = shape
        pad = int(np.ceil(0.02 * wf)) + 4
        x0, x1 = max(0, int(Lq[48:60, 0].min()) - pad), min(wY, int(np.ceil(Lq[48:60, 0].max())) + pad + 1)
        y0, y1 = max(0, int(Lq[48:60, 1].min()) - pad), min(hY, int(np.ceil(Lq[48:60, 1].max())) + pad + 1)
        if x1 - x0 < 8 or y1 - y0 < 6:
            return None
        off = np.array([x0, y0], np.float32)
        P = Lq - off
        m1, m2, m3 = 0.5 * (P[61] + P[67]), 0.5 * (P[62] + P[66]), 0.5 * (P[63] + P[65])
        if which == "upper_lip":
            polys = [np.vstack([P[48:55], m3[None], m2[None], m1[None]])]
        elif which == "lower_lip":
            polys = [np.vstack([P[48][None], m1[None], m2[None], m3[None], P[54:60]])]
        else:
            polys = [P[48:60]]
        o = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for q in polys:
            cv2.fillPoly(o, [np.round(q).astype(np.int32)], 1)
        d = max(1, int(round(0.004 * wf)))
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
        z = (cv2.erode(o, se) > 0).astype(np.float32)
        inner = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(inner, [np.round(P[60:68]).astype(np.int32)], 1)
        if Y is None or Cb is None or Cr is None:
            z = z * (cv2.dilate(inner, se) == 0)
        else:
            # the lips for sure (inside the outer and off the inner landmarks): what a lip is like here
            sure = (z > 0) & (cv2.dilate(inner, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * d + 1, 4 * d + 1))) == 0)
            if int(sure.sum()) < 24:
                z = z * (cv2.dilate(inner, se) == 0)
            else:
                sg = max(0.8, 0.004 * wf)
                Yr = cv2.GaussianBlur(np.ascontiguousarray(Y[y0:y1, x0:x1], np.float32), (0, 0), sg)
                hC, wC = Cb.shape
                if (hC, wC) == (hY, wY):
                    cbr, crr = Cb[y0:y1, x0:x1], Cr[y0:y1, x0:x1]
                else:
                    c0, c1 = int(y0 * hC / hY), min(hC, int(np.ceil(y1 * hC / hY)))
                    e0, e1 = int(x0 * wC / wY), min(wC, int(np.ceil(x1 * wC / wY)))
                    cbr = cv2.resize(Cb[c0:c1, e0:e1], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                    crr = cv2.resize(Cr[c0:c1, e0:e1], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                cm = cv2.GaussianBlur(np.hypot(np.ascontiguousarray(cbr, np.float32), np.ascontiguousarray(crr, np.float32)), (0, 0), sg)
                ymed = float(np.median(Yr[sure]))
                rat = cm / np.maximum(Yr, 1e-3)
                rmed = float(np.median(rat[sure]))
                z = z * _ss(0.45 * ymed, 0.65 * ymed, Yr) * _ss(0.4 * rmed, 0.65 * rmed, rat)
        out = np.zeros(shape, np.float32)
        out[y0:y1, x0:x1] = cv2.GaussianBlur(z.astype(np.float32), (0, 0), max(0.8, 0.004 * wf))
        return out
    except Exception:
        return None


_TONE_DBG = None


def _tone_marks_pass(Y, Cb, Cr, rf, y_per_src: float, M):
    """TONE_MARKS: see the constant."""
    if not isinstance(TONE_MARKS, dict):
        return Y, Cb, Cr
    hY, wY = Y.shape
    for job in rf.jobs:
        ms = TONE_MARKS.get(str(int(job.pid)))
        if not ms or job.face is None or job.wf_src <= 0:
            continue
        ok = _job_skin(job, M, hY, wY)
        if ok is None:
            continue
        has_old = getattr(job, "_part_old", None) is not None and job._part_old.shape == ok.shape
        ok_layer = ok                # the skin as the part layer has it (with PART_MASKS): what a mark's "cover_layer" counts
        if has_old:
            # (a mark laid by hand above the lip, on the nose's wing: the part layer's skin leaves those out) the masks before the layer's too
            ok = np.maximum(ok, np.clip(job._part_old.astype(np.float32) * 1.4, 0.0, 1.0))
        L = np.asarray(job.face, np.float32)[:, :2] * y_per_src
        wf = float(job.wf_src) * y_per_src
        for m in ms:
            try:
                if not (int(m.get("t0", 0)) <= int(rf.t) and (int(m.get("t1", -1)) < 0 or int(rf.t) <= int(m.get("t1", -1)))):
                    continue
                pl = tone_mark_place(L, m)
                if pl is None:
                    continue
                g = _mark_fade(m, L, L[[int(i) for i in m["tri"]]], wf)
                if g < 0.02:
                    continue
                okm, lip_ = ok, False
                if m.get("on") in ("lip", "upper_lip", "lower_lip"):
                    # (021 "입술 튼부분": a pale peeled patch on the upper lip, far wider than a flake) a mark laid on the lips: its skin is the
                    # lips themselves (the mouth's opening and the teeth out), which no mask of the skin holds
                    okm = _lips_only(L, (hY, wY), wf, Y, Cb, Cr, str(m["on"]))
                    if okm is None:
                        continue
                    lip_ = True
                cv_ = m.get("cover")
                if cv_:
                    # (096: hands and a sleeve sweep before the face: a mark half under them evened the hand's edge into the cheek) "cover":
                    # (lo, hi): the mark is on only as far as its ellipse is the person's skin (the share of it: off at lo, whole from hi)
                    Rc_ = int(np.ceil(max(pl[2], pl[3]) * (1.0 + float(m.get("soft", TONE_MARK_SOFT))))) + 2
                    cy0, cy1, cx0, cx1 = max(0, int(pl[1]) - Rc_), min(hY, int(pl[1]) + Rc_ + 1), max(0, int(pl[0]) - Rc_), min(wY, int(pl[0]) + Rc_ + 1)
                    if cy1 - cy0 < 2 or cx1 - cx0 < 2:
                        continue
                    gy_, gx_ = np.mgrid[cy0:cy1, cx0:cx1].astype(np.float32)
                    ca_, sa_ = float(np.cos(pl[4])), float(np.sin(pl[4]))
                    dc_ = np.sqrt((((gx_ - pl[0]) * ca_ + (gy_ - pl[1]) * sa_) / max(2.0, pl[2])) ** 2
                                  + ((-(gx_ - pl[0]) * sa_ + (gy_ - pl[1]) * ca_) / max(2.0, pl[3])) ** 2)
                    me_ = (dc_ <= 1.0).astype(np.float32)
                    # (the whole ellipse counts: what of it lies off the picture is no skin either)
                    full_ = float(np.pi * max(2.0, pl[2]) * max(2.0, pl[3]))
                    cov_ = float((me_ * okm[cy0:cy1, cx0:cx1]).sum()) / max(1e-6, max(float(me_.sum()), 0.95 * full_))
                    g *= float(_ss(float(cv_[0]), float(cv_[1]), cov_))
                    # (096 f5: a sleeve lay over the whole mark and the mark was on, its ellipse all "skin": the masks before the part layer's
                    # hold whatever lies inside the face's outline) "cover_layer": (lo, hi): the same share counted on the part layer's skin
                    # alone, which leaves a sleeve, a hand, a cap out (a clean cheek is 0.93 to 1 of it: the layer's skin stops short of
                    # the hair's edge): the mark is on as far as both shares let it
                    cl_ = m.get("cover_layer")
                    covl_ = None
                    if cl_ and has_old and not lip_:
                        covl_ = float((me_ * ok_layer[cy0:cy1, cx0:cx1]).sum()) / max(1e-6, max(float(me_.sum()), 0.95 * full_))
                        g *= float(_ss(float(cl_[0]), float(cl_[1]), covl_))
                    if _TONE_DBG is not None:
                        _TONE_DBG.append(dict(pid=int(job.pid), id=m.get("id"), cover=cov_, cover_layer=covl_, g=g, t=int(rf.t)))
                    if g < 0.02:
                        continue
                _tone_patch(Y, Cb, Cr, pl[0], pl[1], pl[2], pl[3], pl[4], okm, g * float(m.get("y", 0.5)), g * float(m.get("c", 0.8)),
                            int(m.get("lean", 0)), float(m.get("soft", TONE_MARK_SOFT)), like=m.get("like"))
                if has_old or lip_:
                    R_ = int(np.ceil(max(pl[2], pl[3]) * (1.0 + float(m.get("soft", TONE_MARK_SOFT))) * 1.2)) + 4
                    yy0, yy1, xx0, xx1 = max(0, int(pl[1]) - R_), min(hY, int(pl[1]) + R_ + 1), max(0, int(pl[0]) - R_), min(wY, int(pl[0]) + R_ + 1)
                    if yy1 > yy0 and xx1 > xx0:
                        gy_, gx_ = np.mgrid[yy0:yy1, xx0:xx1].astype(np.float32)
                        ca_, sa_ = float(np.cos(pl[4])), float(np.sin(pl[4]))
                        uu_ = (gx_ - pl[0]) * ca_ + (gy_ - pl[1]) * sa_
                        vv_ = -(gx_ - pl[0]) * sa_ + (gy_ - pl[1]) * ca_
                        dd_ = np.sqrt((uu_ / max(2.0, pl[2])) ** 2 + (vv_ / max(2.0, pl[3])) ** 2)
                        _keep_extra(job, (hY, wY), (yy0, yy1, xx0, xx1), (1.0 - _ss(1.0, 1.0 + float(m.get("soft", TONE_MARK_SOFT)), dd_)) * okm[yy0:yy1, xx0:xx1])
            except Exception:
                import traceback
                traceback.print_exc()
    return Y, Cb, Cr


def _final_pass(Y, Cb, Cr, Y0, Cb0, Cr0, rf, y_per_src, M, spots=None, red_wide=None, marks=None):
    """The last pass (FINAL_*): see the constants. Y0/Cb0/Cr0: the planes as they came in. spots: {id(job): where the blemish stage filled a red
    spot, 0..1 at Y's size} (NOSE_PIMPLE). red_wide: {id(job): (dCb, dCr) of the redness stage with 홍조 넓게} (REDNESS_WIDE_NOSE). marks: {id(job):
    the face marks filled, 0..1 at Y's size} (FACE_MARKS: neither the nose's give-back nor a mole's reaches them)."""
    slid_ = any(float(getattr(j_, "v", {}).get(k_, 0.0)) > 1e-4 for j_ in rf.jobs for k_ in ("bumps", "chin_lines", "nasolabial"))
    neck_ = NECK_STRAND is not None and any("neck" in getattr(j_, "masks", {}) for j_ in rf.jobs)
    if not (FINAL_NOSE > 1e-4 or FINAL_MOLE > 1e-4 or FINAL_BUMP > 1e-4 or FINAL_LONG > 1e-4 or FINAL_CHIN > 1e-4 or FINAL_NASO > 1e-4 or FOLD_HEAL > 1e-4
            or slid_ or neck_):
        return Y, Cb, Cr
    hY, wY = Y.shape
    hC, wC = Cb.shape
    Cr0Y = Cr0 if Cr0.shape == Y.shape else cv2.resize(Cr0, (wY, hY), interpolation=cv2.INTER_LINEAR)
    give = np.zeros(Y.shape, np.float32)          # full give-back (luma and colour)
    mgive = np.zeros(Y.shape, np.float32) if FINAL_MOLE_CAP is not None else None     # (FINAL_MOLE_CAP) the moles' capped give-back
    for job in rf.jobs:
        try:
            wf = job.wf_src * y_per_src if job.wf_src > 0 else 0.11 * max(job.scale, 200.0) * y_per_src
            lmY = None if job.face is None else np.asarray(job.face, np.float32)[:, :2] * y_per_src
            skin = M(job.masks["skin"], (hY, wY)) if "skin" in job.masks else None
            if FINAL_NOSE > 1e-4 and lmY is not None and job.wf_src > 0:
                nm = _nose_area(lmY, (hY, wY), wf)
                if nm is not None:
                    nm = nm * float(np.clip(FINAL_NOSE, 0, 1))
                    fk_ = marks.get(id(job)) if marks else None
                    if fk_ is not None and fk_.shape == nm.shape:
                        nm = nm * (1.0 - np.clip(cv2.dilate(fk_, np.ones((3, 3), np.uint8)) * 1.5, 0.0, 1.0))
                    rs_ = spots.get(id(job)) if spots else None
                    if rs_ is not None and NOSE_PIMPLE > 1e-4 and rs_.shape == nm.shape:
                        # (NOSE_PIMPLE) a red spot filled on the nose stays filled: out of the give-back, with the fill's own reach
                        try:
                            rr_ = _roi(nm, 2)
                            if rr_ is not None:
                                c0, c1, d0, d1 = rr_
                                sub_ = np.clip(rs_[c0:c1, d0:d1] * 2.0, 0.0, 1.0)
                                if float(sub_.max()) > 0.1:
                                    sz_ = float(spot_size(job, wf))
                                    kd_ = max(3, int(round(0.6 * sz_)) | 1)
                                    kp_ = cv2.dilate(sub_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd_, kd_)))
                                    kp_ = cv2.GaussianBlur(kp_, (0, 0), max(1.0, 0.3 * sz_))
                                    nz_ = _nostril_zone(lmY, (hY, wY), wf)
                                    if nz_ is not None:
                                        kp_ = kp_ * (1.0 - np.clip(nz_[c0:c1, d0:d1], 0.0, 1.0))
                                    nm = nm.copy()
                                    nm[c0:c1, d0:d1] *= 1.0 - float(np.clip(NOSE_PIMPLE, 0, 1)) * np.clip(kp_, 0.0, 1.0)
                        except Exception:
                            import traceback
                            traceback.print_exc()
                    s_ = max(1.0, FINAL_NOSE_SIG * wf)
                    r_ = _roi(nm, int(3 * s_) + 2)
                    if r_ is not None:
                        a0, a1, b0, b1 = r_
                        Y[a0:a1, b0:b1] = _nose_give_back(Y[a0:a1, b0:b1], Y0[a0:a1, b0:b1], nm[a0:a1, b0:b1], s_)
                    nC = M(nm, (hC, wC))
                    Cb = Cb + nC * (Cb0 - Cb)
                    Cr = Cr + nC * (Cr0 - Cr)
                    rw_ = red_wide.get(id(job)) if red_wide else None
                    if rw_ is not None and rw_[0].shape == Cb.shape:
                        kn_ = float(np.clip(REDNESS_WIDE_NOSE, 0, 1)) * nC
                        Cb = Cb + kn_ * rw_[0]
                        Cr = Cr + kn_ * rw_[1]
            # where moles and bumps are looked for: the skin, and the landmarks' outline of the face (the skin mask leaves out spots of a strong
            # colour or a hard edge as "things": c029 f4's bump lay outside it)
            spot_reg = skin
            if lmY is not None and job.wf_src > 0 and np.isfinite(lmY[0:27]).all():
                hull_ = np.zeros((hY, wY), np.uint8)
                cv2.fillConvexPoly(hull_, cv2.convexHull(np.round(lmY[0:27]).astype(np.int32)), 255)
                hull_ = hull_.astype(np.float32) / 255.0
                spot_reg = hull_ if skin is None else np.maximum(skin, hull_)
            if FINAL_MOLE > 1e-4 and spot_reg is not None and job.wf_src > 0:
                mm = _final_moles(Y0, Cr0Y, spot_reg, wf, lmY)
                ag_ = _mole_agree(job, rf, (hY, wY), wf) if mm is not None else None
                if ag_ is not None and ag_.shape == mm.shape:
                    mm = mm * ag_
                fk_ = marks.get(id(job)) if marks else None
                if mm is not None and fk_ is not None and fk_.shape == mm.shape:
                    mm = mm * (1.0 - np.clip(cv2.dilate(fk_, np.ones((3, 3), np.uint8)) * 1.5, 0.0, 1.0))
                nm2_ = _marks_not_mole(job, (hY, wY), y_per_src, wf) if mm is not None else None
                if nm2_ is not None and nm2_.shape == mm.shape:
                    mm = mm * (1.0 - nm2_)
                if mm is not None:
                    kft_ = float(np.clip(job.v.get("forehead_tone", 0.0), 0, 1))
                    if FOREHEAD_BLOT is not None and kft_ > 1e-4 and job.face is not None:
                        # (FOREHEAD_BLOT) the forehead's dark spots of a person with 이마 톤 경계 are pimples' marks: none given back there
                        fz_ = forehead_zone(job.face, (hY, wY), y_per_src, wf)
                        if fz_ is not None:
                            mm = mm * (1.0 - min(1.0, kft_ / FOREHEAD_BLOT_FULL) * np.clip(fz_ * 1.5, 0, 1))
                    if mgive is not None:
                        mgive = np.maximum(mgive, mm * float(np.clip(FINAL_MOLE, 0, 1)))
                    else:
                        give = np.maximum(give, mm * float(np.clip(FINAL_MOLE, 0, 1)))
            if FINAL_LONG > 1e-4:
                reg = None
                if "armpit" in job.masks:
                    reg = M(job.masks["armpit"], (hY, wY))
                if reg is not None:
                    lm_ = _final_long_lines(Y0, reg, wf if job.wf_src > 0 else (float(job.wf_arm) * y_per_src if job.wf_arm > 0 else wf))
                    if lm_ is not None:
                        give = np.maximum(give, lm_ * float(np.clip(FINAL_LONG, 0, 1)))
            kbump_ = max(float(FINAL_BUMP), float(job.v.get("bumps", 0.0)))         # (1.26.2) the 요철 slider, or the setting for every face
            breg_ = spot_reg if (FINAL_BUMP_EDGE is None or skin is None) else skin       # (FINAL_BUMP_EDGE: the skin mask only)
            if kbump_ > 1e-4 and breg_ is not None and job.wf_src > 0:
                bb = _final_bumps(Y0, breg_, wf, lmY, Y)
                if bb is not None:
                    bm, bf = bb
                    bm = bm * float(np.clip(kbump_, 0, 1)) * yaw_gate(job.face, getattr(job, 'turn', None))
                    if FINAL_BUMP_NOSE > 1e-4 and lmY is not None:
                        # (ENDING 03:37:09, user 11/24: the nose bridge's highlight blinked) a highlight on the nose sits right at the bump's brightness threshold and
                        # is filled on some frames only: no bump fill on the nose
                        try:
                            na_ = _nose_area(lmY, (hY, wY), wf)
                            if na_ is not None:
                                bm = bm * (1.0 - float(np.clip(FINAL_BUMP_NOSE, 0, 1)) * np.clip(na_, 0, 1))
                        except Exception:
                            pass
                    if BUMP_NOSTRIL > 1e-4 and lmY is not None and np.isfinite(lmY[31:36, :2]).all():
                        # (1.27.1, LNGSHOT BEEP BEEP BTv1 c026 f29: "흰색 점 오류": a nose wing's lit edge taken for a bump's top and the nostril beside it
                        # for its shade, lifted by 33 levels) no bump fill in the nostrils and round them
                        try:
                            nm_ = np.zeros((hY, wY), np.uint8)
                            cv2.fillConvexPoly(nm_, cv2.convexHull(np.round(lmY[31:36, :2]).astype(np.int32)), 255)
                            kn_ = max(3, int(BUMP_NOSTRIL * wf) | 1)
                            nm_ = cv2.GaussianBlur(cv2.dilate(nm_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kn_, kn_))).astype(np.float32) / 255.0, (0, 0), max(1.0, 0.25 * kn_))
                            bm = bm * (1.0 - nm_)
                        except Exception:
                            pass
                    dbf_ = bm * (bf - Y)
                    if BUMP_LIFT_CAP is not None:
                        # what the fill lightens (a bump's shade side) softly capped: a pit is a few levels deep, a dark thing it lifted far is no pit
                        cl_ = float(BUMP_LIFT_CAP)
                        dbf_ = np.where(dbf_ > 0, cl_ * np.tanh(dbf_ / cl_), dbf_)
                    Y = Y + dbf_
            if FINAL_WHITE > 1e-4 and spot_reg is not None and lmY is not None and job.wf_src > 0:
                try:
                    wm_ = _final_whiteheads(Y0, spot_reg, wf, lmY, (hY, wY))
                    if wm_ is not None:
                        wmk_, wfill_ = wm_
                        Y = Y + float(np.clip(FINAL_WHITE, 0, 1)) * wmk_ * (_fill_from(Y, wmk_, wf) - Y)
                except Exception:
                    import traceback
                    traceback.print_exc()
            in_band_ = FINAL_NASO_IN_BAND > 1e-4
            kfn_ = max(float(FINAL_NASO), float(np.clip(job.v.get("nasolabial", 0.0), 0, 1)))     # (1.26.2) the 팔자주름 slider drives the last pass too (the batch had FINAL_NASO 1 with the amount 100)
            if kfn_ > 1e-4 and lmY is not None and job.wf_src > 0 and (not in_band_ or "naso" in job.masks):
                kn_ = float(np.clip(kfn_, 0, 1)) * yaw_gate(job.face, getattr(job, 'turn', None))
                if FOLD_PRESENT is not None:
                    kn_ *= _naso_pres_job(job, Y0, wf, y_per_src)
                if kn_ > 1e-4:
                    Y_p_ = Y.copy() if (in_band_ or (FINAL_NASO_SKIN > 1e-4 and skin is not None)) else None
                    Y = _final_naso(Y, Y0, lmY, wf, kn_)
                    if in_band_:
                        # (Mac IWALY, FINAL_NASO_IN_BAND) the last pass only inside the nasolabial band's own mask
                        fold_gate = M(job.masks["naso"], (hY, wY))
                        Y = Y_p_ + fold_gate * (Y - Y_p_)
                    if FINAL_NASO_SKIN > 1e-4 and skin is not None:
                        # the zone comes from the landmarks alone: where the skin mask says no skin (a hand's fingers in front of the mouth, the gaps between them
                        # are dark "folds": c057 f152) nothing is lifted
                        g_ = np.clip(cv2.GaussianBlur(skin.astype(np.float32), (0, 0), max(1.0, 0.02 * wf)) * 1.25, 0.0, 1.0)
                        Y = Y_p_ + (1.0 - float(FINAL_NASO_SKIN) * (1.0 - g_)) * (Y - Y_p_)
            if FOLD_HEAL > 1e-4 and lmY is not None and job.wf_src > 0 and "naso" in job.masks:
                # a small face's crease, healed (after the nose's give-back: the top of the crease lies inside the nose's area)
                kh_ = float(np.clip(FOLD_HEAL, 0, 1)) * float(np.clip(float(FOLD_HEAL_GAIN) * job.v.get("nasolabial", 0.0), 0, 1)) * max(1.0 - _face_big(job.face, wf, y_per_src), float(FOLD_HEAL_BIG)) * yaw_gate(job.face, getattr(job, 'turn', None))
                if kh_ > 1e-4 and FOLD_PRESENT is not None:
                    kh_ *= _naso_pres_job(job, Y0, wf, y_per_src)
                if kh_ > 1e-4 and FOLD_BIG_AMOUNT is not None:
                    kh_ *= 1.0 - (1.0 - float(FOLD_BIG_AMOUNT)) * float(_ss(FOLD_BIG_WF[0], FOLD_BIG_WF[1], np.array(float(job.wf_src))))
                if kh_ > 1e-4:
                    kh_ *= 1.0 - (1.0 - MOUTH_OPEN_KEEP) * mouth_open(job.face)
                    hb_ = M(job.masks["naso"], (hY, wY))
                    if getattr(job, "naso_lost", False) and NASO_EMPTY_HEAL_FREE:
                        # (NASO_EMPTY_BAND) the band was lost under the hands: the heal's corridor alone says where (the corridor keeps off hard edges, the nose, the lips)
                        hb_ = np.ones_like(hb_)
                    Y, Cb, Cr = _fold_heal(Y, Cb, Cr, Y0, hb_, lmY, wf, kh_)
            kfc_ = max(float(FINAL_CHIN), float(job.v.get("chin_lines", 0.0)))     # (1.26.2) the 턱주름 slider, or the setting for every face
            if kfc_ > 1e-4 and lmY is not None and skin is not None:
                if getattr(job, "_part_deep", None) is not None and job._part_deep.shape == skin.shape:
                    skin = skin * job._part_deep
                Y = _final_chin(Y, lmY, skin, wf, float(np.clip(kfc_, 0, 1)) * _face_big(job.face, wf, y_per_src),
                                _pebble_share(job.face, job.v, getattr(job, 'turn', None), getattr(job, 'slip', None)) if CHIN_PEBBLE_FINAL else 0.0)
                psh_ = _pebble_share(job.face, job.v, getattr(job, 'turn', None), getattr(job, 'slip', None)) if CHIN_LEVEL_ON else 0.0
                if psh_ > 1e-4:
                    rim_ = None
                    if CHIN_RIM_MASK and getattr(job, "chinrim", False):
                        # (CHIN_RIM_MASK) the rim made with the frame's masks: none where the hand cover took it all
                        rim_ = M(job.masks["chinrim"], (hY, wY)) if "chinrim" in job.masks else 0.0
                    Y = _chin_level(Y, lmY, skin, wf, float(np.clip(kfc_, 0, 1)) * psh_ * _face_big(job.face, wf, y_per_src), rim=rim_)
            if NECK_STRAND is not None and "neck" in job.masks and lmY is not None and job.wf_src > 0 and _small_face_gate(wf, NECK_SMALL_WF) > 1e-4:
                # (NECK_STRAND) a strand of hair hanging across the neck keeps its line, whatever stage lifted it
                ns_ = _neck_strands(Y0, M(job.masks["neck"], (hY, wY)), neck_axis(lmY), wf)
                if ns_ is not None:
                    if NECK_STRAND_FULL:
                        Y = Y + ns_ * (Y0 - Y)
                        nC_ = M(ns_.astype(np.float32), (hC, wC))
                        Cb = Cb + nC_ * (Cb0 - Cb)
                        Cr = Cr + nC_ * (Cr0 - Cr)
                    else:
                        Y = _line_restore(Y, Y0, ns_, max(2.0, NECK_STRAND_SIG * wf))
        except Exception:
            import traceback
            traceback.print_exc()
    if mgive is not None and mgive.max() > 1e-3:
        c_ = max(1e-4, float(FINAL_MOLE_CAP))
        d_ = Y - Y0
        dc_ = np.where(d_ > 0, c_ * np.tanh(d_ / c_), d_)
        back_ = np.where(d_ > 1e-4, 1.0 - dc_ / np.maximum(d_, 1e-4), 0.0) * mgive        # the share of the lift taken back
        Y = Y + mgive * (dc_ - d_)
        bC_ = M(back_.astype(np.float32), (hC, wC))
        Cb = Cb + bC_ * (Cb0 - Cb)
        Cr = Cr + bC_ * (Cr0 - Cr)
    if give.max() > 1e-3:
        Y = Y + give * (Y0 - Y)
        gC = M(give, (hC, wC))
        Cb = Cb + gC * (Cb0 - Cb)
        Cr = Cr + gC * (Cr0 - Cr)
    return Y, Cb, Cr


_PLANE = threading.local()      # APPLY_ROI: the whole picture's height while a piece of it is worked on (sizes that follow the picture's height)


def _pxs() -> float:
    """(APPLY_SCALE_WF) full size px per plane px while a piece is worked at a smaller size (1 otherwise): the bounds given in px (the grain band's
    0.8 to 2.4 px) are the full size's."""
    v = getattr(_PLANE, "px", None)
    return float(v) if v else 1.0


def _ph(h: int) -> int:
    """The picture's height for the sizes that follow it (grain, the cloth's reach): the whole picture's while a piece of it is worked on."""
    v = getattr(_PLANE, "h", None)
    return int(v) if v else int(h)


def process_ycc(Y: np.ndarray, Cb: np.ndarray, Cr: np.ndarray, rf: RetouchFrame, y_per_src: float,
                linear_light: bool = False, src: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """_process_ycc (below); on a piece of a picture (APPLY_ROI, rf.full_h) the sizes that follow the picture's height use the whole one."""
    fh = getattr(rf, "full_h", None)
    fw = getattr(rf, "full_w", None)
    old, oldw = getattr(_PLANE, "h", None), getattr(_PLANE, "w", None)
    _PLANE.h = (int(round(fh * Y.shape[0] / max(1.0, float(getattr(rf, "piece_h", Y.shape[0]) or Y.shape[0])))) if fh else None)
    _PLANE.w = (int(round(fw * Y.shape[1] / max(1.0, float(getattr(rf, "piece_w", Y.shape[1]) or Y.shape[1])))) if (fh and fw) else None)
    try:
        Y0 = np.array(Y, np.float32, copy=True) if JAW_SHADE_KEEP is not None else None
        out = _process_ycc(Y, Cb, Cr, rf, y_per_src, linear_light, src)
        if Y0 is not None:
            try:
                with _tm("apply.jaw_shade_keep"):
                    out = (_jaw_shade_keep(out[0], Y0, rf, y_per_src),) + tuple(out[1:])
            except Exception:
                import traceback
                traceback.print_exc()
        return out
    finally:
        _PLANE.h, _PLANE.w = old, oldw


# (12/10, ZB1_KJW_LIVE 013 f63 / 006 f73, the user: "턱선 음영은 살려") on the shaded side of a turned face the cheek, the jaw line and the shadow under
# it came out flatter: the skin smoothing, the texture levelling and the neck lines' lift each took a little of the broad shading (at most 5 to 6 of
# 255, on a dark picture the jaw line's whole depth). JAW_SHADE_KEEP: along the jaw's line (landmarks 2 to 14) from "up" of the face width above it
# to "down" below it (onto the neck), feathered by "feather", what all the stages changed broader than "sigma" of the face width is given back ("k"):
# the bumps, the texture and the narrow lines stay retouched, the jaw's shading stays the picture's. A cut's switch: None = off.
JAW_SHADE_KEEP = None
JAW_SHADE_KEEP_ON = dict(sigma=0.03, up=0.06, down=0.18, feather=0.04, k=1.0)


def jaw_band(L: np.ndarray, shape, wf: float, c: Optional[dict] = None) -> Optional[np.ndarray]:
    """0..1 (JAW_SHADE_KEEP): the band along the jaw's line (L: 68 landmarks in the plane's px)."""
    c = dict(JAW_SHADE_KEEP_ON, **(c or {}))
    L = np.asarray(L, np.float32)[:, :2]
    J_ = L[2:15]
    if not np.isfinite(J_).all() or wf <= 4:
        return None
    h, w = shape
    up, down, fe = float(c["up"]) * wf, float(c["down"]) * wf, float(c["feather"]) * wf
    pad = int(up + down + 3 * fe) + 4
    x0, y0 = np.floor(J_.min(0)).astype(int) - pad
    x1, y1 = np.ceil(J_.max(0)).astype(int) + pad
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    o = np.array([x0, y0], np.float32)
    band = np.zeros((y1 - y0, x1 - x0), np.uint8)
    # the band: the jaw's line drawn thick (up + down) with its middle moved down by (down - up) / 2 (down: away from the face's middle, the nose)
    mid = L[27:31].mean(0)
    P_ = []
    for q in J_:
        v = q - mid
        n_ = v / max(1e-6, float(np.hypot(*v)))
        P_.append(q + n_ * 0.5 * (down - up) - o)
    cv2.polylines(band, [np.round(np.array(P_)).astype(np.int32)], False, 255, thickness=max(1, int(round(up + down))))
    bf = cv2.GaussianBlur(band.astype(np.float32) / 255.0, (0, 0), max(1.0, fe))
    out = np.zeros(shape, np.float32)
    out[y0:y1, x0:x1] = np.clip(bf * 1.2, 0, 1)
    return out


def _jaw_shade_keep(Y: np.ndarray, Y0: np.ndarray, rf, y_per_src: float) -> np.ndarray:
    """JAW_SHADE_KEEP on Y (Y0: the plane before the stages)."""
    c = dict(JAW_SHADE_KEEP_ON, **(JAW_SHADE_KEEP if isinstance(JAW_SHADE_KEEP, dict) else {}))
    out = None
    for j in rf.jobs:
        if j.face is None or not (float(j.wf_src) > 0):
            continue
        wf = float(j.wf_src) * float(y_per_src)
        L = np.asarray(j.face, np.float32)[:, :2] * y_per_src
        b = jaw_band(L, Y.shape[:2], wf, c)
        if b is None or float(b.max()) < 0.02:
            continue
        r = _roi(b, int(3 * float(c["sigma"]) * wf) + 8)
        if r is None:
            continue
        y0, y1, x0, x1 = r
        if out is None:
            out = np.array(Y, np.float32, copy=True)
        d = out[y0:y1, x0:x1] - Y0[y0:y1, x0:x1]
        broad = cv2.GaussianBlur(d, (0, 0), max(1.0, float(c["sigma"]) * wf))
        out[y0:y1, x0:x1] -= float(c["k"]) * b[y0:y1, x0:x1] * broad
    return Y if out is None else out.astype(Y.dtype, copy=False)


def _process_ycc(Y: np.ndarray, Cb: np.ndarray, Cr: np.ndarray, rf: RetouchFrame, y_per_src: float,
                linear_light: bool = False, src: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Y 0..1, Cb/Cr centred on 0 (any resolution each). y_per_src: Y-plane px per source px.

    src (log footage, retouch.logwrap): Y/Cb/Cr are then the display picture (the Rec.709 view), used to find
    what to hold and where. The skin texture itself is thinned on the source luma src["Y"] (the original code values),
    its change goes to src["dY"], and the view follows through src["Jy"/"Jcb"/"Jcr"] (what a unit change of the source
    luma does to the view) so the steps after it see the same picture they would on a display-referred file."""
    hY, wY = Y.shape
    hC, wC = Cb.shape
    cs = wC / wY                                   # chroma px per luma px
    Y = Y.astype(np.float32, copy=True)
    Cb = Cb.astype(np.float32, copy=True)
    Cr = Cr.astype(np.float32, copy=True)
    Y_in, Cb_in, Cr_in = Y.copy(), Cb.copy(), Cr.copy()
    red_filled_: dict = {}                         # id(job) -> where the blemish stage filled a red spot (NOSE_PIMPLE)
    red_wide_: dict = {}                           # id(job) -> (dCb, dCr) of the redness stage with 홍조 넓게 (REDNESS_WIDE_NOSE)
    marks_filled_: dict = {}                       # id(job) -> the face marks filled (FACE_MARKS), 0..1 at Y's size: nothing given back there

    def M(m, shape):
        if m.shape == shape:
            return m
        if m.dtype not in (np.float32, np.uint8):
            m = m.astype(np.float32)        # OpenCV 5 cannot resize float16 / float64 / bool masks (cut 055 armpit, 2026-11-14)
        return cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)

    # out-of-focus faces: whatever the stages did inside the face is taken back by (1 - focus_w) at the very end (the sliders are scaled too, but
    # the stages that do not depend on them, and the final pass, still left a blob on the cheek and a band at the jaw: c037 f6)
    fj_ = [j for j in rf.jobs if float(getattr(j, "focus_w", 1.0)) < 0.999 and j.face is not None and j.wf_src > 0]
    holds = [j.masks["face_hold"] for j in rf.jobs if "face_hold" in j.masks]
    dY0_ = src["dY"].copy() if ((fj_ or holds or HAIR_GATE is not None or PART_MASKS is not None or any(getattr(j, "fkeeps", None) for j in rf.jobs))
                                and src is not None and "dY" in src) else None

    for job in rf.jobs:
        v = job.v
        wf = job.wf_src * y_per_src if job.wf_src > 0 else 0.11 * max(job.scale, 200.0) * y_per_src
        hd_ = he_ = None
        if PART_MASKS is not None and job.masks.get("p_ok") is not None and wf > 0 and not getattr(job, "_part_done", False):
            try:
                job._part_done = True
                if _part_apply(job, M, hY, wY, wf, Y):
                    job._part_wf = wf
                    job._neck_applied = True        # (the layer's neck in place of NECK_APPLY's and of the feathering of the band)
                    job._neck_soft = True
            except Exception:
                import traceback
                traceback.print_exc()
        if NECK_APPLY is not None and job.face is not None and "skin" in job.masks and wf > 0 and not getattr(job, "_neck_applied", False) \
                and float(v.get("neck_lines", 0)) + float(v.get("neck_bumps", 0)) > 1e-4 and _small_face_gate(wf, NECK_SMALL_WF) > 1e-4:
            try:
                # (NECK_APPLY) the neck found on this frame by the face's own skin colour, below the jaw
                CbY_ = Cb if Cb.shape == (hY, wY) else cv2.resize(Cb, (wY, hY), interpolation=cv2.INTER_LINEAR)
                CrY_ = Cr if Cr.shape == (hY, wY) else cv2.resize(Cr, (wY, hY), interpolation=cv2.INTER_LINEAR)
                na_ = _neck_apply_mask(Y, CbY_, CrY_, M(job.masks["skin"], (hY, wY)).astype(np.float32), np.asarray(job.face, np.float32)[:, :2] * y_per_src, wf)
                if na_ is not None:
                    job.masks["neck"] = np.maximum(M(job.masks["neck"], (hY, wY)).astype(np.float32), na_) if "neck" in job.masks else na_
                    job.masks["skin"] = np.maximum(M(job.masks["skin"], (hY, wY)).astype(np.float32), na_)
                job._neck_applied = True
            except Exception:
                import traceback
                traceback.print_exc()
        if NECK_MASK_FEATHER and "neck" in job.masks and wf > 0 and not getattr(job, "_neck_soft", False):
            try:
                # (NECK_MASK_FEATHER) the neck mask's edge faded in from inside it
                nk0_ = M(job.masks["neck"], (hY, wY)).astype(np.float32)
                job.masks["neck"] = _feather_in(nk0_, float(NECK_MASK_FEATHER) * wf)
                if "skin" in job.masks:
                    # the skin mask (scope face, neck) ends with the neck mask: its edge there is faded in the same way (not round the face)
                    rz_ = max(1, int(round(float(NECK_MASK_FEATHER) * wf)))
                    nz_ = cv2.dilate((nk0_ > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rz_ + 1, 2 * rz_ + 1))).astype(np.float32)
                    nz_ = cv2.GaussianBlur(nz_, (0, 0), max(1.0, 0.5 * rz_))
                    if job.face is not None:
                        # below the jaw's line only (the chin and the jaw keep their own edge)
                        lmz_ = np.asarray(job.face, np.float32)[:, :2] * y_per_src
                        if np.isfinite(lmz_[[8, 27]]).all():
                            up_ = lmz_[27] - lmz_[8]
                            up_ = up_ / max(1e-6, float(np.hypot(*up_)))
                            yy_, xx_ = np.mgrid[0:hY, 0:wY].astype(np.float32)
                            dn_ = -((xx_ - lmz_[8, 0]) * up_[0] + (yy_ - lmz_[8, 1]) * up_[1]) / max(wf, 1.0)
                            nz_ = nz_ * np.clip((dn_ - 0.05) / 0.15, 0, 1)
                    sk0_ = M(job.masks["skin"], (hY, wY)).astype(np.float32)
                    job.masks["skin"] = sk0_ + nz_ * (_feather_in(sk0_, float(NECK_MASK_FEATHER) * wf) - sk0_)
                job._neck_soft = True
            except Exception:
                import traceback
                traceback.print_exc()
        if NASO_EMPTY_BAND is not None and v.get("nasolabial", 0) > 1e-4 and job.face is not None and "skin" in job.masks:
            try:
                nb_ = _naso_empty_band(job, (hY, wY), y_per_src, wf, M)
                if nb_ is not None:
                    job.masks["naso"] = nb_
                    job.naso_lost = True
            except Exception:
                import traceback
                traceback.print_exc()
        det = {}
        if DET_ON and _det_wanted(v):
            # where the flaws are: found before anything is changed. With the job when it was prepared with its
            # neighbours (held steady through time), else found here on this picture
            try:
                det = _det_place(job, rf, (hY, wY)) if job.det else _det_now(job, Y, Cb, Cr, wf, y_per_src, M)
            except Exception:
                import traceback
                traceback.print_exc()
                det = {}
        prot_ = det.get("protect")
        # body skin (1.23): its area on this picture, laid at this picture's own pixels, found before anything changes
        bmY = None
        if job.body and job.body.get("mask") is not None and any(v.get(k_, 0) > 1e-4 for k_ in BODY_EFFECTS):
            try:
                with _tm("apply.body_area"):
                    bmY = BS.refine(job.body["mask"], job.body.get("model"), Y, Cb, Cr, rows=_ph(hY))
            except Exception:
                import traceback
                traceback.print_exc()
                bmY = None
        # 0b. body blemishes: before the face's own (what the face's area holds is the face's: the body's spots are
        # filled only inside the rest of the body's area) and before any smoothing
        if bmY is not None and v.get("body_blemish", 0) > 1e-4:
            try:
                regB = bmY
                if v.get("blemish", 0) > 1e-4:
                    for nm_ in ("skinx", "neck"):
                        if nm_ in job.masks:
                            regB = regB * (1.0 - np.clip(M(job.masks[nm_], (hY, wY)), 0, 1))
                bd_ = getattr(job, "bdet", None)
                if bd_ is None and BDET_NOW:
                    bd_ = _bdet_now(job, Y, Cb, Cr, regB, y_per_src)
                if bd_ is None and getattr(job, "bmarks", None):
                    bd_ = BP.empty(y_per_src)
                if bd_ is not None:
                    if getattr(job, "bmarks", None):
                        bd_ = BP.apply_marks(bd_, job.bmarks, bd_["scale"])
                    with _tm("apply.body_spots"):
                        Y, Cb, Cr = BP.fill(Y, Cb, Cr, regB, bd_, float(np.clip(v["body_blemish"], 0, 1)), job.body_size,
                                            float(job.body["ref"]) * y_per_src, y_per_src, cs,
                                            lambda *a_: _spot_fill(*a_, plane_h=_ph(hY)),
                                            org=tuple(getattr(rf, "piece_xy", (0, 0))),
                                            full=(int(getattr(rf, "full_w", wY)), int(getattr(rf, "full_h", hY))))
            except Exception:
                import traceback
                traceback.print_exc()
        attenuation = (job.tone or {}).get("knee_attenuation")
        knee_input = (Y, Cb, Cr) if attenuation is not None else None
        # (12/07, 지시서 §3) where the knee and belly stages may change the picture: the body's area (the regions chosen, this person's,
        # their skin and not their clothes: bmY), the knee's skin the user reviewed added, both only where the knee is this person's on this
        # frame (knee_visible), the face's own regions left out. Whatever a stage does inside (its colour reading of the leg where the area
        # is thin), it is kept to that: a person retouched on the arms changed another person's knee by 2,125 pixels. No area: no stage
        own_ = job.masks.get("knee_visible")
        own_ = None if own_ is None else np.clip(M(own_, (hY, wY)), 0, 1)
        # (the body's area as the analysis made it, before the picture's colours narrow it (BS.refine): a blotch or bruise is not skin coloured,
        # and is what the stage is for)
        area_ = None
        if bmY is not None and job.tone and (job.tone.get("knees") or job.tone.get("belly")):
            try:
                pm_ = job.body["mask"]
                area_ = BS.unpack_mask(pm_, (hY, wY)) if isinstance(pm_, dict) else np.clip(M(pm_, (hY, wY)), 0, 1)
                area_ = _with_holes(np.maximum(area_, bmY))
            except Exception:
                area_ = bmY
        knee_skin = bmY
        if job.tone and "reviewed_skin" in job.tone:
            reviewed_skin = BS.unpack_mask(job.tone["reviewed_skin"], (hY, wY))
            if own_ is not None:
                reviewed_skin = reviewed_skin * own_
            knee_skin = reviewed_skin if bmY is None else np.maximum(bmY, reviewed_skin)
        allowK = None
        if area_ is not None:
            allowK = area_ if knee_skin is None or knee_skin is bmY else np.maximum(area_, knee_skin)
            if own_ is not None:
                allowK = allowK * own_
        if allowK is not None:
            for nm_ in ("skinx", "neck"):
                if nm_ in job.masks:
                    allowK = allowK * (1.0 - np.clip(M(job.masks[nm_], (hY, wY)), 0, 1))
            if float(allowK.max()) < 0.02:
                allowK = None
        k_in_ = (Y, Cb, Cr)
        # 0c. knee tone (1.25): the knee's blotches, redness and bruise-like patches to the leg's own colour; the grain stays
        if job.tone and job.tone.get("knees") and v.get("knee_tone", 0) > 1e-4 and allowK is not None:
            try:
                mac_knee_ = bool(getattr(BTN, "KNEE_V4", False) or getattr(BTN, "KNEE_V3", False))   # (Mac IWALY knee; off: 1.25.0's knee tone)
                regK = knee_skin if mac_knee_ else bmY
                for nm_ in ("skinx", "neck"):
                    if regK is not None and nm_ in job.masks:      # (what the face's area holds is the face's)
                        regK = regK * (1.0 - np.clip(M(job.masks[nm_], (hY, wY)), 0, 1))
                kn_ = [((cx * y_per_src, cy * y_per_src), (ax_, ay_), hf_ * y_per_src)
                       for (cx, cy, ax_, ay_, hf_) in job.tone["knees"]]
                with _tm("apply.knee_tone"):
                    ownership = job.masks.get("knee_visible")
                    if not mac_knee_:
                        Y, Cb, Cr = BTN.knee_tone(Y, Cb, Cr, regK, kn_, float(np.clip(v["knee_tone"], 0, 1)), cs, gains=job.tone.get("gain"))
                    elif getattr(BTN, "KNEE_V4", False):
                        Y, Cb, Cr = BTN.knee_clean(Y, Cb, Cr, regK, None if ownership is None else M(ownership, (hY, wY)),
                                                   kn_, v["knee_tone"], cs, job.tone.get("gain"))
                    elif ownership is not None:
                        Y, Cb, Cr = BTN.visible_knee_tone(Y, Cb, Cr, regK, M(ownership, (hY, wY)),
                                                         kn_, v["knee_tone"], cs, job.tone.get("gain"))
                    elif v.get("knee_fold", 0) <= 1e-4:
                        # Older tone-only projects can use the original local skin reader.
                        Y, Cb, Cr = BTN.knee_tone(Y, Cb, Cr, regK, kn_, v["knee_tone"], cs, gains=job.tone.get("gain"))
            except Exception:
                import traceback
                traceback.print_exc()
        if job.tone and job.tone.get("knees") and v.get("knee_fold", 0) > 1e-4 and allowK is not None:
            visible = job.masks.get("knee_visible")
            if visible is not None:
                try:
                    knees = [((cx * y_per_src, cy * y_per_src), (ax, ay), half * y_per_src)
                             for cx, cy, ax, ay, half in job.tone["knees"]]
                    with _tm("apply.knee_fold"):
                        Y, Cb, Cr = BTN.knee_fold(Y, Cb, Cr, knee_skin, M(visible, (hY, wY)),
                                                 knees, v["knee_fold"], gains=job.tone.get("gain"))
                except Exception:
                    import traceback
                    traceback.print_exc()
        if allowK is not None and (Y is not k_in_[0] or Cb is not k_in_[1] or Cr is not k_in_[2]):
            Y, Cb, Cr = _keep_in(k_in_, (Y, Cb, Cr), allowK)
        if knee_input is not None:
            wy = BS.unpack_mask(attenuation, (hY, wY))
            wc = wy if (hY, wY) == (hC, wC) else BS.unpack_mask(attenuation, (hC, wC))
            Y = Y + wy * (knee_input[0] - Y)
            Cb = Cb + wc * (knee_input[1] - Cb)
            Cr = Cr + wc * (knee_input[2] - Cr)
        # 0c3. leg bruises (1.26): a bruise on a thigh or a calf filled with the leg's own light and colour round it; the grain stays
        if job.tone and job.tone.get("legs") and bmY is not None and v.get("leg_bruise", 0) > 1e-4:
            try:
                from . import legbruise as LBR
                regL = bmY
                for nm_ in ("skinx", "neck"):
                    if nm_ in job.masks:
                        regL = regL * (1.0 - np.clip(M(job.masks[nm_], (hY, wY)), 0, 1))
                legsY = [(ax_ * y_per_src, ay_ * y_per_src, bx_ * y_per_src, by_ * y_per_src, hf_ * y_per_src)
                         for (ax_, ay_, bx_, by_, hf_) in job.tone["legs"]]
                with _tm("apply.leg_bruise"):
                    Y, Cb, Cr = LBR.clean_planes(Y, Cb, Cr, regL, legsY, float(np.clip(v["leg_bruise"], 0, 1)))
            except Exception:
                import traceback
                traceback.print_exc()
        # 0d. belly creases (1.25): the folds a bent trunk makes, filled from the skin round them; none found, nothing changed
        if job.tone and job.tone.get("belly") and v.get("belly_fold", 0) > 1e-4 and bmY is not None:
            try:
                with _tm("apply.belly_fold"):
                    b_in_ = (Y, Cb, Cr)
                    Y, Cb, Cr = BTN.belly_fold(Y, Cb, Cr, bmY, job.tone["belly"], float(np.clip(v["belly_fold"], 0, 1)), y_per_src)
                    allowB = area_ if area_ is not None else bmY
                    for nm_ in ("skinx", "neck"):
                        if nm_ in job.masks:
                            allowB = allowB * (1.0 - np.clip(M(job.masks[nm_], (hY, wY)), 0, 1))
                    Y, Cb, Cr = _keep_in(b_in_, (Y, Cb, Cr), allowB)       # (12/07: the belly's stage kept to the body's area too)
            except Exception:
                import traceback
                traceback.print_exc()
        # 0a. face spots marked by hand (FACE_MARKS): filled first, as found spots are
        if getattr(job, "fmarks", None) and FACE_MARKS > 0 and job.face is not None:
            try:
                Y, Cb, Cr, fmd_ = _face_marks_fill(Y, Cb, Cr, job, y_per_src, wf, cs, M)
                if fmd_ is not None:
                    marks_filled_[id(job)] = fmd_
                Y, Cb, Cr, fma_ = _followed_marks_fill(Y, Cb, Cr, job, y_per_src, wf, M)
                if fma_ is not None:
                    marks_filled_[id(job)] = fma_ if id(job) not in marks_filled_ else np.maximum(marks_filled_[id(job)], fma_)
                    if FACE_MARK_AT_DONE and det:
                        # (12/14) the followed mark's disk is healed: the spot stages find nothing more there (they went on by the detection made on
                        # the source, and what they filled over the healed disk was flat: no texture left in it, a smooth round patch)
                        keep_ = (1.0 - np.clip(fma_, 0.0, 1.0)).astype(np.float32)
                        det = dict(det)
                        for kd_ in ("dark", "red", "bump", "line", "fold"):
                            if kd_ in det and getattr(det[kd_], "shape", None) == keep_.shape:
                                det[kd_] = det[kd_] * keep_
            except Exception:
                import traceback
                traceback.print_exc()
        # 0. blemishes (first, so smoothing never smears a spot around)
        if v.get("blemish", 0) > 1e-4 and det and ("skinx" in job.masks or "neck" in job.masks):
            k = float(np.clip(v["blemish"], 0, 1))
            size = spot_size(job, wf)
            reg = None
            for nm_ in ("skinx", "neck"):
                if nm_ in job.masks:
                    reg = M(job.masks[nm_], (hY, wY)) if reg is None else np.maximum(reg, M(job.masks[nm_], (hY, wY)))
            dk_ = det["dark"]
            if MOLE_KEEP > 0 and reg is not None:
                try:
                    mk_ = _mole_like(Y, Cb, Cr, reg, wf)
                    nm2_ = _marks_not_mole(job, (hY, wY), y_per_src, wf) if mk_ is not None else None
                    if nm2_ is not None and nm2_.shape == mk_.shape:
                        mk_ = mk_ * (1.0 - nm2_)
                    ag_ = det.get("mole") if (FINAL_MOLE_AGREE and mk_ is not None and job.det and "mole" in job.det.get("maps", {})) else None
                    if ag_ is not None and ag_.shape == mk_.shape:
                        kk_ = max(3, int(round(0.012 * wf)) | 1)
                        mk_ = mk_ * np.clip(cv2.dilate(ag_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk_, kk_))) * float(FINAL_MOLE_AGREE), 0.0, 1.0)
                    if mk_ is not None:
                        dk_ = dk_ * (1.0 - float(np.clip(MOLE_KEEP, 0, 1)) * mk_)
                        det = dict(det)
                        det["red"] = det["red"] * (1.0 - float(np.clip(MOLE_KEEP, 0, 1)) * mk_)
                except Exception:
                    import traceback
                    traceback.print_exc()
            if BLEMISH_JAW_HOLD and job.face is not None:
                # (1.27.1, LNGSHOT BEEP BEEP BTv1 c024 f3 p2: "턱 선 아래 밝아짐 오류": a dark bit of the shadow line under the jaw filled as a spot, a light
                # patch under the jaw) the jaw's shadow line is the face's outline: no dark spot is filled on it
                try:
                    jh2_ = under_jaw_hold(job.face, (hY, wY), y_per_src, wf, BLEMISH_JAW_BAND)
                    if jh2_ is not None:
                        dk_ = dk_ * jh2_
                except Exception:
                    pass
            S_ = np.maximum(dk_, det["bump"])
            R_ = det["red"]
            if BLEMISH_SLIT_GUARD is not None and reg is not None:
                try:
                    sg_ = _slit_guard(Y, reg, wf)          # (BLEMISH_SLIT_GUARD) no spot filled on a mouth's or an eye's slit, a shadow's edge
                    if sg_ is not None:
                        S_ = S_ * (1.0 - sg_)
                except Exception:
                    import traceback
                    traceback.print_exc()
            if prot_ is not None:
                S_ = S_ * (1.0 - prot_)
                R_ = R_ * (1.0 - prot_)
            Yin_, Cbin_, Crin_ = Y, Cb, Cr
            Y, Cb, Cr = _spot_fill(Y, Cb, Cr, reg, S_, R_, k, size, cs)
            if v.get("lip_flakes", 0) > 1e-4 and job.face is not None:
                try:
                    lzY_ = lip_zone(np.asarray(job.face, np.float32)[:, :2] * y_per_src, (hY, wY), wf)
                    if lzY_ is not None:
                        lzC_ = cv2.resize(lzY_, (wC, hC), interpolation=cv2.INTER_AREA)
                        lbY_ = lip_band(np.asarray(job.face, np.float32)[:, :2] * y_per_src, (hY, wY), wf)
                        Y, Cr = _lip_flakes(Y, Cr, lzY_, lzC_, wf, cs, float(np.clip(v["lip_flakes"], 0, 1)), band=lbY_)
                except Exception:
                    import traceback
                    traceback.print_exc()
            if MOUTH_SPOTS is not None and job.face is not None and reg is not None:
                try:
                    mz_ = mouth_corner_zone(np.asarray(job.face, np.float32)[:, :2] * y_per_src, (hY, wY), wf)
                    if mz_ is not None:
                        Y = _mouth_spots(Y, mz_ * np.clip(cv2.dilate(reg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.04 * wf) + 1,) * 2)) * 1.5, 0, 1)
                                         * (1.0 if prot_ is None else (1.0 - prot_)), wf, min(1.0, MOUTH_SPOTS_K + k))   # (the skin mask stops short of the lips: the corner's skin counts)
                except Exception:
                    import traceback
                    traceback.print_exc()
            if NOSE_PIMPLE > 1e-4 and R_ is not None and reg is not None:
                red_filled_[id(job)] = (np.clip(R_, 0, 1) * np.clip(reg * 1.5, 0, 1) * k).astype(np.float32)     # (for the last pass: a pimple on the nose stays filled)
            # the dips along the folds beside the mouth are the face's own shade, so the detector leaves them. But
            # when the user asked for those folds to go (팔자주름, 입가주름) they are to go too: there the spot finder
            # of before 1.19 still runs, as it did (2611 cut 011, j2721: the hollow at the mouth's corner was left
            # darker than 1.18 left it). Lightening only, inside the fold zone only
            wfold_ = float(np.clip(max(v.get("nasolabial", 0), v.get("mouth_lines", 0)) / 0.3, 0, 1))
            if FOLD_BIG_AMOUNT is not None and job.face is not None:
                # a big face: this spot finder's lightening in the fold zone (it takes the dark nostril / wing too) is turned down as the fold work is
                wfold_ *= 1.0 - (1.0 - float(FOLD_BIG_AMOUNT)) * float(_ss(FOLD_BIG_WF[0], FOLD_BIG_WF[1], np.array(float(job.wf_src))))
            if FOLD_ZONE_OLD and wfold_ > 1e-3 and "skinx" in job.masks and job.face is not None:
                try:
                    zone_ = DT.fold_zone(np.asarray(job.face, np.float32)[:, :2] * y_per_src, (hY, wY), wf, "folds")
                    if zone_ is not None and zone_.max() > 0.02:
                        Yb_, Cbb_, Crb_ = _blemish(Yin_, Cbin_, Crin_, M(job.masks["skinx"], (hY, wY)),
                                                   M(job.masks["skinx"], (hC, wC)), k, max(2.0, size), cs)
                        zw_ = zone_ * wfold_
                        Y = Y + np.clip(Yb_ - Y, 0, None) * zw_
                        zc_ = zw_ if (hC, wC) == (hY, wY) else cv2.resize(zw_, (wC, hC), interpolation=cv2.INTER_AREA)
                        take_ = (cv2.resize(np.clip(Yb_ - Yin_, 0, None), (wC, hC), interpolation=cv2.INTER_AREA) > 1e-4) * zc_
                        Cb = Cb + (Cbb_ - Cb) * take_
                        Cr = Cr + (Crb_ - Cr) * take_
                except Exception:
                    pass
        elif "skinx" in job.masks and v.get("blemish", 0) > 1e-4:
            k = float(np.clip(v["blemish"], 0, 1))
            size = (0.012 + 0.05 * job.blemish_size) * wf
            Y, Cb, Cr = _blemish(Y, Cb, Cr, M(job.masks["skinx"], (hY, wY)), M(job.masks["skinx"], (hC, wC)),
                                 k, max(2.0, size), cs)
        # 1. skin smoothing
        if "skin" in job.masks and v["skin"] > 1e-4 and job.skin is not None:
            mY = M(job.masks["skin"], (hY, wY))
            mC = M(job.masks["skin"], (hC, wC))
            # the cloth's zone beside the skin (SKIN_CLOTH_GATE): 1 on cloth, hair and the ramp of their edge outside the face's outline, 0 elsewhere; None when there is none
            dkz_ = None
            if SKIN_CLOTH_GATE is not None:
                try:
                    dkz_ = _cloth_zone(Y, mY, wf)
                    if dkz_ is not None:
                        fzg_ = _face_zone(job.face, (hY, wY), y_per_src, wf) if job.face is not None else None
                        if fzg_ is not None:
                            fzc_ = np.clip(fzg_, 0.0, 1.0)
                            nxg_ = None
                            if SKIN_CLOTH_INFACE:
                                # inside the face's outline the zone stays where the exterior (hair, background, cloth) is near: the outline of a turned face lies over the hair
                                rch_ = max(6, int(round(SKIN_CLOTH_REACH * _ph(hY))))
                                sgm_ = max(2.0, SKIN_CLOTH_SOFT * _ph(hY))
                                nxg_ = _exterior_near(M(job.masks["excl"], (hY, wY)) if job.masks.get("excl") is not None else None, job.face, (hY, wY), y_per_src, wf,
                                                      mY, rch_ + 2.0 * sgm_ + 4.0, sgm_)
                            dkz_ = dkz_ * (1.0 - fzc_ if nxg_ is None else 1.0 - fzc_ * (1.0 - nxg_))
                        if float(dkz_.max()) < 0.02:
                            dkz_ = None
                except Exception:
                    dkz_ = None
            try:
                th_ = _things(Y, mY, wf, Cb, Cr)
                if th_ is not None and SKIN_THINGS_OFF_FACE and job.face is not None:
                    # v3: on the face itself strands and paint are already out of the mask (found on the proxy and
                    # held steady through time); the finder here took the nose's shadow side, the lash lines and
                    # the lips' edge for "things" and changed from frame to frame. It stays for the neck and chest
                    # (chains, cords, straps)
                    fz_ = _face_zone(job.face, (hY, wY), y_per_src, wf)
                    if fz_ is not None:
                        th_ = th_ * (1.0 - fz_)
                thp_ = th_
                hd_, he_, ho_ = _hold_maps(Y, Cb, Cr, mY, wf, job.face, y_per_src, parts=True)
                if hd_ is not None:
                    # the narrow smoothing keeps the edges of light and shade by itself: only what is compact and
                    # dark (moles, creases of the lids, lash lines) and what is not this face's colour is held
                    hs_ = np.maximum(hd_, ho_) if SKIN_EDGE_FREE else np.maximum(hd_, he_)
                    th_ = hs_ if th_ is None else np.maximum(th_, hs_)
                if FS_FOREHEAD and getattr(SK, "TEX_FS", False) and job.face is not None:
                    # cut 069 (user 18:19, 56:11/56:17/57:00): above the brows the parser's skin left a soft hole beside
                    # the painted crack whose size changed from frame to frame, so that skin was retouched on some frames
                    # and not on others. The brow band of the face is taken as skin; the paint itself stays held below
                    ff_ = _fs_forehead(job.face, (hY, wY), y_per_src, wf)
                    if ff_ is not None:
                        mY = np.maximum(mY, ff_)
                if th_ is not None:
                    mY = mY * (1.0 - th_)
                    # the colour smoothing reaches as far as its radius: paint must be kept out by that much
                    # more, or its colour bleeds into the skin around it as a purple haze
                    rc_ = max(1, int(round(SK.radius_px(job.skin, y_per_src) * cs)))
                    thC = M(th_, (hC, wC))
                    if thp_ is not None:
                        thC = np.maximum(thC, cv2.dilate(M(thp_, (hC, wC)), cv2.getStructuringElement(
                            cv2.MORPH_ELLIPSE, (2 * rc_ + 1, 2 * rc_ + 1))))
                    mC = mC * (1.0 - np.clip(thC, 0, 1))
            except Exception:
                pass
            # the nose's sides and the bridge: smoothed much less (strong smoothing flattened the nose's own
            # shading sideways, a band of blur across the face at the nose)
            try:
                nhs_ = nose_hold(job.face, (hY, wY), y_per_src, wf)
                if nhs_ is not None:
                    if NOSE_SKIN < 1.0:
                        f_ = NOSE_SKIN + (1.0 - NOSE_SKIN) * nhs_
                        mY = mY * f_
                        mC = mC * M(f_, (hC, wC))
                    if hasattr(SK, "_TLS"):
                        SK._TLS.shape = nhs_          # the wide passes of the texture smoothing spare the nose
                        SK._TLS.rim = _nose_rim(job.face, (hY, wY), y_per_src, wf) if NOSE_RIM is not None else (1.0 - nhs_)
            except Exception:
                pass
            if dkz_ is not None:
                mY = mY * (1.0 - dkz_)
                mC = mC * M(1.0 - dkz_, (hC, wC))
            if SKIN_BROW_HOLD > 1e-4 and job.face is not None:
                # (11/24) the brows' hold of the mask stage, on the smoothing's own mask too (the forehead's did not reach it there, INT_c005 f0)
                try:
                    L_ = np.asarray(job.face, np.float64)[:, :2] * y_per_src
                    if np.isfinite(L_[17:27]).all():
                        kb_ = max(3, int(round(SKIN_BROW_HOLD * wf)) * 2 + 1)
                        qb_ = [np.round(L_[list(idx_)]).astype(np.int32) for idx_ in (range(17, 22), range(22, 27))]

                        def _db(c_, o_, qb_=qb_):
                            for q_ in qb_:
                                cv2.fillConvexPoly(c_, cv2.convexHull(q_ - np.int32(o_)), 255)
                        loc_ = _soft_local((hY, wY), _db, np.vstack(qb_), kb_, max(1.0, 0.5 * SKIN_BROW_HOLD * wf))
                        if loc_ is not None:
                            mY, mC = _hold_yc(mY, mC, loc_, (hY, wY), (hC, wC))
                except Exception:
                    import traceback
                    traceback.print_exc()
            fh_ = float(SKIN_FOREHEAD_HOLD if getattr(job, "forehead_hold", None) is None else job.forehead_hold)
            if fh_ > 1e-4 and job.face is not None:
                # (11/24, INT_c005 f0: the hold in the mask stage did not reach the smoothing) the forehead above the brows taken out here, on the picture's own grid
                try:
                    L_ = np.asarray(job.face, np.float64)[:, :2] * y_per_src
                    if np.isfinite(L_[[8, 17, 21, 22, 26, 27]]).all():
                        up_ = L_[27] - L_[8]
                        up_ = up_ / max(1e-6, float(np.hypot(*up_)))
                        br_ = L_[17:27] + up_ * (0.012 * wf)
                        poly_ = np.round(np.vstack([br_, (br_ + up_ * (0.9 * wf))[::-1]])).astype(np.int32)
                        loc_ = _soft_local((hY, wY), lambda c_, o_: cv2.fillPoly(c_, [poly_ - np.int32(o_)], 255), poly_, 0, max(1.0, 0.02 * wf))
                        if loc_ is not None:
                            mY, mC = _hold_yc(mY, mC, (loc_[0], float(np.clip(fh_, 0, 1)) * loc_[1]), (hY, wY), (hC, wC))
                except Exception:
                    import traceback
                    traceback.print_exc()
            if SKIN_FS_G is not None and len(SKIN_FS_G) == len(SK.FS_S):
                SK.FS_G = tuple(float(g_) for g_ in SKIN_FS_G)      # (11/24) the texture bands' gains set from the engine's settings (control.json engine_cfg)
            if SKIN_FS_NORM is not None:
                SK.FS_NORM = float(SKIN_FS_NORM)
            if SKIN_EDGE_KEEP > 1e-4:
                try:
                    er_ = _skin_edge_ramp(M(job.masks["skin"], (hY, wY)), wf)
                    mY = mY * er_
                    mC = mC * M(er_, (hC, wC))
                except Exception:
                    pass
            r = SK.radius_px(job.skin, y_per_src)
            try:
                if getattr(SK, "PIT", 0) > 0 and hasattr(SK, "_TLS"):
                    pm_ = M(job.masks["skin"], (hY, wY))
                    if ho_ is not None:
                        pm_ = pm_ * (1.0 - np.clip(ho_, 0, 1))
                    if thp_ is not None:
                        pm_ = pm_ * (1.0 - np.clip(thp_, 0, 1))
                    if dkz_ is not None:
                        pm_ = pm_ * (1.0 - dkz_)
                    SK._TLS.pitm = pm_.astype(np.float32)
            except Exception:
                pass
            if hasattr(SK, "_TLS"):
                SK._TLS.wf = float(wf)                 # the face width without rounding (band widths follow it smoothly)
                SK._TLS.sq = float(getattr(job, "sharp_q", 1.0))   # the footage's sharpness against its surroundings
            if src is not None and src["Y"].shape == Y.shape:
                Ys0 = src["Y"]
                # the smoothing's input: the cloth replaced by the skin's own level beside it (SKIN_CLOTH_GATE); its change is added to the picture itself
                Ysi = Ys0 if dkz_ is None else _cloth_input(Ys0, dkz_)
                Ys1 = SK.smooth_channel(Ysi, mY, job.skin.strength, job.keep, r, relative=True)
                if GRAIN_KEEP:
                    Ys1 = _keep_fine(Ysi, Ys1, mY)
                Ys1 = _thin_fine(Ysi, Ys1, mY, fine_thin_amount(job.keep, job.skin.strength, wf * 2160.0 / max(1.0, float(_ph(hY)))))
                dS = Ys1 - Ysi
                if Ysi is not Ys0:
                    Ys1 = Ys0 + dS
                src["Y"] = Ys1
                src["dY"] += dS
                Y = Y + src["Jy"] * dS
                if Cb.shape == dS.shape:
                    Cb = Cb + src["Jcb"] * dS
                    Cr = Cr + src["Jcr"] * dS
            else:
                Y0_ = Y
                Yi_ = Y if dkz_ is None else _cloth_input(Y, dkz_)
                Y = SK.smooth_channel(Yi_, mY, job.skin.strength, job.keep, r, relative=True)
                if GRAIN_KEEP:
                    Y = _keep_fine(Yi_, Y, mY)
                Y = _thin_fine(Yi_, Y, mY, fine_thin_amount(job.keep, job.skin.strength, wf * 2160.0 / max(1.0, float(_ph(hY)))))
                if Yi_ is not Y0_:
                    Y = Y0_ + (Y - Yi_)
            rc = max(1, int(round(r * cs)))
            Cb = SK.smooth_channel(Cb, mC, job.skin.strength * SKIN_CHROMA, 0.0, rc, eps=0.0004)
            Cr = SK.smooth_channel(Cr, mC, job.skin.strength * SKIN_CHROMA, 0.0, rc, eps=0.0004)
        # 1b. body skin: the same smoothing on the body's own area, at the body's own size. Where the face's area
        # (its neck, an older project's body regions) already took a pixel, the body takes only what is left of it:
        # the two never add up to more than one retouch
        if bmY is not None and v.get("body_skin", 0) > 1e-4:
            try:
                mB = bmY
                if "skin" in job.masks and v["skin"] > 1e-4 and job.skin is not None:
                    mB = mB * (1.0 - np.clip(M(job.masks["skin"], (hY, wY)), 0, 1))
                with _tm("apply.body_smooth"):
                    Y, Cb, Cr = _body_smooth(Y, Cb, Cr, mB, job, y_per_src, cs, src)
            except Exception:
                import traceback
                traceback.print_exc()
        # 1c. the armpit's creases (ARMPIT_FOLD): the thin fold where a raised arm meets the chest, inside the armpit's own skin
        if ARMPIT_FOLD > 1e-4 and "armpit" in job.masks and v.get("skin", 0) > 1e-4:
            try:
                mA = np.clip(M(job.masks["armpit"], (hY, wY)), 0, 1)
                if ARMPIT_CORE is not None:
                    mA = mA * _ss(float(ARMPIT_CORE[0]), float(ARMPIT_CORE[1]), mA)
                if NECK_CLOTH_GATE is not None:
                    fref_ = 0.0
                    if ARMPIT_FACE_REF and "skin" in job.masks:
                        fref_ = ARMPIT_FACE_REF * _skin_level(Y, np.clip(M(job.masks["skin"], (hY, wY)), 0, 1))
                    cg_ = _skin_gate(Y, mA, *NECK_CLOTH_GATE, ref_min=fref_)
                    if cg_ is not None:
                        mA = mA * cg_
                # the size the stage goes by: the face's width, else (the face is not in the picture) the one that goes with its zone (Job.wf_arm)
                wfA = wf if job.wf_src > 0 else (float(job.wf_arm) * y_per_src if job.wf_arm > 0 else wf)
                if ARMPIT_CLOSE and ARMPIT_CLOSE > 0:
                    # the fold is a dark valley the mask's brightness / clothes tests leave out: holes and bays narrower than twice this are closed
                    mA = _close_soft(mA, max(2, int(round(ARMPIT_CLOSE * wfA))))
                kA = float(np.clip(ARMPIT_FOLD, 0, 1)) * _small_face_gate(wfA, ARMPIT_SMALL_WF)
                try:
                    import os as _os_dbg
                    if _os_dbg.environ.get("IWALY_ARMPIT_DEBUG"):
                        print("ARMPIT apply pid=%d: face width %.0f px (stage size %.0f px, Job.wf_arm %.0f), small-face gate %.2f, mask > 0.5: %d px, > 0.05: %d px" % (
                            int(job.pid), float(wf), float(wfA), float(job.wf_arm), kA, int((mA > 0.5).sum()), int((mA > 0.05).sum())), flush=True)
                except Exception:
                    pass
                if kA > 1e-4:
                    with _tm("apply.armpit"):
                        Y_arm0 = Y                      # the picture as the stage found it (ARMPIT_LINE_HOLD gives the arm's own line back from it)
                        wA = max(1.5, ARMPIT_W * wfA)
                        gA = float(ARMPIT_LIFT_GAIN) if ARMPIT_LIFT_GAIN else 1.0
                        # the stage works inside the body's skin only (ARMPIT_LIFT_INSET for the lifts, ARMPIT_FOLD_INSET for the flattener): the armpit's mask reaches beyond the skin by the width of the person's
                        # matte, and the finder took the end of a dark stripe of the wall beside the arm for a crease and the outline's own dark rim for a thin line
                        skin_ok = (bmY is not None and bmY.shape == mA.shape)
                        if skin_ok and ARMPIT_LIFT_INSET > 1e-6:
                            mA = mA * _skin_inner(bmY, ARMPIT_EDGE_CLOSE * wfA, ARMPIT_LIFT_INSET * wfA)
                        mA_hold = mA
                        lm_ = _armpit_learned_model()
                        if lm_ is not None and ARMPIT_LEARNED_ONLY:
                            Y, Cb, Cr = _armpit_learned_apply(Y, Cb, Cr, mA, kA, wfA, lm_)
                            raise _ArmpitDone()
                        Y1, Cb, Cr = _crease_lift(Y, Cb, Cr, mA, kA, wA, None, None, fine_lines=bool(ARMPIT_FINE), gain=gA, thin_rng=ARMPIT_THIN, band=ARMPIT_BAND)
                        if ARMPIT_THIN is not None or abs(gA - 1.0) > 1e-3 or ARMPIT_BAND:
                            # the lines budget is judged on what the neck lines' own tests would lift (what it was set against), not on the fuller fill of the armpit's creases
                            lifted = _crease_lift(Y, Cb, Cr, mA, kA, wA, None, None)[0] - Y
                        else:
                            lifted = Y1 - Y
                        if ARMPIT_PIT_W:
                            # the fold itself is wider than a crease line: a second pass of the filler at its width
                            Y1, Cb, Cr = _crease_lift(Y1, Cb, Cr, mA, kA, max(1.5, float(ARMPIT_PIT_W) * wfA), None, None, fine_lines=bool(ARMPIT_FINE), gain=gA, thin_rng=ARMPIT_THIN, band=ARMPIT_BAND)
                        sA, log_ = _lines_budget(lifted, mA, wfA)
                        if sA is not None:
                            for n_, b_, k_ in log_:
                                print("ARMPIT lines: %d px lifted in one armpit at a face %.0f px wide (budget %.0f): that armpit's stage is kept to %.2f" % (n_, wfA, b_, k_), flush=True)
                            Y1 = Y + sA * (Y1 - Y)
                            mA = mA * sA
                        mF = mA
                        if skin_ok and ARMPIT_FOLD_INSET > 1e-6:
                            # the flattener only inside the body's skin, away from its outline (the arm's edge against the wall)
                            mF = mA * _skin_inner(bmY, ARMPIT_EDGE_CLOSE * wfA, ARMPIT_FOLD_INSET * wfA)
                        kF = kA * float(np.clip(ARMPIT_FLAT, 0.0, 1.0))
                        Y = _fold_flat(Y1, mF, wfA, kF, ARMPIT_FLAT_EPS, ARMPIT_FLAT_R) if kF > 1e-4 else Y1
                        if lm_ is not None:
                            Y, Cb, Cr = _armpit_learned_apply(Y, Cb, Cr, mA_hold, kA, wfA, lm_)
                        if ARMPIT_LINE_HOLD > 1e-4 and job.arm_axes:
                            # a hanging arm's own line stays (the lifts and the flattener took it for a crease): given back from the picture before the stage
                            try:
                                fp_ = float(wY) / float(job.masks["armpit"].shape[1])
                                Hl_ = _armpit_line_hold(Y_arm0, mA_hold, wA, wfA, job.arm_axes, fp_)
                                if Hl_ is not None:
                                    Y = _line_restore(Y, Y_arm0, Hl_ * float(np.clip(ARMPIT_LINE_HOLD, 0.0, 1.0)), max(2.0, ARMPIT_LINE_SIG * wA))
                                try:
                                    import os as _os_dbg
                                    if _os_dbg.environ.get("IWALY_ARMPIT_DEBUG"):
                                        print("ARMPIT line hold pid=%d: hanging arms (angle, weight, cx, cy, r) %s, held > 0.5: %d px, > 0.05: %d px" % (
                                            int(job.pid), [(round(a_[0]), round(a_[1], 2), round(a_[2]), round(a_[3]), round(a_[4])) for a_ in job.arm_axes],
                                            0 if Hl_ is None else int((Hl_ > 0.5).sum()), 0 if Hl_ is None else int((Hl_ > 0.05).sum())), flush=True)
                                except Exception:
                                    pass
                            except Exception:
                                import traceback
                                traceback.print_exc()
                        if ARMPIT_LONG_KEEP > 1e-4:
                            # long straight lines (an arm's outline, hair, a strap's shadow) are not creases: given back from the picture before the stage
                            try:
                                Hn_ = _armpit_long_lines(Y_arm0, mA_hold, wA, wfA)
                                if Hn_ is not None:
                                    Y = _line_restore(Y, Y_arm0, Hn_ * float(np.clip(ARMPIT_LONG_KEEP, 0.0, 1.0)), max(2.0, 3.0 * wA))
                            except Exception:
                                import traceback
                                traceback.print_exc()
            except _ArmpitDone:
                pass
            except Exception:
                import traceback
                traceback.print_exc()
        # 2. wrinkles
        ex = job.masks.get("excl")
        exY = M(ex, (hY, wY)) if ex is not None else None
        exC = M(ex, (hC, wC)) if ex is not None else None
        for key, name, sf, ss, fw_ in (("nasolabial", "naso", 0.005, 0.05, 0.022),
                                       ("mouth_lines", "mouthl", 0.0045, 0.042, 0.016)):
            if name in job.masks and v[key] > 1e-4:
                k = float(np.clip(v[key], 0, 1))
                if job.face is not None:
                    k *= 1.0 - (1.0 - MOUTH_OPEN_KEEP) * mouth_open(job.face)
                    k *= yaw_gate(job.face, getattr(job, 'turn', None))
                    if k < 1e-4:
                        continue
                    if FOLD_BIG_AMOUNT is not None:
                        # a big face (a close-up): the user's references change it only a little (c025 / c027 / c037: at most about 1.2 %), the fold work is turned down by this share
                        k *= 1.0 - (1.0 - float(FOLD_BIG_AMOUNT)) * float(_ss(FOLD_BIG_WF[0], FOLD_BIG_WF[1], np.array(float(job.wf_src))))
                if key == "nasolabial" and FOLD_PRESENT is not None:
                    k *= _naso_pres_job(job, Y, wf, y_per_src)       # no crease on this face (c027): none of the nasolabial work
                    if k < 1e-4:
                        continue
                band = M(job.masks[name], (hY, wY))
                if FOLD_FEATHER > 1e-4:
                    # (c048 f50, user 11/24: the fill's dark outline) the band's edge feathered: its inside stays whole, its edge fades out over FOLD_FEATHER of the face width
                    sg_ = max(1.0, float(FOLD_FEATHER) * wf)
                    band = np.clip(cv2.GaussianBlur(np.clip(band, 0, 1).astype(np.float32), (0, 0), sg_) * 1.25, 0, 1) * np.clip(
                        cv2.GaussianBlur(np.clip(band, 0, 1).astype(np.float32), (0, 0), 0.5 * sg_) * 2.0, 0, 1)
                # the fold where it really is in the (wide) search band, plus a little of the band itself
                found = _fold_find(Y, band, wf, max(1.5, fw_ * wf))
                # only where a fold is really found (a quarter of the whole band used to be lifted too: on a
                # face lit from the side that flattened the cheek's shading, which looked painted over)
                # a small face (a wide shot): the fold is only a few pixels wide and is not found, so its band
                # is softened as a whole (lighter, not wiped)
                b0_ = float(FOLD_BASE.get(key, 0.06))
                base_ = b0_ + max(0.0, SMALL_FOLD - b0_) * float(1.0 - _ss(SMALL_WF[0], SMALL_WF[1], np.array(wf)))
                # the face's outer edge (hair, background) is not worked on: the cheek's contour is shading, not a fold (EXT_GUARD)
                gx_ = _exterior_guard(exY, job.face, (hY, wY), y_per_src, wf, band) if (ex is not None and job.face is not None) else None
                # and the landmarks' outline of the face (the parser's exterior does not see a wall of the skin's colour)
                go_ = _outline_guard(job.face, (hY, wY), y_per_src, wf, band) if job.face is not None else None
                if go_ is not None:
                    gx_ = go_ if gx_ is None else np.minimum(gx_, go_)
                bandg = band if gx_ is None else band * gx_
                mY = np.clip(bandg * (base_ + 0.95 * found), 0, 1)
                if key == "nasolabial":
                    nh_ = nose_hold(job.face, (hY, wY), y_per_src, wf, None if NASO_REACH == NOSE_REACH else NASO_REACH)
                    if NASO_DEEP_NOSE > 1e-4 and hd_ is not None and hd_.shape == (hY, wY):
                        # the nostrils and the shade under the nose's wings (compact, far darker than the skin) near the nose are its shape
                        try:
                            nz_ = nose_hold(job.face, (hY, wY), y_per_src, wf, NASO_DEEP_REACH)
                            if nz_ is not None:
                                dh_ = np.clip(hd_ * (1.0 - nz_) * float(NASO_DEEP_NOSE), 0, 1)
                                nh_ = (1.0 - dh_) if nh_ is None else nh_ * (1.0 - dh_)
                        except Exception:
                            pass
                    if nh_ is not None:
                        mY = mY * nh_
                if he_ is not None:
                    mY = mY * (1.0 - he_)
                Y_fb_ = Y if FOLD_TOTAL_CAP else None            # (the luma before this key's fold stages: their total change is capped below, FOLD_TOTAL_CAP)
                Y_fv_ = Y if FOLD_VALLEY else None
                Y = _fold_fill(Y, mY, exY, 0.95 * k, max(0.8, sf * wf), max(2.0, ss * wf), True,
                               valley=max(1.5, 1.6 * fw_ * wf))
                fcf_ = NASO_FOLD if (key == "nasolabial" and NASO_FOLD) else {}
                big_ = _face_big(job.face, wf, y_per_src) * _naso_trust(job.face, wf, y_per_src)   # (a small face: the valley fill alone, FOLD_SIZE; nose landmarks out of order: the same, FOLD_TRUST)
                fb_ = fcf_.get("broad", FOLD_BROAD) * big_
                fl_ = fcf_.get("level", FOLD_LEVEL) * big_
                if fb_ > 1e-4:
                    mb_ = bandg
                    if key == "nasolabial" and nh_ is not None:
                        mb_ = mb_ * nh_
                    if he_ is not None:
                        mb_ = mb_ * (1.0 - he_)
                    Y = _fold_broad(Y, mb_, exY, wf, fb_ * k, FOLD_BROAD_SCALE[key], fcf_.get("broad_cap", FOLD_BROAD_CAP))
                if fl_ > 1e-4 and "skin" in job.masks:
                    mb_ = bandg
                    if key == "nasolabial" and nh_ is not None:
                        mb_ = mb_ * nh_
                    Y = _fold_level(Y, mb_, M(job.masks["skin"], (hY, wY)), exY, wf, fl_ * k, he_,
                                    fcf_.get("excl"), fcf_.get("edge"), fcf_.get("cap"))
                if Y_fb_ is not None:
                    Y = Y_fb_ + _soft_cap(Y - Y_fb_, FOLD_TOTAL_CAP[0], FOLD_TOTAL_CAP[1])
                if Y_fv_ is not None:
                    try:
                        Y = _valley_cap(Y_fv_, Y, np.clip(band, 0, 1).astype(np.float32), wf)
                    except Exception:
                        import traceback
                        traceback.print_exc()
                mC = M(mY, (hC, wC))
                Cb = _fold_fill(Cb, mC, exC, 0.7 * k, max(0.8, sf * wf * cs), max(1.5, ss * wf * cs), False)
                Cr = _fold_fill(Cr, mC, exC, 0.7 * k, max(0.8, sf * wf * cs), max(1.5, ss * wf * cs), False)
        # 2a. fine lines on the face skin, and a pebbled chin (both only where they are found)
        kchin_ = max(float(CHIN_DIMPLE), float(v.get("chin_lines", 0.0)))      # (1.26.2) the 턱주름 slider, or the setting for every face
        if (FACE_LINES > 1e-4 or kchin_ > 1e-4) and "skin" in job.masks and job.face is not None and v["skin"] > 1e-4:
            lmY = np.asarray(job.face, np.float32)[:, :2] * y_per_src
            skY = M(job.masks["skin"], (hY, wY))
            if FACE_LINES > 1e-4:
                mfl = skY if exY is None else skY * (1.0 - exY)
                nh_ = nose_hold(job.face, (hY, wY), y_per_src, wf)
                if nh_ is not None:
                    mfl = mfl * nh_
                if hd_ is not None:
                    mfl = mfl * (1.0 - np.maximum(hd_, he_))
                try:
                    lz_ = _lash_zone(exY, job.face, (hY, wY), y_per_src, wf)
                    if lz_ is not None:
                        mfl = mfl * (1.0 - lz_)
                except Exception:
                    pass
                Y, Cb, Cr = _crease_lift(Y, Cb, Cr, mfl, float(np.clip(FACE_LINES, 0, 1)), max(1.5, 0.012 * wf),
                                         None, jaw_hold(job.face, (hY, wY), y_per_src, wf), feat=feat_dark(job.face, (hY, wY), y_per_src, wf), hair_check=True)
            if kchin_ > 1e-4:
                if getattr(job, "_part_deep", None) is not None and job._part_deep.shape == skY.shape:
                    skY = skY * job._part_deep
                Y = _chin_dimple(Y, lmY, skY, wf, float(np.clip(kchin_, 0, 1)) * _face_big(job.face, wf, y_per_src), _pebble_share(job.face, v, getattr(job, 'turn', None), getattr(job, 'slip', None)))
        # 2a'. frown lines between the brows and across the top of the nose (thin creases only)
        if FROWN_LINES > 1e-4 and "skin" in job.masks and job.face is not None and v["skin"] > 1e-4:
            try:
                fz_ = frown_zone(job.face, (hY, wY), y_per_src, wf)
                if fz_ is not None:
                    mfz = fz_ * M(job.masks["skin"], (hY, wY))
                    if exY is not None:
                        mfz = mfz * (1.0 - exY)
                    if hd_ is not None:
                        mfz = mfz * (1.0 - np.maximum(hd_, he_))
                    try:
                        lz_ = _lash_zone(exY, job.face, (hY, wY), y_per_src, wf)    # the eye's lash fan is no frown line (LASH_REACH)
                        if lz_ is not None:
                            mfz = mfz * (1.0 - lz_)
                    except Exception:
                        pass
                    Y, Cb, Cr = _crease_lift(Y, Cb, Cr, mfz, float(np.clip(FROWN_LINES, 0, 1)), max(1.5, 0.014 * wf),
                                             None, None, feat=feat_dark(job.face, (hY, wY), y_per_src, wf), hair_check=True)
            except Exception:
                pass
        # 2a5. (HAIR_SCALP) a bare patch of the scalp in the hair above the face (the parting): filled with the hair round it
        if HAIR_SCALP is not None and job.face is not None and job.wf_src > 0 and v.get("blemish", 0) >= float(HAIR_SCALP[0]) - 1e-6:
            try:
                Y, Cb, Cr = _hair_scalp(Y, Cb, Cr, np.asarray(job.face, np.float32)[:, :2] * y_per_src, wf, cs,
                                        M(job.masks["skin"], (hY, wY)) if "skin" in job.masks else None)
            except Exception:
                import traceback
                traceback.print_exc()
        # 2a''. forehead lines (이마주름): the thin horizontal lines above the brows
        if (v.get("forehead_lines", 0) > 1e-4 or v.get("forehead_tone", 0) > 1e-4) and "skin" in job.masks and job.face is not None:
            try:
                fhz_ = forehead_zone(job.face, (hY, wY), y_per_src, wf)
                if fhz_ is not None:
                    mfh = fhz_ * M(job.masks["skin"], (hY, wY))
                    if exY is not None:
                        mfh = mfh * (1.0 - exY)
                    if hd_ is not None:
                        mfh = mfh * (1.0 - np.maximum(hd_, he_))
                    kfh_ = float(np.clip(v.get("forehead_lines", 0), 0, 1))
                    # (the user, 11/28: the tone's softening may not suit, so it is a value of its own, 이마 톤 경계 (forehead_tone), with the
                    # lines' value it was tied to before; the same strength at 100 as the 11/28 renders had at 이마주름 100)
                    kft_ = float(np.clip(v.get("forehead_tone", 0), 0, 1))
                    fh0_ = (Y, Cb, Cr)                          # (FOREHEAD_FEATHER) the picture before the forehead's stages
                    freg_ = mfh
                    if FOREHEAD_STEP is not None and kft_ > 1e-4:
                        try:
                            r_ = _roi(mfh, int(4 * FOREHEAD_STEP[1] * wf) + 4)
                            if r_ is not None:
                                y0_, y1_, x0_, x1_ = r_
                                wq_ = (mfh[y0_:y1_, x0_:x1_] > 0.2).astype(np.float32)
                                sel_ = _forehead_step_sel(Y[y0_:y1_, x0_:x1_].astype(np.float32), wq_, wf)
                                sel_ = sel_ * np.clip(mfh[y0_:y1_, x0_:x1_], 0, 1) * (kft_ * float(FOREHEAD_STEP[4]))
                                s1_, s2_ = max(1.0, FOREHEAD_STEP[0] * wf), max(2.0, FOREHEAD_STEP[1] * wf)
                                Yq_ = Y.astype(np.float32, copy=True)
                                Yq_[y0_:y1_, x0_:x1_] = _tone_step_soften(Y[y0_:y1_, x0_:x1_].astype(np.float32), wq_, sel_, s1_, s2_)
                                Y = Yq_
                                # the colour too (a foundation's edge is one of colour as much)
                                c0_, c1_, d0_, d1_ = int(y0_ * cs), int(np.ceil(y1_ * cs)), int(x0_ * cs), int(np.ceil(x1_ * cs))
                                hc_, wc_ = c1_ - c0_, d1_ - d0_
                                if hc_ > 4 and wc_ > 4:
                                    selc_ = cv2.resize(sel_, (wc_, hc_), interpolation=cv2.INTER_AREA)
                                    wqc_ = (cv2.resize(wq_, (wc_, hc_), interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
                                    for Pn_ in ("Cb", "Cr"):
                                        P_ = Cb if Pn_ == "Cb" else Cr
                                        Pq_ = P_.astype(np.float32, copy=True)
                                        Pq_[c0_:c1_, d0_:d1_] = _tone_step_soften(P_[c0_:c1_, d0_:d1_].astype(np.float32), wqc_, selc_, max(0.7, s1_ * cs), max(1.5, s2_ * cs))
                                        if Pn_ == "Cb":
                                            Cb = Pq_
                                        else:
                                            Cr = Pq_
                        except Exception:
                            import traceback
                            traceback.print_exc()
                    if FOREHEAD_BLOT is not None and kft_ > 1e-4:
                        try:
                            Y, Cb, Cr = _forehead_blot(Y, mfh, wf, min(1.0, kft_ / FOREHEAD_BLOT_FULL), (Cb, Cr, cs))          # (FOREHEAD_BLOT) the old pimples' marks
                        except Exception:
                            import traceback
                            traceback.print_exc()
                    if FOREHEAD_HAIRLINE is not None and kft_ > 1e-4:
                        try:
                            Y, Cb, Cr = _forehead_hairline(Y, Cb, Cr, fhz_, mfh, wf, min(1.0, kft_ / FOREHEAD_BLOT_FULL), cs)       # (FOREHEAD_HAIRLINE) the foundation's line
                        except Exception:
                            import traceback
                            traceback.print_exc()
                    mln_ = mfh                                  # the lines' mask: the even mask where that is wider (FOREHEAD_EVEN_WIDE)
                    if FOREHEAD_EVEN is not None and kft_ > 1e-4:
                        try:
                            mev_ = mfh
                            if FOREHEAD_EVEN_WIDE is not None:
                                try:
                                    mev_ = _forehead_even_mask(Y, Cb, Cr, fhz_, mfh, None if hd_ is None else np.maximum(hd_, he_), lmY, wf, cs)
                                except Exception:
                                    import traceback
                                    traceback.print_exc()
                                    mev_ = mfh
                            Y, Cb, Cr = _forehead_even(Y, mev_, wf, min(1.0, kft_ / FOREHEAD_BLOT_FULL), (Cb, Cr, cs))          # (FOREHEAD_EVEN) the blotches
                            freg_ = np.maximum(freg_, mev_)
                            if FOREHEAD_EVEN_LINES:
                                mln_ = mev_
                            if FOREHEAD_WHITE is not None:
                                Y, Cb, Cr = _forehead_whites(Y, Cb, Cr, mev_, wf, min(1.0, kft_ / FOREHEAD_BLOT_FULL), cs)       # (FOREHEAD_WHITE) whiteheads
                        except Exception:
                            import traceback
                            traceback.print_exc()
                    if kfh_ <= 1e-4:
                        pass
                    elif FOREHEAD_MODE == "close":
                        Y = _forehead_close(Y, mln_, job.face, y_per_src, wf, kfh_)
                    else:
                        Y = _forehead_level(Y, mln_, job.face, y_per_src, wf, kfh_)
                        Y, Cb, Cr = _crease_lift(Y, Cb, Cr, mln_, kfh_, max(1.5, FOREHEAD_SIG * wf), None, None, feat=feat_dark(job.face, (hY, wY), y_per_src, wf), hair_check=True)
                    if FOREHEAD_FEATHER is not None:
                        try:
                            Y, Cb, Cr = _feather_change(fh0_, (Y, Cb, Cr), freg_, wf, FOREHEAD_FEATHER)
                        except Exception:
                            import traceback
                            traceback.print_exc()
            except Exception:
                import traceback
                traceback.print_exc()
        # 2a4. 오돌토돌 정리 (texture_level): the skin's and the neck's relief levelled
        if v.get("texture_level", 0) > 1e-4 and ("skin" in job.masks or "neck" in job.masks):
            try:
                mt_ = np.zeros((hY, wY), np.float32)
                if "skin" in job.masks:
                    mt_ = np.maximum(mt_, M(job.masks["skin"], (hY, wY)))
                if "neck" in job.masks:
                    mt_ = np.maximum(mt_, M(job.masks["neck"], (hY, wY)))
                # (v2 review, c027 f66, c034 f54, c046 f13: the bumps beside the mouth left) only the features themselves are kept out: the
                # exclusion map also leaves out what the colour model doubts, the shaded skin round the mouth, where the bumps are
                exF_ = None
                if job.face is not None:
                    try:
                        exF_ = feature_exclusion(np.asarray(job.face, np.float32)[:, :2] * y_per_src, (hY, wY))
                    except Exception:
                        exF_ = None
                if exF_ is not None:
                    mt_ = mt_ * (1.0 - np.clip(exF_, 0, 1))
                elif exY is not None:
                    mt_ = mt_ * (1.0 - exY)
                if hd_ is not None:
                    # (TEXTURE_EDGE_FREE, ILLIT c019 f15: the shaded outer cheek by the hair kept all its bumps at 오돌토돌 정리 100) the
                    # levelling's grey closing and opening keep a step of light and shade by themselves (wider than its bumps): the light's
                    # edge (he_) is no ground to leave the skin out, only what is compact and dark (hd_)
                    he2_ = he_
                    if TEXTURE_EDGE_FREE and he_ is not None and job.face is not None:
                        # inside the face's outline only (the jaw's points and the brows): a hat's or a collar's pattern and the outline itself
                        # keep their hold
                        try:
                            Lf_ = np.asarray(job.face, np.float32)[:, :2] * y_per_src
                            if np.isfinite(Lf_[0:27]).all():
                                fz2_ = np.zeros((hY, wY), np.uint8)
                                cv2.fillConvexPoly(fz2_, cv2.convexHull(np.round(Lf_[0:27]).astype(np.int32)), 1)
                                ke_ = max(3, int(round(float(TEXTURE_EDGE_FREE) * wf)) | 1)
                                fz2_ = cv2.erode(fz2_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke_, ke_)))
                                fz2_ = cv2.GaussianBlur(fz2_.astype(np.float32), (0, 0), max(1.0, ke_ / 3.0))
                                he2_ = he_ * (1.0 - fz2_)
                        except Exception:
                            he2_ = he_
                    mt_ = mt_ * (1.0 - np.maximum(hd_, he2_))
                hl_ = None
                if TEXTURE_NOSE_HL and job.face is not None:
                    try:
                        Ln_ = np.asarray(job.face, np.float32)[:, :2] * y_per_src
                        if np.isfinite(Ln_[27:36]).all():
                            hull_ = cv2.convexHull(np.round(Ln_[27:36]).astype(np.int32))
                            hl_ = np.zeros((hY, wY), np.uint8)
                            cv2.fillConvexPoly(hl_, hull_, 1)
                            pd_ = max(1, int(round(float(TEXTURE_NOSE_HL) * wf)))
                            hl_ = cv2.dilate(hl_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pd_ + 1, 2 * pd_ + 1)))
                            hl_ = cv2.GaussianBlur(hl_.astype(np.float32), (0, 0), max(1.0, pd_ / 2.0))
                    except Exception:
                        hl_ = None
                Y = _level(Y, mt_, wf, float(np.clip(v["texture_level"], 0, 1)), TEXTURE_WIDE, TEXTURE_FINE, TEXTURE_CAP, hold_bright=hl_)
            except Exception:
                import traceback
                traceback.print_exc()
        # 2a5. (UNDER_NOSE) the bumps on the skin between the nose and the upper lip levelled
        if UNDER_NOSE is not None and job.face is not None and v.get("bumps", 0) > 1e-4:
            try:
                with _tm("apply.under_nose"):
                    Y = _under_nose(Y, job, (hY, wY), y_per_src, wf, float(np.clip(v["bumps"], 0, 1)), M)
            except Exception:
                import traceback
                traceback.print_exc()
        # 2b. dark circles: lift the under-eye shading to the cheek's level, cool/purple cast to skin colour
        if "dark" in job.masks and v.get("dark_circle", 0) > 1e-4:
            k = float(np.clip(v["dark_circle"], 0, 1))
            mY = M(job.masks["dark"], (hY, wY))
            Y = _fold_fill(Y, mY, exY, 0.95 * k, max(0.8, 0.008 * wf), max(3.0, 0.07 * wf), True,
                           valley=max(1.5, DARK_VALLEY * wf) if DARK_VALLEY > 0 else 0.0, cap=DARK_CAP)
            mC = M(job.masks["dark"], (hC, wC))
            Cb = _fold_fill(Cb, mC, exC, DARK_CHROMA * k, max(0.8, 0.008 * wf * cs), max(2.0, 0.07 * wf * cs), False)
            Cr = _fold_fill(Cr, mC, exC, DARK_CHROMA * k, max(0.8, 0.008 * wf * cs), max(2.0, 0.07 * wf * cs), False)
            # (UNDER_EYE_LINES) the fine lines under the eyes, filled with the dark circles' amount: the fold fill lifts the shade, not a line
            if UNDER_EYE_LINES > 1e-4 and job.face is not None:
                try:
                    mue_ = mY.copy()
                    if exY is not None:
                        mue_ = mue_ * (1.0 - exY)
                    try:
                        lz_ = _lash_zone(exY, job.face, (hY, wY), y_per_src, wf)
                        if lz_ is not None:
                            mue_ = mue_ * (1.0 - lz_)
                    except Exception:
                        pass
                    Y, Cb, Cr = _crease_lift(Y, Cb, Cr, mue_, float(np.clip(UNDER_EYE_LINES * k, 0, 1)), max(1.5, UNDER_EYE_LINE_W * wf),
                                             None, None, feat=feat_dark(job.face, (hY, wY), y_per_src, wf), hair_check=True)
                except Exception:
                    import traceback
                    traceback.print_exc()
        # 2c. shine
        if "skinx" in job.masks and v.get("shine", 0) > 1e-4:
            k = float(np.clip(v["shine"], 0, 1))
            hz = job.masks.get("hot")
            Y, Cb, Cr = _shine(Y, Cb, Cr, M(job.masks["skinx"], (hY, wY)), M(job.masks["skinx"], (hC, wC)), k, wf, cs,
                               M(hz, (hY, wY)) if hz is not None else None)
        # 3. knee darkness
        if "knee" in job.masks and v["knee_dark"] > 1e-4:
            k = float(np.clip(v["knee_dark"], 0, 1))
            mY = M(job.masks["knee"], (hY, wY))
            sig = max(2.0, 0.035 * max(job.scale, 200.0) * y_per_src)
            Y = _lift(Y, mY, k, sig, keep=0.6)
            mC = M(job.masks["knee"], (hC, wC))
            Cb = _lift(Cb, mC, k, max(1.0, sig * cs), keep=0.0)
            Cr = _lift(Cr, mC, k, max(1.0, sig * cs), keep=0.0)
        nk0_ = (Y, Cb, Cr) if (NECK_FEATHER is not None and "neck" in job.masks) else None      # (NECK_FEATHER) the picture before the neck's stages
        # 3a'. (client's 1st PV feedback 11/28, c023 "우진이 얼굴-목톤") 목 톤 맞춤 (neck_tone): the neck's colour moved to the face's skin colour (the
        # medians over the lit, unshaded skin of each), its brightness by NECK_TONE[1] of the difference; at most NECK_TONE[0] (of the colour planes'
        # range) and NECK_TONE[2] of white; spread smoothly over the neck's mask, so the jaw's shadow and the neck's texture stay
        if "neck" in job.masks and "skin" in job.masks and v.get("neck_tone", 0) > 1e-4:
            try:
                kt_ = float(np.clip(v["neck_tone"], 0, 1))
                mNt_ = M(job.masks["neck"], (hY, wY))
                mSt_ = M(job.masks["skin"], (hY, wY))
                if exY is not None:
                    mSt_ = mSt_ * (1.0 - exY)
                fs_ = (mSt_ > 0.6) & (mNt_ < 0.2)
                ns_ = mNt_ > 0.6
                if fs_.sum() > 200 and ns_.sum() > 200:
                    Yf_ = Y.astype(np.float32)
                    lo_f, hi_f = np.percentile(Yf_[fs_], [20, 90])
                    lo_n, hi_n = np.percentile(Yf_[ns_], [20, 90])
                    fs2_ = fs_ & (Yf_ >= lo_f) & (Yf_ <= hi_f)
                    ns2_ = ns_ & (Yf_ >= lo_n) & (Yf_ <= hi_n)
                    if fs2_.sum() > 100 and ns2_.sum() > 100:
                        dY_ = float(np.median(Yf_[fs2_]) - np.median(Yf_[ns2_]))
                        dY_ = float(np.clip(dY_ * NECK_TONE[1], -NECK_TONE[2], NECK_TONE[2]))
                        fsC_ = cv2.resize(fs2_.astype(np.uint8), (wC, hC), interpolation=cv2.INTER_NEAREST) > 0
                        nsC_ = cv2.resize(ns2_.astype(np.uint8), (wC, hC), interpolation=cv2.INTER_NEAREST) > 0
                        if fsC_.sum() > 30 and nsC_.sum() > 30:
                            dCb_ = float(np.clip(np.median(Cb[fsC_]) - np.median(Cb[nsC_]), -NECK_TONE[0], NECK_TONE[0]))
                            dCr_ = float(np.clip(np.median(Cr[fsC_]) - np.median(Cr[nsC_]), -NECK_TONE[0], NECK_TONE[0]))
                            wN_ = cv2.GaussianBlur(np.clip(mNt_, 0, 1), (0, 0), max(1.0, 0.03 * wf)) * np.clip(mNt_ * 2.0, 0, 1)
                            Y = Y + (kt_ * dY_) * wN_
                            wNc_ = cv2.resize(wN_, (wC, hC), interpolation=cv2.INTER_AREA)
                            Cb = Cb + (kt_ * dCb_) * wNc_
                            Cr = Cr + (kt_ * dCr_) * wNc_
            except Exception:
                import traceback
                traceback.print_exc()
        # 3b. neck lines
        if "neck" in job.masks and v.get("neck_lines", 0) > 1e-4 and _small_face_gate(wf, NECK_SMALL_WF) > 1e-4:
            k = float(np.clip(v["neck_lines"], 0, 1)) * _small_face_gate(wf, NECK_SMALL_WF)
            lmj = job.face
            mN = M(job.masks["neck"], (hY, wY))
            nz_ = neck_zone(lmj, (hY, wY), y_per_src, wf)
            if nz_ is not None:
                mN = mN * nz_
            if getattr(job, "_part_nrim", None) is not None and job._part_nrim.shape == mN.shape:
                mN = (mN * job._part_nrim).astype(np.float32)           # (PART_MASKS "neck_rim": the lines' steps well inside the skin)
            if NECK_CLOTH_GATE is not None:
                try:
                    cg_ = _skin_gate(Y, mN, *NECK_CLOTH_GATE)
                    if cg_ is not None:
                        mN = mN * cg_
                except Exception:
                    pass
            try:
                nd_, ne_ = _hold_maps(Y, Cb, Cr, mN, wf, lmj, y_per_src)
                if nd_ is not None:
                    mN = mN * (1.0 - np.maximum(nd_, ne_))
                # hair lying on the neck (a dark strand is a "line" to the filler) and chains: left alone
                nt_ = _things(Y, mN, wf, Cb, Cr)
                if nt_ is not None:
                    mN = mN * (1.0 - nt_)
            except Exception:
                pass
            jh_ = jaw_hold(lmj, (hY, wY), y_per_src, wf)
            ex_ = det.get("line") if det else None
            if ex_ is not None and prot_ is not None:
                ex_ = ex_ * (1.0 - prot_)
            Y_pre_ = Y
            acw_ = None
            if NECK_ACROSS is not None:
                try:
                    acw_ = _across_weight(Y, mN, neck_axis(lmj), wf)
                except Exception:
                    acw_ = None
            jhc_ = jh_
            if NECK_CREASE_JAW != 1.0 and lmj is not None:
                try:
                    jhc_ = jaw_hold(lmj, (hY, wY), y_per_src, wf, NECK_CREASE_JAW)
                except Exception:
                    jhc_ = jh_
            try:
                nax_ = neck_axis(lmj) if NECK_ALONG is not None else None
            except Exception:
                nax_ = None
            Y, Cb, Cr = _crease_lift(Y, Cb, Cr, mN, k, max(1.5, 0.018 * wf), None, jhc_, extra=ex_,
                                     feat=feat_dark(lmj, (hY, wY), y_per_src, wf), hair_check=True,
                                     along=None if nax_ is None else (nax_, NECK_ALONG[0], NECK_ALONG[1]))
            Y_cr_ = Y
            if det and det.get("fold") is not None:
                fo_ = det["fold"] if prot_ is None else det["fold"] * (1.0 - prot_)
                Y = _fold_any(Y, mN, fo_, jh_, wf, NECK_RING * k)
            # the soft folds (rings) of the neck, wider and fainter than a line
            Y = _fold_flat(Y, mN if jh_ is None else mN * jh_, wf, k)
            if NECK_RING > 1e-4:
                try:
                    ax_ = neck_axis(lmj)
                except Exception:
                    ax_ = None
                Y = _ring_fill(Y, mN, jh_, wf, NECK_RING * k, ax_)
            if NECK_LEVEL > 1e-4:
                try:
                    ax2_ = neck_axis(lmj)
                except Exception:
                    ax2_ = None
                Y = _neck_level(Y, mN, jh_, wf, NECK_LEVEL * k, ax2_)
            bw_ = acw_                                                       # the broad steps only where the structure lies across the neck
            if NECK_BROAD < 0.999:
                bw_ = NECK_BROAD if bw_ is None else bw_ * NECK_BROAD
            if NECK_UNDER_CHIN is not None:
                try:
                    ju_ = jaw_under(lmj, (hY, wY), y_per_src, wf, NECK_UNDER_CHIN)
                except Exception:
                    ju_ = None
                if ju_ is not None:
                    bw_ = ju_ if bw_ is None else bw_ * ju_
            if bw_ is not None:
                Y = (Y_cr_ + (Y - Y_cr_) * bw_).astype(np.float32)
            if NECK_CAP is not None:
                # the creases' filling (Y_cr_ - Y_pre_) and the broad steps (Y - Y_cr_) capped each by its own (NECK_CREASE_CAP, NECK_CAP)
                Yc_ = Y_cr_ if NECK_CREASE_CAP is None else _cap_change(Y_pre_, Y_cr_, mN, NECK_CREASE_CAP)
                Yb_ = _cap_change(Y_cr_, Y, mN, NECK_CAP)
                Y = (Yc_ + (Yb_ - Y_cr_)).astype(np.float32)
            if NECK_TOPHAT is not None and k > 1e-4:
                # (v2 review, c034 f54, c046 f13, c024 f32, c044 f5: "목주름 남아있음") the neck's thin dark lines in any direction (a turned neck's
                # creases run slanted; the stages above go by the neck's axis), lifted toward the grey closing: only what is narrower than
                # NECK_TOPHAT[0] of the face width, long (the structure tensor's coherence), shallower than a strand of hair, off the jaw's line
                try:
                    Y = _neck_tophat(Y, mN if jhc_ is None else mN * jhc_, wf, k)
                except Exception:
                    import traceback
                    traceback.print_exc()
            if getattr(job, "_part_ok", None) is not None and _part_cfg().get("line_level") is not None:
                # (PART_MASKS "line_level"; 009 f21: the neck lit from behind in two narrow strips, the skin between them at the neck's own
                # level: a dark valley to the lines' steps, filled 16 levels up to the strips) a neck line is darker than the neck round it:
                # the lines' steps lift a place no higher than the neck's own level there (the mean over [1] face widths without what is
                # lighter than it: lit strips do not count) plus [0]
                try:
                    ll_ = _part_cfg()["line_level"]
                    r_ = _roi(mN, int(2.0 * float(ll_[1]) * wf) + 6)
                    if r_ is not None:
                        a0, a1, b0, b1 = r_
                        Yp = Y_pre_[a0:a1, b0:b1].astype(np.float32)
                        wr = (mN[a0:a1, b0:b1] > 0.05).astype(np.float32)
                        sg_ = max(2.0, float(ll_[1]) * wf)
                        den = np.maximum(cv2.GaussianBlur(wr, (0, 0), sg_), 1e-3)
                        B1 = cv2.GaussianBlur(Yp * wr, (0, 0), sg_) / den
                        B = cv2.GaussianBlur(np.minimum(Yp, B1) * wr, (0, 0), sg_) / den
                        top = np.maximum(Yp, B + float(ll_[0]))
                        Yn = Y[a0:a1, b0:b1]
                        Y = Y.astype(np.float32, copy=True)
                        Y[a0:a1, b0:b1] = np.minimum(Yn, top)
                except Exception:
                    import traceback
                    traceback.print_exc()
        # 3b'. goose bumps on the neck: softened, never wiped
        if "neck" in job.masks and v.get("neck_bumps", 0) > 1e-4 and _small_face_gate(wf, NECK_SMALL_WF) > 1e-4:
            k = float(np.clip(v["neck_bumps"], 0, 1)) * _small_face_gate(wf, NECK_SMALL_WF)
            mNb_ = M(job.masks["neck"], (hY, wY))
            if NECK_CLOTH_GATE is not None:
                try:
                    cg_ = _skin_gate(Y, mNb_, *NECK_CLOTH_GATE)
                    if cg_ is not None:
                        mNb_ = mNb_ * cg_
                except Exception:
                    pass
            if det and "bump" in det:
                # the raised bumps the detector is sure of go (as with 잡티 제거, but on the neck and at this
                # slider's strength); the softening below then evens the rest of the texture (review 6c3dcb3: the
                # slider alone never used the detection)
                mN_ = mNb_
                Sb_ = det["bump"] * mN_ * ((1.0 - prot_) if prot_ is not None else 1.0)
                if float(Sb_.max()) > 0.05:
                    Y, Cb, Cr = _spot_fill(Y, Cb, Cr, mN_, Sb_, None, k, spot_size(job, wf), cs)
            Y, Cb, Cr = _bump_soften(Y, Cb, Cr, mNb_, M(mNb_, (hC, wC)), k, wf, cs)
        if nk0_ is not None:
            try:
                tw_ = None
                if NECK_TOP_HOLD is not None and job.face is not None:
                    Lf_ = np.asarray(job.face, np.float32)
                    if Lf_.shape[0] >= 36 and np.isfinite(Lf_[27:36, :2]).all():
                        tw_ = Lf_[27:36, :2].mean(0) * y_per_src                 # the nose: the face's middle, which a hand on the chin leaves
                Y, Cb, Cr = _feather_change(nk0_, (Y, Cb, Cr), M(job.masks["neck"], (hY, wY)), wf, NECK_FEATHER, tw_, NECK_TOP_HOLD, NECK_DEEP_HOLD)
            except Exception:
                import traceback
                traceback.print_exc()
        # 3c. redness
        if "tone" in job.masks and v.get("redness", 0) > 1e-4:
            k = float(np.clip(v["redness"], 0, 1))
            kw_ = float(v.get("redness_wide", 0.0) or 0.0)
            Cb_r0, Cr_r0 = Cb, Cr
            Y, Cb, Cr = _redness(Cb, Cr, Y, M(job.masks["tone"], (hC, wC)), None, k, wf, cs, kw_)
            if kw_ > 1e-4 and REDNESS_WIDE_NOSE > 1e-4:
                red_wide_[id(job)] = ((Cb - Cb_r0).astype(np.float32), (Cr - Cr_r0).astype(np.float32))
        # 4. skin tone
        if "tone" in job.masks and any(abs(v[k]) > 1e-4 for k in ("skin_bright", "skin_warm", "skin_sat")):
            mY = M(job.masks["tone"], (hY, wY))
            mC = M(job.masks["tone"], (hC, wC))
            b = v["skin_bright"]
            if abs(b) > 1e-4:
                if b > 0:
                    Y = Y + mY * b * 0.6 * Y * (1 - Y) * 2.2 + mY * b * 0.08 * (1 - Y)
                else:
                    Y = Y * (1 + mY * b * 0.55)
            sat = v["skin_sat"]
            if abs(sat) > 1e-4:
                g = 1 + mC * sat * 1.2
                Cb = Cb * g
                Cr = Cr * g
            warm = v["skin_warm"]
            if abs(warm) > 1e-4:
                Cr = Cr + mC * warm * 0.035
                Cb = Cb - mC * warm * 0.045
        # 5. lips
        if "lips" in job.masks:
            mY = M(job.masks["lips"], (hY, wY))
            mC = M(job.masks["lips"], (hC, wC))
            hue = v["lip_hue"] * 100.0                       # degrees
            if abs(hue) > 1e-3:
                a = np.radians(hue) * mC
                ca, sa = np.cos(a), np.sin(a)
                Cb, Cr = Cb * ca - Cr * sa, Cb * sa + Cr * ca
            if abs(v["lip_sat"]) > 1e-4:
                g = 1 + mC * v["lip_sat"] * 1.0
                Cb = Cb * g
                Cr = Cr * g
            if abs(v["lip_bright"]) > 1e-4:
                bb = v["lip_bright"]
                Y = Y + mY * bb * (0.5 * Y * (1 - Y) * 2.0 if bb > 0 else 0.6 * Y)
        # 6. teeth
        if "teeth" in job.masks and v["teeth"] > 1e-4:
            k = float(np.clip(v["teeth"], 0, 1))
            mY = M(job.masks["teeth"], (hY, wY))
            mC = M(job.masks["teeth"], (hC, wC))
            Cb = Cb * (1 - 0.85 * k * mC)
            Cr = Cr * (1 - 0.7 * k * mC)
            Y = Y + mY * k * 0.14 * (1 - Y)
        # 7. eye whites
        if "eyew" in job.masks and v["eye_white"] > 1e-4:
            k = float(np.clip(v["eye_white"], 0, 1))
            mY = M(job.masks["eyew"], (hY, wY))
            mC = M(job.masks["eyew"], (hC, wC))
        if "eyew" in job.masks and v["eye_white"] > 1e-4 and EYE_WHITE_CLEAN > 1e-4 and job.face is not None:
            # 흰자 정리 (retouch.eyeclean): spots, stains, veins and the shade beside the iris taken off the white, its tone, shading and grain kept
            try:
                from . import eyeclean as EC
                lmY_ = np.asarray(job.face, np.float32)[:, :2] * y_per_src
                kk_ = k * float(np.clip(EYE_WHITE_CLEAN, 0, 1)) * float(np.clip(getattr(job, "face_w", 1.0), 0, 1))
                Y, Cb, Cr = EC.clean_planes(Y, Cb, Cr, lmY_, kk_, EC.MIN_EYE_PX)
            except Exception:
                import traceback
                traceback.print_exc()
        elif "eyew" in job.masks and v["eye_white"] > 1e-4 and EYE_WHITE_V2 > 1e-4:
            lmw_ = None
            if EYE_WHITE_V2_DERED > 1e-6 and job.face is not None:
                try:
                    lmw_ = np.asarray(job.face, np.float32)[:, :2] * y_per_src
                except Exception:
                    lmw_ = None
            mC2_ = M(job.masks["eyew2"], (hC, wC)) if job.masks.get("eyew2") is not None else None
            mYv_ = mY
            if EYE_WHITE_V2_WIDE_FILL and job.masks.get("eyew2") is not None:
                mYv_ = np.maximum(mY, M(job.masks["eyew2"], (hY, wY)))
                mC = np.maximum(mC, mC2_)
            Y, Cb, Cr = _eye_white_apply_v2(Y, Cb, Cr, mYv_, mC, wf, cs, k, lm=lmw_, mC2=mC2_)
        elif "eyew" in job.masks and v["eye_white"] > 1e-4:
            # thin red veins: even out locally first
            rr = max(1, int(round(0.012 * wf)))
            Y = SK.smooth_channel(Y, mY, 0.8 * k, 0.25, rr, eps=0.002)
            Cr = SK.smooth_channel(Cr, mC, k, 0.0, max(1, int(round(rr * cs))), eps=0.002)
            Cb = Cb * (1 - 0.8 * k * mC)
            Cr = Cr * (1 - 0.85 * k * mC)
            Y = Y + mY * k * 0.10 * (1 - Y)
        # 7b. makeup: blush, shading, highlight
        if "blush" in job.masks and v.get("blush", 0) > 1e-4:
            k = float(np.clip(v["blush"], 0, 1))
            mY = M(job.masks["blush"], (hY, wY))
            mC = M(job.masks["blush"], (hC, wC))
            # rose pink at 0; − towards rose / mauve, + towards coral / peach
            tcb, tcr = _target_chroma((0.95, 0.42, 0.50), v.get("blush_hue", 0.0) * 100.0)
            Cb = Cb + k * mC * 0.55 * (tcb * 0.6 - Cb)
            Cr = Cr + k * mC * 0.55 * (tcr * 0.6 - Cr)
            Y = Y * (1 - 0.06 * k * mY)
        if "shade" in job.masks and v.get("shading", 0) > 1e-4:
            k = float(np.clip(v["shading"], 0, 1))
            mY = M(job.masks["shade"], (hY, wY))
            mC = M(job.masks["shade"], (hC, wC))
            Y = Y * (1 - 0.16 * k * mY)
            Cr = Cr + 0.010 * k * mC
            Cb = Cb - 0.014 * k * mC
        if "hilite" in job.masks and v.get("highlight", 0) > 1e-4:
            k = float(np.clip(v["highlight"], 0, 1))
            mY = M(job.masks["hilite"], (hY, wY))
            mC = M(job.masks["hilite"], (hC, wC))
            Y = Y + mY * k * (0.16 * (1 - Y) + 0.03)
            Cb = Cb * (1 - 0.15 * k * mC)
            Cr = Cr * (1 - 0.15 * k * mC)
        # 8. grain (last, so smoothing never eats it)
        if "tone" in job.masks and v["grain"] > 1e-4:
            g = float(np.clip(v["grain"], 0, 1))
            mY = M(job.masks["tone"], (hY, wY))
            r = _roi(mY, 2)
            if r is not None:
                y0, y1, x0, x1 = r
                size = job.grain_size * _ph(hY) / 1080.0
                seed = zlib.crc32(f"{rf.t}:{job.pid}:{getattr(rf, 'full_h', hY)}".encode())     # (the whole picture's height also on a piece of it, APPLY_ROI)
                n = _grain((y1 - y0, x1 - x0), size, seed)
                yy = Y[y0:y1, x0:x1]
                lw = 0.35 + 2.6 * np.clip(yy, 0, 1) * (1 - np.clip(yy, 0, 1))
                Y[y0:y1, x0:x1] = yy + mY[y0:y1, x0:x1] * n * (0.032 * g) * lw
                cg = float(np.clip(v["grain_color"], 0, 1)) * g
                if cg > 1e-4:
                    mC = M(job.masks["tone"], (hC, wC))
                    rc = _roi(mC, 2)
                    if rc is not None:
                        c0, c1, d0, d1 = rc
                        sizec = size * cs
                        for ci, Cx in enumerate((Cb, Cr)):
                            nc = _grain((c1 - c0, d1 - d0), sizec * 1.3, seed + 7 + ci)
                            Cx[c0:c1, d0:d1] += mC[c0:c1, d0:d1] * nc * (0.016 * cg)
    Y, Cb, Cr = _final_pass(Y, Cb, Cr, Y_in, Cb_in, Cr_in, rf, y_per_src, M, red_filled_, red_wide_, marks_filled_)
    if NOSE_SHADE is not None:
        Y, Cb, Cr = _nose_shade_pass(Y, Cb, Cr, rf, y_per_src)
    if HAIR_GATE is not None:
        try:
            Y, Cb, Cr = _hair_gate_pass(Y, Cb, Cr, Y_in, Cb_in, Cr_in, rf, y_per_src, M, marks_filled_, src, dY0_)
        except Exception:
            import traceback
            traceback.print_exc()
    if TONE_MARKS is not None or SKIN_CAST is not None or SKIN_HUE is not None or RED_SPOTS is not None:
        try:
            if RED_SPOTS is not None:
                Y, Cb, Cr = _red_spots_pass(Y, Cb, Cr, rf, y_per_src, M)
            if TONE_MARKS is not None:
                Y, Cb, Cr = _tone_marks_pass(Y, Cb, Cr, rf, y_per_src, M)
            if SKIN_CAST is not None or SKIN_HUE is not None:
                Y, Cb, Cr = _skin_cast_pass(Y, Cb, Cr, rf, y_per_src, M)
        except Exception:
            import traceback
            traceback.print_exc()
    if PART_MASKS is not None:
        try:
            Y, Cb, Cr = _part_takeback(Y, Cb, Cr, Y_in, Cb_in, Cr_in, rf, M, src, dY0_)
        except Exception:
            import traceback
            traceback.print_exc()
    if holds:
        # Clip all accumulated retouch, including the last landmark-only passes and source-space lift.
        hold = holds[0].astype(np.float32)
        for other in holds[1:]:
            hold = np.maximum(hold, other)
        hy = M(hold, Y.shape)
        hc = M(hold, Cb.shape)
        Y += hy * (Y_in - Y)
        Cb += hc * (Cb_in - Cb)
        Cr += hc * (Cr_in - Cr)
        if dY0_ is not None and dY0_.shape == hy.shape:
            src["dY"] += hy * (dY0_ - src["dY"])
    for j_ in fj_:
        try:
            wf_ = j_.wf_src * y_per_src
            lm_ = np.asarray(j_.face, np.float32)[:, :2] * y_per_src
            if not np.isfinite(lm_[0:27]).all():
                continue
            hl_ = np.zeros((hY, wY), np.uint8)
            cv2.fillConvexPoly(hl_, cv2.convexHull(np.round(lm_[0:27]).astype(np.int32)), 255)
            rd_ = max(1, int(round(FOCUS_TAKEBACK[0] * wf_)))
            hl_ = cv2.dilate(hl_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rd_ + 1, 2 * rd_ + 1)))
            R_ = cv2.GaussianBlur(hl_.astype(np.float32) / 255.0, (0, 0), max(1.0, FOCUS_TAKEBACK[1] * wf_))
            k_ = R_ * float(1.0 - np.clip(j_.focus_w, 0.0, 1.0))
            Y = Y + k_ * (Y_in - Y)
            kC_ = M(k_, (hC, wC))
            Cb = Cb + kC_ * (Cb_in - Cb)
            Cr = Cr + kC_ * (Cr_in - Cr)
            if dY0_ is not None and src["dY"].shape == k_.shape:
                src["dY"] = src["dY"] + k_ * (dY0_ - src["dY"])
        except Exception:
            import traceback
            traceback.print_exc()
    # (NOSE_SHADE_KEEP) the shade beside the nose wings keeps its shape: what the stages changed there at the shade's scale is taken back
    if NOSE_SHADE_KEEP is not None:
        for j_ in rf.jobs:
            if j_.face is None or j_.wf_src <= 0:
                continue
            try:
                w_ = _nose_shade_zone(j_, (hY, wY), y_per_src)
                if w_ is None:
                    continue
                wf_ = j_.wf_src * y_per_src
                Y = Y - w_ * _shade_band(Y - Y_in, w_, wf_)
                if src is not None and "dY" in src and src["dY"].shape == w_.shape:
                    src["dY"] = src["dY"] - w_ * _shade_band(src["dY"], w_, wf_)
            except Exception:
                import traceback
                traceback.print_exc()
    # (12/08, IZNA IWALY 1207 JE_#2 / SR_#3 / MAI_#4: a mole or a mark the spot finder took, a dot the smoothing blurred) the operator's keep marks
    # (face marks of kind "keep"): the picture as it came in, in their soft disks, after every stage
    for j_ in rf.jobs:
        if not getattr(j_, "fkeeps", None) or j_.face is None or j_.wf_src <= 0:
            continue
        try:
            k_ = face_mark_disks(j_, (hY, wY), y_per_src, j_.wf_src * y_per_src, 1.0, j_.fkeeps)
            if k_ is None:
                continue
            if FACE_KEEP_SPOT is not None:
                # (12/08, IZNA IWALY 1207 JE_#3, the user: "점 주위로 보정 안된 거 티나": the whole disk kept showed as an unretouched halo round the mole)
                # only the dark spot itself is kept: what the picture has darker than its own surroundings (a blur of the disk's size) by lo..hi
                lo_, hi_, gr_ = (float(x) for x in FACE_KEEP_SPOT)
                r_ = _roi(k_, int(0.08 * j_.wf_src * y_per_src) + 8)
                if r_ is not None:
                    y0_, y1_, x0_, x1_ = r_
                    Yi_ = Y_in[y0_:y1_, x0_:x1_].astype(np.float32)
                    sg_ = max(2.0, 0.02 * j_.wf_src * y_per_src)
                    dk_ = np.clip((cv2.GaussianBlur(Yi_, (0, 0), sg_) - Yi_ - lo_) / max(1e-4, hi_ - lo_), 0, 1)
                    gp_ = max(1, int(round(gr_ * sg_)))
                    dk_ = cv2.dilate(dk_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gp_ + 1, 2 * gp_ + 1)))
                    dk_ = cv2.GaussianBlur(dk_, (0, 0), max(0.8, 0.5 * gp_))
                    ks_ = np.zeros_like(k_); ks_[y0_:y1_, x0_:x1_] = k_[y0_:y1_, x0_:x1_] * dk_
                    k_ = ks_
            Y = Y + k_ * (Y_in - Y)
            kC_ = M(k_, (hC, wC))
            Cb = Cb + kC_ * (Cb_in - Cb)
            Cr = Cr + kC_ * (Cr_in - Cr)
            if dY0_ is not None and src["dY"].shape == k_.shape:
                src["dY"] = src["dY"] + k_ * (dY0_ - src["dY"])
        except Exception:
            import traceback
            traceback.print_exc()
    return Y, Cb, Cr


# --------------------------------------------------------------------------- entry points

_K = (0.2126, 0.7152, 0.0722)


def rgb_to_ycc(rgb: np.ndarray):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    Y = _K[0] * r + _K[1] * g + _K[2] * b
    return Y, (b - Y) / 1.8556, (r - Y) / 1.5748


def ycc_to_rgb(Y, Cb, Cr):
    r = Y + 1.5748 * Cr
    b = Y + 1.8556 * Cb
    g = (Y - _K[0] * r - _K[2] * b) / _K[1]
    return np.stack([r, g, b], -1)


def apply_rgb(img: np.ndarray, rf: Optional[RetouchFrame], y_per_src: float) -> np.ndarray:
    """Preview: uint8 RGB."""
    if rf is None or rf.empty():
        return img
    f = img.astype(np.float32) / 255.0
    Y, Cb, Cr = rgb_to_ycc(f)
    Y, Cb, Cr = process_ycc(Y, Cb, Cr, rf, y_per_src)
    out = ycc_to_rgb(Y, Cb, Cr)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def yuv_scale(max_value: float, rng: Optional[str]) -> Tuple[float, float, float, float]:
    """(Y offset, Y span, chroma centre, chroma span) of a YUV plane's code values: the same convention as
    media.yuv_to_rgb, so Y 0..1 and Cb/Cr here are exactly what the preview gets from the decoded RGB (BT.709)."""
    s = (float(max_value) + 1.0) / 256.0
    if (rng or "tv") == "tv":
        return 16.0 * s, 219.0 * s, 128.0 * s, 224.0 * s
    return 0.0, float(max_value), 128.0 * s, float(max_value)


APPLY_ROI = 1.0     # (11/24) the apply works person by person on each one's own piece of the picture (retouch.logwrap): the same result
                    # where the people's pieces do not overlap, a fraction of the time and memory of the whole 4K frame a person. 0 = the
                    # whole frame for everybody at once, as before
APPLY_ROI_MARGIN = 1.5   # face widths round a person's masks and landmarks that their piece takes in (the blurs and the local levels of the stages reach that far)
APPLY_ROI_COVER = 0.8    # (1.26.3) the pieces are used unless their areas add up to more than this share of the picture times the people: the whole frame is not
                         # "once for all" (every person's stages run on whole-frame arrays then), LNGSHOT 024 (4 faces, pieces 1.05 of the picture): the
                         # retouch 230 -> 121 s over 12 frames, the file the same (j2851). Before 1.26.3: 0.8 of the picture whatever the people
APPLY_ROI_BODY = True    # (12/07) a person with 몸 피부 매끈하게 / 몸 잡티 (and no other body value) is worked on their own piece too (the piece holds their whole
                         # body area): the same numbers, a piece instead of the whole 4K frame (1.27: six people with body values took 3 to 4 GB a frame). False:
                         # such a person on the whole frame, as before
APPLY_ROI_BODY_VALUES = ("body_skin", "body_blemish")
APPLY_ROI_PLAIN = True   # (1.26.3) display-referred footage on the people's pieces too (before: only log footage, retouch.logwrap)
APPLY_SCALE_WF = 1200.0    # (12/09 ZB1_KJW_LIVE: a 4K close-up, the face 1,589 to 2,970 px wide, 40 to 60 s a frame of apply alone) a face wider than this
                         # (plane px) has its piece worked at a smaller size, s = 2 / k (the first k with the face at most this wide and the picture's size
                         # whole at it), and only the change made there is brought up to the full size and added to the original piece. The stages go by
                         # face widths, so they do at the small size what they did at the full one; what is finer than a px of the small size (the grain,
                         # the finest texture) stays as the original has it. None: every face at its own size, as before
APPLY_SCALE_UP = "cubic"    # how the change made at the small size is brought up: "cubic" (12/09 j3028n: ZB1 023 cheek texture taken 82 to 89 % of the full size's, linear 69 to 79 %) or "linear"
APPLY_SCALE_KMAX = 24    # k tried from the first one that fits the face, this many on (the whole picture must come out in whole px at 2 / k)


def roi_pieces(planes, rf: "RetouchFrame", y_per_src: float, dbg=None) -> Optional[list]:
    """The people's pieces (x0, y0, x1, y1, luma px) of a frame for the apply, or None when it works on the whole frame (a body effect,
    no face, planes it cannot cut alike, pieces most of the picture)."""
    say = dbg or (lambda *a: None)
    if float(APPLY_ROI or 0) <= 0 or len(planes) < 3:
        return None
    H, W = planes[0].shape[:2]
    bad = [(j.pid, roi_job_ok(j, why=True)) for j in rf.jobs]
    bad = [b for b in bad if b[1] is not True]
    if bad:
        say("jobs not on their piece", bad)
        return None
    al = 2
    for pl in planes[1:3]:
        if W % pl.shape[1] or H % pl.shape[0]:
            return None
        al = max(al, W // pl.shape[1], H // pl.shape[0])
    boxes = []
    for j in rf.jobs:
        w_ = []
        b = roi_job_box(j, (W, H), rf.proxy_wh, y_per_src, float(APPLY_ROI_MARGIN), al, w_)
        say("job", j.pid, "masks' boxes (proxy px)", w_)
        if b is None:
            say("no box", j.pid)
            return None
        boxes.append(b)
    if sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes) > float(APPLY_ROI_COVER) * W * H * max(1, len(rf.jobs)):
        say("pieces cover most of the picture", boxes)
        return None
    say("on pieces", boxes)
    return boxes


def _apply_scale(j, y_per_src: float, plane_wh, al: int):
    """(APPLY_SCALE_WF) the Fraction 2 / k this job's piece is worked at, or None (its own size)."""
    from fractions import Fraction
    cap = float(APPLY_SCALE_WF or 0)
    try:
        if cap <= 0 or j.face is None or not (float(j.wf_src) > 0):
            return None
        if float((j.v or {}).get("grain", 0)) > 1e-4:
            return None                 # (the grain is made at the plane's own px: it would come up blurred)
        wf = float(j.wf_src) * float(y_per_src)
        if wf <= cap:
            return None
        W, H = int(plane_wh[0]), int(plane_wh[1])
        k0 = max(3, int(np.ceil(2.0 * wf / cap)))
        for k in range(k0, k0 + int(APPLY_SCALE_KMAX)):
            s = Fraction(2, k)
            ws, hs = W * s, H * s
            if ws.denominator == 1 and hs.denominator == 1 and int(ws) % al == 0 and int(hs) % al == 0 and int(ws) >= 8 * al and int(hs) >= 8 * al:
                return s
    except Exception:
        return None
    return None


def _scaled_box(box, s, plane_wh, al: int):
    """(APPLY_SCALE_WF) a piece at the scale s: (its box at s, its box at the full size). The box at s takes in the whole of `box`, its corners
    on a grid of 2 al px at s, so the full size's box is whole px on the chroma's grid too."""
    import math
    from fractions import Fraction
    x0, y0, x1, y1 = (int(v) for v in box)
    W, H = int(plane_wh[0]), int(plane_wh[1])
    Ws, Hs = int(W * s), int(H * s)
    u = 2 * int(al)
    xs0 = int(math.floor(Fraction(x0) * s / u)) * u
    ys0 = int(math.floor(Fraction(y0) * s / u)) * u
    xs1 = min(Ws, int(math.ceil(Fraction(x1) * s / u)) * u)
    ys1 = min(Hs, int(math.ceil(Fraction(y1) * s / u)) * u)
    full = []
    for v_, lim_, lims_ in ((xs0, W, Ws), (ys0, H, Hs), (xs1, W, Ws), (ys1, H, Hs)):
        f_ = Fraction(v_) / s
        full.append(lim_ if v_ == lims_ else int(f_))
        if v_ != lims_ and f_.denominator != 1:
            return None
    return (xs0, ys0, xs1, ys1), tuple(full)


def _scaled_piece(planes_out, rf, j, box, plane_wh, y_per_src: float, al: int, s, one, maxv=None):
    """(APPLY_SCALE_WF) job j worked on its piece at the scale s: the piece read from planes_out at the full size, brought down (area), retouched
    there by one(sub, rf_of_the_piece, y_per_src at s), and the change brought up (linear) and added to the full size's piece, in place.
    The piece's job (for its naso_pres), or None when it could not be done (then nothing is changed)."""
    W, H = plane_wh
    bx = _scaled_box(box, s, plane_wh, al)
    if bx is None:
        return None
    (xs0, ys0, xs1, ys1), (x0, y0, x1, y1) = bx
    Ws, Hs = int(W * s), int(H * s)
    fs = float(s)
    with _tm("apply.scaled"):
        rfs = roi_frame(rf, j, (xs0, ys0, xs1, ys1), (Ws, Hs), y_per_src * fs)
        full_, small_ = [], []
        for pl in planes_out[:3]:
            kx, ky = W // pl.shape[1], H // pl.shape[0]
            f_ = pl[y0 // ky:y1 // ky, x0 // kx:x1 // kx]
            full_.append(f_)
            small_.append(cv2.resize(f_.astype(np.float32), ((xs1 - xs0) // kx, (ys1 - ys0) // ky), interpolation=cv2.INTER_AREA))
        old_px = getattr(_PLANE, "px", None)
        _PLANE.px = 1.0 / fs
        try:
            res = one([np.array(a_, copy=True) for a_ in small_], rfs, y_per_src * fs)
        finally:
            _PLANE.px = old_px
        for pl, f_, a_, r_ in zip(planes_out[:3], full_, small_, res[:3]):
            kx, ky = W // pl.shape[1], H // pl.shape[0]
            d_ = np.asarray(r_, np.float32) - a_
            if not np.any(d_):
                continue
            up_ = cv2.resize(d_, (f_.shape[1], f_.shape[0]), interpolation=cv2.INTER_CUBIC if str(APPLY_SCALE_UP) == "cubic" else cv2.INTER_LINEAR)
            v_ = f_.astype(np.float32) + up_
            if np.issubdtype(pl.dtype, np.integer):
                hi_ = float(maxv) if maxv is not None else float(np.iinfo(pl.dtype).max)
                v_ = np.clip(np.rint(v_), 0, hi_)
            pl[y0 // ky:y1 // ky, x0 // kx:x1 // kx] = v_.astype(pl.dtype)
    return rfs.jobs[0]


def _plane_al(planes) -> Optional[int]:
    """The chroma's grid (luma px) of YUV planes, or None when they cannot be cut alike."""
    if len(planes) < 3:
        return None
    H, W = planes[0].shape[:2]
    al = 2
    for pl in planes[1:3]:
        if W % pl.shape[1] or H % pl.shape[0]:
            return None
        al = max(al, W // pl.shape[1], H // pl.shape[0])
    return al


def scale_whole_boxes(planes, rf: "RetouchFrame", y_per_src: float) -> Optional[list]:
    """(APPLY_SCALE_WF) when the people's pieces are not used (they cover most of the picture: a face filling a close-up) and every job would be
    worked at a smaller size, the whole picture as each one's piece; None otherwise."""
    if not APPLY_SCALE_WF or float(APPLY_ROI or 0) <= 0 or rf is None or not rf.jobs:
        return None
    al = _plane_al(planes)
    if al is None:
        return None
    H, W = planes[0].shape[:2]
    for j in rf.jobs:
        if roi_job_ok(j) is not True or _apply_scale(j, y_per_src, (W, H), al) is None:
            return None
    return [(0, 0, W, H)] * len(rf.jobs)


def apply_on_pieces(planes, rf: "RetouchFrame", y_per_src: float, boxes: list, one, scaled=None, maxv=None) -> List[np.ndarray]:
    """Each person on their own piece, one after the other (a later person's piece is read from the planes the earlier ones left).
    one(sub_planes, rf_of_the_piece) -> the piece's planes retouched. scaled(sub_planes, rf_of_the_piece, y_per_src): the same at another size,
    for the jobs APPLY_SCALE_WF works smaller (None: every job at its own size); maxv: the planes' top code value there."""
    H, W = planes[0].shape[:2]
    out = [np.array(p, copy=True) for p in planes[:3]]
    al_ = _plane_al(planes) if (APPLY_SCALE_WF and scaled is not None) else None
    for j, (x0, y0, x1, y1) in zip(rf.jobs, boxes):
        s_ = _apply_scale(j, y_per_src, (W, H), al_) if al_ is not None else None
        if s_ is not None:
            try:
                js_ = _scaled_piece(out, rf, j, (x0, y0, x1, y1), (W, H), y_per_src, al_, s_, scaled, maxv)
            except Exception:
                import traceback
                traceback.print_exc()
                js_ = None
            if js_ is not None:
                j.naso_pres = js_.naso_pres
                continue
        rfj = roi_frame(rf, j, (x0, y0, x1, y1), (W, H), y_per_src)
        sub = []
        for pl in out:
            kx, ky = W // pl.shape[1], H // pl.shape[0]
            sub.append(pl[y0 // ky:y1 // ky, x0 // kx:x1 // kx])
        res = one(sub, rfj)
        for pl, r in zip(out, res[:3]):
            kx, ky = W // pl.shape[1], H // pl.shape[0]
            pl[y0 // ky:y1 // ky, x0 // kx:x1 // kx] = r
        j.naso_pres = rfj.jobs[0].naso_pres
    return out + list(planes[3:])


def roi_job_ok(j, why: bool = False):
    """A job the apply can work on its own piece of the picture: a face, no body effects (their areas and the armpit's scale
    are of the whole picture). why: the reason it cannot (a string) instead of False."""
    def no(r):
        return r if why else False
    try:
        v = j.v
        if j.face is None or not (j.wf_src > 0) or not np.isfinite(np.asarray(j.face, np.float32)[:, :2]).all():
            # (APPLY_ROI_BODY) a person seen without a face (a close-up of the arm and the legs) is worked on their body's piece
            if not (APPLY_ROI_BODY and j.face is None and j.body and isinstance(j.body.get("mask"), dict)
                    and any(v.get(k_, 0) > 1e-4 for k_ in APPLY_ROI_BODY_VALUES)):
                return no("no face")
        on = [k for k in BODY_EFFECTS + ("knee_dark",) if v.get(k, 0) > 1e-4]
        if on and APPLY_ROI_BODY:
            on = [k for k in on if k not in APPLY_ROI_BODY_VALUES]
            if not on:
                if not j.body or j.body.get("mask") is None:
                    on = ["body area missing"]
                elif v.get("body_blemish", 0) > 1e-4 and getattr(j, "bdet", None) is None:
                    on = ["body spots not found ahead"]          # (found on the plane itself, _bdet_now: on a piece they would be another find)
        if on:
            return no("body values " + ",".join(on))
        if "armpit" in j.masks:
            return no("armpit mask")
        if v.get("knee_dark", 0) > 1e-4 and "knee" in j.masks:
            return no("knee")
        if j.bmarks or getattr(j, "arm_axes", None):
            return no("body marks / arm axes")
        return True
    except Exception as e:
        return no("error " + repr(e))


def roi_job_box(j, plane_wh: Tuple[int, int], proxy_wh: Tuple[int, int], y_per_src: float, margin: float = 0.8,
                align: int = 2, why_: Optional[list] = None) -> Optional[Tuple[int, int, int, int]]:
    """The piece of the plane (x0, y0, x1, y1, plane px) a job's retouch can reach: its masks, its landmarks and its flaws' box,
    grown by `margin` face widths (at least 48 px), on a grid of `align` px (the chroma of 4:2:x files)."""
    W, H = plane_wh
    pw, ph = proxy_wh
    fx, fy = W / float(pw), H / float(ph)
    xs, ys = [], []
    for k, m in j.masks.items():
        if m is None or k == "excl":           # (excl: where the features are held, 1 outside the face too; RetouchFrame.union leaves it out as well)
            continue
        a = np.asarray(m)
        rr = np.nonzero(a.max(1) > 0.004)[0]
        cc = np.nonzero(a.max(0) > 0.004)[0]
        if len(rr) and len(cc):
            if why_ is not None:
                why_.append((k, int(cc[0]), int(rr[0]), int(cc[-1]) + 1, int(rr[-1]) + 1, a.shape[1], a.shape[0]))
            sx_, sy_ = W / float(a.shape[1]), H / float(a.shape[0])
            xs += [cc[0] * sx_, (cc[-1] + 1) * sx_]
            ys += [rr[0] * sy_, (rr[-1] + 1) * sy_]
    if j.face is not None:
        lm = np.asarray(j.face, np.float32)[:, :2] * y_per_src
        xs += [float(lm[:, 0].min()), float(lm[:, 0].max())]
        ys += [float(lm[:, 1].min()), float(lm[:, 1].max())]
    if j.det and j.det.get("box") is not None:
        bx = j.det["box"]
        xs += [bx[0] * fx, bx[2] * fx]
        ys += [bx[1] * fy, bx[3] * fy]
    m_ = max(48.0, margin * max(0.0, float(j.wf_src or 0.0)) * y_per_src)
    if APPLY_ROI_BODY and j.body and isinstance(j.body.get("mask"), dict) and any(j.v.get(k_, 0) > 1e-4 for k_ in APPLY_ROI_BODY_VALUES):
        # (APPLY_ROI_BODY) the body's area (as BS.unpack_mask lays it on the plane) and its spots' patches, with room for the widest reach of the
        # body's stages round them (_body_smooth's pad, a spot fill's 2.5 sizes)
        pm_ = j.body["mask"]
        bh_, bw_ = pm_["shape"]
        ax0, ay0, ax1, ay1 = pm_["box"]
        gx, gy = W / float(bw_), H / float(bh_)
        xs += [ax0 * gx - 2, (ax1 + 1) * gx + 2]
        ys += [ay0 * gy - 2, (ay1 + 1) * gy + 2]
        bd_ = getattr(j, "bdet", None)
        if bd_ is not None and len(bd_["cands"]):
            c_ = bd_["cands"]
            xs += [float(c_["px0"].min()) * y_per_src, float((c_["px0"] + c_["w"] / bd_["scale"]).max()) * y_per_src]
            ys += [float(c_["py0"].min()) * y_per_src, float((c_["py0"] + c_["h"] / bd_["scale"]).max()) * y_per_src]
        ref_ = float(j.body.get("ref", 0.0)) * y_per_src
        m_ = max(m_, 0.12 * ref_ + 64.0, 2.5 * max(2.0, (0.012 + 0.05 * float(j.body_size)) * ref_) + 40.0)
    # on the masks' grid too (a piece whose corner is a whole proxy pixel: its masks are then made exactly as M() makes the whole
    # mask, roi_frame); 2560 -> 3840: every 3 px
    ax, ay = align, align
    shp = next((np.asarray(m).shape for k, m in j.masks.items() if m is not None), None)
    if shp is not None:
        from fractions import Fraction
        from math import lcm
        ax = lcm(ax, Fraction(W, shp[1]).numerator)
        ay = lcm(ay, Fraction(H, shp[0]).numerator)
    if not xs or not ys:
        return None
    x0 = int(max(0, np.floor((min(xs) - m_) / ax) * ax))
    y0 = int(max(0, np.floor((min(ys) - m_) / ay) * ay))
    x1 = int(min(W, np.ceil((max(xs) + m_) / ax) * ax))
    y1 = int(min(H, np.ceil((max(ys) + m_) / ay) * ay))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return x0, y0, x1, y1


def _piece_of_resized(a: np.ndarray, box, plane_wh) -> np.ndarray:
    """cv2.resize(a, plane_wh, INTER_LINEAR)[y0:y1, x0:x1] (what process_ycc's M() makes of the whole mask, cut to the piece) without
    making the whole: the mask's piece with a margin of whole pixels is resized at the same scale and the margin cut off. Exact when
    the piece's corners lie on the mask's grid (roi_job_box); else a warp at the same pixel centres."""
    from fractions import Fraction
    x0, y0, x1, y1 = box
    W, H = plane_wh
    if a.dtype not in (np.float32, np.uint8):
        a = a.astype(np.float32)
    h, w = a.shape[:2]
    fx, fy = Fraction(W, w), Fraction(H, h)
    nx, dx, ny, dy = fx.numerator, fx.denominator, fy.numerator, fy.denominator
    if x0 % nx == 0 and y0 % ny == 0 and (x1 % nx == 0 or x1 == W) and (y1 % ny == 0 or y1 == H) and nx <= 64 and ny <= 64:
        p0, q0 = x0 * dx // nx, y0 * dy // ny
        p1 = w if x1 == W else x1 * dx // nx
        q1 = h if y1 == H else y1 * dy // ny
        pl, pt = min(p0, 2 * dx), min(q0, 2 * dy)           # whole groups of the grid: the margin is a whole number of plane px
        pr, pb = min(w - p1, 2 * dx), min(h - q1, 2 * dy)
        pr -= pr % dx if p1 + pr < w else 0
        pb -= pb % dy if q1 + pb < h else 0
        sub = a[q0 - pt:q1 + pb, p0 - pl:p1 + pr]
        ow = (p1 + pr - (p0 - pl)) * nx // dx
        oh = (q1 + pb - (q0 - pt)) * ny // dy
        if (p1 + pr - (p0 - pl)) * nx % dx == 0 and (q1 + pb - (q0 - pt)) * ny % dy == 0:
            r = cv2.resize(sub, (ow, oh), interpolation=cv2.INTER_LINEAR)
            ox, oy = pl * nx // dx, pt * ny // dy
            out = r[oy:oy + (y1 - y0), ox:ox + (x1 - x0)]
            if out.shape[:2] == (y1 - y0, x1 - x0):
                return np.ascontiguousarray(out, dtype=np.float32) if a.dtype != np.uint8 else np.ascontiguousarray(out)
    fx_, fy_ = w / float(W), h / float(H)
    A = np.array([[fx_, 0.0, (x0 + 0.5) * fx_ - 0.5], [0.0, fy_, (y0 + 0.5) * fy_ - 0.5]], np.float64)
    return cv2.warpAffine(a.astype(np.float32), A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def roi_frame(rf: "RetouchFrame", j, box, plane_wh: Tuple[int, int], y_per_src: float) -> "RetouchFrame":
    """A RetouchFrame of one job laid on the piece `box` (plane px) of the picture: its masks made at the piece's own pixels
    (what M() would make of the whole mask, cut there), its landmarks and boxes moved by the piece's corner."""
    import copy as _copy
    x0, y0, x1, y1 = box
    W, H = plane_wh
    pw, ph = rf.proxy_wh
    wc, hc = x1 - x0, y1 - y0
    jc = _copy.copy(j)
    ms = {}
    for k, m in j.masks.items():
        if m is None:
            ms[k] = m
            continue
        ms[k] = _piece_of_resized(np.asarray(m), (x0, y0, x1, y1), (W, H))
    jc.masks = ms
    off = np.array([x0 / y_per_src, y0 / y_per_src], np.float32)
    if j.face is not None:
        f_ = np.array(j.face, np.float32, copy=True)
        f_[:, :2] -= off
        jc.face = f_
    for nm_ in ("fmarks", "fkeeps"):               # (12/13) marks followed on the picture carry a place of their own: into the piece with the face
        ms_ = getattr(j, nm_, None)
        if ms_ and any(m.get("at") is not None for m in ms_):
            setattr(jc, nm_, [dict(m, at=[float(m["at"][0]) - float(off[0]), float(m["at"][1]) - float(off[1])]) if m.get("at") is not None else m
                              for m in ms_])
    jc.__dict__.pop("_not_mole", None)
    if j.skin is not None:
        sk_ = _copy.copy(j.skin)
        if sk_.face is not None:
            sf_ = np.array(sk_.face, np.float32, copy=True)
            sf_[:, :2] -= off
            sk_.face = sf_
        if getattr(sk_, "head", None) is not None:
            sk_.head = np.asarray(sk_.head, np.float32) - off
        jc.skin = sk_
    if j.det:
        d_ = dict(j.det)
        if d_.get("box") is not None:
            ox, oy = x0 * pw / float(W), y0 * ph / float(H)
            b_ = d_["box"]
            d_["box"] = (b_[0] - ox, b_[1] - oy, b_[2] - ox, b_[3] - oy)
        jc.det = d_
    if j.body and isinstance(j.body.get("mask"), dict):
        # (APPLY_ROI_BODY) the body's area laid on the whole plane as the whole frame's apply lays it (BS.unpack_mask), cut at the piece: the
        # same numbers. Its spots stay in the picture's px: the fill is told the piece's corner (piece_xy, full_w / full_h)
        b_ = dict(j.body)
        b_["mask"] = BS.unpack_mask(j.body["mask"], (H, W), piece=(x0, y0, x1, y1))
        jc.body = b_
    out = RetouchFrame(rf.t, [jc], (wc * pw / float(W), hc * ph / float(H)), (wc / y_per_src, hc / y_per_src))
    out.full_h = getattr(rf, "full_h", H)
    out.full_w = getattr(rf, "full_w", W)
    out.piece_h = hc
    out.piece_w = wc
    # the piece's corner in the whole picture (plane px): what is given in the picture's own px (RED_SPOTS' `at`) is laid by it
    pxy_ = getattr(rf, "piece_xy", (0, 0))
    out.piece_xy = (int(pxy_[0]) + int(x0), int(pxy_[1]) + int(y0))
    return out


def apply_planes(planes: List[np.ndarray], subsample, max_value: float, pix_fmt: str,
                 rf: Optional[RetouchFrame], y_per_src: float = 1.0, disp=None, rng: Optional[str] = "tv", _roi: bool = True) -> List[np.ndarray]:
    """Render: native planes. YUV planes stay YUV (chroma at its own resolution); float RGB goes through
    Y/Cb/Cr and back. disp = (ColourManager, ViewSettings, range) for footage that is not display-referred
    (log): the finding of what to hold is done on the Rec.709 view, the skin texture is thinned on the original
    code values (retouch.logwrap)."""
    if rf is None or rf.empty():
        return planes
    if disp is not None:
        from . import logwrap as LW
        if LW.wanted(disp[0], disp[1]):
            return LW.apply_planes_display(planes, subsample, max_value, pix_fmt, rf, y_per_src,
                                           disp[0], disp[1], disp[2] if len(disp) > 2 else "tv")
    if pix_fmt.startswith("yuv"):
        if _roi and APPLY_ROI_PLAIN:
            try:
                boxes_ = roi_pieces(planes, rf, y_per_src)
            except Exception:
                import traceback
                traceback.print_exc()
                boxes_ = None
            if boxes_ is None and APPLY_SCALE_WF:
                try:
                    boxes_ = scale_whole_boxes(planes, rf, y_per_src)
                except Exception:
                    import traceback
                    traceback.print_exc()
                    boxes_ = None
            if boxes_ is not None:
                return apply_on_pieces(planes, rf, y_per_src, boxes_,
                                       lambda sub, rfj: apply_planes(sub, subsample, max_value, pix_fmt, rfj, y_per_src, None, rng, _roi=False),
                                       (lambda sub, rfj, yps: apply_planes(sub, subsample, max_value, pix_fmt, rfj, yps, None, rng, _roi=False))
                                       if APPLY_SCALE_WF else None, max_value)
        # the file's own range (limited: Y 64..940 in 10 bits): read as if full range, every retouch that depends on
        # the brightness worked on other values than in the preview (grey 51 + skin brightness 50 %: 86 / 95)
        y0, ys, c0, cs_ = yuv_scale(max_value, rng)
        Y = (planes[0].astype(np.float32) - y0) / ys
        Cb = (planes[1].astype(np.float32) - c0) / cs_
        Cr = (planes[2].astype(np.float32) - c0) / cs_
        Y, Cb, Cr = process_ycc(Y, Cb, Cr, rf, y_per_src)
        out = []
        for pl, val in zip(planes, (Y * ys + y0, Cb * cs_ + c0, Cr * cs_ + c0)):
            if np.issubdtype(pl.dtype, np.integer):
                out.append(np.clip(np.rint(val), 0, max_value).astype(pl.dtype))
            else:
                out.append(val.astype(pl.dtype))
        return out + list(planes[3:])
    # gbrpf32le: planes are G, B, R
    g, b, r = planes[0], planes[1], planes[2]
    rgb = np.stack([r, g, b], -1).astype(np.float32)
    Y, Cb, Cr = rgb_to_ycc(rgb)
    Y, Cb, Cr = process_ycc(Y, Cb, Cr, rf, y_per_src)
    o = ycc_to_rgb(Y, Cb, Cr)
    return [o[..., 1].astype(planes[0].dtype), o[..., 2].astype(planes[1].dtype), o[..., 0].astype(planes[2].dtype)] \
        + list(planes[3:])


# (12/02, MG SUNRISE feedback slide 22: 009 f74..108, the man's cheek seen past a dog's head: no face landmarks on those frames (the tracker lost
# the face, the person's track switched), so no retouch and no face mark could hold a pimple there) FRAME_SPOTS: spots placed by hand on single
# frames, without a face: {"<frame>": [[x, y, r], ...]} in source px (a cut's own constant). Each is filled like a face mark: the spot's darker and
# redder pixels taken to the skin round it (a low-pass membrane from its ring), the grain kept, the disk's edge feathered. None = off.
FRAME_SPOTS = None


FRAME_SPOTS_BLOB = (0.3, 0.6)
FRAME_SPOTS_BLOB_MAX = None      # (12/03) blob mode: what is dark over a straight piece this many spot sizes (2 r) long is a line or a shade and stays, only the dips shorter than that are spots (None: any dark piece within reach, as it was)
FRAME_SPOTS_BLOB_OWN = 0.5       # (with FRAME_SPOTS_BLOB_MAX) a dip is a spot when it is at least this share of the whole lift at its deepest point (a cap on a deep shade is not)


def _spot_blobs(P, x: float, y: float, r: float, R: float, lev: float) -> None:
    """FRAME_SPOTS [x, y, r, R] on the float planes P (Y, Cb, Cr), in place (see frame_spots)."""
    thr, peak = (float(v) for v in FRAME_SPOTS_BLOB)
    hY, wY = P[0].shape
    mY = None
    for ci in (0, 2):
        Pl = P[ci]
        h_, w_ = Pl.shape
        sx_, sy_ = w_ / float(wY), h_ / float(hY)
        sc = max(sx_, sy_)
        cx, cy, rr, RR = x * sx_, y * sy_, max(1.5, r * sc), R * sc
        xa, xb = max(0, int(cx - RR - 4 * rr)), min(w_, int(cx + RR + 4 * rr) + 1)
        ya, yb = max(0, int(cy - RR - 4 * rr)), min(h_, int(cy + RR + 4 * rr) + 1)
        if xb - xa < 8 or yb - ya < 8:
            return
        roi = Pl[ya:yb, xa:xb]
        kr = max(1, int(round(2.0 * rr)))
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kr + 1, 2 * kr + 1))
        if ci == 0:
            low = cv2.GaussianBlur(roi, (0, 0), max(1.0, rr / 3.0))
            th = np.maximum(cv2.GaussianBlur(cv2.morphologyEx(low, cv2.MORPH_CLOSE, se), (0, 0), rr / 2.0) - low, 0.0)
            n, lab, _st, _ = cv2.connectedComponentsWithStats((th > thr * lev).astype(np.uint8), connectivity=8)
            yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
            dd = np.hypot(xx - cx, yy - cy)
            keep = np.zeros(n, bool)
            for i in range(1, n):
                sel = lab == i
                keep[i] = float(th[sel].max()) >= peak * lev and float(dd[sel].min()) <= RR
            ke = max(1, int(rr * 0.8))
            se_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ke + 1, 2 * ke + 1))
            if FRAME_SPOTS_BLOB_MAX is not None:
                # (FRAME_SPOTS_BLOB_MAX; 017 f188..f262: the jaw's shadow, a dark band a spot's width across, lay beside a neck pimple and was
                # lifted 17 levels along 40 px as "a blob", and where the two touched they were one piece) a spot is short every way: what of
                # the closing's lift holds a straight piece FRAME_SPOTS_BLOB_MAX spot sizes (2 r) long, in any direction, is a line or a shade
                # (an opening by lines), and so is all that hangs on it at its own depth (rebuilt under the lift: a band's flanks, its bends);
                # what is left is the dips of their own, a spot beside or on a line as deep as it goes below the line's flank. Those are the
                # blobs, found and lifted as before
                L = max(5, int(round(float(FRAME_SPOTS_BLOB_MAX) * 2.0 * rr)) | 1)
                mark = np.zeros_like(th)
                c_ = L // 2
                for a_ in range(8):
                    k_ = np.zeros((L, L), np.uint8)
                    dx_, dy_ = np.cos(np.pi * a_ / 8.0) * c_, np.sin(np.pi * a_ / 8.0) * c_
                    cv2.line(k_, (int(round(c_ - dx_)), int(round(c_ - dy_))), (int(round(c_ + dx_)), int(round(c_ + dy_))), 1, 1)
                    mark = np.maximum(mark, cv2.morphologyEx(th, cv2.MORPH_OPEN, k_))
                k3 = np.ones((3, 3), np.uint8)
                for _i in range(4 * max(th.shape)):
                    nx = np.minimum(th, cv2.dilate(mark, k3))
                    if not (nx > mark + 1e-4).any():
                        break
                    mark = nx
                th0, th = th, th - mark
                n, lab, _st, _ = cv2.connectedComponentsWithStats((th > thr * lev).astype(np.uint8), connectivity=8)
                keep = np.zeros(n, bool)
                for i in range(1, n):
                    sel = lab == i
                    v_ = np.where(sel, th, -1.0)
                    py_, px_ = np.unravel_index(int(np.argmax(v_)), th.shape)
                    # (a band's deepest stretch stands a little above the rest of it too: a sliver of 3 levels on a 20 level shadow. A spot
                    # is mostly its own: its dip at least FRAME_SPOTS_BLOB_OWN of all the closing lifts there)
                    keep[i] = float(v_[py_, px_]) >= max(peak * lev, float(FRAME_SPOTS_BLOB_OWN) * float(th0[py_, px_])) and float(dd[sel].min()) <= RR
            if not keep.any():
                return
            mk = keep[lab].astype(np.float32)
            mk = cv2.GaussianBlur(cv2.dilate(mk, se_), (0, 0), max(1.5, rr * 0.5))
            mk = np.clip(mk * 1.3, 0, 1) * np.clip((RR + rr - dd) / max(rr, 1.0), 0, 1)
            Pl[ya:yb, xa:xb] = roi + mk * th
            mY = (mk, (ya, yb, xa, xb))
        else:
            mk, (a0, a1, b0, b1) = mY
            if (h_, w_) != (hY, wY):
                full = np.zeros((hY, wY), np.float32)
                full[a0:a1, b0:b1] = mk
                mk = cv2.resize(full, (w_, h_), interpolation=cv2.INTER_AREA)[ya:yb, xa:xb]
            elif (ya, yb, xa, xb) != (a0, a1, b0, b1):
                continue
            lc = cv2.GaussianBlur(roi, (0, 0), max(1.0, rr / 2.0))
            op = cv2.GaussianBlur(cv2.morphologyEx(lc, cv2.MORPH_OPEN, se), (0, 0), rr / 2.0)
            Pl[ya:yb, xa:xb] = roi - mk * np.maximum(lc - op, 0.0)


def frame_spots(planes: List[np.ndarray], subsample, max_value: float, pix_fmt: str, t: int, rng: Optional[str] = "tv") -> List[np.ndarray]:
    """FRAME_SPOTS of frame t filled on YUV planes; anything else is given back as it came."""
    sp = (FRAME_SPOTS or {}).get(str(int(t))) if isinstance(FRAME_SPOTS, dict) else None
    if not sp or not pix_fmt.startswith("yuv"):
        return planes
    try:
        y0_, ys_, c0_, cs_ = yuv_scale(max_value, rng)
        out = list(planes)
        P = [planes[0].astype(np.float32), planes[1].astype(np.float32), planes[2].astype(np.float32)]
        hY, wY = P[0].shape
        lev_ = ys_ / 219.0
        for e_ in sp:
            if len(e_) >= 4:
                # (12/03 SUNRISE: a disk filled where the tracked point said left the pimple when the point was a few px off, and a pale
                # disk where there was none) [x, y, r, R]: within R of (x, y) the dark blobs of about r across are found on this frame
                # (what a closing at 2 r lifts by FRAME_SPOTS_BLOB[0] 8-bit levels, a blob's deepest FRAME_SPOTS_BLOB[1]) and lifted by
                # just that, their red taken down the same way (an opening of Cr); feathered. No blob there: nothing is done
                _spot_blobs(P, float(e_[0]), float(e_[1]), max(2.0, float(e_[2])), float(e_[3]), lev_)
                continue
            x, y, r = e_
            x, y, r = float(x), float(y), max(2.0, float(r))
            R = int(np.ceil(3.0 * r)) + 4
            for ci in range(3):
                Pl = P[ci]
                h_, w_ = Pl.shape
                sx_, sy_ = w_ / float(wY), h_ / float(hY)
                cx, cy, rr = x * sx_, y * sy_, r * max(sx_, sy_)
                Rc = int(np.ceil(R * max(sx_, sy_)))
                xa, xb = max(0, int(cx) - Rc), min(w_, int(cx) + Rc + 1)
                ya, yb = max(0, int(cy) - Rc), min(h_, int(cy) + Rc + 1)
                if xb - xa < 4 or yb - ya < 4:
                    continue
                roi = Pl[ya:yb, xa:xb]
                yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
                dd = np.hypot(xx - cx, yy - cy)
                disk = np.clip((1.25 * rr - dd) / max(0.5 * rr, 1.0), 0, 1).astype(np.float32)
                hole = (dd <= 1.3 * rr).astype(np.uint8)
                low = cv2.GaussianBlur(roi, (0, 0), max(0.8, rr / 3.0))
                fill = cv2.inpaint(low, hole, max(2.0, rr), cv2.INPAINT_TELEA)
                dlt = fill - low
                if ci == 0:
                    dlt = np.maximum(dlt, 0.0)          # a spot is darker: it is lifted, never darkened
                elif ci == 2:
                    dlt = np.minimum(dlt, 0.0)          # and redder: its red taken down, never added
                else:
                    dlt = 0.6 * dlt
                Pl[ya:yb, xa:xb] = roi + disk * dlt
        for ci in range(3):
            pl = planes[ci]
            out[ci] = np.clip(np.rint(P[ci]), 0, max_value).astype(pl.dtype) if np.issubdtype(pl.dtype, np.integer) else P[ci].astype(pl.dtype)
        return out
    except Exception:
        import traceback
        traceback.print_exc()
        return planes


# (12/02, MG SUNRISE: the user, "남은 한계도 어떻게든 해결해" - a woman's eye wrinkles in 001 the tracker never found as a face, the blotchy cheek of
# 009 f74..108 behind a dog, a neck in 012) FRAME_SMOOTH: skin smoothing in ellipses placed by hand on frames, without a face: {"<frame>": [[cx, cy,
# rx, ry, angle_deg, strength], ...]} in source px (a cut's own constant). Inside each ellipse (feathered over FRAME_SMOOTH_FEATHER of its radii)
# the brightness is taken to an edge-keeping blur (bilateral: what differs by more than FRAME_SMOOTH_EDGE 8-bit levels, an eye's rim, a nostril,
# stays) with the finest grain put back, and the colour's blotches evened the same way; strength 0..1. None = off.
FRAME_SMOOTH = None
FRAME_SMOOTH_FEATHER = 0.45
FRAME_SMOOTH_EDGE = 7.0
FRAME_SMOOTH_SPACE = 0.07     # x the ellipse's smaller radius: the blur's reach (at least 2 px)


def frame_smooth(planes: List[np.ndarray], subsample, max_value: float, pix_fmt: str, t: int, rng: Optional[str] = "tv") -> List[np.ndarray]:
    """FRAME_SMOOTH of frame t on YUV planes; anything else is given back as it came."""
    el = (FRAME_SMOOTH or {}).get(str(int(t))) if isinstance(FRAME_SMOOTH, dict) else None
    if not el or not pix_fmt.startswith("yuv"):
        return planes
    try:
        y0_, ys_, c0_, cs_ = yuv_scale(max_value, rng)
        lev = ys_ / 219.0                                   # one 8-bit level in code values
        out = list(planes)
        P = [planes[0].astype(np.float32), planes[1].astype(np.float32), planes[2].astype(np.float32)]
        hY, wY = P[0].shape
        for e in el:
            cx, cy, rx, ry = (float(v) for v in e[:4])
            ang = float(e[4]) if len(e) > 4 else 0.0
            k = float(np.clip(float(e[5]) if len(e) > 5 else 1.0, 0.0, 1.0))
            if rx < 3 or ry < 3 or k <= 0:
                continue
            R = int(np.ceil(max(rx, ry) * (1.0 + FRAME_SMOOTH_FEATHER))) + 8
            for ci in range(3):
                Pl = P[ci]
                h_, w_ = Pl.shape
                sx_, sy_ = w_ / float(wY), h_ / float(hY)
                xa, xb = max(0, int((cx - R) * sx_)), min(w_, int((cx + R) * sx_) + 1)
                ya, yb = max(0, int((cy - R) * sy_)), min(h_, int((cy + R) * sy_) + 1)
                if xb - xa < 8 or yb - ya < 8:
                    continue
                roi = Pl[ya:yb, xa:xb]
                yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
                dx, dy = xx / sx_ - cx, yy / sy_ - cy
                ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
                u, v = (dx * ca + dy * sa) / rx, (-dx * sa + dy * ca) / ry
                dn = np.sqrt(u * u + v * v)
                m = np.clip((1.0 + FRAME_SMOOTH_FEATHER - dn) / FRAME_SMOOTH_FEATHER, 0.0, 1.0)
                m = m * m * (3.0 - 2.0 * m)
                if float(m.max()) <= 0:
                    continue
                sp = max(2.0, FRAME_SMOOTH_SPACE * min(rx, ry) * max(sx_, sy_))
                if ci == 0:
                    sc = FRAME_SMOOTH_EDGE * lev
                    B_ = cv2.bilateralFilter(roi, 0, sc, sp)
                    B_ = cv2.bilateralFilter(B_, 0, sc, sp)
                    grain = roi - cv2.GaussianBlur(roi, (0, 0), 1.0)
                    tgt = B_ + 0.9 * grain
                    w_k = k
                else:
                    sc = 0.6 * FRAME_SMOOTH_EDGE * lev * (cs_ / ys_)
                    tgt = cv2.bilateralFilter(cv2.GaussianBlur(roi, (0, 0), 1.0), 0, sc, sp * 1.5)
                    w_k = 0.8 * k
                Pl[ya:yb, xa:xb] = roi + (w_k * m) * (tgt - roi)
        for ci in range(3):
            pl = planes[ci]
            out[ci] = np.clip(np.rint(P[ci]), 0, max_value).astype(pl.dtype) if np.issubdtype(pl.dtype, np.integer) else P[ci].astype(pl.dtype)
        return out
    except Exception:
        import traceback
        traceback.print_exc()
        return planes


# (11/29, LNGSHOT BEEP BEEP 1100AM) a project's own constants: CONTOUR_ENGINE_CONST = JSON {"NAME": value, "SK.NAME": value, "DT.NAME": value}, set on the
# engine (and skin.py / detect.py) when it is imported, so a render's worker processes, which inherit the environment, have them too. For what one
# client wants and another does not (LNGSHOT: every dark dot goes and the nose's skin is evened; 2611 IWALY: moles stay, the nose is given back),
# without changing the defaults. A name that is not a constant of the module is left out. ENV_CONSTS: what was set.
def _env_consts() -> dict:
    raw = os.environ.get("CONTOUR_ENGINE_CONST", "")
    if not raw.strip():
        return {}
    import json as _json
    import sys as _sys
    if raw.startswith("@"):                 # (12/04) "@<file>": the JSON is in that file (too long for a variable: use_consts)
        try:
            with open(raw[1:], encoding="utf-8") as f:
                raw = f.read()
        except Exception:
            return {}
    try:
        d = _json.loads(raw)
    except Exception:
        return {}
    done = {}
    for k, v in (d.items() if isinstance(d, dict) else ()):
        if k.startswith("SK."):
            mod, key = SK, k[3:]
        elif k.startswith("DT."):
            mod, key = DT, k[3:]
        elif k.startswith("FW."):
            from ..warp import face as _FW
            mod, key = _FW, k[3:]
        elif k.startswith("AS."):
            from . import autospots as _AS
            mod, key = _AS, k[3:]
        else:
            mod, key = _sys.modules[__name__], k
        if not key.isupper() or not hasattr(mod, key) or callable(getattr(mod, key)):
            continue
        old = getattr(mod, key)
        setattr(mod, key, v if (isinstance(old, list) or not isinstance(v, list)) else tuple(v))
        done[k] = v
    return done


ENV_CONSTS = _env_consts()

# (11/30) a project's / cut's constants saved with the project (Project.engine_const, Cut.engine_const): use_consts puts them on the modules for
# the cut being rendered or looked at, over the defaults and the environment's, and gives back what an earlier call set and this one does not.
# The environment's CONTOUR_ENGINE_CONST is set to the same, so processes a render starts have them too. APPLIED: what is set now.
ENV_CONST_MAX = 30000        # past this many characters the constants' JSON goes to a file (use_consts)
APPLIED: dict = {}
_CONST_BASE: dict = {}       # name -> its value before any use_consts (the default or the environment's)


def _const_target(k: str):
    import sys as _sys
    if k.startswith("SK."):
        return SK, k[3:]
    if k.startswith("DT."):
        return DT, k[3:]
    if k.startswith("FW."):
        from ..warp import face as _FW      # (12/02) the face shape warp's constants (JAW_WEIGHT_LINEAR, JAW_KEEP_CONVEX)
        return _FW, k[3:]
    if k.startswith("TM."):
        # (12/03, WANNA GO main 021: a head whipping through a third of the frame from one frame to the next: the flow carried the
        # neighbours' fill of a scab half a spot off, forward and backward alike, and the median cut this frame's fill in two, a disc's
        # edge on the nose, f30) the steadying through time's constants (retouch.temporal: "TM.STEADY": false, a shot written as its
        # frames were retouched, each on its own)
        from . import temporal as _TM
        return _TM, k[3:]
    if k.startswith("AS."):
        # (12/16) the spots found and followed through the shot (retouch.autospots: "AS.AUTO_SPOTS": true)
        from . import autospots as _AS
        return _AS, k[3:]
    return _sys.modules[__name__], k


def use_consts(d: Optional[dict]) -> dict:
    global APPLIED
    import json as _json
    d = dict(d or {})
    if d == APPLIED:
        return APPLIED
    for k in list(APPLIED):
        if k not in d and k in _CONST_BASE:
            mod, key = _const_target(k)
            setattr(mod, key, _CONST_BASE[k])
    done = {}
    for k, v in d.items():
        mod, key = _const_target(str(k))
        if not key.isupper() or not hasattr(mod, key) or callable(getattr(mod, key)):
            continue
        if k not in _CONST_BASE:
            _CONST_BASE[k] = getattr(mod, key)
        old = _CONST_BASE[k]
        setattr(mod, key, v if (isinstance(old, list) or not isinstance(v, list)) else tuple(v))
        done[k] = v
    APPLIED = done
    env = dict(ENV_CONSTS)
    env.update(done)
    if env:
        js = _json.dumps(env)
        if len(js) > ENV_CONST_MAX:
            # (12/04, WANNA GO 102: a mark a frame for six spots, 144 marks) Windows holds a variable to 32767 characters and the set
            # raised: the JSON goes to a file of this process's own and the variable names it ("@<file>", read by _env_consts)
            import tempfile as _tf
            fp = os.path.join(_tf.gettempdir(), "contour_engine_const_%d.json" % os.getpid())
            with open(fp, "w", encoding="utf-8") as f:
                f.write(js)
            js = "@" + fp
        os.environ["CONTOUR_ENGINE_CONST"] = js
    else:
        os.environ.pop("CONTOUR_ENGINE_CONST", None)
    return APPLIED
