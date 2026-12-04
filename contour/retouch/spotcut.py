"""Spots found over a whole shot, not frame by frame (12/04).

A pimple that a frame's own search takes on the sharp frames and loses on a blurred one comes back for that frame; a fleck that only one
frame's blur makes is taken on that frame alone. Here every frame's candidates (what is more purple-red and darker than the skin round
it: Lab a - b, the means over the skin alone, so a coloured brim or a sky beside the face does not pull them) are linked through the
shot (the next place: the last one moved as the nose's landmarks moved, then the nearest candidate), a run of them is a spot only if
enough sharp frames show it, and a kept spot gets a place on every frame of its run (found again with a low bar where no candidate was,
else carried). The result is RED_SPOTS' `at`: {"<frame>": [[x, y, r], ...]} in the picture's px. Nothing here touches a frame's pixels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

NOSE = tuple(range(27, 36))

DEFAULT = dict(
    zone="nose",          # "nose": round the nose's landmarks | "face": inside the face's outline
    fine=0.012,           # a spot's own scale, x the face's width
    coarse=0.045,         # the skin round it
    dark=0.15,            # how much being darker counts beside being redder
    thr=3.0,              # a candidate: this far out of the skin round it
    low=1.0,              # a kept spot found again on a frame without a candidate
    link=0.035,           # a candidate this near the carried place is the same spot (x the face's width)
    gap=3,                # frames a run may miss before it ends
    min_frames=5,         # a spot: seen on at least this many frames ...
    min_share=0.4,        # ... and on this share of its run's sharp frames (084: three grainy frames of a dark hall made a run)
    sharp=0.85,           # a sharp frame: its sharpness over this share of the shot's best
    far=0.56,             # a nostril: a compact piece darker than this share of the skin a way off (a scab: 0.59 and up; 074, 102),
    far_max=0.22,         # no larger than this (a brim, the hair),
    far_skin=0.7,         # with this share of skin round it,
    far_margin=0.035,     # and this much round it as its rim (x the face's width)
    base=0.045,           # along the nose's base (the landmarks) and under it: none (x the face's width)
    need_red=3.0,         # a spot's run on its own finding: this much redder (Lab a - b, 8 bit steps) ...
    need_dark=10.0,       # ... and this much darker (L, 8 bit steps) than the skin round it, both (a faint one: a seed)
    seed_reach=0.03,      # a run this near a seed (x the face's width) is the seed's
    r=0.034,              # the radius given to a place
    max_spots=6,          # per face
    extend=True,          # a kept run is followed past its ends with the low bar
)


@dataclass
class Frame:
    t: int
    bgr: np.ndarray                     # a crop of the picture round the face, uint8
    x0: float                           # the crop's corner in the picture, px
    y0: float
    sc: float                           # crop px per picture px
    L: np.ndarray                       # 68 x 2 landmarks, picture px
    skin: Optional[np.ndarray] = None   # 0..1 over the crop; None: guessed from the colours


@dataclass
class Run:
    pts: Dict[int, Tuple[float, float, float]] = field(default_factory=dict)   # t -> x, y (picture px), score
    found: Dict[int, bool] = field(default_factory=dict)


def _wf(L) -> float:
    return float(np.hypot(*(L[16] - L[0])))


def _guess_skin(bgr: np.ndarray) -> np.ndarray:
    a = bgr.astype(np.float32)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    off = ((a[..., 0] > a[..., 2] + 6) | (lab[..., 0] < 14)).astype(np.uint8)
    return 1.0 - (cv2.dilate(off, np.ones((5, 5), np.uint8)) > 0).astype(np.float32)


def score_map(bgr: np.ndarray, skin: Optional[np.ndarray], wf_px: float, cfg=DEFAULT, parts: Optional[dict] = None) -> np.ndarray:
    """How far each px is out of the skin round it (redder across the skin's own colour, and darker). Off the skin: -99.
    `parts`: filled with the two parts apart ("red", "dark": Lab's own 8 bit steps)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = _guess_skin(bgr) if skin is None else np.clip(skin.astype(np.float32), 0.0, 1.0)
    m = (m > 0.5).astype(np.float32)

    def nb(v, sg):
        return cv2.GaussianBlur(v * m, (0, 0), sg) / np.maximum(1e-3, cv2.GaussianBlur(m, (0, 0), sg))

    s0, s1 = max(1.0, float(cfg["fine"]) * wf_px), max(2.5, float(cfg["coarse"]) * wf_px)
    pur = lab[..., 1] - lab[..., 2]
    red, drk = nb(pur, s0) - nb(pur, s1), nb(lab[..., 0], s1) - nb(lab[..., 0], s0)
    if parts is not None:
        parts["red"], parts["dark"] = red, drk
    s = red + float(cfg["dark"]) * drk
    # a nostril (wherever the landmarks put it: from below or from the side they do not hold its place): a compact dark piece, far darker
    # than the skin a way off at a nostril's own size (a scab's dark is averaged away there), with skin round it (a cap's brim, the
    # hair, the background are dark with no skin round them, and a scab right under a brim must stay, 074). It and its rim (red and dark
    # against the wing: it scores as a pimple does, 102 f6~11) are no candidates
    Lb = cv2.GaussianBlur(lab[..., 0], (0, 0), max(1.2, 0.012 * wf_px))
    dk = (Lb < float(cfg.get("far", 0.56)) * nb(lab[..., 0], 0.12 * wf_px)).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(dk, connectivity=8)
    kr = max(2, int(round(0.02 * wf_px)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kr + 1, 2 * kr + 1))
    hole = np.zeros(dk.shape, np.uint8)
    H, W = dk.shape
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if max(w, h) > float(cfg.get("far_max", 0.22)) * wf_px or a < 9:
            continue
        u0, u1, v0, v1 = max(0, y - kr - 1), min(H, y + h + kr + 1), max(0, x - kr - 1), min(W, x + w + kr + 1)
        ci = (lb[u0:u1, v0:v1] == i).astype(np.uint8)
        ring = (cv2.dilate(ci, se) > 0) & (dk[u0:u1, v0:v1] == 0)
        if int(ring.sum()) >= 8 and float(m[u0:u1, v0:v1][ring].mean()) >= float(cfg.get("far_skin", 0.7)):
            hole[u0:u1, v0:v1] |= ci
    k = max(1, int(round(float(cfg.get("far_margin", 0.035)) * wf_px)))
    s[cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0] = -99.0
    s[m < 0.5] = -99.0
    return s


def sharpness(bgr: np.ndarray, skin: Optional[np.ndarray], wf_px: float) -> float:
    """The skin's detail at a pore's to a pimple's scale against its broad shading (a motion-blurred or defocused frame loses the
    first; the finest scale is left out: grain and compression fill it on any frame), whatever the contrast of the light."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = max(1.0, 0.008 * wf_px)
    b1, b3, b4, b12 = (cv2.GaussianBlur(g, (0, 0), k * m) for m in (1.0, 3.0, 4.0, 12.0))
    m = _guess_skin(bgr) if skin is None else skin
    sel = m > 0.5
    if int(sel.sum()) < 50:
        return 0.0
    return float(np.abs(b1 - b3)[sel].mean() / max(1e-3, np.abs(b4 - b12)[sel].mean()))


def _zone(shape, Lc: np.ndarray, wf_px: float, zone: str) -> np.ndarray:
    z = np.zeros(shape[:2], np.uint8)
    if not np.isfinite(Lc).all():
        return z
    if zone == "face":
        hull = cv2.convexHull(np.vstack([Lc[0:17], Lc[17:27]]).astype(np.float32))
        cv2.fillConvexPoly(z, hull.astype(np.int32), 1)
        return z
    hull = cv2.convexHull(Lc[list(NOSE)].astype(np.float32))
    cv2.fillConvexPoly(z, hull.astype(np.int32), 1)
    k = max(3, int(round(0.07 * wf_px)))
    return cv2.dilate(z, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))


def _peaks(s: np.ndarray, z: np.ndarray, thr: float, sep: float) -> List[Tuple[float, float, float]]:
    k = max(1, int(round(sep)))
    mx = cv2.dilate(s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    ys, xs = np.nonzero((s >= mx) & (s >= thr) & (z > 0))
    out = sorted(((float(s[y, x]), float(x), float(y)) for y, x in zip(ys, xs)), reverse=True)
    return [(x, y, v) for v, x, y in out[:40]]


def _refine(s: np.ndarray, cx: float, cy: float, win: float, floor: float) -> Optional[Tuple[float, float, float]]:
    h, w = s.shape
    a0, a1, b0, b1 = int(max(0, cy - win)), int(min(h, cy + win + 1)), int(max(0, cx - win)), int(min(w, cx + win + 1))
    if a1 - a0 < 3 or b1 - b0 < 3:
        return None
    sub = s[a0:a1, b0:b1]
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    pk = float(sub[iy, ix])
    if pk < floor:
        return None
    return (b0 + ix + 0.0, a0 + iy + 0.0, pk)


def cut_spots(frames: Iterable[Frame], cfg: Optional[dict] = None, info: Optional[dict] = None,
              seeds: Optional[List[Tuple[int, float, float]]] = None) -> Dict[str, List[List[float]]]:
    """-> RED_SPOTS' `at`: {"<frame>": [[x, y, r], ...]} (the picture's px). `info`: filled with the runs and what decided them.
    `seeds`: [(frame, x, y)] places someone pointed at (a client's note, a click): the run through each is kept whatever its strength
    (on its own the search keeps only what is plainly a pimple: on 074 and 102 the wing's shade and a faint flush ran as steadily
    through the shot as the faint one of the two real pimples, and nothing measured here told them apart); a seed with no run through
    it is followed from its own place."""
    c = dict(DEFAULT)
    c.update(cfg or {})
    F = sorted(frames, key=lambda f: f.t)
    S, Z, WF, SH, C, PARTS = {}, {}, {}, {}, {}, {}
    by = {f.t: f for f in F}
    for f in F:
        if f.L is None or not np.isfinite(f.L[[0, 16] + list(NOSE)]).all():
            continue
        wf = _wf(f.L) * f.sc
        if wf < 8:
            continue
        Lc = (f.L - np.float32([f.x0, f.y0])) * f.sc
        pr = {}
        s = score_map(f.bgr, f.skin, wf, c, pr)
        PARTS[f.t] = pr
        z = _zone(f.bgr.shape, Lc, wf, c["zone"])
        S[f.t], Z[f.t], WF[f.t] = s, z, wf
        SH[f.t] = sharpness(f.bgr, f.skin, wf)
        # (a nostril seen from the side is no darker than a scab, 102 f6~11: what lies along the nose's base by the landmarks, and
        # under it, is left out too)
        bs = float(c.get("base", 0.045) or 0.0)
        if bs > 0:
            bz = np.zeros(s.shape, np.uint8)
            cv2.polylines(bz, [Lc[31:36].astype(np.int32)], False, 1, max(1, int(round(2 * bs * wf))))
            lowp = np.vstack([Lc[31:36], Lc[35] + (Lc[33] - Lc[30]), Lc[31] + (Lc[33] - Lc[30])]).astype(np.int32)
            cv2.fillPoly(bz, [lowp], 1)
            s[bz > 0] = -99.0
        C[f.t] = _peaks(s, z, float(c["thr"]), 0.02 * wf)
    ts = sorted(S)
    if not ts:
        return {}
    best = float(np.percentile(list(SH.values()), 90)) or 1.0
    sharp = {t: SH[t] >= float(c["sharp"]) * best for t in ts}

    def pic(t, x, y):
        f = by[t]
        return f.x0 + (x + 0.5) / f.sc, f.y0 + (y + 0.5) / f.sc

    def crop(t, px, py):
        f = by[t]
        return (px - f.x0) * f.sc - 0.5, (py - f.y0) * f.sc - 0.5

    def carry(t_from, t_to, px, py):
        d = by[t_to].L[list(NOSE)].astype(np.float64).mean(0) - by[t_from].L[list(NOSE)].astype(np.float64).mean(0)
        k = _wf(by[t_to].L) / max(1e-6, _wf(by[t_from].L))
        n0 = by[t_from].L[list(NOSE)].astype(np.float64).mean(0)
        return n0[0] + d[0] + (px - n0[0]) * k, n0[1] + d[1] + (py - n0[1]) * k

    runs: List[Run] = []
    live: List[Tuple[Run, int]] = []                     # (run, the last frame it was seen on)
    for i, t in enumerate(ts):
        cand = [pic(t, x, y) + (v,) for x, y, v in C[t]]
        used = set()
        nxt = []
        for run, tl in sorted(live, key=lambda r: -len(r[0].pts)):
            px, py, _ = run.pts[tl]
            gx, gy = carry(tl, t, px, py)
            lim = float(c["link"]) * WF[t] / by[t].sc
            bj, bd = -1, lim
            for j, (qx, qy, qv) in enumerate(cand):
                d = float(np.hypot(qx - gx, qy - gy))
                if j not in used and d <= bd:
                    bj, bd = j, d
            if bj >= 0:
                used.add(bj)
                run.pts[t] = cand[bj]
                run.found[t] = True
                nxt.append((run, t))
            elif t - tl <= int(c["gap"]):
                nxt.append((run, tl))
        for j, q in enumerate(cand):
            if j not in used and sharp[t]:              # (a blurred frame's own flecks begin nothing)
                r = Run()
                r.pts[t] = q
                r.found[t] = True
                runs.append(r)
                nxt.append((r, t))
        live = nxt

    kept = []
    for r in runs:
        seen = sorted(r.pts)
        a, b = seen[0], seen[-1]
        span = [t for t in ts if a <= t <= b]
        sh = [t for t in span if sharp[t]]
        hit = [t for t in sh if t in r.pts]
        share = len(hit) / float(len(sh)) if sh else 0.0
        mean = float(np.mean([r.pts[t][2] for t in seen]))
        # a pimple is both: redder than the skin round it and darker. Red alone is a flush (RED_SPOTS' own search takes a red dot), dark
        # alone a shade beside the wing or a crease; both were found beside the real ones on 074 and 102 and their marks lifted the wing's
        # shade. The real ones there: red 1.9 and up, dark 6 and up
        fx = [t for t in seen if sharp[t]] or seen
        rd, dk = [], []
        for t in fx:
            x, y = crop(t, r.pts[t][0], r.pts[t][1])
            xi, yi = int(np.clip(round(x), 0, S[t].shape[1] - 1)), int(np.clip(round(y), 0, S[t].shape[0] - 1))
            rd.append(float(PARTS[t]["red"][yi, xi])); dk.append(float(PARTS[t]["dark"][yi, xi]))
        rdm, dkm = float(np.median(rd)), float(np.median(dk))
        sd = None
        for k, (st_, sx, sy) in enumerate(seeds or []):
            if int(st_) in r.pts and np.hypot(r.pts[int(st_)][0] - sx, r.pts[int(st_)][1] - sy) <= float(c["seed_reach"]) * WF[int(st_)] / by[int(st_)].sc:
                sd = k
        ok = (len(seen) >= int(c["min_frames"]) and share >= float(c["min_share"]) and rdm >= float(c["need_red"]) and dkm >= float(c["need_dark"])) or sd is not None
        kept.append((ok, (1e9 if sd is not None else 0.0) + len(seen) * mean, r,
                     dict(first=a, last=b, seen=len(seen), share=round(share, 2), score=round(mean, 2), red=round(rdm, 1), dark=round(dkm, 1), seed=sd)))
    got = {k[3]["seed"] for k in kept if k[3]["seed"] is not None}
    for k, (st_, sx, sy) in enumerate(seeds or []):          # a seed nothing ran through: a run of its own from its place
        if k in got or int(st_) not in S:
            continue
        r = Run()
        r.pts[int(st_)] = (float(sx), float(sy), 0.0)
        r.found[int(st_)] = True
        kept.append((True, 1e9, r, dict(first=int(st_), last=int(st_), seen=1, share=0.0, score=0.0, red=0.0, dark=0.0, seed=k)))
    good = sorted([k for k in kept if k[0]], key=lambda k: -k[1])[: int(c["max_spots"])]

    out: Dict[str, List[List[float]]] = {}
    report = []
    for _, _, r, meta in good:
        seen = sorted(r.pts)
        # the frames between: found again with the low bar round the carried place, else the carried place itself
        def fill(t_from, t, low_only=False):
            px, py, _ = r.pts[t_from]
            gx, gy = carry(t_from, t, px, py)
            cx, cy = crop(t, gx, gy)
            q = _refine(S[t], cx, cy, float(c["link"]) * WF[t], float(c["low"]))
            if q is not None and Z[t][int(q[1]), int(q[0])] > 0:
                r.pts[t] = pic(t, q[0], q[1]) + (q[2],)
                r.found[t] = True
                return True
            if low_only:
                return False
            r.pts[t] = (gx, gy, 0.0)
            r.found[t] = False
            return True
        for t in [t for t in ts if seen[0] < t < seen[-1] and t not in r.pts]:
            prev = max(u for u in r.pts if u < t)
            fill(prev, t)
        if c["extend"]:
            # past its ends a run goes on only on what is still plainly there (half a candidate's bar), and no further than `gap`
            # blurred frames (102 f12 on: the head whips, the low bar followed the nose's shade through the smear to the shot's end)
            for step in (1, -1):
                edge = max(r.pts) if step > 0 else min(r.pts)
                k = ts.index(edge) + step
                miss = blur = 0
                while 0 <= k < len(ts) and miss <= int(c["gap"]) and blur <= int(c["gap"]):
                    if fill(edge, ts[k], low_only=True) and r.pts[ts[k]][2] >= max(float(c["low"]), 0.5 * float(c["thr"])):
                        edge = ts[k]
                        miss = 0
                        blur = 0 if sharp[ts[k]] else blur + 1
                    else:
                        r.pts.pop(ts[k], None)
                        r.found.pop(ts[k], None)
                        miss += 1
                    k += step
                # (the blurred frames at the very end of what was followed are given back)
                while len(r.pts) > 1:
                    e = max(r.pts) if step > 0 else min(r.pts)
                    if sharp[e] or e in (seen[0], seen[-1]):
                        break
                    r.pts.pop(e); r.found.pop(e, None)
        for t in sorted(r.pts):
            px, py, _ = r.pts[t]
            out.setdefault(str(t), []).append([round(px, 1), round(py, 1), round(float(c["r"]) * _wf(by[t].L), 1)])
        meta.update(first_out=min(r.pts), last_out=max(r.pts), carried=sum(1 for t in r.found if not r.found[t]))
        report.append(dict(meta, pts={int(t): [round(v, 2) for v in r.pts[t]] for t in sorted(r.pts)}))
    if info is not None:
        info["runs"] = report
        info["landmarks"] = {int(t): by[t].L for t in ts}
        info["dropped"] = [k[3] for k in kept if not k[0]]
        info["sharp"] = {int(t): bool(sharp[t]) for t in ts}
        info["sharpness"] = {int(t): round(SH[t], 3) for t in ts}
    return out


def tone_marks(info: dict, face_turn=None, tri=(36, 45, 8), r: float = 0.03, y: float = 0.8, c: float = 0.85, lean: int = 1, like: bool = True,
               tag: str = "sc", smooth: bool = True) -> List[dict]:
    """The runs of cut_spots (its `info`) as TONE_MARKS: a mark a frame, made on that frame's own landmarks at the spot's own place (a mark
    held by the landmarks alone slides off a pimple as the head turns or under a cap's brim: 074 by 30 px, 102 by 12). One set of values
    did on 074 and 102 what the hand-set marks did. `face_turn`: the engine's (Lq) -> turn, for the marks' own field."""
    out: List[dict] = []
    for i, run in enumerate(info.get("runs") or []):
        ts = sorted(run["pts"])
        P = np.array([run["pts"][t][:2] for t in ts], np.float64)
        if smooth and len(ts) > 2:
            gaps = np.diff(ts)
            Q = P.copy()
            for k in range(1, len(ts) - 1):
                if gaps[k - 1] == 1 and gaps[k] == 1:
                    Q[k] = 0.25 * P[k - 1] + 0.5 * P[k] + 0.25 * P[k + 1]
            P = Q
        for k, t in enumerate(ts):
            Lq = np.asarray(info["landmarks"][t], np.float64)[:, :2]
            wf = float(np.hypot(*(Lq[16] - Lq[0])))
            T = Lq[list(tri)]
            A = np.array([[T[0][0], T[1][0], T[2][0]], [T[0][1], T[1][1], T[2][1]], [1.0, 1.0, 1.0]])
            if abs(np.linalg.det(A)) < 1e-6:
                continue
            bary = np.linalg.solve(A, np.array([P[k][0], P[k][1], 1.0]))
            ar = 0.5 * abs((T[1][0] - T[0][0]) * (T[2][1] - T[0][1]) - (T[1][1] - T[0][1]) * (T[2][0] - T[0][0]))
            out.append(dict(id="%s%d_%03d" % (tag, i, t), kind="tone", tri=[int(v) for v in tri], bary=[float(v) for v in bary], t0=int(t), t1=int(t), note="",
                            turn=float(face_turn(Lq)) if face_turn is not None else 0.0, area=float(ar / (wf * wf)),
                            rx=float(r), ry=float(r), ang=0.0, y=float(y), c=float(c), lean=int(lean), like=bool(like)))
    return out


def marks_for_cut(prj, cut, pid: int, seeds: Optional[List[Tuple[int, float, float]]] = None, cfg: Optional[dict] = None,
                  info: Optional[dict] = None, **mark_kw) -> List[dict]:
    """A person's nose spots of a shot as TONE_MARKS (a mark a frame): the shot's own frames read from its source (a crop round the
    face), the face's landmarks from the shot's tracks. Frames and seeds: the shot's own frame numbers (0 = its first), places in the
    source's px. The marks are for `cut.engine_const["TONE_MARKS"][str(pid)]`; nothing is written here."""
    from pathlib import Path

    from ..core import media as M
    from ..track.store import TrackStore
    from . import engine as EN
    st = TrackStore.load(Path(prj.cut_dir(cut)) / "tracks.npz")
    if st is None or not st.has(int(pid)) or not st.has_face:
        return []
    F = st.face[st.index(int(pid))][:, :, :2].astype(np.float32)
    mi = cut.info
    W, H = int(mi.width), int(mi.height)
    frames: List[Frame] = []
    for t in range(min(int(mi.frames), len(F))):
        L = F[t]
        if not np.isfinite(L).all():
            continue
        wf = _wf(L)
        if wf < 40:
            continue
        x0, y0 = int(max(0, L[:, 0].min() - 0.25 * wf)), int(max(0, L[:, 1].min() - 0.45 * wf))
        x1, y1 = int(min(W, L[:, 0].max() + 0.25 * wf)), int(min(H, L[:, 1].max() + 0.15 * wf))
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        rgb = M.read_frame_rgb(mi, t)            # (the reader adds the shot's own offset in its source)
        bgr = np.ascontiguousarray((np.clip(rgb[y0:y1, x0:x1, ::-1], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
        frames.append(Frame(t, bgr, float(x0), float(y0), 1.0, L))
    inf = info if info is not None else {}
    cut_spots(frames, cfg, inf, seeds=seeds)
    return tone_marks(inf, face_turn=EN.face_turn, **mark_kw)
