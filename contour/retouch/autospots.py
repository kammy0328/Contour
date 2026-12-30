"""Spots found and followed through the shot by the engine itself (12/16, LNGSHOT BEEP c038: a pimple on a turning cheek was taken out on some frames
and left on others, however the per-frame detection was tuned; the operator's mark followed on the picture (retouch.marktrack) took it out on every
frame. The user: "일단 자동으로 지우고 나중에 살릴 수도 있게해줘").

Before a render, the cut is looked through once: on every frame the engine's own (steadied) spot scores give the strong places of each person
(dark or raised, PEAK); each such place is followed on the picture through the work range as a hand-made mark is (marktrack.follow); a place that
  - is seen as a spot on at least THERE_MIN frames and THERE_SHARE of the frames it was followed on (a shadow's edge is "there" on a few),
  - was found by the detection near the followed place on at least SUPPORT_MIN frames,
  - lies inside the skin (the engine's skin mask at least SKIN_MIN all round it; a strand of the hairline is not),
becomes a track. A track the shot takes for a mole (the mole vote on at least MOLE[0] of its frames, its median at least MOLE[1]) is kept; the
others are removed, each as a followed "remove" mark (engine._face_marks_on / _face_marks_fill), so a spot is taken out alike on every frame.

What was found is kept beside the cut's analysis (path_for: autospots.json), with each track's choice: None (the engine's: remove, a mole kept),
"remove" or "keep" set later by the operator for that cut alone. A later render of the same range reads it and looks again only when the range,
the people or this module's settings changed. The project is not written.

Trial (j3163a, 12/15): beep c038 3 spots of 3, sunrise c017 2 of 2 (the shadow edge on the nose left out), beep c020 1 (the hairline left out),
sunrise c008's mole untouched. On by default since 12/20 (AUTO_SPOTS); the frames its look prepares are taken by the render (warp.render AS_REUSE).
"""
import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
from ..core.memguard import up as _up

AUTO_SPOTS = True           # look for and follow the spots before a render (False: as before). (12/20: on by default, the user: "기본값 당연히 켜기")
VERSION = 19
PEAK = 0.75                 # a frame's spot score (dark or raised, steadied) from which a place is a candidate
PEAK_N = 40                 # at most this many candidates a person and frame
NEAR = 0.053                # x the face width: a detection this near the followed place is the same spot (16 px on c038's 300 px face)
TRACKS_MAX = 30             # tracks a person
THERE_MIN = 6
THERE_SHARE = 0.5
SUPPORT_MIN = 3
SKIN_MIN = 0.85
SKIN_REACH = 0.03           # x the face width: the skin mask's least within this of the place
MOLE = (3, 0.5)
MOLE_HOLD = True            # (12/18, ILLIT c040: the cheek mole beside the nose faded on the frames where it was small and soft, f60..f72, and was held
                            # from f78) a track taken for a mole is put on as a keep mark followed through the shot: held on every frame. False: a mole
                            # was only not removed (each frame's own mole test still decided)
SIZE_MAX = 0.11             # x the face width: the place's score blob (the strongest score's half-height, the median over the frames that found it) no
                            # wider than this: beep c038's pimple 0.056..0.073 (0.07 left it out: j3169a), the hollow under beep c046's lower lip 0.12
FOLD_MAX = 0.5              # the face's own round shading (detect.fold_zone: the folds from the nose's wings past the mouth's corners, the hollow between
                            # the lower lip and the chin, the hollows under the eyes): a place whose zone value (the median over the frames that found it)
                            # is above this is no spot (beep c046: the hollow under the lower lip, 0.99, healed as a disk: 35 levels, j3168a)
LIP_GAP = 0.04              # x the face width: a place this near the lips' outline (landmarks 48..59) is no spot (the lip's own shade and edge)
JUMP = 0.2                  # x the face width: a followed place this far from where the face's move (its landmarks' similarity, as marktrack
                            # uses) puts it from the frame before is lost there (beep c020 f53 -> f54: 144 px off, onto another place). (Against the
                            # landmarks' centre it cut beep c038's turning cheek short and left its pimples out: j3170a)
COLOR_MAX = 0.05            # the place's colour (Cb, Cr round it) this far from the face's skin colour (the median where the skin mask is sure) is
                            # no skin (the stitching of a turquoise cap's brim in wannago c074, which the skin mask held: j3171a)
NOSE_GAP = 0.0              # x the face width: a place this near the nose (the hull of landmarks 27..35) is no spot (0: none left out). (12/17: 0.03 left
                            # out the spots beside the nose; the user: "코 옆 잡티 빠지면 안되는데". The heal beside the nose keeps off it instead:
                            # engine.FACE_MARK_AT_NOSE; ILLIT c027's pale patch was a bright bump, which DARK_MIN leaves out)
DARK_MIN = 0.006            # the place's centre this much darker than the skin round it (median over the frames it is seen on, a share of that skin's
                            # level, the picture's own code values): a raised bump with a highlight (ILLIT c027: brighter than its ring) is left to the
                            # bump smoothing; a heal is for what is darker (a pimple's mark, a dark dot: beep c038 and c020, sunrise c017's neck)
LINE_MAX = 1.8              # the place's darkness this much longer than it is wide (its second moments, median over the frames) is a line, no spot:
                            # a crease (beep c020, 12/17: the crease under the eye by the nose healed into a smooth gap in it)
COVER_EDGE = 2              # (12/20) frames: a spot to take out is followed from within this of the face's first frame in the range to within this of
                            # its last (else left alike on every frame: ILLIT c040's neck dot went in the middle of the shot). None: no such test
# (12/21, ILLIT c008: the pimple under the brow, on the lid: the spot maps and the skin mask leave the lids out, and LID_SPOTS' finder, a frame at a
# time, finds it on half the frames (19 of 38) and hair, brows and the lid's fold on others) LID_AUTO: the lids' red spots found by that finder
# (engine.lid_spots_found) followed through the shot as the dark spots are, and taken out on every frame of the face's time when the spot is
# found on LID_SUPPORT of those frames (and SUPPORT_MIN at least), is red (LID_RED: its 90th percentile redness over the skin round it, 8-bit
# levels, the median over the frames that found it), deep (LID_DEPTH levels, the same way), on what the face parser takes for skin (LID_PARSE:
# its skin there, the median; hair over the lid is 0.03..0.46 there, c008's pimple 0.86) and no line (LID_LINE, as LINE_MAX). Its place is
# followed on the picture (marktrack) over the face's whole time in the range (COVER_EDGE); whether a spot is there on a frame is what the finder
# says, not marktrack's darkness (a red pimple is hardly darker: m76 had c008's followed on 1 frame of 38), and the mark is on, alike, on every
# frame of the path. The mark's radius LID_RADIUS face widths (the brow is near). False: none (as before)
FOLLOW_THREADS = 4         # (12/23) seeds followed ahead side by side (1: one after the other, as before; the same tracks either way)
COVER_FAST = 0.08           # (12/23) face move a frame / face width: frames outside a spot's seen time moving faster do not count for the whole-time rule. None: as before
COVER_TURN = (0.25, 0.15)   # (12/23) (face turn difference, the spot's distance off the nose / face width): see the whole-time rule. None: as before
SEEN_SKIP = True            # (12/23) a seed on the path of a spot already dropped for what it is (not for being lost) is not followed again. False: as before
LID_AUTO = True
LID_SUPPORT = 0.3
LID_RED = 1.25
LID_RED_Q = 0.75            # (12/21) the quantile of a lid spot's redness over its frames that must reach LID_RED (0.5: the median, as before)
LID_DEPTH = 3.5
LID_PARSE = 0.8
LID_RADIUS = 0.014
LID_NEAR = 0.035            # x the face width: a lid spot found this near the followed place is the same spot (c008: the brow's own red dot lies 0.06 off)
LID_LINE = 2.5
LID_WF_MIN = 400.0          # source px: smaller faces' lids are left (c048's 250 px faces: the nose's bridge and an eye's inner corner were taken)
LID_ON = 0.02               # x the face width: a lid's spot lies across from an eye (its corners, this beside) between its brow (this above) and the eye. 0: anywhere
LID_ON_OUTER = 0.08         # x the face width: past the eye's outer corner the lid reaches this far (12/21, c094). 0: LID_ON there too
LID_EYE_GAP = (0.02, 0.06)  # x the face width: no lid spot within [0] of an eye's outline (its landmarks' hull) nor within [1] of its inner corner (39, 42: the red caruncle)
WORK_FREE_GB = 20.0         # (12/20) work_dir: what the temporary folder keeps free beyond what the look writes there
RADIUS = 0.04               # x the face width: the mark's radius (12 px on a 300 px face, as in the trial)
WORK_WIDTH = 2000           # the score maps of wider pictures are looked at half size; the spots are always followed on the picture at its own size
                            # (followed at half size on beep c038 the places lay 15..20 px off the pimple, which stayed: j3164a, 12/16)


def tag() -> str:
    """This computer's name and this program's number, for the names of what the look writes while it runs (letters and digits, then the number)."""
    import platform
    import re
    host = re.sub(r"[^A-Za-z0-9]", "", platform.node() or "")[:24] or "pc"
    return "%s_%d" % (host, os.getpid())


def _left_behind(name: str) -> bool:
    """name is a file or folder of this module's (autospots_y_<computer>_<pid>_..., autospots_prep_<computer>_<pid>_...) written on this
    computer by a program that no longer runs. A name of another computer's (a temporary folder on a shared drive) or without a computer's
    name (written before 12/26) is not judged here: it goes a day on."""
    import re
    m = re.match(r"autospots_(?:y|prep)_([A-Za-z0-9]+)_(\d+)_", name)
    if not m or (m.group(1) + "_" + m.group(2)) == tag() or m.group(1) != tag().rsplit("_", 1)[0]:
        return False
    try:
        from ..track.matte_rev import _alive
        return not _alive(int(m.group(2)))
    except Exception:
        _up()
        return False


def work_dir(tracker, need_bytes: int = 0) -> Path:
    """(12/20) Where the look keeps what it writes while it runs (the frames' brightness, the frames it prepares for the render): the computer's
    own temporary folder when it has room for it and a margin (a project on the NAS: 17 MB a 4K frame written over the network and read back),
    else beside the cut's analysis as before."""
    import shutil
    import tempfile
    try:
        from ..core.settings import scratch_root
        d = Path(scratch_root() or tempfile.gettempdir()) / "diap_autospots"       # (1.39.2: under the cache folder when one is set)
        d.mkdir(parents=True, exist_ok=True)
        now = time.time()
        for f in d.iterdir():                  # (what a render that stopped halfway left there, a day on)
            try:
                # (12/25) at once when the program that wrote it is gone (its number is in the name): three renders that ended halfway left
                # 2.4 GB each in the temporary folder for a day
                if now - f.stat().st_mtime > 86400 or _left_behind(f.name):
                    shutil.rmtree(f, ignore_errors=True) if f.is_dir() else f.unlink()
            except Exception:
                _up()
                pass
        if shutil.disk_usage(str(d)).free >= int(need_bytes) + WORK_FREE_GB * 2 ** 30:
            return d
    except Exception:
        _up()
        pass
    return Path(tracker.project.cache_dir(tracker.cut))


def settings() -> dict:
    return dict(v=VERSION, peak=PEAK, n=PEAK_N, near=NEAR, tracks=TRACKS_MAX, there=[THERE_MIN, THERE_SHARE], support=SUPPORT_MIN,
                skin=[SKIN_MIN, SKIN_REACH], mole=list(MOLE), work=WORK_WIDTH, cover=COVER_EDGE, size=SIZE_MAX, lip=LIP_GAP, jump=JUMP, fold=FOLD_MAX, colour=COLOR_MAX, nose=NOSE_GAP, dark=DARK_MIN, line=LINE_MAX, seen=SEEN_SKIP, cover_turn=None if COVER_TURN is None else list(COVER_TURN), cover_fast=COVER_FAST,
                lid=[LID_AUTO, LID_SUPPORT, LID_RED, LID_DEPTH, LID_PARSE, LID_RADIUS, LID_NEAR, LID_LINE, LID_WF_MIN, list(LID_EYE_GAP), LID_ON, LID_ON_OUTER, LID_RED_Q])


def path_for(tracker) -> Path:
    return Path(tracker.project.cache_dir(tracker.cut)) / "autospots.json"


def load(tracker) -> Optional[dict]:
    try:
        p = path_for(tracker)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        _up()
        return None


def save(tracker, data: dict) -> None:
    p = path_for(tracker)
    tmp = p.with_suffix(".json.part")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(p)


def made_from(cut) -> dict:
    """What a look's spots hold for beside its range and people: the cut's analysis (a new one may number the people otherwise and moves the
    landmarks the spots were found by) and the picture's file."""
    src = ""
    try:
        info = cut.info
        st = os.stat(info.path if info.kind == "video" else info.seq_pattern % info.seq_start)
        src = "%d:%d" % (st.st_size, int(st.st_mtime))
    except Exception:
        _up()
        src = ""
    return dict(analysis=int(getattr(cut, "analysis_version", 0) or 0), source=src)


def current(data: Optional[dict], a: int, b: int, persons, cut=None) -> bool:
    """data was made for this range, these people and these settings (a choice set by the operator is kept by the caller).

    (12/25) and, with cut, for this analysis and this file of the picture: a cut analysed again, or its picture replaced by another grade,
    kept the spots of before (on the people as they were numbered then). A look saved before this says neither and counts as current; a file
    that cannot be asked now (the NAS) does not make it old."""
    ok = bool(data) and data.get("range") == [int(a), int(b)] and sorted(data.get("persons", [])) == sorted(int(p) for p in persons) \
        and data.get("settings") == settings()
    if not ok or cut is None or "made_from" not in data:
        return ok
    was, now = data.get("made_from") or {}, made_from(cut)
    if was.get("analysis") != now["analysis"]:
        return False
    return not (was.get("source") and now["source"] and was["source"] != now["source"])


def _wf(L) -> float:
    try:
        L = np.asarray(L, np.float64)
        if L.shape[0] >= 17 and np.isfinite(L[[0, 16], :2]).all():
            return float(np.hypot(*(L[16, :2] - L[0, :2])))
    except Exception:
        _up()
        pass
    return 0.0


def _luma(planes, pix_fmt: str) -> np.ndarray:
    if pix_fmt.startswith("yuv"):
        return np.asarray(planes[0])
    # planar rgb (gbrp...): green, blue, red
    g, b_, r = (np.asarray(planes[i], np.float32) for i in range(3))
    return 0.7152 * g + 0.0722 * b_ + 0.2126 * r


Y_RAM_GB = 2.0          # the frames' brightness in memory up to this (120 frames of 4K) ...
RAM_LEFT_GB = 6.0       # ... with this much of the computer's memory still free after it
# (12/30, 1.39.2, ZB1 014: 110 frames of 3840x2880 are 2.4 GB, just over Y_RAM_GB, so their brightness went to a file whatever memory the
# computer had: 31 GB there. With the file on a slow disk (the scratch folder follows the cache folder now, and that may be a NAS) the look
# for spots read it back piece by piece: 4,905 steps of following took 361 s of the threads' time, most of it reads) more than
# Y_RAM_GB is kept in memory too, up to [0] GB, where [1] GB of memory stays free after it. None: Y_RAM_GB alone, as before
Y_RAM_BIG = (8.0, 12.0)


def _fits(need_bytes: int) -> bool:
    big = bool(Y_RAM_GB) and need_bytes > Y_RAM_GB * 2 ** 30
    if not Y_RAM_GB or (big and (not Y_RAM_BIG or need_bytes > float(Y_RAM_BIG[0]) * 2 ** 30)):
        return False
    try:
        from ..core import memguard as MG
        # (12/26) not when the render started short of memory (render._memory_start, taken before the look since 12/26: low, or fewer side by
        # side): RAM_LEFT_GB is one number for every picture, and a 4K frame with four people wants 9.6 GB free to run at full width; with
        # 8 GB free the look took 2 GB more for its frames' brightness from a render that was already holding back. The file as before
        if MG.low() or MG.reduced():
            return False
        f = MG.free_gb()
    except Exception:
        _up()
        return False
    return f >= 0 and f - need_bytes / 2 ** 30 >= (float(Y_RAM_BIG[1]) if big else RAM_LEFT_GB)


def scan(cut, tracker, read_planes: Callable[[], Optional[list]], pix_fmt: str, a: int, b: int, prep: Callable[[int], object],
         progress: Optional[Callable[[float, str], None]] = None, cancel: Optional[Callable[[], bool]] = None, disp=None,
         rng: Optional[str] = None) -> Optional[dict]:
    """Looks through frames a..b-1 (read_planes gives them in order) and returns the tracks (see the module). None: cancelled."""
    from . import engine as RE
    from . import marktrack as MT
    t0_ = time.time()
    st = tracker.store
    W, H = int(cut.info.width), int(cut.info.height)
    s = 0.5 if W > WORK_WIDTH else 1.0
    ws, hs = int(round(W * s)), int(round(H * s))
    # the frames' brightness at their own size, kept in a file beside the analysis while the spots are followed (a long 4K cut does not fit
    # in memory) and removed after
    n = b - a
    # (12/25) kept in memory where there is plenty (Y_RAM_GB at most, and RAM_LEFT_GB left free after it): no file, a project on the NAS reads
    # nothing back over the network
    tmp = None
    if _fits(max(1, n) * H * W * 2):
        mm = np.zeros((max(1, n), H, W), np.uint16)
    else:
        tmp = work_dir(tracker, n * H * W * 2) / ("autospots_y_%s_%x.tmp" % (tag(), id(tracker)))
        from ..core.proxy import FrameArray
        # (12/30: not made at its whole length first: on a NAS that alone took 141 s of this cut's look; the frames are written in their order
        # and none is read before the last is written)
        mm = FrameArray(tmp, dtype=np.uint16, mode="w+", shape=(max(1, n), H, W), presize=False)
    got = 0
    peaks: Dict[tuple, list] = {}
    lids: Dict[tuple, list] = {}            # (pid, t) -> [(x, y source px, depth, red, parse skin)] (LID_AUTO)
    lid_sec = [0.0]
    tm_ = {"read": 0.0, "prep": 0.0, "peaks": 0.0, "store": 0.0}        # (12/23) where the look's time goes, in the result's "timing"
    tm_["in_memory"] = tmp is None
    persons = set()
    layer = None
    maxv = 1.0
    if LID_AUTO:
        try:
            from ..track import facelayer as FL
            from ..core import media as MD
            layer = FL.load(tracker)
            maxv = float(MD.plane_layout(pix_fmt, W, H).max_value)
        except Exception:
            _up()
            layer = None
    def chroma(pl_, k):
        c = np.asarray(pl_[k], np.float32)
        return cv2.resize(c, (ws, hs), interpolation=cv2.INTER_AREA) if c.shape != (hs, ws) else c
    tm_["setup"] = time.time() - t0_            # (12/30: before the first frame: the file for the frames' brightness, the face layer)
    for t in range(a, b):
        if cancel and cancel():
            if tmp is not None:
                mm.close()
                tmp.unlink(missing_ok=True)
            return None
        tr0_ = time.time()
        pl_ = read_planes()
        tm_["read"] += time.time() - tr0_
        if pl_ is None:
            break
        ts0_ = time.time()                       # ("store": the frame's brightness kept, its colour planes at the working size)
        mm[t - a] = np.asarray(_luma(pl_, pix_fmt)).astype(np.uint16, copy=False)
        got += 1
        cb_ = cr_ = None
        if pix_fmt.startswith("yuv") and len(pl_) >= 3:
            import re as _re
            m_ = _re.search(r"p(\d+)le", pix_fmt)
            mx_ = float((1 << int(m_.group(1))) - 1) if m_ else 255.0
            cb_, cr_ = chroma(pl_, 1) / mx_, chroma(pl_, 2) / mx_
        tm_["store"] += time.time() - ts0_
        if progress and (t - a) % 4 == 0:
            progress(0.0, "자동 잡티 찾는 중 %d/%d" % (t - a + 1, n))
        tp0_ = time.time()
        rf = prep(t)
        tm_["prep"] += time.time() - tp0_
        big_ = [jj for jj in (getattr(rf, "jobs", []) or []) if float(getattr(jj, "wf_src", 0.0) or 0.0) >= 0.9 * LID_WF_MIN]
        if LID_AUTO and big_:
            tl0_ = time.time()
            try:
                rfl_ = rf
                if len(big_) < len(rf.jobs):
                    import copy as _cp
                    rfl_ = _cp.copy(rf)                  # (the finder only on faces large enough for a lid's spot: LID_WF_MIN)
                    rfl_.jobs = big_
                fl_ = RE.lid_spots_found(list(pl_), maxv, pix_fmt, rfl_, disp, rng or getattr(cut.info, "color_range", None) or "tv")
                if fl_:
                    shp_ = (int(rf.proxy_wh[1]), int(rf.proxy_wh[0]))
                    sx_ = rf.proxy_wh[0] / float(rf.src_wh[0])
                    fms_ = {}
                    for f_ in fl_:
                        pid_ = int(f_["pid"])
                        if pid_ not in fms_:
                            fms_[pid_] = layer.maps(pid_, t, shp_) if layer is not None else None
                        ps_ = -1.0
                        if fms_[pid_] is not None:
                            j_ = next((jj for jj in rf.jobs if int(jj.pid) == pid_), None)
                            R_ = max(2, int(0.02 * float(getattr(j_, "wf_src", 300.0)) * sx_))
                            xp_, yp_ = int(f_["x"] * sx_), int(f_["y"] * sx_)
                            win_ = fms_[pid_]["skin"][max(0, yp_ - R_):yp_ + R_ + 1, max(0, xp_ - R_):xp_ + R_ + 1]
                            ps_ = float(win_.mean()) if win_.size else -1.0
                        lids.setdefault((pid_, t), []).append((float(f_["x"]), float(f_["y"]), float(f_["depth"]), float(f_["red"]), ps_))
            except Exception:
                _up()
                import traceback
                traceback.print_exc()
            lid_sec[0] += time.time() - tl0_
        tk0_ = time.time()
        for j in getattr(rf, "jobs", []) or []:
            pid = int(getattr(j, "pid", -1))
            if pid < 0 or not getattr(j, "det", None):
                continue
            persons.add(pid)
            pm = RE._det_place(j, rf, (hs, ws), only=("dark", "bump", "mole"))
            if "dark" not in pm:
                continue
            S = np.maximum(pm["dark"], pm.get("bump", 0.0)).copy()
            S0 = S.copy()
            wf = float(getattr(j, "wf_src", 0.0)) * s
            if wf < 20:
                continue
            try:
                sk = cv2.resize(np.asarray(RE._mask_unpack(j.masks["skinx"]), np.float32), (ws, hs), interpolation=cv2.INTER_LINEAR)
            except Exception:
                _up()
                sk = None
            mole = pm.get("mole")
            skin_c = None
            if cb_ is not None and sk is not None and int((sk > 0.9).sum()) > 50:
                skin_c = (float(np.median(cb_[sk > 0.9])), float(np.median(cr_[sk > 0.9])))
            fz = None
            try:
                from . import detect as DT_
                Lf = np.asarray(st.face[st.index(pid), t], np.float32)[:, :2] * s
                fz = DT_.fold_zone(Lf, (hs, ws), wf) if np.isfinite(Lf[[8, 27, 30, 31, 35, 48, 54, 57]]).all() else None
            except Exception:
                _up()
                fz = None
            r_sk, r_cl, r_mo = max(3, int(SKIN_REACH * wf)), max(3, int(0.045 * wf)), max(3, int(0.02 * wf))
            out = []
            for _ in range(PEAK_N):
                yy, xx = np.unravel_index(int(S.argmax()), S.shape)
                v = float(S[yy, xx])
                if v < PEAK:
                    break
                skv = float(sk[max(0, yy - r_sk):yy + r_sk + 1, max(0, xx - r_sk):xx + r_sk + 1].min()) if sk is not None else 1.0
                mv = float(mole[max(0, yy - r_mo):yy + r_mo + 1, max(0, xx - r_mo):xx + r_mo + 1].max()) if mole is not None else 0.0
                # the blob's width: the extent of the score above half the peak, connected to the peak (in face widths)
                r_b = max(6, int(0.15 * wf))
                y0b, y1b, x0b, x1b = max(0, yy - r_b), min(S0.shape[0], yy + r_b + 1), max(0, xx - r_b), min(S0.shape[1], xx + r_b + 1)
                nb, lb, stb, _ = cv2.connectedComponentsWithStats((S0[y0b:y1b, x0b:x1b] >= 0.5 * v).astype(np.uint8), connectivity=8)
                ext = float(max(stb[lb[yy - y0b, xx - x0b], 2], stb[lb[yy - y0b, xx - x0b], 3])) / wf if nb > 1 else 0.0
                fv = float(fz[yy, xx]) if fz is not None else 0.0
                cd = 0.0
                if skin_c is not None:
                    r_c = max(3, int(0.03 * wf))
                    pc_ = (float(cb_[max(0, yy - r_c):yy + r_c + 1, max(0, xx - r_c):xx + r_c + 1].mean()),
                           float(cr_[max(0, yy - r_c):yy + r_c + 1, max(0, xx - r_c):xx + r_c + 1].mean()))
                    cd = float(np.hypot(pc_[0] - skin_c[0], pc_[1] - skin_c[1]))
                out.append((int(xx), int(yy), round(v, 3), round(mv, 3), round(skv, 3), round(ext, 4), round(fv, 3), round(cd, 4)))
                cv2.circle(S, (int(xx), int(yy)), r_cl, 0, -1)
            peaks[(pid, t)] = out
        tm_["peaks"] += time.time() - tk0_
    b_ = a + got
    tf0_ = time.time()
    if tmp is not None:
        mm.flush()
    lv_: Dict[int, float] = {}

    def level(q):
        if q not in lv_:
            lv_[q] = MT.top_level(mm[q - a])
        return lv_[q]
    tracks: List[dict] = []
    dropped: List[dict] = []

    def frame_y(q):
        if not a <= q < b_:
            return None
        return mm[q - a] if tmp is None else mm.frame(q - a)        # (from the file: only the rows of the piece looked at)
    for pid in sorted(persons):
        try:
            i0 = st.index(pid)
        except Exception:
            _up()
            continue

        def lm(t, i0=i0):
            try:
                L = np.asarray(st.face[i0, t], np.float64)[:, :2]
                return L if np.isfinite(L).all() else None
            except Exception:
                _up()
                return None
        # (the peaks' places in source px)
        seeds = sorted(((p[2], t, (p[0] / s, p[1] / s) + tuple(p[2:])) for (q, t), ps in peaks.items() if q == pid for p in ps if lm(t) is not None),
                       key=lambda x: -x[0])
        mine = 0
        seen_ = {}

        def taken(t, p, pid=pid):
            near_ = NEAR * (_wf(lm(t)) or 300.0)
            if any(tr["pid"] == pid and str(t) in tr["_p"] and np.hypot(tr["_p"][str(t)][0] - p[0], tr["_p"][str(t)][1] - p[1]) < near_ for tr in tracks):
                return True
            return bool(SEEN_SKIP and any(str(t) in sp_ and np.hypot(sp_[str(t)][0] - p[0], sp_[str(t)][1] - p[1]) < near_ for sp_ in seen_.get(pid, [])))

        def fol(t, p, lm=lm):
            return _no_jumps(MT.follow(frame_y, lm, t, (float(p[0]), float(p[1])), a, b_ - 1, level=level), lm, t)
        # (12/23) the seeds' following done ahead, side by side (FOLLOW_THREADS): a path depends on its seed alone, so the same paths come out as
        # one after the other; a seed taken meanwhile by a track is not used (its following is thrown away)
        pool_ = futs_ = None
        if FOLLOW_THREADS and FOLLOW_THREADS > 1 and len(seeds) > 1:
            from concurrent.futures import ThreadPoolExecutor
            pool_, futs_ = ThreadPoolExecutor(max_workers=int(FOLLOW_THREADS)), {}
        try:
            for k_, (sc, t, p) in enumerate(seeds):
                if mine >= TRACKS_MAX or (cancel and cancel()):
                    break
                L_ = lm(t)
                near = NEAR * (_wf(L_) or 300.0)
                if taken(t, p):
                    f_ = futs_.pop(k_, None) if futs_ is not None else None
                    if f_ is not None:
                        f_.cancel()
                    continue
                if pool_ is not None:
                    j_ = k_
                    while len(futs_) < 2 * int(FOLLOW_THREADS) and j_ < len(seeds):
                        if j_ not in futs_ and (j_ == k_ or not taken(seeds[j_][1], seeds[j_][2])):
                            futs_[j_] = pool_.submit(fol, seeds[j_][1], seeds[j_][2])
                        j_ += 1
                    path = futs_.pop(k_).result()
                else:
                    path = fol(t, p)
                there = sum(1 for v in path.values() if (v[2] if len(v) > 2 else 1.0) >= 0.5)
                sup, mo, skn, exs, fds, cds = 0, [], [], [], [], []
                for q, v in path.items():
                    for pk in peaks.get((pid, int(q)), []):
                        if np.hypot(pk[0] / s - v[0], pk[1] / s - v[1]) < near:
                            sup += 1
                            mo.append(pk[3])
                            skn.append(pk[4])
                            exs.append(pk[5])
                            fds.append(pk[6])
                            cds.append(pk[7])
                            break
                share = there / max(1, len(path))
                skin = float(np.median(skn)) if skn else 0.0
                ext = float(np.median(exs)) if exs else 1.0
                lip = _lip_gap(lm, path)
                nose = _nose_gap(lm, path)
                dark, line = _darkness(frame_y, lm, path)
                fold = float(np.median(fds)) if fds else 0.0
                col = float(np.median(cds)) if cds else 0.0
                why = [w_ for w_, bad in (("there", there < THERE_MIN or share < THERE_SHARE), ("support", sup < SUPPORT_MIN), ("skin", skin < SKIN_MIN),
                                           ("size", ext > SIZE_MAX), ("lip", lip < LIP_GAP), ("fold", fold > FOLD_MAX), ("colour", col > COLOR_MAX),
                                           ("nose", nose < NOSE_GAP), ("dark", dark < DARK_MIN),
                                           ("line", line > LINE_MAX)) if bad]
                if why:
                    if SEEN_SKIP and not (set(why) & {"there", "support"}):
                        # (12/23, ILLIT c038: one fold followed 23 times from its seeds on other frames, 278 s of a 518 s look) a spot dropped for what it
                        # is (a fold, its colour, a line, by the lips or nose...) is not followed again from another seed on its path
                        seen_.setdefault(pid, []).append(path)
                    if sup >= SUPPORT_MIN and len(dropped) < 40:
                        dropped.append(dict(pid=pid, seed=[int(t), round(p[0], 1), round(p[1], 1)], why=why, there=round(share, 3), support=sup,
                                            skin=round(skin, 3), size=round(ext, 4), lip=round(lip, 3), fold=round(fold, 3), colour=round(col, 4),
                                            nose=round(nose, 3), dark=round(dark, 4), line=round(line, 2)))
                    continue
                is_mole = bool(len(mo) >= MOLE[0] and float(np.median(mo)) >= MOLE[1])
                if not is_mole and COVER_EDGE is not None:
                    # (12/20, ILLIT c040 p2: a dot on the neck followed f7..f28 of a face seen f0..f35 was taken out from f12 and left before: it went
                    # away in the middle of the shot) a spot is taken out only when it is followed over the whole time the face is in the range
                    # (its first and last frames within COVER_EDGE of the face's); else it is left as the picture has it, alike on every frame
                    # (m72 on c040: the path was followed f0..f28 but seen at its place f10..f24 only, and taken out from f12, 19 px off the dot on
                    # f10, f11: the frames that count are those the spot is seen at its place on, with no gap among them longer than COVER_EDGE)
                    fts_ = [q for q in range(a, b_) if lm(q) is not None]
                    pts_ = sorted(int(q) for q, v in path.items() if (v[2] if len(v) > 2 else 1.0) >= 0.5)
                    gap_ = max([y_ - x_ - 1 for x_, y_ in zip(pts_, pts_[1:])] or [0])
                    if COVER_TURN and pts_ and fts_:
                        # (12/23, LNGSHOT BEEP c038: a pimple on the side of the cheek comes into view as the head turns to its profile, f42, and goes
                        # as it turns back; the face is there from f0 frontal, so the whole-time rule dropped it and it was never taken out) before the
                        # spot is first seen and after it is last seen, the frames where the head is turned far otherwise than while it is seen do
                        # not count, for a spot on the side of the face (off the nose by COVER_TURN[1] of the face width): there it is out of view,
                        # and it comes and goes with the turn, not in the middle of a still face
                        tn_ = {q: RE.face_turn(lm(q)) for q in fts_}
                        t_seen = float(np.median([tn_[q] for q in pts_ if q in tn_] or [0.0]))
                        sides_ = []
                        for q in pts_:
                            Lq = lm(q)
                            if Lq is not None and str(q) in path:
                                sides_.append(abs(float(path[str(q)][0]) - float(Lq[30, 0])) / max(1.0, _wf(Lq) or 1.0))
                        if sides_ and float(np.median(sides_)) >= float(COVER_TURN[1]):
                            fts_ = [q for q in fts_ if pts_[0] <= q <= pts_[-1] or abs(tn_[q] - t_seen) < float(COVER_TURN[0])]
                    if COVER_FAST and pts_ and fts_:
                        # (12/23, the same c038 with COVER_TURN: still dropped for the frames f37..41 and f74..82, where the head whips into and out
                        # of the shot, 60..180 px a frame, and the spot is a smear the finder does not see) before the spot is first seen and after it
                        # is last seen, the frames where the face moves more than COVER_FAST of its width a frame do not count: a spot taken out from
                        # the frame the move slows down is not seen to go in the blur
                        def _nose_(q):
                            Lq = lm(q)
                            return None if Lq is None else (np.asarray(Lq, np.float64)[30, :2], float(_wf(Lq) or 0.0))
                        nz_ = {q: _nose_(q) for q in fts_}
                        def _fast_(q):
                            c_ = nz_.get(q)
                            if c_ is None or c_[1] <= 1.0:
                                return False
                            sp_ = [float(np.hypot(*(c_[0] - nz_[r][0]))) for r in (q - 1, q + 1) if nz_.get(r) is not None]
                            return bool(sp_) and max(sp_) / c_[1] >= float(COVER_FAST)
                        fts_ = [q for q in fts_ if pts_[0] <= q <= pts_[-1] or not _fast_(q)]
                    if fts_ and (not pts_ or pts_[0] > fts_[0] + int(COVER_EDGE) or pts_[-1] < fts_[-1] - int(COVER_EDGE) or gap_ > int(COVER_EDGE)):
                        if len(dropped) < 40:
                            dropped.append(dict(pid=pid, seed=[int(t), round(p[0], 1), round(p[1], 1)], why=["cover"], there=round(share, 3), support=sup,
                                                span=[pts_[0], pts_[-1]] if pts_ else [], gap=gap_, face=[fts_[0], fts_[-1]]))
                        continue
                tracks.append(dict(_p=path, pid=pid, seed=[int(t), round(p[0], 1), round(p[1], 1), round(float(sc), 3)], frames=len(path),
                                   there=round(share, 3), support=sup, skin=round(skin, 3), size=round(ext, 4), lip=round(lip, 3), fold=round(fold, 3), colour=round(col, 4), nose=round(nose, 3), dark=round(dark, 4), line=round(line, 2), mole=is_mole, choice=None))
                mine += 1
        finally:
            if pool_ is not None:
                pool_.shutdown(wait=True, cancel_futures=True)
    if LID_AUTO and lids:
        _lid_tracks(st, lids, frame_y, a, b_, tracks, dropped, cancel, level)
    if tmp is not None:
        mm.close()
    mm = None
    try:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    except Exception:
        _up()
        pass
    for k, tr in enumerate(tracks):
        tr["id"] = "auto%d" % k
        tr["path"] = {q: [round(v[0], 1), round(v[1], 1)] + list(v[2:3]) for q, v in tr.pop("_p").items()}
    lid_seen = {}
    for (q_, t_), ps_ in lids.items():
        lid_seen.setdefault(str(int(t_)), []).extend([[int(q_), round(p_[0], 1), round(p_[1], 1), round(p_[3], 2)] for p_ in ps_])
    return dict(range=[int(a), int(b)], persons=sorted(persons), settings=settings(), made=time.strftime("%Y-%m-%d %H:%M:%S"),
                seconds=round(time.time() - t0_, 1), lid_seconds=round(lid_sec[0], 1),
                timing=dict({k: (v if isinstance(v, bool) else round(v, 1)) for k, v in tm_.items()}, follow=round(time.time() - tf0_, 1), frames=int(got)),
                tracks=tracks, dropped=dropped, lid_seen=lid_seen)


def _lid_tracks(st, lids: dict, frame_y, a: int, b_: int, tracks: list, dropped: list, cancel=None, level=None) -> None:
    """(LID_AUTO) the lids' red spots followed through the shot; those to take out added to tracks (kind "lid"), the others' reasons to
    dropped."""
    from . import marktrack as MT
    for pid in sorted({q for (q, _) in lids}):
        try:
            i0 = st.index(pid)
        except Exception:
            _up()
            continue

        def lm(t, i0=i0):
            try:
                L = np.asarray(st.face[i0, t], np.float64)[:, :2]
                return L if np.isfinite(L).all() else None
            except Exception:
                _up()
                return None
        fts = [q for q in range(a, b_) if lm(q) is not None]
        if not fts or float(np.median([_wf(lm(q)) for q in fts])) < LID_WF_MIN:
            continue

        def off_eyes(t, x, y):
            """(LID_EYE_GAP, LID_ON) the place is on an upper lid on frame t: across from one eye (between its corners), between its brow and
            the eye, clear of the eye's outline and its inner corner (prep_065: red-lit skin between the brows and down the nose's bridge was
            taken: a lid's spot lies over an eye)."""
            L = lm(t)
            if L is None:
                return False
            wf_ = _wf(L) or 300.0
            for e0, e1, inner in ((36, 42, 39), (42, 48, 42)):
                hull = cv2.convexHull(L[e0:e1].astype(np.float32))
                if cv2.pointPolygonTest(hull, (float(x), float(y)), True) > -LID_EYE_GAP[0] * wf_:
                    return False
                if np.hypot(x - L[inner, 0], y - L[inner, 1]) < LID_EYE_GAP[1] * wf_:
                    return False
            if not LID_ON:
                return True
            ex = L[45] - L[36]
            ex = ex / max(1e-6, float(np.hypot(*ex)))
            ey = np.array([-ex[1], ex[0]])
            if (L[8] - L[27]) @ ey < 0:
                ey = -ey                                             # (ey points down the face)
            q = np.array([x, y], np.float64)
            for e0, e1, b0, b1, inner in ((36, 42, 17, 22, 39), (42, 48, 22, 27, 42)):
                E_, B_ = L[e0:e1], L[b0:b1]
                u = (q - E_.mean(0)) @ ex
                ue = (E_ - E_.mean(0)) @ ex
                # (12/21, WANNA GO c094: the spot above the outer corner, 0.055 face widths past it) on the outer side (away from the inner
                # corner) the lid reaches LID_ON_OUTER past the corner; on the inner side LID_ON (the nose's bridge, the glabella)
                inner_low = float((L[inner] - E_.mean(0)) @ ex) < 0
                lo_ = ue.min() - (LID_ON if inner_low else max(LID_ON, LID_ON_OUTER)) * wf_
                hi_ = ue.max() + (max(LID_ON, LID_ON_OUTER) if inner_low else LID_ON) * wf_
                if not (lo_ <= u <= hi_):
                    continue
                v = q @ ey
                top_eye = float(min(E_ @ ey))                        # the eye's highest point (ey down)
                brow = float(np.mean(B_ @ ey))
                low_ = top_eye
                if LID_ON_OUTER and (u < ue.min() if not inner_low else u > ue.max()):
                    # (12/21, c094: past the outer corner the lid comes down to the corner: the spot lay level with the eye's top, a hair
                    # below it on 4 of 6 frames) down to the outer corner's height, less a hundredth of the face width
                    oc_ = E_[int(np.argmin(ue))] if not inner_low else E_[int(np.argmax(ue))]
                    low_ = max(top_eye, float(oc_ @ ey) - 0.01 * wf_)
                if brow - LID_ON * wf_ <= v <= low_:
                    return True
            return False
        lids_p = {t: [pk for pk in ps if off_eyes(t, pk[0], pk[1])] for (q, t), ps in lids.items() if q == pid}
        seeds = sorted(((p[2] * max(p[3], 0.0), t, p) for t, ps in lids_p.items() for p in ps
                        if p[3] >= LID_RED and p[2] >= LID_DEPTH and p[4] >= LID_PARSE), key=lambda x: -x[0])
        mine = 0
        seen = []                                   # the paths looked at (a seed on one of them is the same spot)
        for sc, t, p in seeds:
            if mine >= TRACKS_MAX or (cancel and cancel()):
                break
            L_ = lm(t)
            near = LID_NEAR * (_wf(L_) or 300.0)
            if any(str(t) in pth and np.hypot(pth[str(t)][0] - p[0], pth[str(t)][1] - p[1]) < near for pth in seen) or \
                    any(tr["pid"] == pid and str(t) in tr["_p"] and np.hypot(tr["_p"][str(t)][0] - p[0], tr["_p"][str(t)][1] - p[1]) < near for tr in tracks):
                continue
            path = _no_jumps(MT.follow(frame_y, lm, t, (float(p[0]), float(p[1])), a, b_ - 1, level=level), lm, t)
            seen.append(path)
            reds, deps, pss, offs = [], [], [], []
            for q, v in path.items():
                cand_ = [(np.hypot(pk[0] - v[0], pk[1] - v[1]), pk) for pk in lids_p.get(int(q), [])]
                cand_ = [c_ for c_ in cand_ if c_[0] < near]
                if cand_:
                    pk = min(cand_, key=lambda c_: c_[0])[1]             # (the nearest: the brow's spot beside it is another)
                    reds.append(pk[3])
                    deps.append(pk[2])
                    pss.append(pk[4])
                    offs.append((pk[0] - v[0], pk[1] - v[1]))
            if len(offs) >= 3:
                # (c008: the seed, the middle of what the finder kept on f17, lay 13 px above the pimple's middle; the path went with it and the
                # disk took the pimple at its edge) the path set on the spot: moved by the median of where the finder saw it off the path
                ox_, oy_ = (float(np.median([o[0] for o in offs])), float(np.median([o[1] for o in offs])))
                path = {q: [v[0] + ox_, v[1] + oy_] + list(v[2:]) for q, v in path.items()}
            sup = len(reds)
            share = len(path) / max(1, len(fts))
            # (12/21, WANNA GO c094: a pimple red on half the frames, 0.4 to 1.9 against the skin, median 1.0) a lid spot's redness is its upper
            # quartile over the frames it is seen on (LID_RED_Q); hair and brows are never red, on any frame
            red = float(np.percentile(reds, 100.0 * LID_RED_Q)) if reds else 0.0
            dep = float(np.median(deps)) if deps else 0.0
            ps = float(np.median(pss)) if pss else 0.0
            _, line = _darkness(frame_y, lm, {q: [v[0], v[1], 1.0] for q, v in path.items()})
            pts_ = sorted(int(q) for q in path)
            gap_ = max([y_ - x_ - 1 for x_, y_ in zip(pts_, pts_[1:])] or [0])
            ce_ = int(COVER_EDGE or 0)
            cover = bool(pts_) and pts_[0] <= fts[0] + ce_ and pts_[-1] >= fts[-1] - ce_ and gap_ <= ce_
            why = [w_ for w_, bad in (("support", sup < max(SUPPORT_MIN, LID_SUPPORT * len(fts))), ("red", red < LID_RED),
                                       ("depth", dep < LID_DEPTH), ("parse", ps < LID_PARSE), ("line", line > LID_LINE),
                                       ("cover", COVER_EDGE is not None and not cover)) if bad]
            rec = dict(pid=pid, seed=[int(t), round(p[0], 1), round(p[1], 1)], kind="lid", there=round(share, 3), support=sup, faces=len(fts),
                       red=round(red, 2), depth=round(dep, 1), parse=round(ps, 2), line=round(line, 2), span=[pts_[0], pts_[-1]] if pts_ else [], gap=gap_)
            if why:
                if len(dropped) < 60:
                    rec["why"] = why
                    dropped.append(rec)
                continue
            rec.update(_p={q: [v[0], v[1], 1.0] for q, v in path.items()}, frames=len(path), mole=False, choice=None)
            rec["seed"].append(round(float(sc), 3))
            tracks.append(rec)
            mine += 1


def _no_jumps(path: dict, lm, t0: int) -> dict:
    """The followed path cut where the place jumps: between two frames it lands more than JUMP face widths from both where the face's
    landmarks carry it (a similarity of the two frames' landmarks) and where its own last step carries it. Either guide is enough, so a
    cheek turning away from the landmarks' centre, or frames with no landmarks, keep the path; a jump to another place matches neither.
    The part with the frame it was found on is kept."""
    from . import marktrack as MT
    ts = sorted(int(q) for q in path)
    keep = {int(t0)}
    for side in (1, -1):
        prev, before, wf_last = int(t0), None, None
        back = path.get(str(int(t0) - side))
        if back is not None:  # the first step's own motion: the seed's step from the other side, carried on
            before = np.asarray(back[:2], np.float64)
        for t in (u for u in (ts if side > 0 else ts[::-1]) if (u - t0) * side > 0):
            if abs(t - prev) != 1:
                break
            La, Lb = lm(prev), lm(t)
            wf = _wf(Lb) or _wf(La) or wf_last or 300.0
            wf_last = wf
            p0 = np.asarray(path[str(prev)][:2], np.float64)
            guides = [p0]
            if La is not None and Lb is not None:
                M = MT._similarity(np.asarray(La, np.float64)[:, :2], np.asarray(Lb, np.float64)[:, :2])
                if M is not None:
                    guides.append(np.array([M[0, 0] * p0[0] + M[0, 1] * p0[1] + M[0, 2], M[1, 0] * p0[0] + M[1, 1] * p0[1] + M[1, 2]]))
            if before is not None:
                guides.append(2.0 * p0 - before)
            q = np.asarray(path[str(t)][:2], np.float64)
            if min(float(np.hypot(*(q - g))) for g in guides) > JUMP * wf:
                break
            keep.add(t)
            before, prev = p0, t
    return {q: v for q, v in path.items() if int(q) in keep}


def _nose_gap(lm, path: dict) -> float:
    """The least distance of the followed place from the nose (the hull of landmarks 27..35), in face widths (1.0 where no frame has the nose)."""
    best = 1.0
    for q, v in path.items():
        L = lm(int(q))
        if L is None or L.shape[0] < 36:
            continue
        wf = _wf(L)
        if wf <= 0:
            continue
        H = cv2.convexHull(np.ascontiguousarray(np.asarray(L[27:36, :2], np.float32)).reshape(-1, 1, 2))
        d = -cv2.pointPolygonTest(H, (float(v[0]), float(v[1])), True)
        best = min(best, max(0.0, d) / wf)
    return float(best)


def _darkness(frame_y, lm, path: dict):
    """(darkness, line): how much darker the followed place's centre is than the skin round it, per frame it is seen on (the median of the ring
    between r and 2r minus the mean within r/2) / that median, r = RADIUS/2 face widths; and how much longer than wide what is darker than that
    ring within 1.5 r is (the square root of its second moments' ratio). Medians over the frames (0 and 1 where it cannot be measured)."""
    out, lines = [], []
    for q, v in path.items():
        if (v[2] if len(v) > 2 else 1.0) < 0.5:
            continue
        Y = frame_y(int(q))
        L = lm(int(q))
        if Y is None:
            continue
        wf = _wf(L) if L is not None else 0.0
        if wf <= 0:
            continue
        r = max(2, int(round(RADIUS * 0.5 * wf)))
        x, y = int(round(v[0])), int(round(v[1]))
        H, W = Y.shape[:2]
        if not (2 * r <= x < W - 2 * r and 2 * r <= y < H - 2 * r):
            continue
        win = np.asarray(Y[y - 2 * r:y + 2 * r + 1, x - 2 * r:x + 2 * r + 1], np.float64)
        yy, xx = np.mgrid[-2 * r:2 * r + 1, -2 * r:2 * r + 1]
        d = np.hypot(xx, yy)
        ring = float(np.median(win[(d > r) & (d <= 2 * r)]))
        if ring <= 0:
            continue
        out.append((ring - float(win[d <= max(1.0, r * 0.5)].mean())) / ring)
        w_ = np.clip(ring - win, 0.0, None) * (d <= 1.5 * r)
        sw = float(w_.sum())
        if sw > 0:
            mx, my = float((w_ * xx).sum() / sw), float((w_ * yy).sum() / sw)
            cxx = float((w_ * (xx - mx) ** 2).sum() / sw)
            cyy = float((w_ * (yy - my) ** 2).sum() / sw)
            cxy = float((w_ * (xx - mx) * (yy - my)).sum() / sw)
            ev = np.linalg.eigvalsh(np.array([[cxx, cxy], [cxy, cyy]]))
            lines.append(float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))))
    return (float(np.median(out)) if out else 0.0), (float(np.median(lines)) if lines else 1.0)


def _lip_gap(lm, path: dict) -> float:
    """The least distance of the followed place from the lips' outline, in face widths (1.0 where no frame has the lips)."""
    best = 1.0
    for q, v in path.items():
        L = lm(int(q))
        if L is None or L.shape[0] < 60:
            continue
        wf = _wf(L)
        if wf <= 0:
            continue
        P = np.ascontiguousarray(np.asarray(L[48:60, :2], np.float32)).reshape(-1, 1, 2)
        d = -cv2.pointPolygonTest(P, (float(v[0]), float(v[1])), True)
        best = min(best, max(0.0, d) / wf)
    return float(best)


def keep_choices(old: Optional[dict], new: dict) -> dict:
    """The operator's choices of an earlier look carried to the same spots of a new one (same person, the seed's frame on both paths, within NEAR)."""
    if not old:
        return new
    for tr in new.get("tracks", []):
        q = str(tr["seed"][0])
        # (12/26) the same person's first; then by the place alone: since 12/25 a cut analysed again is looked through again, and a new analysis
        # may number the people otherwise. The choice ("이 잡티는 유지") is of a place in the picture, and went with the old number
        for same in (True, False):
            for o in old.get("tracks", []):
                if o.get("choice") is None or (int(o.get("pid", -1)) == int(tr["pid"])) != same:
                    continue
                if q in o.get("path", {}) and np.hypot(o["path"][q][0] - tr["path"][q][0], o["path"][q][1] - tr["path"][q][1]) < 24:
                    tr["choice"] = o["choice"]
                    break
            if tr.get("choice") is not None:
                break
    return new


def kept(tr: dict) -> bool:
    """A track left as it is: the operator's "keep", or the engine's own choice of a mole."""
    c = tr.get("choice")
    return c == "keep" or (c is None and bool(tr.get("mole")))


def removed(tr: dict) -> bool:
    c = tr.get("choice")
    return c == "remove" or (c is None and not tr.get("mole"))


def put_marks(cut, tracker, data: dict) -> list:
    """The tracks to be removed put on the cut's people as followed face marks; returns what to give back (restore())."""
    from . import engine as RE
    st = tracker.store
    back = []
    by_pid: Dict[int, list] = {}
    for tr in data.get("tracks", []):
        if removed(tr) or (MOLE_HOLD and kept(tr)):
            by_pid.setdefault(int(tr["pid"]), []).append(tr)
    for pid, trs in by_pid.items():
        try:
            pp = cut.params_for(pid)
            i0 = st.index(pid)
        except Exception:
            _up()
            continue
        old = list(getattr(pp, "face_marks", []) or [])
        add = []
        for tr in trs:
            fm = None
            for q in sorted(tr["path"], key=lambda q: abs(int(q) - int(tr["seed"][0]))):
                L = np.asarray(st.face[i0, int(q)], np.float64)
                wf = _wf(L)
                if wf <= 0:
                    continue
                fm = RE.face_mark_make(L, float(tr["path"][q][0]), float(tr["path"][q][1]), (LID_RADIUS if tr.get("kind") == "lid" else RADIUS) * wf,
                                       int(q), tr["id"])
                if fm is not None:
                    break
            if fm is None:
                continue
            fm["t0"], fm["t1"] = 0, -1
            fm["note"] = "auto"
            fm["path"] = {q: list(v) for q, v in tr["path"].items()}
            if tr.get("kind") == "lid":
                fm["lid"] = True            # (LID_AUTO: healed on the lid, where the skin masks are not)
            if not removed(tr):
                # (MOLE_HOLD) a mole, or a spot the operator keeps: held as it is on every frame it was followed on, however faint it is there
                # (a keep mark that turned off where the spot is faint let the blemish fill take it: ILLIT c040 f60..f72)
                fm["kind"] = "keep"
                fm["path"] = {q: [float(v[0]), float(v[1]), 1.0] for q, v in tr["path"].items()}
            add.append(fm)
        if add:
            back.append((pp, old))
            pp.face_marks = old + add
    return back


def restore(back: list) -> None:
    for pp, old in back:
        pp.face_marks = old
