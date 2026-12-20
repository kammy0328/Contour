"""The render's analysis of each frame kept on disk, so a cut whose grade is replaced is rendered again with the retouch stage alone (11/28).

A render does two things to every frame: it prepares it (engine.prepare: the masks of every person, the flaws found, the values; made from the
analysis picture, the tracks and the values, and held steady over the frames round it) and then retouches the full picture with what was prepared
(engine.apply_planes) before the warp. Here what prepare gives is written to a folder, frame by frame (save_cut: the preparing alone, no picture
read, retouched or written), and a later render of the same cut with the same values takes it from there (Reader) instead of preparing the frame
again: only the retouch, the warp and the writing are left.

What is kept is the prepared frame as the render would have used it, every mask in its own type (float32 or float16) and to the bit: a box round its
non-zero part and zlib (_pack). So a render from the folder gives the file a render with prepare gives, as long as the analysis picture is the one
it was saved from. With a new grade the masks are those of the grade before; check_grade says how far the two grades' analysis pictures are apart
on the skin, for the caller to decide a cut must be prepared again.

A folder holds one range of one cut with one set of values: meta.json (the cut, the range, the values' signature, the code's tag) and t00000.pz ... A render takes from it
only when the cut, the range and the values are the same (Reader.open); anything else is prepared as ever. CONTOUR_PREP_CACHE (the root folder)
with CONTOUR_PREP_CACHE_MODE "read" switches the render's use on (warp.render); "write" has a render save what it prepares."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import threading
import zlib
from typing import Optional

import numpy as np

FORMAT = 1
LEVEL = 1                      # zlib level: the masks are smooth floats; level 1 is within a few percent of 6 and five times faster


class _Box:
    """A 2-D array kept as the box of its non-zero part, in its own dtype (to the bit)."""
    __slots__ = ("shape", "dtype", "y0", "x0", "a")

    def __init__(self, shape, dtype, y0, x0, a):
        self.shape, self.dtype, self.y0, self.x0, self.a = shape, dtype, y0, x0, a

    def __getstate__(self):
        return (self.shape, self.dtype, self.y0, self.x0, self.a)

    def __setstate__(self, st):
        self.shape, self.dtype, self.y0, self.x0, self.a = st


def _box(v):
    from . import engine as E
    if isinstance(v, E._PackedMask):
        return v                                   # already a box (float16, as the raw frames are kept): pickled as it is
    if not isinstance(v, np.ndarray) or v.ndim != 2:
        return v
    rows = np.flatnonzero(v.any(1))
    if rows.size == 0:
        return _Box(v.shape, v.dtype.str, 0, 0, np.zeros((0, 0), v.dtype))
    cols = np.flatnonzero(v.any(0))
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    return _Box(v.shape, v.dtype.str, y0, x0, np.ascontiguousarray(v[y0:y1, x0:x1]))


def _unbox(v):
    if isinstance(v, _Box):
        out = np.zeros(v.shape, np.dtype(v.dtype))
        if v.a.size:
            out[v.y0:v.y0 + v.a.shape[0], v.x0:v.x0 + v.a.shape[1]] = v.a
        return out
    return v


def _pickled(rf) -> bytes:
    """A prepared frame pickled now, its jobs' masks boxed (the frame itself is not changed; what is done to it afterwards is not in the bytes)."""
    import copy
    if rf is None:
        return pickle.dumps(None, protocol=5)
    r2 = copy.copy(rf)
    r2.jobs = []
    for j in rf.jobs:
        jj = copy.copy(j)
        jj.masks = {k: _box(v) for k, v in j.masks.items()}
        r2.jobs.append(jj)
    return pickle.dumps(r2, protocol=5)


def _pack(rf) -> bytes:
    return zlib.compress(_pickled(rf), LEVEL)


def _unpack(b: bytes):
    rf = pickle.loads(zlib.decompress(b))
    if rf is not None:
        for j in rf.jobs:
            j.masks = {k: _unbox(v) for k, v in j.masks.items()}
    return rf


def values_sig(cut) -> str:
    """What the prepared frames depend on besides the pictures and the tracks: every target's values (and the analysis' version)."""
    d = {str(p.id): cut.params_for(p.id).to_dict() for p in cut.targets()}
    d["__analysis__"] = getattr(cut, "analysis_version", 0)
    try:
        from . import engine as _EN
        if _EN.APPLIED:
            d["__const__"] = dict(_EN.APPLIED)       # (11/30) the project's / cut's constants the frames were prepared with
    except Exception:
        pass
    return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:16]


def folder(root: str, cut, a: int, b: int) -> str:
    """A range of a cut with its values (two versions of a cut with other values are two folders)."""
    return os.path.join(root, "%s_%d_%d_%s" % (str(cut.name).replace(os.sep, "_").replace("/", "_"), int(a), int(b), values_sig(cut)[:8]))


def _fpath(d: str, t: int) -> str:
    return os.path.join(d, "t%05d.pz" % int(t))


def _meta(cut, a, b, tag) -> dict:
    return dict(format=FORMAT, cut=str(cut.name), a=int(a), b=int(b), values=values_sig(cut), tag=str(tag or ""))


STAGE = ".writing"         # (12/07) a folder being written: <folder>.writing, put in the folder's place whole when every frame is there


class Writer:
    """Frames written by a thread of their own (packing and the disk off the caller's way); close() waits for them and writes meta.json last.

    (12/07) The frames go to <folder>.writing; only a complete set takes the folder's place (the one there before stays readable until then and
    is kept when this one fails, is cancelled or cannot be written). published(folder) is called after that (the cut's other folders cleared)."""

    def __init__(self, d: str, meta: dict, queue: int = 4, published=None):
        import queue as Q
        import shutil
        self.final = d
        d = d + STAGE
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)
        self.published = published
        self.extra = {}           # name -> bytes written beside the frames (look.npz)
        self.d, self.meta = d, meta
        self.q = Q.Queue(maxsize=max(1, queue))
        self.err = None
        self.lock = threading.Lock()
        self.seen = set()
        self.bytes = 0
        self.n = 0
        self.th = threading.Thread(target=self._run, daemon=True, name="prep-cache")
        self.th.start()

    def _run(self):
        while True:
            it = self.q.get()
            if it is None:
                return
            t, raw = it
            try:
                b = zlib.compress(raw, LEVEL)
                p = _fpath(self.d, t)
                with open(p + ".tmp", "wb") as f:
                    f.write(b)
                os.replace(p + ".tmp", p)
                self.bytes += len(b)
                self.n += 1
            except Exception as e:          # noqa: BLE001
                self.err = e

    def put(self, t: int, rf) -> None:
        """The frame as it is now (pickled here: the render goes on to retouch with it), written by the thread."""
        if self.err is not None:
            raise self.err
        with self.lock:
            if int(t) in self.seen:
                return
            self.seen.add(int(t))
        self.q.put((int(t), _pickled(rf)))

    def close(self, ok: bool = True) -> dict:
        import shutil
        self.q.put(None)
        self.th.join()
        want = self.meta.get("b", 0) - self.meta.get("a", 0)
        done = False
        try:
            if self.err is not None:
                raise self.err
            if ok and self.n == want:
                m = dict(self.meta, frames=self.n, bytes=self.bytes)
                tmp = os.path.join(self.d, "meta.json.tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(m, f, ensure_ascii=False, indent=1)
                os.replace(tmp, os.path.join(self.d, "meta.json"))
                old = self.final + ".old"
                shutil.rmtree(old, ignore_errors=True)
                if os.path.isdir(self.final):
                    os.replace(self.final, old)
                os.replace(self.d, self.final)
                shutil.rmtree(old, ignore_errors=True)
                done = True
                if self.published is not None:
                    try:
                        self.published(self.final)
                    except Exception:
                        pass
        finally:
            if not done:
                shutil.rmtree(self.d, ignore_errors=True)      # (the folder before, if any, stays as it was)
        return dict(frames=self.n, bytes=self.bytes, published=done)


def save_cut(cut, tracker, a: int, b: int, root: str, tag: str = "", progress=None, cancel=None) -> dict:
    """Prepare frames a..b-1 of an open cut as its render would (engine.prepare in order, the next frames' raw masks made ahead where the computer
    allows: retouch.rawahead) and write them to the cut's folder under root. Returns {frames, bytes, seconds, folder}."""
    import time
    from . import engine as E
    from . import rawahead as RA
    t0 = time.time()
    d = folder(root, cut, a, b)
    w = Writer(d, _meta(cut, a, b, tag))
    ra = RA.start_for_render(cut, tracker, a, b)
    ok = False
    try:
        for t in range(int(a), int(b)):
            if cancel and cancel():
                break
            rf = E.prepare(cut, tracker, t)
            w.put(t, rf)
            if progress:
                progress(t - a + 1, b - a)
        else:
            ok = True
    finally:
        if ra is not None:
            RA.stop_for_render(tracker)
        r = w.close(ok)
    r.update(seconds=round(time.time() - t0, 1), folder=d, complete=ok)
    return r


class Reader:
    """The prepared frames of a cut's range, read from its folder; open() gives None when the folder is not for this cut, range and values."""

    def __init__(self, d: str, meta: dict):
        self.d, self.meta = d, meta
        self.hit = 0
        self.miss = 0
        self.bad = []           # [(t, why)]: frames whose file could not be read

    @classmethod
    def open(cls, root: str, cut, a: int, b: int, tag: Optional[str] = None) -> "tuple[Optional[Reader], str]":
        d = folder(root, cut, a, b)
        try:
            with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
                m = json.load(f)
        except Exception:
            return None, "no saved analysis for this range"
        want = _meta(cut, a, b, tag if tag is not None else m.get("tag", ""))
        for k in ("format", "cut", "a", "b", "values", "tag"):
            if m.get(k) != want.get(k):
                return None, "saved analysis is not for this (%s)" % k
        if int(m.get("frames", -1)) != int(b) - int(a):
            return None, "saved analysis is not complete"
        return cls(d, m), ""

    def get(self, t: int):
        """(True, frame) from the folder, or (False, None) when this frame is not there or cannot be read (12/07: a cut short or damaged .pz
        stopped the whole render with a zlib error): the caller prepares it as ever. The damaged frames are told by bad / summary()."""
        try:
            with open(_fpath(self.d, t), "rb") as f:
                b = f.read()
        except OSError:
            self.miss += 1
            return False, None
        try:
            rf = _unpack(b)
            if rf is not None and not hasattr(rf, "jobs"):
                raise ValueError("not a prepared frame")
        except Exception as e:      # noqa: BLE001
            self.miss += 1
            self.bad.append((int(t), "%s: %s" % (e.__class__.__name__, str(e)[:80])))
            return False, None
        self.hit += 1
        return True, rf

    def summary(self) -> str:
        """One line for the render's warnings when frames of the folder could not be read; "" when none."""
        if not self.bad:
            return ""
        ts = sorted(t for t, _ in self.bad)
        return "저장된 분석 %d프레임이 손상되어 다시 분석함 (%s%s)" % (len(ts), ", ".join(str(t) for t in ts[:6]), " …" if len(ts) > 6 else "")


def mode() -> str:
    return (os.environ.get("CONTOUR_PREP_CACHE_MODE") or "").strip().lower() if os.environ.get("CONTOUR_PREP_CACHE") else ""


def reader_for_render(cut, a: int, b: int, warnings: Optional[list] = None) -> Optional[Reader]:
    """The render's reader when the environment asks for it (CONTOUR_PREP_CACHE, CONTOUR_PREP_CACHE_MODE read) and the folder fits."""
    if mode() != "read":
        return None
    why = ""
    for root in roots():                       # (several folders: "C:\\a;Y:\\b", the first that has this range)
        r, why = Reader.open(root, cut, a, b, os.environ.get("CONTOUR_PREP_CACHE_TAG"))
        if r is not None:
            return r
    if warnings is not None:
        warnings.append("저장된 분석을 쓰지 않음: " + why)
    return None


def roots() -> list:
    return [r for r in (os.environ.get("CONTOUR_PREP_CACHE") or "").split(";") if r.strip()]


def writer_for_render(cut, a: int, b: int, warnings: Optional[list] = None) -> Optional[Writer]:
    """(CONTOUR_PREP_CACHE_MODE write) the render saves each frame's analysis as it prepares it, so the cut can be rendered again on a new grade
    from it (a render that is cancelled or fails leaves a folder that is never read)."""
    if mode() != "write":
        return None
    try:
        root = roots()[0]
        if not _room(root):
            if warnings is not None:
                warnings.append("분석 저장 안 함: 디스크 공간 부족")
            return None
        return Writer(folder(root, cut, a, b), _meta(cut, a, b, os.environ.get("CONTOUR_PREP_CACHE_TAG", "")))
    except Exception as e:      # noqa: BLE001
        if warnings is not None:
            warnings.append("분석 저장 안 함: " + str(e)[:120])
        return None


MIN_FREE_GB = 20.0


def _room(root: str) -> bool:
    import shutil
    try:
        os.makedirs(root, exist_ok=True)
        return shutil.disk_usage(root).free / 2 ** 30 >= MIN_FREE_GB
    except OSError:
        return False


def check_grade(old_rgb: np.ndarray, new_rgb: np.ndarray, mask: Optional[np.ndarray]) -> dict:
    """How far two grades' analysis pictures (uint8 RGB, the same size) are apart where the retouch works (mask > 0.3; None: everywhere):
    mean and 99th percentile of the absolute difference per channel, in 8-bit levels."""
    a = old_rgb.astype(np.int16)
    b = new_rgb.astype(np.int16)
    d = np.abs(a - b).max(-1)
    if mask is not None:
        m = mask > 0.3
        if m.shape != d.shape:
            import cv2
            m = cv2.resize(mask.astype(np.float32), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.3
        v = d[m]
    else:
        v = d.ravel()
    if v.size == 0:
        return dict(n=0, mean=0.0, p99=0.0)
    return dict(n=int(v.size), mean=float(v.mean()), p99=float(np.percentile(v, 99)))


# ---------------------------------------------------------------------------------------------------- (1.28) the app: 설정 > 렌더할 때 분석 저장

COLOR_MAX = 8.0        # mean change of the picture (8-bit levels, the 3 frames looked at) past which a saved analysis is not used: a new grade much
                       # brighter or of other colours would have the masks (the skin's colour model among them) of another picture
SHAPE_MIN = 0.6        # outline correlation of each frame looked at (the same shot graded or cleaned: 0.88 ~ 0.99; another shot: about 0)
LOOK_WH = (320, 180)
FLAT = 1e-3             # mean square of a frame's outline under which it has none
DARK = 6.0              # 8-bit levels: a frame darker than this on average is black (its outline is its noise, normalised)


def _flat(outline, pic) -> bool:
    return float(np.mean(outline * outline)) < FLAT or float(np.asarray(pic, np.float32).mean()) < DARK


SIG_SKIP_DIRS = ("prep_cache", "qa", "renders", "logs", "autospots_prep")    # (12/20 autospots_prep: the frames the look for spots kept for the render, removed after it)
SIG_SKIP_FILES = ("prescan.json", "batch_result.json", "matte_undo.npz")


def _cut_files(folder) -> list:
    """(12/07) Every file of the cut's folder an analysis or an edit writes and the prepared frames may be made from: tracks, identities, the
    person mattes and their revisions, the face layer, the part layer (cache/parts: a file a frame and its state.json, the model that made it
    among them), the clothing and segmentation, the cut's spots. Name, size and time (mapped .u8 files: name and size, their time moves late on
    Windows; what is written into them goes with a meta file written whole). Before, five files only: a part layer made again with another model
    left the saved frames in use."""
    out = []
    root = str(folder)
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(d for d in dn if d not in SIG_SKIP_DIRS and not d.startswith(("proxy", "autospots_prep")) and not d.endswith((STAGE, ".old")))
        rel_ = os.path.relpath(dp, root)
        for n in sorted(fn):
            ext = os.path.splitext(n)[1].lower()
            if ext not in (".json", ".npz", ".u8", ".npy") or n in SIG_SKIP_FILES or ".tmp" in n or ".part." in n or n.startswith("proxy"):
                continue
            try:
                st = os.stat(os.path.join(dp, n))
            except OSError:
                continue
            r = n if rel_ == "." else rel_.replace(os.sep, "/") + "/" + n
            out.append("%s:%d" % (r, st.st_size) if ext == ".u8" else "%s:%d:%d" % (r, st.st_size, st.st_mtime_ns))
    return out


def source_sig(cut) -> str:
    """What the cut's frames are read from: the file (path, size, time), where the cut starts in it and its frames."""
    info = getattr(cut, "info", None)
    p = str(getattr(info, "path", "") or "")
    try:
        st = os.stat(p)
        f = "%d:%d" % (st.st_size, st.st_mtime_ns)
    except OSError:
        f = "-"
    d = [p, f, getattr(info, "offset", 0), getattr(info, "frames", 0), getattr(info, "width", 0), getattr(info, "height", 0)]
    return hashlib.sha1(json.dumps(d, default=str).encode("utf-8")).hexdigest()[:16]


def analysis_sig(project, cut) -> str:
    """What else the prepared frames depend on: the cut's analysis files (_cut_files), the settings that choose the models, the colours and the
    analysis picture's size (playcache.SETTING_KEYS, the part model), the model packages in use, and where the cut lies in its source. (A source
    file replaced by a graded copy keeps the key: for_project_render compares the pictures then.)"""
    parts = [str(getattr(cut, "analysis_version", 0))]
    try:
        parts += _cut_files(project.cut_dir(cut))
    except Exception:
        parts.append("?")
    try:
        from ..core import playcache as PLC
        from ..core.settings import settings
        parts.append(repr(PLC.setting_values()))
        parts.append("part_model=%s" % getattr(settings(), "part_model", ""))
        parts.append(repr(PLC._model_versions()))
    except Exception:
        parts.append("settings?")
    info = getattr(cut, "info", None)          # (where the cut starts in its source and its size; the file itself: source_sig, for_project_render)
    parts.append("src=%s:%s:%s:%s" % (getattr(info, "offset", 0), getattr(info, "frames", 0), getattr(info, "width", 0), getattr(info, "height", 0)))
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


ALGO = 1                # (12/07) the saved frames' own version: raised by hand only when what prepare makes changes and the code below misses it


def engine_sig() -> str:
    """(12/07) The code the prepared frames are made by (contour/retouch, contour/track: every .py, by content) and ALGO / FORMAT. An app update
    that leaves them as they were (the window, the render's writing, the warp) keeps the saved analyses; before, any new version dropped them."""
    if _ENGINE_SIG[0] is None:
        h = hashlib.sha1(("%d|%d" % (FORMAT, ALGO)).encode())
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for sub in ("retouch", "track"):
            dd = os.path.join(base, sub)
            for n in sorted(os.listdir(dd)):
                if n.endswith(".py"):
                    h.update(n.encode())
                    with open(os.path.join(dd, n), "rb") as f:
                        h.update(f.read())
        _ENGINE_SIG[0] = h.hexdigest()[:16]
    return _ENGINE_SIG[0]


_ENGINE_SIG = [None]


def work_sig(cut) -> str:
    """The cut's work that the prepared frames depend on and the values' signature does not hold: who the people are (role, still, held), the
    joints set by hand and their locks, the protect settings, the colour space and LUT, the mode."""
    def plain(v):
        if hasattr(v, "to_dict"):
            return plain(v.to_dict())
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        return str(v)
    d = dict(persons=[[p.id, getattr(p, "role", ""), bool(getattr(p, "still", False)), getattr(p, "hold", "")] for p in getattr(cut, "persons", [])])
    for k in ("joint_keys", "locked", "confirmed", "hidden", "protect", "input_cs", "lut_path", "mode", "removed", "edit_points"):
        d[k] = plain(getattr(cut, k, None))
    return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:16]


def _app_version() -> str:
    try:
        from ..core.settings import APP_VERSION
        return str(APP_VERSION)
    except Exception:
        return ""


def look(info, a: int, b: int):
    """Three frames of the cut's source (first, middle, last of the range) small: their outlines (edges whatever the colours) and the pictures."""
    from ..core import media as MD
    from ..core import replace as RPL
    outs, pics = [], []
    n = max(1, int(b) - int(a))
    for t in sorted({int(a), int(a) + n // 2, int(a) + n - 1}):
        rd = MD.FrameReader(info, t, 1, "rgb24", size=LOOK_WH, prefetch=0)
        try:
            pl = rd.read()
        finally:
            rd.close()
        if pl is None:
            return None
        rgb = np.asarray(pl[0] if isinstance(pl, (list, tuple)) else pl)
        if rgb.ndim == 1:
            rgb = rgb.reshape(LOOK_WH[1], LOOK_WH[0], 3)
        rgb = rgb.reshape(LOOK_WH[1], LOOK_WH[0], 3).astype(np.uint8)
        outs.append(RPL._outline(rgb.astype(np.float32) / 255.0).ravel().astype(np.float32))
        pics.append(rgb)
    return np.stack(outs), np.stack(pics)


def same_picture(saved, now) -> "tuple[bool, str]":
    """Whether the source the analysis was saved from and the cut's source now are the same shot with colours close enough."""
    if saved is None or now is None or saved[0].shape != now[0].shape:
        return False, "화면을 비교할 수 없음"
    # (12/07) a frame with no outline in either (black, a flat fill) has nothing to correlate: its colours decide (before: 0, "another shot")
    shape = [1.0 if _flat(x, p) and _flat(y, q) else float(np.mean(x * y)) for x, y, p, q in zip(saved[0], now[0], saved[1], now[1])]
    col = float(np.abs(saved[1].astype(np.float32) - now[1].astype(np.float32)).mean())
    if min(shape) < SHAPE_MIN:
        return False, "다른 화면 (윤곽 일치 %.2f)" % min(shape)
    if col > COLOR_MAX:
        return False, "색이 많이 바뀜 (평균 %.1f레벨)" % col
    return True, "윤곽 일치 %.2f, 색 차이 %.1f레벨" % (min(shape), col)


def _drop_others(root: str, keep: str) -> None:
    """The cut's own prep_cache holds one saved analysis: the folders of other values or ranges (each 10~25 MB a frame) go when a new one is
    written. Only folders this module made (t*.pz, meta.json, look.npz) under the cut's prep_cache."""
    import shutil
    try:
        for nm in os.listdir(root):
            d = os.path.join(root, nm)
            if os.path.isdir(d) and os.path.normcase(os.path.abspath(d)) != os.path.normcase(os.path.abspath(keep)):
                if all(f.endswith((".pz", ".tmp")) or f in ("meta.json", "look.npz") for f in os.listdir(d)):
                    shutil.rmtree(d, ignore_errors=True)
    except OSError:
        pass


def for_project_render(project, cut, a: int, b: int, warnings: Optional[list] = None):
    """(설정 > 렌더할 때 분석 저장) the render's (reader, writer) in the cut's folder: a reader when a saved analysis fits (cut, range, values,
    analysis, the same shot with close colours), else a writer that saves this render's. (None, None) when the setting is off or the environment
    decides (CONTOUR_PREP_CACHE)."""
    if mode() or project is None:
        return None, None
    try:
        from ..core.settings import settings
        if not bool(getattr(settings(), "keep_analysis", False)):
            return None, None
        root = str(project.cut_dir(cut) / "prep_cache")
        sig = analysis_sig(project, cut)
        src = source_sig(cut)
        # (what else the saved frames are for: the analysis files and settings, the cut's work, the engine's code that prepared them, the source)
        more = dict(analysis=sig, work=work_sig(cut), engine=engine_sig(), app=_app_version(), source=src)
        r, why = Reader.open(root, cut, a, b)
        if r is not None:
            if r.meta.get("analysis") != sig:
                why = "분석이 바뀜"
            elif r.meta.get("work") != more["work"]:
                why = "인물 설정이나 보호 설정이 바뀜"
            elif r.meta.get("engine") != more["engine"]:
                why = "보정 엔진이 바뀜" if r.meta.get("engine") else "앱 버전이 바뀜"
            elif r.meta.get("source") == src:
                return r, None                         # (the very file it was saved from: nothing to compare)
            else:
                try:
                    z = np.load(os.path.join(r.d, "look.npz"))
                    saved = (z["outline"], z["pic"])
                except Exception:
                    saved = None
                ok, why = same_picture(saved, look(cut.info, a, b))
                if ok:
                    return r, None
            if warnings is not None:
                warnings.append("저장된 분석을 쓰지 않고 다시 분석: " + why)
        if not _room(root):
            if warnings is not None:
                warnings.append("분석 저장 안 함: 디스크 공간 부족")
            return None, None
        d = folder(root, cut, a, b)
        w = Writer(d, dict(_meta(cut, a, b, ""), **more), published=lambda d_: _drop_others(root, d_))
        lk = look(cut.info, a, b)
        if lk is not None:
            np.savez(os.path.join(w.d, "look.npz"), outline=lk[0], pic=lk[1])
        return None, w
    except Exception as e:      # noqa: BLE001  (the render goes on as ever)
        if warnings is not None:
            warnings.append("분석 저장 안 함: " + str(e)[:120])
        return None, None
