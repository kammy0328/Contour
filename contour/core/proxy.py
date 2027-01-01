"""Display-referred 8-bit proxy cache (memory-mapped) used by the viewer and all analysis."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from .colour import ColourManager, ViewSettings
from .media import FrameReader, MediaInfo, planes_to_rgb_float


def proxy_size(info: MediaInfo, long_side: int) -> Tuple[int, int]:
    w, h = info.width, info.height
    s = min(1.0, float(long_side) / max(w, h))
    pw = max(2, int(round(w * s / 2)) * 2)
    ph = max(2, int(round(h * s / 2)) * 2)
    return pw, ph


SHARED = "proxy_shared.json"       # in a timeline cut's cache: its frames are a stretch of the bake's proxy
SPACE_MARGIN = 1 << 30             # free space left on the drive after a proxy or matte is written


class DiskSpaceError(RuntimeError):
    pass


def ensure_space(path: Path, total: int, what: str) -> None:
    """Before a memory-mapped file of `total` bytes is made at `path`: enough room on its drive (a full drive halfway
    through writing a mapped file stops the app with an error deep in numpy)."""
    path = Path(path)
    have = 0
    try:
        if path.exists():
            have = path.stat().st_size
    except OSError:
        pass
    need = max(0, int(total) - have)
    if need <= 0:
        return
    try:
        free = shutil.disk_usage(path.parent if path.parent.exists() else path.anchor).free
    except OSError:
        return
    if free < need + SPACE_MARGIN:
        drive = path.anchor or str(path.parent)
        raise DiskSpaceError(
            f"{what}을(를) 만들 공간이 부족합니다 ({drive}): 필요 {need / 1e9:.1f}GB, 남은 공간 {free / 1e9:.1f}GB.\n"
            "프로젝트 관리에서 쓰지 않는 프로젝트의 '프록시 캐시 정리'로 공간을 비우거나, 설정에서 캐시 폴더를 "
            "공간이 넉넉한 드라이브로 바꾸세요.")


class _FrameFile:
    """The frames of a raw uint8 file read with plain reads, not a memory map (1.26.1). A page of a mapped file that
    cannot be read (a project on a network drive answering late or not at all while a proxy is built over it) is not
    an error Python can catch: Windows ends the process ('Windows fatal exception: page error', 11/26, the
    retouch preview reading a matte of a project on Y:). A failed read here raises OSError, which the callers handle.
    One handle, reads one at a time; dropping the object closes the file (a file in use cannot be replaced on Windows)."""

    def __init__(self, path, shape):
        import threading
        self.path = Path(path)
        self.shape = tuple(int(v) for v in shape)
        self.nbytes = int(np.prod(self.shape))
        self._f = None
        self._lock = threading.Lock()

    def read(self, i: int) -> np.ndarray:
        a = np.empty(self.shape, np.uint8)
        with self._lock:
            if self._f is None:
                self._f = open(self.path, "rb", buffering=0)
            self._f.seek(int(i) * self.nbytes)
            # (12/26) read to the frame's end: a read may give less than was asked for with more to come (a network drive); one call was made
            # and a short answer taken for a failed read, tried again by the callers after their waits
            v, n = memoryview(a).cast("B"), 0
            while n < self.nbytes:
                k = self._f.readinto(v[n:])
                if not k:
                    break
                n += k
        if n != self.nbytes:
            raise OSError(f"{self.path.name}: frame {i}: {n} of {self.nbytes} bytes")
        return a

    def close(self) -> None:
        with self._lock:
            f, self._f = self._f, None
        if f is not None:
            try:
                f.close()
            except OSError:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass



class _Rows:
    """Frame t of a FrameArray, read when a piece of it is asked for, and only the rows of the piece."""

    def __init__(self, arr: "FrameArray", t: int):
        self._arr, self._t = arr, arr._at(t)
        self.shape, self.dtype, self.ndim = arr.frame_shape, arr.dtype, len(arr.frame_shape)
        self._last = None               # (12/30) the rows read last: (y0, y1, rows)

    def __array__(self, dtype=None, copy=None):
        a = self._arr[self._t]
        return a if dtype is None else a.astype(dtype, copy=False)

    def __getitem__(self, k):
        r, rest = (k[0], k[1:]) if isinstance(k, tuple) else (k, ())
        if not isinstance(r, slice) or r.step not in (None, 1):
            return np.asarray(self)[k]
        y0, y1, _ = r.indices(self.shape[0])
        y1 = max(y0, y1)
        # (12/30, 1.39.2, the look for spots with its file on a NAS: 14,760 reads of 4.3 MB, 85 to 106 ms each, for 4,905 steps of following)
        # a piece within the rows read last is taken from them: a step reads the rows it searches, then looks at the spot's place in them, and
        # the next step takes its pattern from the same rows. What is given is a copy, as before
        c = self._last
        if c is not None and c[0] <= y0 and y1 <= c[1]:
            a = c[2][y0 - c[0]:y1 - c[0]]
        else:
            a = self._arr._read(self._t, y0, y1)
            self._last = (y0, y1, a)
        return np.array(a[(slice(None),) + rest] if rest else a)


# (12/30, 1.39.3, measured on the user's NAS, j3210e / j3213a) Making a new file at its whole length at once (truncate) took 3.6 s for 60 MB,
# 8.7 s for 125 MB, 32.5 s for 500 MB, 147 s for 2.27 GB: the server writes the whole length itself, 15 MB a second, marked sparse or not.
# The same length written from here as zeros took 0.5 s for 125 MB and 2.3 s for 500 MB. An analysis makes up to four stores a cut in the
# project's folder (matte, seglab, cloth, parts: a 252-frame cut at 960x540 is 125 MB each): 35 s of a cut's analysis went to this.
# A new file on a network drive is first tried with a short one (PRESIZE_PROBE_MB at once): where that takes longer than PRESIZE_SLOW_S the
# server is one of this kind, and files on that drive are written out as zeros; elsewhere (a local disk, a server that sets the length at
# once) as before. The same file of zeros either way. PRESIZE_PROBE_MB = None: always at once, as before
PRESIZE_PROBE_MB = 4
PRESIZE_SLOW_S = 0.10
PRESIZE_MIN_MB = 16             # (a file smaller than this is made at once whatever the drive: the probe would cost as much)
_presize_slow: dict = {}        # a network drive -> its probe's answer, once a run


def _drive_of(path: Path) -> str:
    p = str(path)
    if p.startswith("\\\\"):
        return "\\".join(p.split("\\")[:4]).lower()             # (\\\\server\\share)
    return os.path.splitdrive(p)[0].lower()


def _is_remote(path: Path) -> bool:
    """A network drive (Windows: a mapped letter or a \\\\server path). Elsewhere False: the length is set at once, as before."""
    if os.name != "nt":
        return False
    try:
        p = str(Path(path).resolve() if not str(path).startswith("\\\\") else path)
        if p.startswith("\\\\"):
            return True
        import ctypes
        root = os.path.splitdrive(p)[0] + "\\"
        return int(ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(root))) == 4          # DRIVE_REMOTE
    except Exception:
        return False


def _probe_slow(folder: Path) -> bool:
    """Does this drive's server take its time over a file's length? A file of PRESIZE_PROBE_MB made at once, timed, removed."""
    p = Path(folder) / (".presize_probe_%d_%d" % (os.getpid(), int(time.time() * 1000) % 100000))
    try:
        t = time.perf_counter()
        with open(p, "wb") as f:
            f.truncate(int(PRESIZE_PROBE_MB) << 20)
        return (time.perf_counter() - t) > float(PRESIZE_SLOW_S)
    except OSError:
        return False
    finally:
        try:
            p.unlink()
        except OSError:
            pass


def _new_zero_file(path: Path, total: int) -> None:
    """A new file `total` bytes long, all zeros (what open(path, "wb") and truncate(total) give)."""
    slow = False
    if PRESIZE_PROBE_MB and total >= (int(PRESIZE_MIN_MB) << 20):
        try:
            if _is_remote(path):
                key = _drive_of(Path(path))
                slow = _presize_slow.get(key)
                if slow is None:
                    slow = _presize_slow[key] = _probe_slow(Path(path).parent)
        except Exception:
            slow = False
    with open(path, "wb") as f:
        if not slow:
            f.truncate(total)
            return
        z = bytes(8 << 20)
        left = int(total)
        while left > 0:
            n = min(left, len(z))
            f.write(z if n == len(z) else z[:n])
            left -= n


class FrameArray:
    """An array of frames in a raw file, read and written with plain reads and writes: what np.memmap(path, dtype, mode, shape) gave (x[t],
    x[t, y0:y1, x0:x1], x[t] = ..., flush), without a memory map. 12/25: a render on the PC ended without a word three times (0xC0000006, the
    look for spots with its frames' brightness mapped in a file on the NAS); see _FrameFile. A read or write that fails is tried again on a new
    handle and then raises OSError, which can be handled. mode: "w+" a new file of zeros, "r+" the file there is, "r" the same to read only.
    What x[t] gives is a copy: a change to it is written by x[t] = ... only.
    presize (with "w+"): False = the new file is empty and grows as frames are written, in their order; a frame not written yet cannot be
    read (OSError). 12/30: making a file 2.27 GB long at once took 147 s on the NAS (the server writes the whole length, marked sparse or
    not), the same frames written into a file that grows 7 s. For a writer that fills every frame in order and reads none before."""

    def __init__(self, path, dtype=np.uint8, mode: str = "r+", shape=(), presize: bool = True):
        import threading
        self.path, self.dtype, self.mode = Path(path), np.dtype(dtype), mode
        self.shape = tuple(int(v) for v in shape)
        self.frame_shape = self.shape[1:]
        self.nbytes = int(np.prod(self.frame_shape, dtype=np.int64)) * self.dtype.itemsize
        self._lock = threading.RLock()                  # (writes one after the other; the handles' list)
        self._tl, self._all, self._gen = threading.local(), [], 0
        if mode == "w+":
            if presize:
                _new_zero_file(self.path, self.shape[0] * self.nbytes)
            else:
                open(self.path, "wb").close()
        elif self.path.stat().st_size < self.shape[0] * self.nbytes:
            raise ValueError(f"{self.path.name}: shorter than {self.shape[0]} frames")

    def __len__(self) -> int:
        return self.shape[0]

    def _at(self, t: int) -> int:
        t = int(t)
        if t < 0:
            t += self.shape[0]
        if not 0 <= t < self.shape[0]:
            raise IndexError(t)
        return t

    def _do(self, what):
        # (12/26) a handle a thread: the seeds of the look for spots are followed by four threads at once, each reading pieces of frames; with
        # one handle they read one after the other (a memory map, which this class replaced, let them read side by side)
        tl = self._tl
        for k in range(len(AGAIN) + 1):
            f = None
            try:
                f = getattr(tl, "f", None)
                if f is None or getattr(tl, "gen", -1) != self._gen:
                    f = open(self.path, "rb" if self.mode == "r" else "r+b", buffering=0)
                    with self._lock:
                        gen = self._gen
                        self._all.append(f)
                    tl.f, tl.gen = f, gen
                return what(f)
            except OSError:
                tl.f = None
                try:
                    if f is not None:
                        f.close()
                except OSError:
                    pass
                if k == len(AGAIN):
                    raise
                time.sleep(AGAIN[k])

    def _read(self, t: int, y0: int = 0, y1: Optional[int] = None) -> np.ndarray:
        """Frame t, or its rows y0..y1-1."""
        if y1 is None:
            shape, at, want = self.frame_shape, t * self.nbytes, self.nbytes
        else:
            row = self.nbytes // max(1, self.frame_shape[0])
            shape, at, want = (y1 - y0,) + self.frame_shape[1:], t * self.nbytes + y0 * row, (y1 - y0) * row
        a = np.empty(shape, self.dtype)
        if not want:
            return a
        v = memoryview(a).cast("B")

        def go(f):
            f.seek(at)
            n = 0
            while n < want:
                k = f.readinto(v[n:])
                if not k:
                    raise OSError(f"{self.path.name}: frame {t}: {n} of {want} bytes")
                n += k
        self._do(go)
        return a

    def frame(self, t: int) -> _Rows:
        """Frame t to look at pieces of: only the rows asked for are read."""
        return _Rows(self, t)

    def _write(self, t: int, a: np.ndarray) -> None:
        v = memoryview(np.ascontiguousarray(a)).cast("B")

        def go(f):
            f.seek(t * self.nbytes)
            n = 0
            while n < self.nbytes:
                n += f.write(v[n:]) or 0
        self._do(go)

    def __getitem__(self, k):
        t, rest = (k[0], k[1:]) if isinstance(k, tuple) else (k, ())
        if isinstance(t, slice):
            a = np.stack([self._read(i) for i in range(*t.indices(self.shape[0]))]) if len(range(*t.indices(self.shape[0]))) \
                else np.empty((0,) + self.frame_shape, self.dtype)
            return a[(slice(None),) + rest] if rest else a
        a = self._read(self._at(t))
        return a[rest] if rest else a

    def __setitem__(self, k, value) -> None:
        t, rest = (k[0], k[1:]) if isinstance(k, tuple) else (k, ())
        with self._lock:
            many = isinstance(t, slice)
            ts = list(range(*t.indices(self.shape[0]))) if many else [self._at(t)]
            if many and rest:
                # (12/26) a piece of each frame of a stretch (x[2:5, 10:20] = ...): the stretch read, set as an array is set, written back. No
                # caller does this (they write whole frames, one at a time); before, a value a frame raised ValueError here where np.memmap took it
                block = np.stack([self._read(i) for i in ts]) if ts else np.empty((0,) + self.frame_shape, self.dtype)
                block[(slice(None),) + rest] = value
                for j, i in enumerate(ts):
                    self._write(i, block[j])
                return
            each = many and np.ndim(value) >= len(self.shape)            # (a stretch of frames: one after the other)
            if each and len(value) not in (1, len(ts)):
                raise ValueError(f"{len(value)} frames for {len(ts)}")
            for j, i in enumerate(ts):
                v = value[j if len(value) > 1 else 0] if each else value
                if rest:
                    a = self._read(i)
                    a[rest] = v
                else:
                    a = np.empty(self.frame_shape, self.dtype)
                    a[...] = v
                self._write(i, a)

    def flush(self) -> None:
        pass                                # (written without a buffer: nothing waits to be flushed)

    def close(self) -> None:
        with self._lock:
            fs, self._all = self._all, []
            self._gen += 1                  # (a thread that reads after this opens the file anew)
        for f in fs:
            try:
                f.close()
            except OSError:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


AGAIN = (0.2, 1.0, 3.0)            # seconds before a read or write of FrameArray is tried again


class Proxy:
    """A whole cut decoded once into a file. Optional since 1.18: frames come from the original (frames.SourceFrames)
    when there is none; this file only makes repeated access faster."""
    kind = "proxy"

    def __init__(self, cache_dir: Path, info: MediaInfo, long_side: int = 1920, size: Optional[Tuple[int, int]] = None):
        self.dir = Path(cache_dir)
        self.info = info
        self.w, self.h = (int(size[0]), int(size[1])) if size else proxy_size(info, long_side)
        self.n = info.frames
        self.offset = 0                 # first frame of this cut inside the (shared) proxy file
        self.n_file = self.n            # frames in the proxy file
        self.meta_path = self.dir / "proxy_meta.json"
        shared = self._shared()
        if shared is not None:
            # a stretch of the edited timeline's bake: the bake's one proxy serves every shot
            self.path, self.meta_path = Path(shared["path"]), Path(shared["meta"])
            self.offset, self.n_file = int(shared["offset"]), int(shared["n"])
            self.w, self.h = int(shared["w"]), int(shared["h"])
        else:
            m = self.meta()
            if size is None and m.get("complete") and m.get("n") == self.n and m.get("w") and m.get("h"):
                # keep the size this cut's proxy was made at (the default may have changed since)
                self.w, self.h = int(m["w"]), int(m["h"])
            self.path = self.dir / f"proxy_{self.w}x{self.h}.u8"
        self.sx = self.w / info.width
        self.sy = self.h / info.height
        self._mm: Optional[_FrameFile] = None
        self._gray_cache: dict = {}

    def _shared(self) -> Optional[dict]:
        f = self.dir / SHARED
        if not f.exists():
            return None
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            m = json.loads(Path(d["meta"]).read_text(encoding="utf-8"))
        except Exception:
            return None
        if not (Path(d["path"]).exists() and m.get("complete")):
            return None
        if int(d["offset"]) + self.n > int(m.get("n", 0)):
            return None
        return dict(d, w=m["w"], h=m["h"], n=m["n"])

    # ------------------------------------------------------------------ state
    def meta(self) -> dict:
        if self.meta_path.exists():
            try:
                return json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _source_sig(self) -> str:
        try:
            st = os.stat(self.info.path if self.info.kind == "video" else self.info.seq_pattern % self.info.seq_start)
            return f"{st.st_size}:{int(st.st_mtime)}"
        except OSError:
            return ""

    def is_valid(self, view_key: str) -> bool:
        m = self.meta()
        return (self.has_frames() and m.get("view") == view_key
                and m.get("w") == self.w and m.get("h") == self.h and m.get("n") == self.n_file
                and m.get("sig") == self._source_sig())

    def has_frames(self) -> bool:
        """Every frame is in the file: a build that was cancelled, failed or decoded too few frames is not (its frames
        past that point are black). Used before analysis, render and export."""
        m = self.meta()
        if not (self.path.exists() and m.get("complete") and m.get("w") == self.w and m.get("h") == self.h
                and m.get("n") == self.n_file):
            return False
        if int(m.get("n_decoded", self.n_file) or 0) < self.n_file:
            return False                    # made by 1.15 or older from a file that ended early: a black tail
        try:
            return self.path.stat().st_size >= self.n_file * self.w * self.h * 3
        except OSError:
            return False

    @property
    def shared(self) -> bool:
        return self.n_file != self.n or self.offset != 0

    def open(self) -> None:
        if self._mm is None and self.path.exists():
            self._mm = _FrameFile(self.path, (self.h, self.w, 3))

    def close(self) -> None:
        self._mm = None
        self._gray_cache.clear()
        sc = self.__dict__.get("_src_crops")        # pieces of the original read for this cut (frames.SourceCrops)
        if sc is not None:
            sc.close()

    # ------------------------------------------------------------------ access
    def frame(self, i: int) -> np.ndarray:
        i = int(np.clip(i, 0, self.n - 1)) + self.offset
        err = None
        for k in range(3):
            self.open()
            mm = self._mm
            if mm is None:
                break
            try:
                return mm.read(i)
            except (OSError, ValueError) as e_:
                self._mm = None             # (a read that failed: a new handle, then black after three tries)
                err = e_
                time.sleep(0.05 * (k + 1))
        if err is not None:
            # (12/25) in a render: the frame again (memguard.lost), not its masks made from a black picture without a word
            from . import memguard as MG
            MG.lost("프록시 프레임 %d" % i, err)
        return np.zeros((self.h, self.w, 3), np.uint8)

    def gray(self, i: int) -> np.ndarray:
        g = self._gray_cache.get(i)
        if g is None:
            g = cv2.cvtColor(np.asarray(self.frame(i)), cv2.COLOR_RGB2GRAY)
            if len(self._gray_cache) > 64:
                self._gray_cache.pop(next(iter(self._gray_cache)))
            self._gray_cache[i] = g
        return g

    def to_proxy(self, xy: np.ndarray) -> np.ndarray:
        out = np.array(xy, dtype=np.float32, copy=True)
        out[..., 0] *= self.sx
        out[..., 1] *= self.sy
        return out

    def to_source(self, xy: np.ndarray) -> np.ndarray:
        out = np.array(xy, dtype=np.float32, copy=True)
        out[..., 0] /= self.sx
        out[..., 1] /= self.sy
        return out

    # ------------------------------------------------------------------ build
    def build(self, cm: ColourManager, vs: ViewSettings, progress: Optional[Callable[[float, str], None]] = None,
              cancel: Optional[Callable[[], bool]] = None) -> bool:
        if self.shared:
            # never rewrite the bake's shared proxy from one shot: build this shot its own
            try:
                (self.dir / SHARED).unlink()
            except OSError:
                pass
            self.offset, self.n_file = 0, self.n
            self.meta_path = self.dir / "proxy_meta.json"
            self.path = self.dir / f"proxy_{self.w}x{self.h}.u8"
        self.close()
        self.dir.mkdir(parents=True, exist_ok=True)
        ensure_space(self.path, self.n * self.h * self.w * 3, "프록시")
        mm = FrameArray(self.path, dtype=np.uint8, mode="w+", shape=(self.n, self.h, self.w, 3))
        pf = "gbrpf32le" if self.info.is_float else "rgb48le"
        meta = {"w": self.w, "h": self.h, "n": self.n, "view": vs.key(), "complete": False, "sig": self._source_sig(),
                "built": time.time()}
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")
        t0 = time.time()
        done = 0
        with FrameReader(self.info, 0, self.n, pf, size=(self.w, self.h)) as reader:
            for i, planes in enumerate(reader):
                if cancel and cancel():
                    del mm
                    return False
                rgb = planes_to_rgb_float(planes, reader.layout)
                mm[i] = cm.to_display_u8(rgb, vs)
                done = i + 1
                if progress and (i % 8 == 0 or i == self.n - 1):
                    el = time.time() - t0
                    fps = done / max(el, 1e-3)
                    progress(done / self.n, f"프록시 생성 {done}/{self.n} ({fps:.0f} fps)")
            err = reader.error_text
        mm.flush()
        del mm
        if done < self.n:
            # fewer frames than the file says: the rest of the proxy would be black (analysed as an empty picture,
            # shown as a black tail). Never marked complete; the cut cannot be used until the file is fixed.
            meta["n_decoded"] = done
            self.meta_path.write_text(json.dumps(meta), encoding="utf-8")
            if done == 0:
                raise RuntimeError("프레임을 디코딩하지 못했습니다. " + err[:300])
            raise RuntimeError(f"영상에서 {done}/{self.n} 프레임만 읽혔습니다. 파일이 잘렸거나 메타데이터의 프레임 수가 "
                               f"실제와 다릅니다. 원본을 다시 내보낸 뒤 불러오세요. {err[:200]}")
        meta["complete"] = True
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return True

    def thumbnail(self, i: int, width: int = 160) -> np.ndarray:
        f = np.asarray(self.frame(i))
        h = max(1, int(round(f.shape[0] * width / f.shape[1])))
        return cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA)


class MatteStore:
    """Per-frame combined person matte (uint8) at half proxy resolution.

    The same layout keeps the SAM 2 person labels (prefix 'seglab': 0 = nobody, else person id + 1)."""

    def __init__(self, cache_dir: Path, n: int, w: int, h: int, prefix: str = "matte"):
        self.n, self.w, self.h = n, w, h
        self.path = Path(cache_dir) / f"{prefix}_{w}x{h}.u8"
        self.live_path = self.path          # the file in use (path is the stage's while a new version is written)
        self.stage_removed = False          # the new version has no such file (remove() while staged)
        self._mm = None

    # ---- a whole new version written beside the one in use (1.22.3: a new analysis or a matte made again writes
    # here; the file in use stays as it is until track.matte_rev activates the new version, and for good when the
    # work is cancelled or fails)
    @property
    def stage_path(self) -> Path:
        return self.live_path.with_name(self.live_path.name + ".stage")

    @property
    def staged(self) -> bool:
        return self.path != self.live_path

    def begin_stage(self, copy: bool = True) -> None:
        """From here on this store reads and writes the stage: a copy of the file in use (copy=False, or no file
        yet: nothing until create() makes it)."""
        import shutil
        self._mm = None
        self.stage_removed = False
        try:
            self.stage_path.unlink()
        except OSError:
            pass
        live = self.live_path
        if copy and live.exists() and live.stat().st_size == self.n * self.w * self.h:
            ensure_space(self.stage_path, self.n * self.h * self.w, "인물 매트")
            shutil.copyfile(live, self.stage_path)
        self.path = self.stage_path

    def end_stage(self, drop: bool = True) -> None:
        """Back on the file in use. drop: the stage file is deleted (cancelled, failed, or already activated)."""
        self._mm = None
        if drop:
            try:
                self.stage_path.unlink()
            except OSError:
                pass
        self.path = self.live_path
        self.stage_removed = False

    def exists(self) -> bool:
        return self.path.exists() and self.path.stat().st_size == self.n * self.w * self.h

    def create(self) -> "FrameArray":
        self._mm = None
        ensure_space(self.path, self.n * self.h * self.w, "인물 매트")
        return FrameArray(self.path, dtype=np.uint8, mode="w+", shape=(self.n, self.h, self.w))

    def get(self, i: int) -> Optional[np.ndarray]:
        """Frame i, or None (no store, or it could not be read). The file's size is checked when it is opened, not on
        every frame (two requests per frame to a network drive)."""
        mm = self._mm
        if mm is None:
            if not self.exists():
                return None
            mm = self._mm = _FrameFile(self.path, (self.h, self.w))
        try:
            from . import memguard as MG
            # (12/25) read again when the disk or the network fails; in a render the frame is then made again, not made without the matte
            def rd():
                f_ = self._mm
                if f_ is None:
                    f_ = self._mm = _FrameFile(self.path, (self.h, self.w))
                try:
                    return f_.read(int(np.clip(i, 0, self.n - 1)))
                except (OSError, ValueError):
                    self._mm = None         # (a new handle for the next try)
                    raise
            return MG.read_again(rd, "%s 프레임 %d" % (self.path.name, i))
        except (OSError, ValueError) as e_:
            self._mm = None
            if type(e_).__name__ == "FrameError":
                raise
            return None

    def close(self):
        self._mm = None

    def open_rw(self) -> "FrameArray":
        """Write access to an existing store (creates it when missing)."""
        self._mm = None
        if not self.exists():
            return self.create()
        return FrameArray(self.path, dtype=np.uint8, mode="r+", shape=(self.n, self.h, self.w))

    def remove(self) -> None:
        self._mm = None
        if self.staged:
            self.stage_removed = True       # the file in use goes only when the new version is activated
        try:
            self.path.unlink()
        except OSError:
            pass

    # ---- rebuilt beside the one in use, swapped in only when complete (clothing masks, 1.22.1)
    @property
    def tmp_path(self) -> Path:
        return self.path.with_name(self.path.name + ".tmp")

    def open_tmp(self) -> "FrameArray":
        """A writable copy of the store (empty when there is none) next to it; the store in use is not touched."""
        import shutil
        ensure_space(self.tmp_path, self.n * self.h * self.w, "옷 영역")
        if self.exists():
            shutil.copyfile(self.path, self.tmp_path)
            return FrameArray(self.tmp_path, dtype=np.uint8, mode="r+", shape=(self.n, self.h, self.w))
        return FrameArray(self.tmp_path, dtype=np.uint8, mode="w+", shape=(self.n, self.h, self.w))

    def commit_tmp(self) -> None:
        """The finished copy replaces the store in use (retried while a reader on Windows still has it mapped)."""
        import os
        import time as _t
        for i in range(60):
            self._mm = None
            try:
                os.replace(self.tmp_path, self.path)
                return
            except PermissionError:
                if i == 59:
                    raise
                _t.sleep(0.05)

    def drop_tmp(self) -> None:
        try:
            self.tmp_path.unlink()
        except OSError:
            pass


def link_shared(cut_cache_dir: Path, bake_proxy: "Proxy", offset: int) -> None:
    """Points a timeline shot at the bake's proxy (frames offset .. offset + shot length)."""
    d = Path(cut_cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    if d.resolve() != Path(bake_proxy.dir).resolve():
        # a proxy of its own made while the shot was in another colour space: no longer used
        for f in list(d.glob("proxy_*.u8")) + [d / "proxy_meta.json"]:
            try:
                f.unlink()
            except OSError:
                pass
    (d / SHARED).write_text(json.dumps(dict(path=str(bake_proxy.path), meta=str(bake_proxy.meta_path),
                                            offset=int(offset))), encoding="utf-8")
