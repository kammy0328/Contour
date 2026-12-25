"""Working with other programs open, and on computers with little memory (12/05).

Before this, how much a render did side by side was decided by the memory installed (core.perf), and the frames retouched at once by the
memory free at the start (perf.FrameGate, which also gives slots back and takes them away while it runs). What other programs took after
that, or a computer that cannot hold even one frame's work at the size chosen, ended in a MemoryError and the render failed (IWALY c004,
6 people with body effects: the 31 GB PC at 32 GB with other programs open, 11/27).

Here:
- level(): how short the computer is now, from the physical memory free: "ok", "tight" (TIGHT_GB), "low" (LOW_GB), "critical" (CRITICAL_GB).
- low mode (set_low): everything one at a time: the people of a frame, a person's masks, no frames made ahead, one frame retouched at once,
  the decoded-frame and playback caches small. The work and its result are the same (these only say how much goes side by side; the tests of
  prepare and render threads check that), only slower. core.perf reads it.
- squeeze(): what can be given back now: the caches made small, the cycle collector run. restore() gives the caches their size back.
- wait_for(): waits for memory to come free (another program closed), with a message, for a while; then goes on anyway.
- is_oom(e): an error that is the computer's memory running out (MemoryError, numpy's, OpenCV's "Insufficient memory").

The render (warp.render) uses them: at the start (low mode when one frame does not fit what is free), before each frame it reads
(critical: no new frame until the frames under way finish, then a wait), and around each frame (out of memory: squeeze, low mode, wait,
the same frame again, at most RETRIES times). The app (ui) runs watch() for the preview's caches.

DIAP_LOW_MEMORY=1 starts in low mode (a computer with 8 to 16 GB that is always short); DIAP_MEMGUARD=0 switches the waits and the retries off."""
from __future__ import annotations

import gc
import os
import sys
import threading
import time
from typing import Callable, Optional

TIGHT_GB = 4.0        # under this much free: nothing more side by side than needed (mask threads off, nothing made ahead)
LOW_GB = 2.0          # under this: the caches are made small (squeeze)
CRITICAL_GB = 1.0     # under this: no new frame is started until memory comes free or the frames under way finish
SQUEEZED_POOL_MB = 384      # the decoded frames' cache while squeezed (DEFAULT 1536)
SQUEEZED_PLAY_MB = 256      # the playback cache while squeezed (DEFAULT 1200)
LOW_START_GB = 2.5          # a render starts in low mode under this (+0.25 GB a person, +0.06 GB a megapixel) free; above it, fewer side by side
RETRIES = 2                 # a frame that ran out of memory is made again this many times (in low mode, after a wait)
WAIT_S = 90.0               # how long a render waits for memory to come free before it goes on anyway

_state = {"low": os.environ.get("DIAP_LOW_MEMORY", "") == "1", "why": "", "squeezed": False, "since": 0.0, "reduced": False}
WAIT_AGAIN_S = 10.0         # a later wait in the same render (memory stayed short: the render itself fills it; it goes on slower)
_lock = threading.Lock()


def on() -> bool:
    return os.environ.get("DIAP_MEMGUARD", "1") != "0"


def free_gb() -> float:
    from . import perf
    return perf.free_gb(max_age=0.25)


def level(free: Optional[float] = None) -> str:
    f = free_gb() if free is None else float(free)
    if f < 0:
        return "ok"                      # (not known)
    if f < CRITICAL_GB:
        return "critical"
    if f < LOW_GB:
        return "low"
    if f < TIGHT_GB:
        return "tight"
    return "ok"


def _setting() -> bool:
    try:
        from .settings import settings
        return bool(getattr(settings(), "low_memory", False))
    except Exception:
        return False


def low() -> bool:
    """Low mode: set for this render (set_low), asked for by the environment (DIAP_LOW_MEMORY=1) or by 설정 > 저메모리 모드."""
    return bool(_state["low"]) or _setting()


def reduced() -> bool:
    """(a render that started with less free than it would use at full width: j3039b/j3040b, 8 GB free went to 0.04 GB with 4 people side by
    side and 5 frames made ahead) nothing made ahead, at most REDUCED_PREP people side by side, a person's masks one after the other. Low mode
    is reduced too."""
    return bool(_state["reduced"]) or low()


REDUCED_PREP = 2


def set_reduced(v: bool) -> None:
    with _lock:
        _state["reduced"] = bool(v)


def why() -> str:
    if not _state["low"] and _setting():
        return "설정 > 저메모리 모드"
    return str(_state["why"])


def set_low(v: bool, reason: str = "") -> bool:
    """Low mode on or off; True when this changed it."""
    with _lock:
        if bool(_state["low"]) == bool(v):
            return False
        _state["low"] = bool(v)
        _state["why"] = reason if v else ""
        _state["since"] = time.monotonic()
    return True


def is_oom(e: BaseException) -> bool:
    if isinstance(e, MemoryError):
        return True
    s = str(e)
    n = type(e).__name__
    if n == "error" and ("Insufficient memory" in s or "Failed to allocate" in s or "out of memory" in s.lower()):
        return True                      # (OpenCV)
    if "bad_alloc" in s or "Unable to allocate" in s:
        return True
    return False


def is_passing(e: BaseException) -> bool:
    """An error that says nothing of the frame itself and may be gone a moment later: memory, or a frame of the original that could not be read."""
    if is_oom(e):
        return True
    return type(e).__name__ == "FrameError"


_strict = {"n": 0, "lenient": False, "missed": []}


def strict_begin() -> None:
    """(12/25) from here a passing error (is_passing) inside a stage is not swallowed by the stage (up): the frame is made again. A render's time."""
    with _lock:
        _strict["n"] += 1
        if _strict["n"] == 1:
            _strict["missed"] = []
            _strict["lenient"] = False


def strict_end() -> None:
    with _lock:
        _strict["n"] = max(0, _strict["n"] - 1)


def strict_off_for_good() -> None:
    """The retries are used up: stages go on without what failed, as outside a render; what was left out is counted (missed)."""
    with _lock:
        _strict["lenient"] = True


def missed() -> list:
    return list(_strict["missed"])


def up() -> None:
    """First line of a stage's `except Exception`: a passing error goes on up while a render is strict; else the stage deals with it as ever."""
    e = sys.exc_info()[1]
    if e is None or not _strict["n"] or not is_passing(e):
        return
    if not _strict["lenient"]:
        raise e
    with _lock:
        if len(_strict["missed"]) < 200:
            _strict["missed"].append(repr(e)[:160])


READ_WAITS = (0.2, 1.0, 3.0)      # seconds before a file that could not be read is read again


def lost(what: str, e: Optional[BaseException] = None) -> None:
    """A file a frame is made from could not be read (the disk or the network, after the tries of read_again). While a render is strict: FrameError,
    the frame is made again; with the retries used up, or outside a render: counted, and the caller goes on without it as it always did."""
    if not _strict["n"]:
        return
    if not _strict["lenient"]:
        from .frames import FrameError
        raise FrameError("%s: 읽지 못했습니다 (%s)" % (what, repr(e)[:160])) from e
    with _lock:
        if len(_strict["missed"]) < 200:
            _strict["missed"].append("%s: %s" % (what, repr(e)[:120]))


def read_again(fn: Callable[[], object], what: str = ""):
    """fn() (a read of a file of the analysis: a layer, a matte, a proxy), again after a wait when the disk or the network failed it (12/25: a
    project on the NAS answering late made a frame's layer empty for the whole render, or the face layer None, without a word). A file that
    is not there is not waited for. A file that reads but is not what it should be (cut short, damaged) is read again too: a read the network
    cut short looks the same; still so after the tries, its error goes to the caller as before. A read that fails to the end: lost(), then the
    error."""
    import zipfile
    import zlib
    last = None
    waits = READ_WAITS if _strict["n"] else READ_WAITS[:1]      # (outside a render: one more try, the window does not wait seconds)
    for k in range(len(waits) + 1):
        try:
            return fn()
        except FileNotFoundError:
            raise
        except (OSError, zipfile.BadZipFile, zlib.error, EOFError) as e:
            last = e
            if k < len(waits):
                time.sleep(waits[k])
    if isinstance(last, OSError):
        lost(what, last)
    raise last


def squeeze() -> float:
    """The caches made small and the cycle collector run: what this process can give back now. Returns the GB this process held less
    after it (0 when not known)."""
    from . import perf
    before = perf.process_gb()
    try:
        from .frames import pool
        p = pool()
        with _lock:
            if not _state["squeezed"]:
                _state["pool_limit"] = p.limit
        p.set_limit(min(p.limit, SQUEEZED_POOL_MB * 1024 * 1024))
    except Exception:
        pass
    try:
        from . import playcache as PC
        c = PC.cache()
        with _lock:
            if not _state["squeezed"]:
                _state["play_limit"] = c.limit
        c.set_limit(min(c.limit, SQUEEZED_PLAY_MB * 1024 * 1024))
    except Exception:
        pass
    with _lock:
        _state["squeezed"] = True
    gc.collect()
    after = perf.process_gb()
    return max(0.0, before - after) if (before >= 0 and after >= 0) else 0.0


def squeezed() -> bool:
    return bool(_state["squeezed"])


def restore() -> None:
    """The caches back to their size (after a render, or when memory has been plentiful again)."""
    with _lock:
        if not _state["squeezed"]:
            return
        _state["squeezed"] = False
        pl, cl = _state.pop("pool_limit", None), _state.pop("play_limit", None)
    try:
        from .frames import pool
        if pl:
            pool().set_limit(int(pl))
    except Exception:
        pass
    try:
        from . import playcache as PC
        if cl:
            PC.cache().set_limit(int(cl))
    except Exception:
        pass


def wait_for(need_gb: float, timeout: float = WAIT_S, tell: Optional[Callable[[str], None]] = None,
             cancel: Optional[Callable[[], bool]] = None, step: float = 1.0) -> bool:
    """Waits until need_gb of physical memory is free (True), at most timeout seconds (False: go on anyway), telling what it waits for every
    few seconds. Cancel ends the wait (False)."""
    if not on():
        return False
    t0 = time.monotonic()
    said = -1e9
    while True:
        f = free_gb()
        if f < 0 or f >= need_gb:
            return True
        now = time.monotonic()
        if now - t0 >= timeout or (cancel is not None and cancel()):
            return False
        if tell is not None and now - said >= 3.0:
            said = now
            left = int(round(timeout - (now - t0)))
            try:
                tell(f"메모리 부족 (남은 {max(0.0, f):.1f} GB): 다른 프로그램을 닫으면 바로 계속합니다 · {left}초 뒤 느린 방식으로 계속")
            except Exception:
                pass
        time.sleep(step)


class Watch:
    """The app's watcher (a thread): squeezes the caches when memory runs low, gives their size back after a while of plenty, and says so
    once each time (tell). Not during a render (the render looks after itself)."""

    def __init__(self, tell: Optional[Callable[[str], None]] = None, every: float = 2.0, calm_s: float = 60.0):
        self.tell, self.every, self.calm_s = tell, float(every), float(calm_s)
        self._stop = threading.Event()
        self._calm_since = None
        self.busy = lambda: False            # (set by the app: a render or an analysis runs)
        self.alive = lambda: True            # (set by the app: False once its window is gone; the watcher then ends)
        self._t = threading.Thread(target=self._run, name="diap-memwatch", daemon=True)

    def start(self) -> "Watch":
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def step(self) -> None:
        lv = level()
        if lv in ("low", "critical"):
            self._calm_since = None
            if not squeezed():
                squeeze()
                if self.tell is not None:
                    try:
                        self.tell(f"메모리가 부족해 (남은 {max(0.0, free_gb()):.1f} GB) 미리보기 캐시를 줄였습니다. 다른 프로그램을 닫으면 다시 늘립니다")
                    except Exception:
                        pass
        elif lv == "ok" and squeezed():
            now = time.monotonic()
            if self._calm_since is None:
                self._calm_since = now
            elif now - self._calm_since >= self.calm_s and not self.busy():
                restore()
                self._calm_since = None
        else:
            self._calm_since = None

    def _run(self) -> None:
        while not self._stop.wait(self.every):
            try:
                if not self.alive():
                    return
                self.step()
            except Exception:
                pass
