"""A render in a process of its own (12/07, 렌더 설정 격리).

The engine's constants (a project's and a cut's own, engine.use_consts), ffmpeg's threads, the memory guard's low mode and the
caches' sizes are the process's: a render made in the app's own process read the constants of whatever cut the viewer opened
while it ran (a cut whose SKIN_CHROMA is 0 rendered with the viewer's 0.3 and 0.9 by turns), and put back at its end what was
there at its start over the cut opened meanwhile. Here each queue item is rendered by a child process that loads the saved
project and settles everything of the job at its start: the cut's constants, range, people and keys, the models, the colour
pipeline and the output. What is changed in the app meanwhile goes to the next job.

    python -m contour.batch render <spec.json>      (a packed app: <app> --worker batch render <spec.json>)

spec: {"kind": "cut" | "timeline", "project": path, "cut": id, "output": OutputSettings dict, "export": TimelineExport dict,
"qa": bool, "preview_dir": folder, "cancel_file": path, "alive_file": path}. The child writes lines `@@DIAP <json>` on stdout:
{"p": 0..1, "m": message}, {"preview": frame, "file": .npy}, and at the end {"done": report} or {"fail": text, "cancelled": bool}.
The cancel file appearing cancels it, and so does the app's alive file not touched for ALIVE_LOST seconds (the app gone). (Not its
stdin: on Windows a thread waiting on a pipe holds the handle, and every ffmpeg the render starts, which inherits it, waited for it.)
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import fields
from pathlib import Path
from typing import Callable, Optional

TAG = "@@DIAP "
CANCEL_WAIT = 60.0          # s: a child told to cancel that has not ended by then is ended
ALIVE_EVERY = 2.0           # s: the app touches its alive file this often
ALIVE_LOST = 60.0           # s: the child takes the app for gone when the file is older
IN_PROCESS_ENV = "DIAP_RENDER_INPROC"     # "1": queue items are rendered in the app's own process as before 12/07


def wanted() -> bool:
    """The queue renders in a child process unless DIAP_RENDER_INPROC=1 or the setting render_in_process is on."""
    if os.environ.get(IN_PROCESS_ENV, "") == "1":
        return False
    try:
        from ..core.settings import settings
        return not bool(getattr(settings(), "render_in_process", False))
    except Exception:
        return True


# ------------------------------------------------------------------------------------------------ the job itself (either process)
def run_job(spec: dict, progress: Callable, cancelled: Callable[[], bool], preview: Optional[Callable] = None):
    """What a queue item does: the cut's render and its check (core.renderqa), or the timeline's export."""
    from ..core.project import OutputSettings, Project
    prj = Project.load(spec["project"])
    if spec.get("kind") == "timeline":
        from .tlrender import TimelineExport, render_timeline
        return render_timeline(prj, TimelineExport.from_dict(spec["export"]), progress, cancelled)
    from ..track.analyze import CutTracker
    from .render import render_cut
    from ..core.frames import frames_for, source_present
    cut = prj.cut(spec["cut"])
    if cut is None:
        raise RuntimeError("프로젝트에서 컷을 찾을 수 없습니다.")
    if not source_present(cut.info):
        raise RuntimeError("원본 파일을 찾을 수 없습니다: " + str(cut.source or cut.info.path))
    px = frames_for(prj, cut)              # the masks' frames: its proxy, else the original
    try:
        tr = CutTracker(prj, cut, px)
        out = OutputSettings.from_dict(spec["output"])
        rep_ = render_cut(prj, cut, tr, out, progress, cancelled, preview=preview)
        # (1.27.1) the rendered file checked right after (core.renderqa): the frames, every face's retouch frame by frame, what blinks
        if not rep_.cancelled and rep_.out_path and spec.get("qa"):
            t_q = time.time()
            try:
                from ..core import renderqa as RQ
                a_, b_ = cut.work_range
                rep_.qa = RQ.check(prj, cut, tr, rep_.out_path, a_, b_, progress, cancelled)
            except Exception as e:
                rep_.qa = dict(ok=False, problems=[f"검수를 하지 못했습니다 ({e.__class__.__name__})"])
            try:
                rep_.stages["qa"] = dict(seconds=round(time.time() - t_q, 2), count=1)
            except Exception:
                pass
        return rep_
    finally:
        try:
            px.close()
        except Exception:
            pass


def _report_dict(rep) -> dict:
    d = {}
    for k, v in vars(rep).items():
        try:
            json.dumps(v)
            d[k] = v
        except Exception:
            d[k] = str(v)
    d["__type__"] = type(rep).__name__
    return d


def report_from(d: dict):
    """The child's report again as the class the queue knows (RenderReport / TimelineReport); what else it carried as attributes."""
    from .render import RenderReport
    from .tlrender import TimelineReport
    cls = TimelineReport if d.get("__type__") == "TimelineReport" else RenderReport
    names = {f.name for f in fields(cls)}
    rep = cls(**{k: v for k, v in d.items() if k in names})
    for k, v in d.items():
        if k not in names and k != "__type__":
            setattr(rep, k, v)
    return rep


# ------------------------------------------------------------------------------------------------ the child
T_START = time.time()


def _memory() -> dict:
    """The process' peak and current memory in MB (Windows: the working set; elsewhere: resident set), and the GPU's memory in use when nvidia-smi
    answers."""
    out = {}
    try:
        import psutil
        mi = psutil.Process().memory_info()
        out["rss_mb"] = int(mi.rss / 2 ** 20)
        pk = getattr(mi, "peak_wset", None)
        if pk:
            out["peak_mb"] = int(pk / 2 ** 20)
    except Exception:
        pass
    if "peak_mb" not in out and sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL("kernel32")
            psapi = ctypes.WinDLL("psapi")
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                out["peak_mb"] = int(c.PeakWorkingSetSize / 2 ** 20)
                out["rss_mb"] = int(c.WorkingSetSize / 2 ** 20)
        except Exception:
            pass
    if "peak_mb" not in out:
        try:
            import resource
            out["peak_mb"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        except Exception:
            pass
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                           creationflags=0x08000000 if sys.platform == "win32" else 0)
        if r.returncode == 0 and r.stdout.strip():
            out["gpu_used_mb"] = int(r.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return out


def child_main(spec_path: str) -> int:
    out = sys.stdout
    sys.stdout = sys.stderr                 # whatever else prints does not mix into the lines the app reads
    lock = threading.Lock()

    def send(d):
        with lock:
            try:
                out.write(TAG + json.dumps(d, ensure_ascii=False) + "\n")
                out.flush()
            except Exception:
                pass
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    stop = threading.Event()
    cf, af = spec.get("cancel_file") or "", spec.get("alive_file") or ""

    def watch():
        while not stop.is_set():
            try:
                if cf and os.path.exists(cf):
                    stop.set()
                elif af and time.time() - os.path.getmtime(af) > ALIVE_LOST:
                    stop.set()                  # the app is gone: nobody wants the file
            except OSError:
                if af:
                    stop.set()
            time.sleep(0.25)
    threading.Thread(target=watch, daemon=True, name="renderworker-watch").start()
    try:
        for k, v in (spec.get("env") or {}).items():
            os.environ[str(k)] = str(v)
        if spec.get("settings"):
            # (measurements) settings for this job only, never saved
            from ..core.settings import settings as _st, AppSettings as _AS
            _AS.save = lambda self: None
            for k, v in spec["settings"].items():
                setattr(_st(), str(k), v)
        from ..core import media as M
        from ..core.colour import manager
        M.configure_ffmpeg()
        manager()
        hook = spec.get("setup")             # (tests) "module:function" run before the job
        if hook:
            import importlib
            mn, _, fn = hook.partition(":")
            getattr(importlib.import_module(mn), fn or "setup")()
    except Exception:
        traceback.print_exc()
    last = [0.0]

    def progress(f, m=""):
        now = time.time()
        if m or now - last[0] > 0.2:
            last[0] = now
            send({"p": float(f), "m": str(m or "")})
    pdir = spec.get("preview_dir") or ""
    pn = [0]

    def preview(t, rgb):
        if not pdir:
            return
        try:
            import numpy as np
            pn[0] += 1
            f = os.path.join(pdir, "p%06d.npy" % pn[0])
            np.save(f, np.ascontiguousarray(rgb))
            send({"preview": int(t), "file": f})
        except Exception:
            pass
    try:
        t_job = time.time()
        rep = run_job(spec, progress, stop.is_set, preview)
        try:
            # (12/07, 지시서 §4-4) the child's start (imports, settings) and its memory at the end
            st_ = getattr(rep, "stages", None)
            if isinstance(st_, dict):
                st_["start"] = dict(seconds=round(t_job - T_START, 2), count=1)
            rep.memory = _memory()
        except Exception:
            pass
        send({"done": _report_dict(rep)})
        code = 0
    except Exception as e:
        from ..track.analyze import Cancelled
        send({"fail": f"{e}\n\n{traceback.format_exc()}", "cancelled": bool(isinstance(e, Cancelled) or stop.is_set())})
        code = 1
    # (12/07) the process ends here: threads of a cancelled render still on a frame are not waited for (their work is thrown away)
    try:
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(code)


# ------------------------------------------------------------------------------------------------ the app's side

def _command(spec_path: str):
    """(program, arguments). From source or the Windows install the child is told where this code is (-c with the folder put first on its
    path): an embedded Python (a ._pth file) takes neither PYTHONPATH nor the working folder, and would load whatever contour it lists."""
    try:
        from ..ui.batchrun import worker_command
        exe, args = worker_command(["render", spec_path])
    except Exception:
        exe, args = sys.executable, ["-m", "contour.batch", "render", spec_path]
    if args[:2] == ["-m", "contour.batch"]:
        root = str(Path(__file__).resolve().parents[2])
        code = "import sys; sys.path.insert(0, %r); from contour.batch import main; sys.exit(main(sys.argv[1:]))" % root
        args = ["-c", code, "render", spec_path]
    return exe, args


def _child_env() -> dict:
    """The app's environment, less what its viewer's cut put there: CONTOUR_ENGINE_CONST holds the viewer's cut's constants
    (engine.use_consts); the child is given only what the app was started with (engine.ENV_CONSTS) and sets its own cut's."""
    env = dict(os.environ)
    try:
        from ..retouch import engine as RE
        if RE.ENV_CONSTS:
            env["CONTOUR_ENGINE_CONST"] = json.dumps(RE.ENV_CONSTS)
        else:
            env.pop("CONTOUR_ENGINE_CONST", None)
    except Exception:
        env.pop("CONTOUR_ENGINE_CONST", None)
    env["PYTHONUNBUFFERED"] = "1"
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def run(spec: dict, progress: Callable, cancelled: Callable[[], bool], preview: Optional[Callable] = None, log_dir: Optional[str] = None):
    """The job in a child process; returns its report, raises Cancelled / RuntimeError as the job did."""
    from ..core.settings import scratch_root
    tmp = tempfile.mkdtemp(prefix="diap_render_", dir=scratch_root())        # (1.39.2: under the cache folder when one is set)
    spec = dict(spec)
    spec["preview_dir"] = tmp if preview is not None else ""
    spec["cancel_file"] = os.path.join(tmp, "cancel")
    spec["alive_file"] = os.path.join(tmp, "alive")
    Path(spec["alive_file"]).touch()
    sp = os.path.join(tmp, "spec.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False)
    exe, args = _command(sp)
    if log_dir is None:
        try:
            from ..core import logs
            log_dir = str(logs.folder())
        except Exception:
            log_dir = tmp
    os.makedirs(log_dir, exist_ok=True)
    errf = open(os.path.join(log_dir, "render_worker.log"), "a", encoding="utf-8", errors="replace")
    errf.write("\n==== %s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), json.dumps({k: spec.get(k) for k in ("kind", "project", "cut")}, ensure_ascii=False)))
    errf.flush()
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = 0x08000000           # CREATE_NO_WINDOW
    p = subprocess.Popen([exe] + list(args), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errf, env=_child_env(),
                         cwd=str(Path(__file__).resolve().parents[2]), **kw)
    q: "queue.Queue" = queue.Queue()

    def read():
        for raw in p.stdout:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith(TAG):
                try:
                    q.put(json.loads(line[len(TAG):]))
                except Exception:
                    pass
        q.put(None)
    threading.Thread(target=read, daemon=True, name="renderworker-read").start()
    end = None
    told, told_at = False, 0.0
    beat = 0.0
    try:
        while True:
            if time.time() - beat > ALIVE_EVERY:
                beat = time.time()
                try:
                    os.utime(spec["alive_file"], None)
                except OSError:
                    pass
            if cancelled() and not told:
                told, told_at = True, time.time()
                try:
                    Path(spec["cancel_file"]).touch()
                except Exception:
                    pass
            if told and time.time() - told_at > CANCEL_WAIT and p.poll() is None:
                _kill(p)
            try:
                m = q.get(timeout=0.2)
            except queue.Empty:
                continue
            if m is None:
                break
            if "p" in m:
                progress(m["p"], m.get("m", ""))
            elif "preview" in m:
                try:
                    import numpy as np
                    rgb = np.load(m["file"])
                    os.remove(m["file"])
                    if preview is not None:
                        preview(int(m["preview"]), rgb)
                except Exception:
                    pass
            elif "done" in m or "fail" in m:
                end = m
    finally:
        try:
            p.wait(timeout=30)
        except Exception:
            _kill(p)
        errf.close()
        try:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
        except Exception:
            pass
    if end is not None and "done" in end:
        return report_from(end["done"])
    if (end is not None and end.get("cancelled")) or told:
        from ..track.analyze import Cancelled
        raise Cancelled()
    if end is not None:
        raise RuntimeError(end["fail"])
    raise RuntimeError("렌더 프로세스가 결과 없이 끝났습니다 (코드 %s). 로그 폴더의 render_worker.log를 보세요." % p.returncode)


def _kill(p) -> None:
    try:
        from ..ui.batchrun import _kill_tree, _tree
        _kill_tree(_tree(p.pid))
    except Exception:
        try:
            p.kill()
        except Exception:
            pass
