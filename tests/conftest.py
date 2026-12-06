"""Shared fixtures: an isolated home (settings, data folder), a tiny project made from generated frames, and an
offscreen Qt application. No model is needed."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["CONTOUR_NO_UPDATE"] = "1"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("USERPROFILE", str(h))
    import contour.core.settings as S
    import contour.core.playcache as PC
    S._settings = None
    PC._cache = None                 # the finished frames kept for playback, and what cuts were left with
    PC.revisions().forget()
    try:                             # (1.27) the sessions kept between uses and what is known of TensorRT RTX: every test its own
        import contour.track.models as TM
        import contour.track.backend as TB
        TM._kept.clear()
        TM._rtx_failed.clear()
        TB._rtx = None
    except Exception:
        pass
    yield h
    try:                             # (12/07) the readers a test left open (a window it closed keeps its sessions): their threads end now
        from contour.core import media as _MD
        _MD.close_all_readers()
    except Exception:
        pass
    _drop_closed_windows()
    S._settings = None
    PC._cache = None
    PC.revisions().forget()


def _drop_closed_windows():
    """(12/07) the windows a test closed are deleted (Qt's deferred delete run now): kept, every later window was made beside all of them
    and a main window's setup grew from 2 s to 12 s over the run."""
    import sys as _sys
    if "PySide6.QtWidgets" not in _sys.modules:
        return
    try:
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app is None:
            return
        n = 0
        for w in app.topLevelWidgets():
            if not w.isVisible() and w.metaObject().className() == "MainWindow":
                w.deleteLater()
                n += 1
        if n:
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            app.processEvents()
    except Exception:
        pass


def make_video(path: Path, n: int = 6, w: int = 64, h: int = 48, fps: int = 24, fmt: str = "mp4") -> Path:
    """n frames of a moving gradient, written with ffmpeg (rawvideo in)."""
    from contour.core import media as MD
    MD.configure_ffmpeg()
    frames = []
    for i in range(n):
        x = np.linspace(0, 255, w, dtype=np.float32)[None, :, None]
        f = np.clip(x + i * 10, 0, 255).repeat(h, 0).repeat(3, 2).astype(np.uint8)
        frames.append(f)
    cmd = [MD.ffmpeg_bin(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-"]
    if fmt == "mov":
        cmd += ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"]
    else:
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv444p", "-qp", "0"]
    cmd += [str(path)]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)
    return path


@pytest.fixture
def project(tmp_path):
    """A project with two plain cuts (no analysis)."""
    from contour.core import media as MD
    from contour.core.project import Project
    v1 = make_video(tmp_path / "a.mp4")
    v2 = make_video(tmp_path / "b.mp4")
    prj = Project.create(str(tmp_path), "T")
    prj.add_cut(MD.probe(str(v1)), "a")
    prj.add_cut(MD.probe(str(v2)), "b")
    prj.save()
    return prj


@pytest.fixture(autouse=True)
def _gc_after_each_test():
    """(12/05) with the UI's cycle collector on (contour.ui.gcguard: automatic collection off, a timer collects on the UI thread), a test
    that runs no event loop collects nothing: the cycles of each test are collected after it, on this (the main) thread."""
    yield
    try:
        from contour.ui import gcguard
        if gcguard.installed():
            import gc
            gc.collect()
    except Exception:
        pass


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    from contour.ui import theme
    theme.apply(app)
    return app


# (12/07) tests that render whole cuts or train networks (about 5 of the 12 minutes): marked slow. Pull requests run the rest
# (python -m pytest -m "not slow"); the release runs them all before it builds.
SLOW_FILES = {"test_body_skin.py", "test_memguard_render_1205.py", "test_skinnet.py", "test_spotnet.py", "test_partnet_1206.py"}


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: renders whole cuts or trains a network (left out of the pull requests' quick run)")


def pytest_collection_modifyitems(config, items):
    for it in items:
        if Path(str(it.fspath)).name in SLOW_FILES:
            it.add_marker(pytest.mark.slow)


_EXIT = {}


def pytest_sessionfinish(session, exitstatus):
    _EXIT["status"] = int(exitstatus)


def pytest_unconfigure(config):
    """The tests' result is what the run says. Qt objects that live to the interpreter's exit have aborted the process
    after the last test on CI (malloc(): unaligned tcache chunk, exit 134, 478 passed), so on CI the run ends here, after
    the report is written."""
    if os.environ.get("GITHUB_ACTIONS") and "status" in _EXIT:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_EXIT["status"])
