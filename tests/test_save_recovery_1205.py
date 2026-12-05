"""(12/05) a save removes the recovery files this window's autosave wrote by name, without searching every cut's folder again (on a network
drive that search held the screen 5 to 21 s); torch is found without being imported."""
import time
from pathlib import Path

import pytest
from PySide6.QtWidgets import QMessageBox


def _pump(app, sec=0.3):
    t0 = time.time()
    while time.time() - t0 < sec:
        app.processEvents()
        time.sleep(0.01)


@pytest.fixture
def win(qapp, project, monkeypatch):
    from contour.core.settings import settings
    settings().ask_proxy = False
    from contour.ui import main_window as MW
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    w = MW.MainWindow()
    monkeypatch.setattr(w, "show_error", lambda title, text: None)
    w.open_project(project.path, wait=True)
    _pump(qapp, 0.4)
    yield w
    w.proxy_builder.cancel()
    w.session.dirty = False
    w._discard_on_close = True
    w.close()


def test_save_clears_its_own_recovery_files_by_name(win, qapp, monkeypatch):
    from contour.ui import main_window as MW
    pp = Path(win.session.project.path)
    searches = []
    orig = MW.MainWindow._recovery_paths
    monkeypatch.setattr(MW.MainWindow, "_recovery_paths", staticmethod(lambda folder: (searches.append(1), orig(folder))[1]))
    win.session.dirty = True
    assert win.save()
    n0 = len(searches)
    assert win._recovery_at == str(pp) and win._recovery_files is not None, "this project's leftovers were cleared once in this window"
    win.session.dirty = True
    win._autosave()
    rec = pp / "autosave" / "recovery.json"
    assert rec.is_file() and str(rec) in win._recovery_files
    assert win.save()
    assert not rec.exists() and len(searches) == n0, "removed by name, no search"
    win.session.dirty = True
    win._autosave()
    assert win.save() and not rec.exists() and len(searches) == n0


def test_torch_found_without_import():
    import sys
    from contour.learn import refiner as RF
    RF._TORCH.clear()
    had = "torch" in sys.modules
    RF.torch_available()
    assert ("torch" in sys.modules) == had
