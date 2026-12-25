"""12/25: what a render that ended halfway left in the temporary folder goes at the next look, not a day later; a running render's stays."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from contour.retouch import autospots as AS


def test_only_what_a_gone_program_left_is_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    gone, live = p.pid, os.getppid()
    d = tmp_path / "diap_autospots"
    d.mkdir()
    for pid in (gone, live, os.getpid()):
        (d / ("autospots_y_%d_1f.tmp" % pid)).write_bytes(b"x")
        (d / ("autospots_prep_%d_1f.writing" % pid)).mkdir()
    (d / "other.txt").write_bytes(b"x")
    monkeypatch.setattr(AS, "WORK_FREE_GB", 0.0)
    tr = SimpleNamespace(project=SimpleNamespace(cache_dir=lambda c: str(tmp_path)), cut=None)
    assert Path(AS.work_dir(tr)) == d
    left = sorted(f.name for f in d.iterdir())
    assert not [n for n in left if "_%d_" % gone in n]
    assert len([n for n in left if "_%d_" % live in n]) == 2 and len([n for n in left if "_%d_" % os.getpid() in n]) == 2 and "other.txt" in left
