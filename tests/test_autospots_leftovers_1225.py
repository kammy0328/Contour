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
    host = AS.tag().rsplit("_", 1)[0]
    for pid in (gone, live, os.getpid()):
        (d / ("autospots_y_%s_%d_1f.tmp" % (host, pid))).write_bytes(b"x")
        (d / ("autospots_prep_%s_%d_1f.writing" % (host, pid))).mkdir()
    (d / ("autospots_y_OTHERPC_%d_1f.tmp" % gone)).write_bytes(b"x")          # (another computer's, on a shared temporary folder: not judged)
    (d / ("autospots_y_%d_1f.tmp" % gone)).write_bytes(b"x")                  # (a name of before 12/26)
    (d / "other.txt").write_bytes(b"x")
    monkeypatch.setattr(AS, "WORK_FREE_GB", 0.0)
    tr = SimpleNamespace(project=SimpleNamespace(cache_dir=lambda c: str(tmp_path)), cut=None)
    assert Path(AS.work_dir(tr)) == d
    left = sorted(f.name for f in d.iterdir())
    assert not [n for n in left if "_%s_%d_" % (host, gone) in n]
    assert len([n for n in left if "_%s_%d_" % (host, live) in n]) == 2 and len([n for n in left if "_%s_%d_" % (host, os.getpid()) in n]) == 2
    assert "other.txt" in left and "autospots_y_OTHERPC_%d_1f.tmp" % gone in left and "autospots_y_%d_1f.tmp" % gone in left


def test_a_look_is_old_after_a_new_analysis_or_another_picture(tmp_path):
    f = tmp_path / "a.mov"
    f.write_bytes(b"12345")
    cut = SimpleNamespace(info=SimpleNamespace(path=str(f), kind="video"), analysis_version=3)
    d = dict(range=[0, 9], persons=[0], settings=AS.settings())
    assert AS.current(d, 0, 9, [0], cut)                         # (saved before 12/25: says nothing of it)
    d["made_from"] = AS.made_from(cut)
    assert AS.current(d, 0, 9, [0], cut) and AS.current(d, 0, 9, [0])
    cut.analysis_version = 4
    assert not AS.current(d, 0, 9, [0], cut)
    cut.analysis_version = 3
    f.write_bytes(b"1234567")
    assert not AS.current(d, 0, 9, [0], cut)
    f.unlink()
    assert AS.current(d, 0, 9, [0], cut)                         # (the file cannot be asked now: not old for that)
