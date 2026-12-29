"""(1.39.2) What the program writes only while it runs follows the cache folder when one is set (settings.scratch_root): the frames a render
reads ahead and the frames the look for spots prepares went to the system's temporary folder, on the system drive whatever was set."""
import os
import tempfile
import time
from pathlib import Path

import contour.core.settings as S


def test_no_cache_folder_set_is_the_systems_temporary_folder():
    assert S.settings().cache_dir == ""
    assert S.scratch_root() is None
    d = tempfile.mkdtemp(prefix="diap_render_", dir=S.scratch_root())
    try:
        assert Path(d).parent == Path(tempfile.gettempdir())
    finally:
        os.rmdir(d)


def test_cache_folder_set_gives_its_tmp_folder(tmp_path):
    S.settings().cache_dir = str(tmp_path / "cache")
    r = S.scratch_root()
    assert r == str(tmp_path / "cache" / S.SCRATCH_NAME) and Path(r).is_dir()
    assert not any(Path(r).iterdir())                    # (the probe file is gone)
    d = tempfile.mkdtemp(prefix="contour_raw_", dir=S.scratch_root())
    assert Path(d).parent == Path(r)
    # set back to none within one run: the system's again
    S.settings().cache_dir = ""
    assert S.scratch_root() is None


def test_cache_folder_that_cannot_be_made_falls_back(tmp_path):
    f = tmp_path / "a_file"
    f.write_text("x")
    S.settings().cache_dir = str(f / "under_a_file")      # (a folder cannot be made under a file: as a drive that is off)
    assert S.scratch_root() is None


def test_old_leftovers_are_removed_and_others_stay(tmp_path):
    root = tmp_path / "cache" / S.SCRATCH_NAME
    root.mkdir(parents=True)
    old = time.time() - (S.SCRATCH_OLD_DAYS + 1) * 86400
    a = root / "contour_raw_old"
    a.mkdir()
    (a / "f.bin").write_bytes(b"1")
    b = root / "diap_render_running"                     # (an old folder with a file touched lately: a run that goes on)
    b.mkdir()
    (b / "alive").write_bytes(b"1")
    c = root / "someone_elses"
    c.mkdir()
    for p in (a / "f.bin", a, b, c):
        os.utime(p, (old, old))
    S.settings().cache_dir = str(tmp_path / "cache")
    assert S.scratch_root() == str(root)
    assert not a.exists() and b.exists() and c.exists()


def test_look_for_spots_works_under_the_cache_folder(tmp_path):
    from contour.retouch import autospots as AS
    S.settings().cache_dir = str(tmp_path / "cache")

    class _T:
        pass
    d = AS.work_dir(_T(), 0) if _room(tmp_path) else None
    if d is not None:
        assert d == tmp_path / "cache" / S.SCRATCH_NAME / "diap_autospots" and d.is_dir()


def _room(p) -> bool:
    import shutil
    from contour.retouch import autospots as AS
    return shutil.disk_usage(str(p)).free >= AS.WORK_FREE_GB * 2 ** 30


def test_scratch_folder_is_not_an_unused_project_cache(tmp_path):
    from contour.core import projects as PJ
    S.settings().cache_dir = str(tmp_path / "cache")
    S.scratch_root()
    (tmp_path / "cache" / "123_gone").mkdir()
    u = PJ.cache_usage()
    assert [d.name for d in u["orphans"]] == ["123_gone"]
