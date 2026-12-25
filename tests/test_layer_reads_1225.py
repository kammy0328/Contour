"""12/25: a file of the analysis the disk or the network fails for a moment is read again; in a render a read that fails to the end makes the
frame again (FrameError) instead of a frame without its layer, without a word."""
import numpy as np
import pytest

from contour.core import memguard as MG, proxy as PX
from contour.core.frames import FrameError
from contour.track import partlayer as PL


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(MG, "READ_WAITS", (0.0, 0.0, 0.0))
    yield
    while MG._strict["n"]:
        MG.strict_end()


def _flaky(real, fails):
    left = [fails]

    def f(*a, **k):
        if left[0] > 0:
            left[0] -= 1
            raise OSError(64, "The specified network name is no longer available")
        return real(*a, **k)
    return f, left


def test_read_again_then_the_value_and_a_missing_file_is_not_waited_for():
    f, left = _flaky(lambda: 7, 1)
    assert MG.read_again(f) == 7 and left[0] == 0
    n = [0]

    def gone():
        n[0] += 1
        raise FileNotFoundError("x")
    with pytest.raises(FileNotFoundError):
        MG.read_again(gone)
    assert n[0] == 1


def test_in_a_render_a_read_lost_for_good_is_a_frame_error_outside_it_the_old_way(tmp_path):
    f, _ = _flaky(lambda: 7, 99)
    with pytest.raises(OSError):
        MG.read_again(f, "x")
    MG.strict_begin()
    with pytest.raises(FrameError):
        MG.read_again(f, "x")
    MG.strict_off_for_good()
    with pytest.raises(OSError):
        MG.read_again(f, "x")
    assert MG.missed()


def test_a_part_layer_row_and_its_keys_survive_a_failed_read(tmp_path, monkeypatch):
    fn = tmp_path / "000003.npz"
    np.savez_compressed(str(fn), m1=np.ones((4, 4), np.uint8), b1=np.arange(4))
    MG.strict_begin()
    real = np.load
    f, left = _flaky(real, 2)
    monkeypatch.setattr(np, "load", f)
    row = PL._row_read(fn)
    assert set(row) == {"m1", "b1"} and left[0] == 0
    monkeypatch.setattr(np, "load", real)
    import zipfile
    f2, left2 = _flaky(zipfile.ZipFile, 2)
    monkeypatch.setattr(zipfile, "ZipFile", f2)
    assert PL._keys(fn) == {"m1", "b1"}
    monkeypatch.setattr(zipfile, "ZipFile", _flaky(zipfile.ZipFile, 99)[0])
    with pytest.raises(FrameError):
        PL._keys(fn)
    MG.strict_end()
    assert PL._keys(fn) is None                     # (outside a render: not readable, as before)
    assert PL._keys(tmp_path / "none.npz") is None


def test_matte_and_proxy(tmp_path, monkeypatch):
    ms = PX.MatteStore(tmp_path, 3, 8, 6)
    mm = ms.create()
    mm[1] = 9
    mm.flush()
    mm.close()
    real = PX._FrameFile.read
    f, left = _flaky(real, 2)
    monkeypatch.setattr(PX._FrameFile, "read", f)
    MG.strict_begin()
    assert (ms.get(1) == 9).all() and left[0] == 0
    monkeypatch.setattr(PX._FrameFile, "read", _flaky(real, 99)[0])
    with pytest.raises(FrameError):
        ms.get(1)
    MG.strict_end()
    assert ms.get(1) is None
