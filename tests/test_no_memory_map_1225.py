"""12/25: three renders on the PC ended without a word (0xC0000006): a memory-mapped file on the NAS that could not be read. No mapped files."""
from pathlib import Path

import numpy as np
import pytest

from contour.core import proxy as PX


def test_no_module_maps_a_file():
    root = Path(PX.__file__).resolve().parents[1]
    bad = [str(f.relative_to(root)) for f in root.rglob("*.py")
           if "np.memmap(" in f.read_text(encoding="utf-8").replace("what np.memmap(path", "") or "mmap_mode=" in f.read_text(encoding="utf-8")]
    assert not bad, bad


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_the_same_as_a_map(tmp_path, dtype):
    r = np.random.default_rng(1)
    shape = (5, 40, 31)
    a, m = PX.FrameArray(tmp_path / "a", dtype, "w+", shape), np.memmap(tmp_path / "m", dtype=dtype, mode="w+", shape=shape)
    assert (np.asarray(a[4]) == 0).all()
    for t in (0, 3, 4):
        f = r.integers(0, 255, shape[1:]).astype(dtype)
        a[t] = f
        m[t] = f
    sub = r.integers(0, 255, (7, 9)).astype(dtype)
    a[3, 5:12, 2:11] = sub
    m[3, 5:12, 2:11] = sub
    a[1], m[1] = 7, 7
    many = r.integers(0, 255, (2,) + shape[1:]).astype(dtype)
    a[1:3], m[1:3] = many, many
    a.flush()
    m.flush()
    assert (tmp_path / "a").read_bytes() == (tmp_path / "m").read_bytes()
    assert np.array_equal(a[3, 5:20, 1:30], m[3, 5:20, 1:30]) and np.array_equal(a[-1], m[-1]) and np.array_equal(a[1:4], m[1:4])
    f = a.frame(3)
    assert f.shape == (40, 31) and np.array_equal(f[4:21, 3:17], m[3][4:21, 3:17]) and np.array_equal(np.asarray(f, np.float32), np.asarray(m[3], np.float32))
    a.close()
    b = PX.FrameArray(tmp_path / "a", dtype, "r+", shape)
    assert np.array_equal(b[3], m[3])


def test_a_read_that_fails_is_tried_again_then_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(PX, "AGAIN", (0.0, 0.0))
    a = PX.FrameArray(tmp_path / "a", np.uint8, "w+", (2, 8, 8))
    a[1] = 9
    a.close()
    real, left = open, [2]

    def bad(*x, **k):
        if left[0] > 0:
            left[0] -= 1
            raise OSError(59, "network")
        return real(*x, **k)
    monkeypatch.setattr("builtins.open", bad)
    assert (a[1] == 9).all() and left[0] == 0
    a.close()
    left[0] = 9
    with pytest.raises(OSError):
        a[1]
