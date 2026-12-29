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


def test_threads_read_side_by_side_each_on_a_handle_of_its_own(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    r = np.random.default_rng(5)
    shape = (12, 64, 48)
    ref = r.integers(0, 60000, shape).astype(np.uint16)
    a = PX.FrameArray(tmp_path / "a", np.uint16, "w+", shape)
    for t in range(shape[0]):
        a[t] = ref[t]

    def job(k):
        rr = np.random.default_rng(k)
        for _ in range(300):
            t, y0, x0 = int(rr.integers(0, 12)), int(rr.integers(0, 50)), int(rr.integers(0, 30))
            if not np.array_equal(a.frame(t)[y0:y0 + 9, x0:x0 + 11], ref[t, y0:y0 + 9, x0:x0 + 11]):
                return False
        return True
    with ThreadPoolExecutor(6) as ex:
        assert all(ex.map(job, range(6)))
    assert len(a._all) >= 2                                   # (the writer's handle and the readers')
    a.close()
    assert not a._all and np.array_equal(a[3], ref[3])         # (read after close: opened anew)
    a.close()
    (tmp_path / "a").unlink()                                   # (nothing holds the file)


def test_random_reads_and_writes_as_an_array(tmp_path):
    """(12/26) 3,000 reads and writes with random indices (negative ones, steps, a stretch of frames with a piece of each): what an array of
    the same shape gives, an error where it gives one. Found: a piece of each frame of a stretch (x[2:5, 3] = a row a frame) raised here."""
    import random
    rnd = random.Random(7)

    def rslice(n):
        if rnd.random() < 0.15:
            return slice(None)
        a, b = rnd.randint(-n - 2, n + 2), rnd.randint(-n - 2, n + 2)
        return slice(a if rnd.random() < 0.8 else None, b if rnd.random() < 0.8 else None, rnd.choice([None, None, None, 1, 2, 3, -1, -2]))

    def ridx(n):
        return rnd.randint(-n, n - 1) if rnd.random() < 0.6 else rslice(n)

    for shape, dt in (((6, 7, 9), np.uint16), ((4, 5, 6, 3), np.uint8)):
        fa, ref = PX.FrameArray(tmp_path / ("f%d" % len(shape)), dt, "w+", shape), np.zeros(shape, dt)
        for _ in range(1500):
            nd = rnd.randint(1, len(shape))
            key = tuple(ridx(shape[i]) for i in range(nd))
            key = key[0] if nd == 1 and rnd.random() < 0.5 else key
            if rnd.random() < 0.45:
                val = rnd.randint(0, 200) if rnd.random() < 0.3 else np.random.default_rng(rnd.randint(0, 9999)).integers(0, 250, ref[key].shape).astype(dt)
                fa[key] = val
                ref[key] = val
            else:
                got = fa[key]
                assert np.shape(got) == ref[key].shape and np.array_equal(got, ref[key]), key
            t = rnd.randint(-shape[0], shape[0] - 1)
            k2 = tuple(ridx(shape[1 + i]) for i in range(rnd.randint(1, len(shape) - 1)))
            assert np.array_equal(fa.frame(t)[k2], ref[t][k2]), (t, k2)
        assert np.array_equal(fa[:], ref)
        fa.close()


def test_a_frame_given_in_pieces_is_read_to_its_end(tmp_path):
    """(12/26) a read that gives less than was asked for, with more to come, is not a failed read: the rest is read."""
    shape = (6, 5, 3)
    data = np.arange(4 * 6 * 5 * 3, dtype=np.uint8).reshape((4,) + shape)
    (tmp_path / "p.raw").write_bytes(data.tobytes())
    ff = PX._FrameFile(tmp_path / "p.raw", shape)
    ff.read(0)
    real = ff._f

    class Pieces:
        def seek(self, at):
            return real.seek(at)

        def readinto(self, v):
            return real.readinto(v[:7])          # seven bytes a call

        def close(self):
            real.close()
    ff._f = Pieces()
    assert np.array_equal(ff.read(2), data[2]) and np.array_equal(ff.read(3), data[3])
    with pytest.raises(OSError):
        ff.read(4)                               # past the file's end: still an error
    ff.close()


def test_a_file_that_grows_as_it_is_written(tmp_path, monkeypatch):
    """(12/30, 1.39.2) presize=False: the look for spots' file is not made at its whole length first (147 s for 2.27 GB on the NAS, where the
    server writes the whole length). The frames written in their order read back the same; one not written yet is an error, not zeros"""
    monkeypatch.setattr(PX, "AGAIN", ())                       # (no waits before the error of the frame not written)
    p = tmp_path / "y.tmp"
    A = PX.FrameArray(p, dtype=np.uint16, mode="w+", shape=(5, 40, 60), presize=False)
    assert p.stat().st_size == 0
    rng = np.random.default_rng(3)
    fr = rng.integers(0, 1000, (5, 40, 60)).astype(np.uint16)
    for t in range(3):
        A[t] = fr[t]
    assert p.stat().st_size == 3 * 40 * 60 * 2
    assert np.array_equal(A[1], fr[1]) and np.array_equal(A.frame(2)[10:20, 5:9], fr[2, 10:20, 5:9])
    with pytest.raises(OSError):
        A[4]
    for t in range(3, 5):
        A[t] = fr[t]
    assert np.array_equal(A[4], fr[4]) and p.stat().st_size == 5 * 40 * 60 * 2
    A.close()
    # as before for every other writer: the whole length at once, zeros where nothing was written
    B = PX.FrameArray(tmp_path / "m.u8", dtype=np.uint8, mode="w+", shape=(4, 8, 8))
    assert (tmp_path / "m.u8").stat().st_size == 4 * 64 and not B[3].any()
    B.close()


def test_a_piece_within_the_rows_read_last_is_not_read_again(tmp_path):
    """(12/30, 1.39.2) the following reads the rows it searches, then looks at the spot's place in them, and takes the next pattern from them:
    three reads of the file a step were one too many twice. The same numbers, and what is given is a copy"""
    p = tmp_path / "y.tmp"
    fr = np.arange(3 * 50 * 70, dtype=np.uint16).reshape(3, 50, 70)
    A = PX.FrameArray(p, dtype=np.uint16, mode="w+", shape=(3, 50, 70))
    for t in range(3):
        A[t] = fr[t]
    n = {"k": 0}
    rd = A._read

    def counted(t, y0=0, y1=None):
        n["k"] += 1
        return rd(t, y0, y1)
    A._read = counted
    Y = A.frame(1)
    w = Y[10:40, 5:60]
    assert n["k"] == 1 and np.array_equal(w, fr[1, 10:40, 5:60])
    s = Y[20:30, 30:36]                                   # (within the rows read: no read)
    assert n["k"] == 1 and np.array_equal(s, fr[1, 20:30, 30:36])
    s[:] = 7                                              # (a copy: the rows kept are not changed by it)
    assert np.array_equal(Y[20:30, 30:36], fr[1, 20:30, 30:36]) and n["k"] == 1
    w[:] = 9
    assert np.array_equal(Y[10:40, 5:60], fr[1, 10:40, 5:60]) and n["k"] == 1
    assert np.array_equal(Y[5:45, 0:70], fr[1, 5:45]) and n["k"] == 2          # (rows outside: read)
    assert np.array_equal(A.frame(2)[10:12], fr[2, 10:12]) and n["k"] == 3      # (another frame's own object)
    A.close()
