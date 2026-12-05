"""(12/05) a FrameReader let go without close(): it is freed and its ffmpeg process ends (its threads used to keep it alive)."""
import gc
import time
import weakref

from conftest import make_video


def test_reader_let_go_ends_its_process(tmp_path):
    from contour.core import media as M
    v = make_video(tmp_path / "v.mp4", n=60)
    info = M.probe(str(v))
    r = M.FrameReader(info, 0, info.n_frames if hasattr(info, "n_frames") else 60, "rgb24", prefetch=1)
    assert r.read() is not None
    proc, th = r._proc, r._t
    wr = weakref.ref(r)
    del r
    gc.collect()
    assert wr() is None, "nothing but the caller holds a reader"
    t0 = time.time()
    while (proc.poll() is None or th.is_alive()) and time.time() - t0 < 5:
        time.sleep(0.05)
    assert proc.poll() is not None and not th.is_alive()


def test_reader_reads_to_the_end_and_closes(tmp_path):
    from contour.core import media as M
    v = make_video(tmp_path / "v.mp4", n=12)
    info = M.probe(str(v))
    with M.FrameReader(info, 0, 12, "rgb24", prefetch=2) as r:
        n = sum(1 for _ in r)
        assert n == 12 and r.error_text == ""
