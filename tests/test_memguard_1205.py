"""(12/05) other programs open, little memory (core.memguard): low mode, the caches made small and given back, the waits, the thread counts by
the memory free, and a render that runs out of memory on a frame making it again and giving the same frames."""
import numpy as np
import pytest

from contour.core import memguard as MG
from contour.core import perf as PF


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("DIAP_LOW_MEMORY", raising=False)
    monkeypatch.delenv("CONTOUR_PREP_THREADS", raising=False)
    monkeypatch.delenv("CONTOUR_MASK_THREADS", raising=False)
    monkeypatch.delenv("CONTOUR_RAW_AHEAD", raising=False)
    monkeypatch.setattr(PF, "_off", lambda: False)
    monkeypatch.setattr(MG, "_setting", lambda: False)
    MG.set_low(False)
    MG.set_reduced(False)
    yield
    MG.set_low(False)
    MG.set_reduced(False)
    MG.restore()


def test_levels_and_oom():
    assert MG.level(10) == "ok" and MG.level(3) == "tight" and MG.level(1.5) == "low" and MG.level(0.5) == "critical"
    assert MG.level(-1) == "ok"
    assert MG.is_oom(MemoryError()) and not MG.is_oom(ValueError("x"))
    import cv2
    assert MG.is_oom(cv2.error("OpenCV(4.10) ... error: (-4:Insufficient memory) Failed to allocate 1 bytes"))
    try:
        np.empty((1 << 22, 1 << 22), np.uint8)          # 16 TB: refused
    except Exception as e:                       # numpy's _ArrayMemoryError
        assert MG.is_oom(e)


def test_threads_follow_the_memory_free(monkeypatch):
    monkeypatch.setattr(PF, "ram_gb", lambda: 31.7)
    monkeypatch.setattr(PF.os, "cpu_count", lambda: 18)
    monkeypatch.setattr(MG, "free_gb", lambda: 20.0)
    assert PF.prep_threads() == 4 and PF.mask_threads(4) == 3 and PF.raw_ahead(4) == (5, 4)
    monkeypatch.setattr(MG, "free_gb", lambda: 5.0)            # other programs took most of it
    assert PF.prep_threads() == 2 and PF.mask_threads(4) == 3 and PF.raw_ahead(4) == (0, 0)
    monkeypatch.setattr(MG, "free_gb", lambda: 3.5)
    assert PF.prep_threads() == 1 and PF.mask_threads(4) == 0
    monkeypatch.setattr(MG, "free_gb", lambda: 20.0)
    MG.set_reduced(True)                                        # a render that started with less than its full width needs
    assert PF.prep_threads() == 2 and PF.mask_threads(4) == 0 and PF.raw_ahead(4) == (0, 0)
    MG.set_reduced(False)
    MG.set_low(True, "test")
    assert PF.prep_threads() == 1 and PF.mask_threads(4) == 0 and PF.raw_ahead(4) == (0, 0)
    MG.set_low(False)
    monkeypatch.setattr(MG, "_setting", lambda: True)          # 설정 > 저메모리 모드
    assert MG.low() and PF.prep_threads() == 1 and MG.why() == "설정 > 저메모리 모드"


def test_squeeze_and_restore():
    from contour.core.frames import pool
    from contour.core import playcache as PC
    p, c = pool(), PC.cache()
    l0, c0 = p.limit, c.limit
    MG.squeeze()
    assert p.limit <= MG.SQUEEZED_POOL_MB * 1024 * 1024 and c.limit <= MG.SQUEEZED_PLAY_MB * 1024 * 1024 and MG.squeezed()
    MG.squeeze()                                                  # (twice: the sizes before are kept from the first)
    MG.restore()
    assert p.limit == l0 and c.limit == c0 and not MG.squeezed()


def test_wait_for(monkeypatch):
    seq = iter([0.5, 0.6, 3.0])
    monkeypatch.setattr(MG, "free_gb", lambda: next(seq))
    said = []
    assert MG.wait_for(2.0, timeout=5, tell=said.append, step=0.01)
    assert said and "다른 프로그램" in said[0]
    monkeypatch.setattr(MG, "free_gb", lambda: 0.5)
    assert not MG.wait_for(2.0, timeout=0.05, step=0.01)


def test_gate_to_one():
    g = PF.FrameGate(4, people=2, megapixels=8.3, free=lambda: 30.0, held=lambda: 2.0)
    g.hint(False)
    assert g.slots > 1
    g.to_one()
    assert g.slots == 1 and g.workers == 1 and g.on


def test_watch(monkeypatch):
    free = [0.8]
    monkeypatch.setattr(MG, "free_gb", lambda: free[0])
    said = []
    w = MG.Watch(tell=said.append, calm_s=0.0)
    w.step()
    assert MG.squeezed() and len(said) == 1
    w.step()
    assert len(said) == 1, "said once"
    free[0] = 20.0
    w.step()
    w.step()
    assert not MG.squeezed()
