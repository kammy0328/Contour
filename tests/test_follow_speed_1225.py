"""(12/25) marktrack.follow measures the frame's level once and turns only the piece it looks at into float: the numbers of before."""
import cv2
import numpy as np

from contour.retouch import autospots as AS
from contour.retouch import marktrack as MT


def _shot(n=5, H=500, W=700):
    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2.0) * 9000 + 30000
    cv2.circle(base, (350, 250), 5, 21000, -1)
    base = cv2.GaussianBlur(base, (0, 0), 1.2)
    return [np.clip(cv2.warpAffine(base, np.float32([[1, 0, 3 * k], [0, 1, 2 * k]]), (W, H), borderMode=cv2.BORDER_REFLECT), 0, 65535).astype(np.uint16) for k in range(n)]


def test_the_piece_gives_the_whole_frames_numbers():
    F = _shot()
    lv = MT.top_level(F[0])
    for p in ((350.0, 250.0), (30.4, 20.2), (690.0, 480.0)):
        whole = MT.presence(np.asarray(F[0], np.float32) * (255.0 / lv), p, 9.0)
        assert MT.presence(F[0], p, 9.0, 255.0 / lv) == whole


def test_a_kept_level_follows_the_same_path():
    F = _shot()
    n = {"k": 0}

    def level(t):
        n["k"] += 1
        return MT.top_level(F[t])
    fy = lambda t: F[t] if 0 <= t < len(F) else None
    a = MT.follow(fy, lambda t: None, 2, (356.0, 254.0), 0, 4)
    b = MT.follow(fy, lambda t: None, 2, (356.0, 254.0), 0, 4, level=level)
    assert a == b and len(a) == 5 and n["k"] == 1


def test_kept_in_memory_only_with_room(monkeypatch):
    from contour.core import memguard as MG
    monkeypatch.setattr(MG, "free_gb", lambda: 20.0)
    monkeypatch.setattr(AS, "Y_RAM_BIG", None)                # (as before 1.39.2: Y_RAM_GB alone)
    assert AS._fits(2 ** 30) and not AS._fits(3 * 2 ** 30)
    monkeypatch.setattr(MG, "free_gb", lambda: 6.5)
    assert not AS._fits(2 ** 30)


def test_a_larger_cut_is_kept_in_memory_where_much_stays_free(monkeypatch):
    """(12/30, 1.39.2, ZB1 014: 110 frames of 3840x2880 are 2.4 GB, over Y_RAM_GB, and went to a file on a computer with 31 GB) up to
    Y_RAM_BIG[0] GB where Y_RAM_BIG[1] GB stays free after it; a render short of memory keeps the file as before"""
    from contour.core import memguard as MG
    monkeypatch.setattr(MG, "_setting", lambda: False)
    was = dict(MG._state)
    try:
        MG.set_reduced(False)
        MG._state["low"] = False
        need = int(2.43 * 2 ** 30)
        monkeypatch.setattr(MG, "free_gb", lambda: 20.0)
        assert AS._fits(need) and AS._fits(2 ** 30)
        assert not AS._fits(int(8.5 * 2 ** 30))              # (over the cap)
        monkeypatch.setattr(MG, "free_gb", lambda: 14.0)
        assert not AS._fits(need) and AS._fits(2 ** 30)       # (11.6 GB would stay free: the file; a small cut as before)
        monkeypatch.setattr(MG, "free_gb", lambda: 20.0)
        MG.set_reduced(True)
        assert not AS._fits(need)
    finally:
        MG._state.update(was)


def test_not_kept_in_memory_by_a_render_short_of_memory(monkeypatch):
    """(12/26) a render that started holding back (fewer side by side, or low mode) keeps the look's frames in the file, whatever is free."""
    from contour.core import memguard as MG
    monkeypatch.setattr(MG, "free_gb", lambda: 20.0)
    monkeypatch.setattr(MG, "_setting", lambda: False)
    was = dict(MG._state)
    try:
        MG.set_reduced(False)
        assert AS._fits(2 ** 30)
        MG.set_reduced(True)
        assert not AS._fits(2 ** 30)
        MG.set_reduced(False)
        MG._state["low"] = True
        assert not AS._fits(2 ** 30)
    finally:
        MG._state.update(was)
