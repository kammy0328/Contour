"""(12/05) the cycle collector runs on the UI thread only (contour.ui.gcguard)."""
import gc
import threading
import time


def test_gc_on_the_ui_thread(qapp):
    from contour.ui import gcguard
    assert gcguard.installed() and not gc.isenabled()
    freed_on = []

    class Cyc:
        def __init__(self):
            self.me = self

        def __del__(self):
            freed_on.append(threading.current_thread().name)

    def work():
        for _ in range(200):
            Cyc()
        junk = [[i] for i in range(50000)]          # allocations: the automatic collector would have run here
        del junk
    old = gc.get_threshold()
    gc.set_threshold(50, old[1], old[2])            # (the timer's check then collects at once)
    try:
        th = threading.Thread(target=work, name="worker")
        th.start()
        th.join()
        assert "worker" not in freed_on
        t0 = time.time()
        while len(freed_on) < 200 and time.time() - t0 < 5:
            for _ in range(100):
                [[i] for i in range(10)]            # (keeps the young generation's count above the threshold, as the UI does)
            qapp.processEvents()
            time.sleep(0.05)
    finally:
        gc.set_threshold(*old)
    assert len(freed_on) >= 200 and set(freed_on) == {threading.main_thread().name}
