"""Python's cycle collector on the UI thread only (12/05).

Python frees most objects the moment their last reference goes; objects caught in a reference cycle (a closed window, a dialog, a page whose
slots hold it) wait for the cycle collector, which runs on whichever thread happens to be allocating at that moment. A Qt object freed so on a
worker thread (a cut opened on a thread, the next cut prepared ahead, a render) cannot stop its timers there ("QObject::~QObject: Timers cannot
be stopped from another thread"): the timer stays registered and later fires on freed memory, and the whole app crashes at a random moment
afterwards (the release's tests on 12/04 and 12/05: a segfault in QTimerInfoList::activateTimers on the UI thread, the window freed on
'diap-nextcut'). So the automatic collection is turned off and the same collection is run by a timer on the UI thread, by the collector's own
thresholds (gc.get_threshold) checked every INTERVAL_MS: what is freed and when it is freed stay about the same; only the thread is fixed.
Objects without cycles (numpy arrays, frames) are freed by their references as before, on any thread."""
import gc

INTERVAL_MS = 500

_timer = []


def _check() -> None:
    t0, t1, t2 = gc.get_threshold()
    c0, c1, c2 = gc.get_count()
    if c0 > t0:
        gen = 0
        if c1 > t1:
            gen = 1
            if c2 > t2:
                gen = 2
        gc.collect(gen)


def install(app) -> None:
    """Once, on the UI thread, after the QApplication exists."""
    if _timer:
        return
    from PySide6.QtCore import QTimer
    gc.disable()
    t = QTimer(app)
    t.setInterval(INTERVAL_MS)
    t.timeout.connect(_check)
    t.start()
    _timer.append(t)


def installed() -> bool:
    return bool(_timer)
