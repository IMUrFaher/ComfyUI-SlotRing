"""全局锁：aimdo 的 C 层用全局 devctx（control.c 里 set_devctx），
不是线程安全的。滑窗的生产者线程与主线程必须串行进入库。

"""
import threading
import time

LOCK = threading.RLock()

STATS = {}
_ENABLED = True


class timed_call:
    """统计：进入锁的等待时间 + 持锁调用时间。每 200 次打一行。"""

    def __init__(self, name):
        self.name = name

    def __call__(self, fn):
        if not _ENABLED:
            return fn

        def wrapper(*a, **k):
            st = STATS.get(self.name)
            if st is None:
                st = STATS[self.name] = [0, 0.0, 0.0, 0.0]
            t0 = time.perf_counter()
            with LOCK:
                t1 = time.perf_counter()
                r = fn(*a, **k)
            t2 = time.perf_counter()
            st[0] += 1
            st[1] += t1 - t0
            st[2] += t2 - t1
            if st[2] > st[3]:
                st[3] = st[2]
            if st[0] % 200 == 0:
                try:
                    import logging as _lg
                    _lg.info("[aimdo-lock] %s n=%d lock_wait=%.2fs call=%.2fs",
                             self.name, st[0], st[1], st[2])
                except Exception:
                    pass
            return r

        return wrapper


def report():
    import logging as _lg
    for name, st in sorted(STATS.items()):
        _lg.info("[aimdo-lock-final] %s n=%d lock_wait=%.2fs call=%.2fs", name, st[0], st[1], st[2])
