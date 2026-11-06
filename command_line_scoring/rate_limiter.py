import threading
import time


class RateLimiter:
    def __init__(self, max_calls, period=60.0, max_concurrent=1_000):
        self.max_calls = max_calls
        self.period = period
        self.max_concurrent = max_concurrent

        self._cond = threading.Condition()
        self.sent = []
        self.active = 0
        self.not_before = 0.0
        self.min_interval = 3.0

    def block_for(self, seconds):
        with self._cond:
            self.not_before = max(self.not_before, time.monotonic()+seconds)
            self._cond.notify_all()

    def earliest_allowed(self, now):
        while self.sent and self.sent[0] <= now - self.period:
            self.sent.pop(0)

        t = self.not_before

        if len(self.sent) >= self.max_calls:
            t = max(t, self.sent[0] + self.period)

        return t

    def acquire(self):
        start = time.monotonic()

        with self._cond:
            while True:
                now = time.monotonic()

                if self.active >= self.max_concurrent:
                    self._cond.wait(timeout=5.0)
                    continue

                t = self.earliest_allowed(now)
                if t <= now:
                    self.sent.append(now)
                    self.not_before = now + self.min_interval
                    self.active += 1
                    return

                self._cond.wait(timeout=t-now)

    def release(self):
        with self._cond:
            if self.active <= 0:
                raise ValueError('Release called more often than Acquire.')

            self.active -= 1
            self._cond.notify_all()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False