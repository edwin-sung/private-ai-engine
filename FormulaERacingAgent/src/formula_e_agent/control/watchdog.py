from __future__ import annotations

import math
from collections.abc import Callable
from threading import Event, Lock, Thread

from formula_e_agent.clock import now_ns


class LoopStalledError(RuntimeError):
    """The driving loop missed its watchdog deadline, so control was stopped."""


class LoopWatchdog:
    """Release held keys when the driving loop stops reporting in.

    The release callable runs on the watchdog thread, so it must only touch the keyboard.
    The deadline is a conservative choice and has not been tuned against the live game.
    """

    def __init__(
        self,
        release: Callable[[], None],
        *,
        deadline_ns: int = 250_000_000,
        clock: Callable[[], int] = now_ns,
    ) -> None:
        if type(deadline_ns) is not int or deadline_ns <= 0:
            raise ValueError("The watchdog deadline must be a positive integer of nanoseconds.")
        self._release = release
        self._deadline_ns = deadline_ns
        self._clock = clock
        self._lock = Lock()
        self._armed = False
        self._last_ns = 0
        self._tripped = False
        self._releasing = False
        self._release_confirmed = False
        self._release_error: BaseException | None = None
        self._stop = Event()
        self._thread: Thread | None = None

    @property
    def tripped(self) -> bool:
        return self._tripped

    @property
    def release_confirmed(self) -> bool:
        return self._release_confirmed

    @property
    def release_error(self) -> BaseException | None:
        return self._release_error

    def arm(self) -> None:
        with self._lock:
            if not self._tripped:
                self._last_ns = self._clock()
                self._armed = True

    def disarm(self) -> None:
        with self._lock:
            self._armed = False

    def beat(self) -> bool:
        """Report that the loop is alive; False means control has been stopped."""
        with self._lock:
            if self._tripped:
                return False
            if self._armed:
                self._last_ns = self._clock()
            return True

    def check(self) -> bool:
        """Trip on a missed deadline and keep retrying the release until it succeeds."""
        with self._lock:
            if self._releasing:
                return False
            if not self._tripped:
                now = self._clock()
                if not self._armed or not (
                    now < self._last_ns or now - self._last_ns > self._deadline_ns
                ):
                    return False
                self._tripped = True
            elif self._release_confirmed:
                return False
            self._releasing = True
        try:
            self._release()
        except (Exception, BaseExceptionGroup) as error:
            self._release_error = error
        else:
            self._release_error = None
            self._release_confirmed = True
        finally:
            self._releasing = False
        return True

    def start(self, *, interval_seconds: float = 0.01) -> None:
        if (
            isinstance(interval_seconds, bool)
            or not isinstance(interval_seconds, (int, float))
            or not math.isfinite(interval_seconds)
            or interval_seconds <= 0
        ):
            raise ValueError("The watchdog interval must be positive and finite.")
        if self._thread is not None:
            raise RuntimeError("The watchdog is already running.")
        self.arm()
        self._stop.clear()
        self._thread = Thread(
            target=self._run, args=(interval_seconds,), name="loop-watchdog", daemon=True
        )
        self._thread.start()

    def _run(self, interval_seconds: float) -> None:
        while not self._stop.wait(interval_seconds):
            self.check()

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=2.0)
        self.disarm()
