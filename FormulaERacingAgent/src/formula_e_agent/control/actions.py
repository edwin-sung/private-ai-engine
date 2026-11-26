from __future__ import annotations

from collections.abc import Callable
from typing import Literal, Protocol

from formula_e_agent.control.run_guard import RunSafetyContext, SafetyDecision, assess_run_safety


class KeyboardBoundary(Protocol):
    def down(self, key: str) -> None: ...

    def up(self, key: str) -> None: ...


class GuardedInput:
    """Mockable input boundary; it is not connected to a live keyboard."""

    def __init__(
        self, keyboard: KeyboardBoundary, *, read_safety: Callable[[], RunSafetyContext]
    ) -> None:
        self._keyboard = keyboard
        self._read_safety = read_safety
        self._held: set[str] = set()
        self._release_uncertain = False

    def refresh(self) -> SafetyDecision:
        try:
            decision = assess_run_safety(self._read_safety())
        except BaseException as error:
            self._release_after_failure(error)
            raise
        if not decision.allowed:
            self.release_all()
        return decision

    def hold(self, action: Literal["lane_up", "lane_down", "jump"]) -> SafetyDecision:
        keys = {"lane_up": "Up", "lane_down": "Down", "jump": "Space"}
        if not isinstance(action, str) or action not in keys:
            error = ValueError("Unsupported driving action.")
            self._release_after_failure(error)
            raise error
        if self._release_uncertain:
            self.release_all()
        decision = self.refresh()
        if not decision.allowed:
            return decision
        key = keys[action]
        if key in self._held:
            return decision
        if self._held:
            self.release_all()
            decision = self.refresh()
            if not decision.allowed:
                return decision
        self._held.add(key)
        try:
            self._keyboard.down(key)
        except BaseException as error:
            self._release_after_failure(error)
            raise
        return decision

    def _release_after_failure(self, error: BaseException) -> None:
        try:
            self.release_all()
        except BaseException as release_error:
            raise BaseExceptionGroup(
                "Input operation and key release both failed.", [error, release_error]
            ) from None

    def release_all(self) -> None:
        released = False
        try:
            for key in sorted(self._held):
                self._keyboard.up(key)
                self._held.remove(key)
            released = True
        finally:
            self._release_uncertain = not released
