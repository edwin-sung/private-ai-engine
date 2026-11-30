from __future__ import annotations

import math

from formula_e_agent.capture.freshness import FrameAge
from formula_e_agent.control.run_guard import RunSafetyContext
from formula_e_agent.perception.game_state import GameScreen
from formula_e_agent.perception.hud import HudObservation


def _valid_age(age: object) -> bool:
    return (
        isinstance(age, (int, float))
        and not isinstance(age, bool)
        and math.isfinite(age)
        and age >= 0
    )


def build_safety_context(
    hud: HudObservation | None,
    frame_age: FrameAge | None,
    *,
    owner_enabled: bool,
    organiser_permission: bool,
    visible: bool,
    native_foreground_verified: bool,
    run_consent_active: bool,
    hits_taken: int | None,
) -> RunSafetyContext:
    """Assemble the run guard's facts, failing closed on anything missing or malformed.

    The HUD should already have passed through the running-state tracker, and the frame age
    must describe the same frame. This function only combines verified facts; it senses nothing.
    """
    verified_age = (
        frame_age is not None and frame_age.verified is True and _valid_age(frame_age.age_ms)
    )
    return RunSafetyContext(
        owner_enabled=owner_enabled is True,
        organiser_permission=organiser_permission is True,
        visible=visible is True,
        screen=hud.screen if hud is not None else GameScreen.UNKNOWN,
        frame_age_ms=frame_age.age_ms if verified_age else None,
        hits_taken=hits_taken if isinstance(hits_taken, int) and not isinstance(hits_taken, bool) else None,
        native_foreground_verified=native_foreground_verified is True,
        run_consent_active=run_consent_active is True,
        capture_freshness_verified=verified_age,
    )
