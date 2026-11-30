from dataclasses import dataclass
import math

from formula_e_agent.perception.game_state import GameScreen


@dataclass(frozen=True)
class RunSafetyContext:
    owner_enabled: bool = False
    organiser_permission: bool = False
    visible: bool = False
    screen: GameScreen = GameScreen.UNKNOWN
    frame_age_ms: float | None = None
    hits_taken: int | None = None
    native_foreground_verified: bool = False
    run_consent_active: bool = False
    capture_freshness_verified: bool = False


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    reason: str


def assess_run_safety(context: RunSafetyContext) -> SafetyDecision:
    if context.owner_enabled is not True:
        return SafetyDecision(False, "automated runs are not enabled by the owner")
    if context.organiser_permission is not True:
        return SafetyDecision(False, "organiser permission is not confirmed")
    if context.visible is not True:
        return SafetyDecision(False, "the owner-visible game window is not confirmed")
    if context.native_foreground_verified is not True:
        return SafetyDecision(False, "native game-window foreground is not verified")
    if context.run_consent_active is not True:
        return SafetyDecision(False, "run-scoped owner consent is not active")
    if context.screen is not GameScreen.RUNNING:
        return SafetyDecision(False, "the game is not in a running state")
    if context.capture_freshness_verified is not True:
        return SafetyDecision(False, "frame capture freshness is not verified")
    if (
        context.frame_age_ms is None
        or isinstance(context.frame_age_ms, bool)
        or not isinstance(context.frame_age_ms, (int, float))
        or (isinstance(context.frame_age_ms, float) and not math.isfinite(context.frame_age_ms))
        or context.frame_age_ms < 0
    ):
        return SafetyDecision(False, "frame age is unavailable or invalid")
    if context.frame_age_ms >= 100:
        return SafetyDecision(False, "the latest frame is stale")
    if (
        context.hits_taken is None
        or isinstance(context.hits_taken, bool)
        or not isinstance(context.hits_taken, int)
        or context.hits_taken < 0
    ):
        return SafetyDecision(False, "hit state is unavailable or invalid")
    if context.hits_taken > 0:
        return SafetyDecision(False, "the run has taken a hit")
    return SafetyDecision(True, "run state is safe")
