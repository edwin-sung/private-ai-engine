from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Literal

from formula_e_agent.perception.hud import HudObservation, ResultObservation, ResultTelemetry

EndReason = Literal["reached_cambridge", "charge_empty", "ended_after_hit"]


@dataclass(frozen=True)
class TerminalClassification:
    outcome: Literal["pending", "ended", "invalid"]
    reason: str
    end_reason: EndReason | None = None
    game_verified: bool = False
    distance_km: float | None = None
    duration_seconds: float | None = None
    hits_taken: int | None = None
    telemetry: ResultTelemetry | None = None


def _invalid(reason: str) -> TerminalClassification:
    return TerminalClassification("invalid", reason)


def classify_terminal(
    result: ResultObservation | None,
    *,
    final_hud: HudObservation | None,
    finish_observed: bool,
    target_distance_km: float,
) -> TerminalClassification:
    """Classify a run end from observed evidence only; anything uncertain is invalid."""
    if (
        isinstance(target_distance_km, bool)
        or not isinstance(target_distance_km, (int, float))
        or not math.isfinite(target_distance_km)
        or target_distance_km <= 0
    ):
        raise ValueError("The route length must be positive and finite.")
    if result is None or result.verification == "pending":
        return TerminalClassification("pending", "The result has not been verified yet.")
    if result.verification != "verified":
        return _invalid("The result overlay was not recognised as verified.")
    distance = final_hud.distance_km if final_hud is not None else None
    if distance is None:
        return _invalid("The final route distance was not observed.")
    duration = result.telemetry.running_time_seconds
    if duration is None or duration <= 0:
        return _invalid("The running time was not observed.")
    observed = result.observed_end_reason
    if observed is not None and finish_observed:
        return _invalid("The result and the finish overlay disagree about how the run ended.")
    if observed is None:
        if not finish_observed:
            return _invalid("The end reason was not recognised.")
        if distance < target_distance_km:
            return _invalid("A finish was shown before the full route length was reached.")
        end_reason: EndReason = "reached_cambridge"
    else:
        end_reason = observed
    hits = result.telemetry.hits_taken
    if end_reason == "ended_after_hit" and (hits is None or hits < 1):
        return _invalid("A hit ending was shown without a recorded hit.")
    return TerminalClassification(
        "ended", "The result was verified.", end_reason, True, distance, duration, hits,
        result.telemetry,
    )


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("The end time must be a timezone-aware datetime.")
    return value.astimezone(timezone.utc)


def _running_race(connection: sqlite3.Connection, race_id: str, ended_at: datetime) -> sqlite3.Row:
    ended = _utc(ended_at)
    race = connection.execute(
        "SELECT status, target_distance, started_at FROM races WHERE race_id = ?", (race_id,)
    ).fetchone()
    if race is None:
        raise LookupError(f"Race not found: {race_id}")
    if race["status"] != "running":
        raise ValueError("Only a running race can be finalised.")
    if race["started_at"] is not None:
        started = datetime.fromisoformat(race["started_at"])
        if started.utcoffset() is None or ended < started:
            raise ValueError("The race end must not precede a valid start time.")
    return race


def _update_running_race(connection: sqlite3.Connection, race_id: str, sql: str, values: tuple) -> None:
    with connection:
        updated = connection.execute(sql + " WHERE race_id = ? AND status = 'running'",
                                     (*values, race_id)).rowcount
    if updated != 1:
        raise ValueError("Only a running race can be finalised.")


def finalise_race(
    connection: sqlite3.Connection,
    race_id: str,
    *,
    result: ResultObservation | None,
    final_hud: HudObservation | None,
    finish_observed: bool,
    ended_at: datetime,
) -> TerminalClassification:
    """Record a verified end, or mark the race invalid when the evidence is not sufficient."""
    race = _running_race(connection, race_id, ended_at)
    classification = classify_terminal(
        result, final_hud=final_hud, finish_observed=finish_observed,
        target_distance_km=race["target_distance"],
    )
    ended = _utc(ended_at).isoformat()
    if classification.outcome == "pending":
        raise ValueError("The result is still pending; the race cannot be finalised yet.")
    if classification.outcome == "invalid":
        _update_running_race(
            connection, race_id,
            "UPDATE races SET status = 'invalid', ended_at = ?, game_verified = 0, invalid_reason = ?",
            (ended, classification.reason),
        )
        return classification
    assert classification.telemetry is not None
    _update_running_race(
        connection, race_id,
        """UPDATE races SET status = 'ended', ended_at = ?, end_reason = ?, game_verified = 1,
               distance_completed = ?, duration_seconds = ?, hits_taken = ?, run_telemetry_json = ?""",
        (ended, classification.end_reason, classification.distance_km,
         classification.duration_seconds, classification.hits_taken,
         json.dumps(asdict(classification.telemetry), sort_keys=True)),
    )
    return classification


def interrupt_race(
    connection: sqlite3.Connection, race_id: str, reason: str, *, ended_at: datetime
) -> None:
    """Mark a running race interrupted; interrupted races are never ranked or counted as clean."""
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("An interruption reason is required.")
    _running_race(connection, race_id, ended_at)
    _update_running_race(
        connection, race_id,
        "UPDATE races SET status = 'interrupted', ended_at = ?, game_verified = 0, invalid_reason = ?",
        (_utc(ended_at).isoformat(), reason.strip()),
    )
