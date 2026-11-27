from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from formula_e_agent.experiments.runner import (
    PolicyEvaluation, policy_snapshot_selection, replay_policy_snapshot,
)
from formula_e_agent.persistence.repository import (
    PolicyVersion,
    load_car_configuration,
    load_policy_ancestry,
    load_policy_evaluation_snapshots,
)


@dataclass(frozen=True)
class PolicyProgressSnapshot:
    snapshot_id: str
    created_at: str
    method_version: str
    target_distance: float | None
    evaluation: PolicyEvaluation
    average_verified_distance: float | None
    average_finish_seconds: float | None
    selection: Literal["explicit", "all_recorded"] | None


@dataclass(frozen=True)
class PolicyProgress:
    policy_version_id: str
    configuration_id: str
    ancestry: tuple[PolicyVersion, ...]
    snapshots: tuple[PolicyProgressSnapshot, ...]


def load_policy_progress(
    connection: sqlite3.Connection, policy_version_id: str, configuration_id: str,
) -> PolicyProgress:
    """Report saved selected samples in time order, without asserting a trend."""
    for identifier in (policy_version_id, configuration_id):
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("Policy and configuration identifiers must be nonempty.")
    connection.execute("SAVEPOINT load_policy_progress")
    try:
        load_car_configuration(connection, configuration_id)
        ancestry = load_policy_ancestry(connection, policy_version_id)
        snapshots = tuple(
            snapshot
            for policy in ancestry
            for snapshot in load_policy_evaluation_snapshots(
                connection, policy.policy_version_id, configuration_id=configuration_id,
            )
        )
    except BaseException:
        connection.execute("ROLLBACK TO SAVEPOINT load_policy_progress")
        connection.execute("RELEASE SAVEPOINT load_policy_progress")
        raise
    connection.execute("RELEASE SAVEPOINT load_policy_progress")

    ordered: list[tuple[datetime, PolicyProgressSnapshot]] = []
    for snapshot in snapshots:
        try:
            timestamp = datetime.fromisoformat(snapshot.created_at)
        except (TypeError, ValueError) as error:
            raise ValueError("Policy snapshot time must be an ISO timestamp with timezone.") from error
        if timestamp.utcoffset() is None:
            raise ValueError("Policy snapshot time must include a timezone.")
        evaluation, target = replay_policy_snapshot(snapshot)
        ranked = evaluation.ranking.ranked
        finishes = tuple(race for race in ranked if race.end_reason == "reached_cambridge")
        average_distance = (
            math.fsum(race.distance_completed / len(ranked) for race in ranked) if ranked else None
        )
        average_finish = (
            math.fsum(race.duration_seconds / len(finishes) for race in finishes) if finishes else None
        )
        ordered.append((timestamp.astimezone(timezone.utc), PolicyProgressSnapshot(
            snapshot.snapshot_id, snapshot.created_at, snapshot.method_version, target,
            evaluation, average_distance, average_finish, policy_snapshot_selection(snapshot),
        )))
    ordered.sort(key=lambda item: (item[0], item[1].snapshot_id))
    return PolicyProgress(policy_version_id, configuration_id, ancestry, tuple(item[1] for item in ordered))
