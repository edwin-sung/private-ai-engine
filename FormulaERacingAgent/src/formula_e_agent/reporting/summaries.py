from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Literal

from formula_e_agent.experiments.runner import (
    PolicyEvaluation, RankedRace, policy_snapshot_selection, replay_policy_snapshot,
)
from formula_e_agent.persistence.repository import (
    PolicyVersion,
    load_car_configuration,
    load_policy_ancestry,
    load_policy_evaluation_snapshot,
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


@dataclass(frozen=True)
class SampleImprovement:
    baseline_snapshot_id: str
    candidate_snapshot_id: str
    baseline: PolicyEvaluation
    candidate: PolicyEvaluation
    target_distance: float | None
    baseline_best: RankedRace | None
    candidate_best: RankedRace | None
    metric: Literal["distance", "finish_time"] | None
    relative_improvement: float | None
    sample_meets_10_percent: bool | None
    baseline_selection: Literal["explicit", "all_recorded"] | None
    candidate_selection: Literal["explicit", "all_recorded"] | None


@dataclass(frozen=True)
class CleanRunSampleTargets:
    baseline_50_percent: bool | None
    final_90_percent: bool | None


def clean_run_sample_targets(evaluation: PolicyEvaluation) -> CleanRunSampleTargets:
    """Assess sample counts, without claiming SC-004 or SC-005."""
    if evaluation.clean_run_rate is None:
        return CleanRunSampleTargets(None, None)
    started, clean = evaluation.started_attempts, evaluation.clean_runs
    enough = started >= 20
    return CleanRunSampleTargets(
        enough and clean * 2 >= started,
        enough and clean * 10 >= started * 9,
    )


def compare_sample_improvement(
    connection: sqlite3.Connection, baseline_id: str, candidate_id: str,
) -> SampleImprovement:
    """Compare two saved samples, without asserting comparable conditions or SC-006."""
    if any(not isinstance(value, str) or not value.strip() for value in (baseline_id, candidate_id)):
        raise ValueError("Both snapshot identifiers must be nonempty.")
    if baseline_id == candidate_id:
        raise ValueError("Policy snapshots must be distinct.")
    connection.execute("SAVEPOINT compare_sample_improvement")
    try:
        baseline_snapshot = load_policy_evaluation_snapshot(connection, baseline_id)
        candidate_snapshot = load_policy_evaluation_snapshot(connection, candidate_id)
    except BaseException:
        connection.execute("ROLLBACK TO SAVEPOINT compare_sample_improvement")
        connection.execute("RELEASE SAVEPOINT compare_sample_improvement")
        raise
    connection.execute("RELEASE SAVEPOINT compare_sample_improvement")
    baseline, baseline_target = replay_policy_snapshot(baseline_snapshot)
    candidate, candidate_target = replay_policy_snapshot(candidate_snapshot)
    if baseline_target is not None and candidate_target is not None and baseline_target != candidate_target:
        raise ValueError("Cannot compare snapshots with different target distances.")
    target = baseline_target if baseline_target is not None and candidate_target is not None else None
    first = baseline.ranking.ranked[0] if baseline.ranking.ranked else None
    second = candidate.ranking.ranked[0] if candidate.ranking.ranked else None
    if baseline.ranking.fastest_full_route is not None and candidate.ranking.fastest_full_route is not None:
        first = baseline.ranking.fastest_full_route
        second = candidate.ranking.fastest_full_route
    metric: Literal["distance", "finish_time"] | None = None
    improvement: float | None = None
    meets: bool | None = None
    if first is not None and second is not None and target is not None:
        both_finished = first.end_reason == second.end_reason == "reached_cambridge"
        metric = "finish_time" if both_finished else "distance"
        initial = Decimal(str(first.duration_seconds if both_finished else first.distance_completed))
        final = Decimal(str(second.duration_seconds if both_finished else second.distance_completed))
        if initial > 0:
            change = (initial - final if both_finished else final - initial) / initial
            improvement = float(change)
            if not math.isfinite(improvement):
                raise ValueError("Sample improvement is not representable.")
            meets = final * 10 <= initial * 9 if both_finished else final * 10 >= initial * 11
    return SampleImprovement(
        baseline_id, candidate_id, baseline, candidate, target, first, second, metric, improvement, meets,
        policy_snapshot_selection(baseline_snapshot), policy_snapshot_selection(candidate_snapshot),
    )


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
