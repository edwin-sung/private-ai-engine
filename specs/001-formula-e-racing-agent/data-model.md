# Data Model: Formula E Racing Agent

**Feature**: [spec.md](./spec.md)

## Entities

### GameCatalogue

Versioned record of discovered game behavior and configuration choices.

| Field | Type | Rules |
|-------|------|-------|
| catalogue_id | identifier | Primary key |
| observed_at | timestamp | Required |
| game_version | text, nullable | Record only when visible or exposed by the game |
| screens | structured data | Known screens and navigation |
| controls | structured data | Observed input and action mapping |
| race_rules | structured data | Route length and stops (for example Dover at 1,240 km), end conditions, verification and the leaderboard ranking rule (furthest distance first; a faster time breaks a tie) |
| car_options | structured data | Development levels (owner decisions; never bought by the agent) and free setup options with the game's own measurements |
| leaderboard_benchmarks | structured data, nullable | Numbers only (place, distance, time, current car level) with the time they were read; never driver names |
| evidence_ref | path, nullable | Optional local screenshot/evidence reference; no auth/session data |

### CarConfiguration

Complete car setup used by an experiment or race.

| Field | Type | Rules |
|-------|------|-------|
| configuration_id | identifier | Primary key |
| created_at | timestamp | Required |
| component_settings | structured data | Observed development levels (Pace, Range, Regen, Slipstream, Resilience) and the aerodynamics and tyres-and-chassis setup choices, with the game's keys and values |
| energy_settings | structured data | Power delivery choice (Balanced, Endurance, Attack) and any other observed energy options |
| source | text | Baseline, manual, or experiment |
| notes | text, nullable | Explain unusual or constrained setup |

### SetupEvaluation

One read-only evaluation of candidate free setup combinations shown by the Garage's controlled-test panel.

| Field | Type | Rules |
|-------|------|-------|
| evaluation_id | identifier | Primary key |
| started_at | timestamp | Required |
| ended_at | timestamp, nullable | Required when completed |
| original_configuration_id | identifier | References `CarConfiguration`; the setup fitted before evaluation |
| status | enum | planned, running, completed, interrupted, invalid |
| combinations_expected | integer | 27 for the currently observed three-by-three-by-three free setup choices |
| combinations_observed | integer | Non-negative and no greater than `combinations_expected` |
| restoration_verified | boolean | True only when the original fitted settings are visibly confirmed after evaluation |
| invalid_reason | text, nullable | Cause when evaluation is interrupted or invalid |

### SetupMeasurement

One value visibly reported by the controlled-test panel for a candidate or fitted setup.

| Field | Type | Rules |
|-------|------|-------|
| measurement_id | identifier | Primary key |
| evaluation_id | identifier | References `SetupEvaluation` |
| configuration_id | identifier | References `CarConfiguration` |
| observed_at | timestamp | Required |
| test_name | text | Exact visible measurement label, such as 0-180 km/h, steady top speed or clear-air charge use |
| value | number | Required; exactly as visibly reported, without extrapolating race results |
| unit | text, nullable | Visible unit, such as seconds, km/h or J/m |
| category | enum | acceleration, cruise, tow, strip, impact, other |
| setup_role | enum | fitted, candidate |
| description | text, nullable | Visible test conditions/description from the page |
| evidence_ref | path, nullable | Optional local screenshot reference; no auth/session data |
| raw_text | text, nullable | Original visible measurement text when available |
| development_preview | boolean, nullable | True for an unfitted development preview, false for fitted development, null when unknown |

### SetupRecommendation

An explainable setup suggestion based on observed controlled measurements and the distance-first race objective.

| Field | Type | Rules |
|-------|------|-------|
| recommendation_id | identifier | Primary key |
| evaluation_id | identifier | References `SetupEvaluation` |
| configuration_id | identifier | References the recommended `CarConfiguration` |
| created_at | timestamp | Required |
| method_version | text | Version of the transparent ranking rules |
| rationale | text | Trade-offs and measured evidence behind the suggestion |
| status | enum | provisional, verified, rejected |
| owner_approved_at | timestamp, nullable | Only set when the owner approves fitting the setup |
| confirming_race_id | identifier, nullable | References a verified race used to validate the recommendation |

### Experiment

Controlled comparison of one or more configurations under a known driving policy.

| Field | Type | Rules |
|-------|------|-------|
| experiment_id | identifier | Primary key |
| created_at | timestamp | Required |
| baseline_configuration_id | identifier | References `CarConfiguration` |
| changed_parameters | structured data | Parameters intentionally varied |
| policy_version_id | identifier, nullable | References `PolicyVersion` when present |
| status | enum | planned, running, completed, invalid |
| rationale | text | Why the experiment was run or repeated |

Offline single-variable proposals can be stored as planned experiments, including the original and candidate
values, snapshots of the three setup choices and any retest reason. Their baseline choices and optional policy
reference are checked against local records. Newly recorded proposals also snapshot all stored baseline
component and energy settings. An existing race can be linked when its stored configuration matches that
snapshot or its single-variable candidate, and its policy reference matches. The link fails if the baseline
has changed, the race is linked elsewhere, the experiment is completed or invalid, or the full snapshot is
missing; older proposals are not backfilled.
The offline experiment summary reports race identifiers, but these links do not verify a fitted setup or
establish that a controlled comparison took place.

### Race

One run in the game, from its start to the result screen or interruption.

| Field | Type | Rules |
|-------|------|-------|
| race_id | identifier | Primary key |
| experiment_id | identifier, nullable | References `Experiment` |
| configuration_id | identifier | References `CarConfiguration` |
| policy_version_id | identifier, nullable | References `PolicyVersion` |
| started_at | timestamp | Required once race starts |
| ended_at | timestamp, nullable | Required for terminal outcomes |
| status | enum | running, ended, interrupted, invalid |
| end_reason | enum, nullable | reached_cambridge, charge_empty, ended_after_hit; required when `status = ended` |
| game_verified | boolean | True only when the result screen for this run shows the game's verification message ("Run verified and saved") |
| distance_completed | number, nullable | Non-negative distance from this run's result screen; unknown if no result is available |
| target_distance | number | Route length from `GameCatalogue.race_rules` (1,480 game-km when observed) |
| duration_seconds | number, nullable | Running time from this run's result screen; positive when present |
| average_speed | number, nullable | Non-negative when present |
| energy_used | number, nullable | Non-negative when present |
| hits_taken | integer, nullable | Non-negative; from the HUD during the run and the result screen at the end; unknown is never treated as zero |
| lane_changes | integer | Non-negative |
| successful_avoidances | integer | Non-negative |
| drafting_share | number, nullable | Share of running time with the DRAFTING chip shown; between 0 and 1 |
| stop_splits | structured data, nullable | Charge, distance and time when passing route stops (for example Calais and Dover) |
| run_telemetry | structured data, nullable | The result screen's run telemetry as shown: energy drawn and regenerated, surge strips taken and seen, best chain, hits taken, regen, running time and execution |
| final_state | structured data, nullable | Last observed state, including partial HUD distance and time; not a substitute for a verified result |
| finish_evidence_ref | path, nullable | Optional local evidence file |
| classification | enum, nullable | fast_unsuccessful, successful_inefficient, successful_optimised (see invariants) |
| invalid_reason | text, nullable | Required for invalid/interrupted outcomes when known |

### ControlConfirmation

The owner's explicit, run-scoped authorization for the agent to control the visible game window.

| Field | Type | Rules |
|-------|------|-------|
| confirmation_id | identifier | Primary key |
| run_id | identifier | Unique, bound to this confirmation; must match `race_id` when linked |
| race_id | identifier, nullable | References `Race`; linked once the confirmed run starts |
| confirmed_at | timestamp | Timezone-aware; required before any game input |
| released_at | timestamp, nullable | Timezone-aware; not before confirmation; set when the run ends, owner withdraws consent or foreground/focus is lost |
| window_title | text | Visible game-window identity used for the confirmation; no personal data |
| window_handle, process_id, executable_path | native identity | Positive handle and process ID, and executable path pinned to this grant |
| permitted_keys | structured data | Only Up, Down and Space |
| release_reason | enum, nullable | run_ended, owner_withdrew, foreground_lost, safety_stop |

Consent timestamps written by the repository are normalized to UTC with microsecond precision. Legacy active
records are normalized when released. Database connections must be initialized by the package to register the
timestamp comparison used by race-link safeguards. A persisted record is audit evidence, not a reusable grant.

### DrivingDecision

One control decision and its observed outcome.

| Field | Type | Rules |
|-------|------|-------|
| decision_id | identifier | Primary key |
| race_id | identifier | References `Race` |
| observed_at | timestamp | Required; ordered within race |
| frame_age_ms | number, nullable | Non-negative age of the frame the decision used, or null when unknown; no game input is sent from an unknown frame age or a frame 100 ms old or older |
| state | structured data | Player lane, nearby cars, obstacles, slipstream trails and surge strips, HUD readings and confidence |
| tactic | enum | avoid, ride_trail, wait_for_strip, late_lane_change, jump_lane_change, tow_lane_change, abandon_after_hit, none |
| action | structured data | Lane up, lane down, jump, no-op, or "Restart run" when the abandon rule allows it |
| rationale | text, nullable | Explain rule/policy decision when available |
| outcome | structured data, nullable | Result observed after the action |
| reward | number, nullable | Learning signal, if used |
| latency_ms | number, nullable | Non-negative decision/control latency |
| evidence_ref | path, nullable | Optional locally stored frame; exclude tokens and personal data |

The offline repository saves decision timestamps in UTC and returns records in chronological order. A previously
unknown outcome can be completed once; invalid or non-finite numeric and JSON values are rejected. Saving a record
does not validate frame freshness, authorize input or connect it to a driving loop. Do not include credentials,
session data or personal information in structured data or evidence references. Standard older databases with a
required frame age are migrated transactionally; unsupported custom table definitions fail explicitly instead of
being rewritten. Offline lifecycle records label their actions as proposals, not delivered inputs. Ordinary
evaluation exceptions are stored as failed evaluations with their error type and message, then re-raised; they
are not delivered actions. If the failure cannot be recorded, both errors are reported.

### RoadFeatureObservation

One road feature seen in a race, where it appeared on the route, and its measured effect. Observations from
different races are compared by route distance and lane to test whether layouts repeat.

| Field | Type | Rules |
|-------|------|-------|
| observation_id | identifier | Primary key |
| race_id | identifier | References `Race` |
| decision_id | identifier, nullable | References the associated `DrivingDecision` |
| kind | enum | surge_strip, slipstream_trail, car, static_obstacle, downhill, lane_hint |
| route_distance | number | Distance on the route when the feature reached the player; non-negative |
| lane | integer, nullable | 1 to 3 when the feature is in one lane |
| coverage | enum, nullable | whole, partial, missed, jumped; surge strips only |
| distance_interval | structured data | Start/end distance when available |
| speed_effect | number, nullable | Measured, not assumed |
| energy_effect | number, nullable | Measured, not assumed |
| time_effect | number, nullable | Measured, not assumed |
| evidence_ref | path, nullable | Optional local frame or segment evidence |

Offline storage checks finite effects, non-negative route and interval distances, valid lane and strip-only
coverage. Interval objects may contain `start` and `end`, with unknown endpoints represented by null or omission.
An associated decision must belong to the same race. Saving measurements does not establish causation or layout
repeatability; the repository does not produce layout predictions. Database triggers prevent new cross-race links
and reparenting linked records. Existing invalid links are preserved and reported on read.
An offline comparison reports unique kind/lane/distance matches, ambiguous or unmatched records and unknown
lanes using an explicit distance tolerance. Matching records do not prove repeatability; an unmatched record
does not prove a feature was absent.

### PolicyVersion

Named version of a driving policy and its evaluated performance.

| Field | Type | Rules |
|-------|------|-------|
| policy_version_id | identifier | Primary key |
| version | text | Required and unique |
| created_at | timestamp | Required |
| parent_version_id | identifier, nullable | References prior `PolicyVersion` |
| method | text | Rule-based, learned, or other recorded method |
| training_runs | integer | Non-negative |
| best_verified_distance | number, nullable | Clean runs only |
| best_verified_seconds | number, nullable | Running time of the run that gave `best_verified_distance`; for equal distance the shorter time wins |
| average_verified_distance | number, nullable | Clean runs only |
| average_finish_seconds | number, nullable | Clean runs that reached Cambridge only |
| clean_run_rate | number, nullable | Between 0 and 1; clean runs divided by all started attempts in the evaluation set, including hit-abandoned and invalid attempts |
| notes | text, nullable | Model/policy description; no model binaries in database |

### PolicyEvaluationSnapshot

Point-in-time result for an explicitly selected attempt set or all matching recorded attempts at evaluation time.
Saving is opt-in and does not update the policy's aggregate fields or imply learning. A snapshot retains its
attempt IDs and evidence. New snapshots also record whether selection was explicit or all-recorded; older
snapshots have an unknown selection mode.

| Field | Type | Rules |
|-------|------|-------|
| snapshot_id | identifier | Primary key |
| policy_version_id | identifier | References `PolicyVersion` |
| configuration_id | identifier | References `CarConfiguration` |
| created_at | timestamp | Timezone-aware, normalized to UTC |
| method_version | text | Identifies the evaluation rules used |
| evaluation | structured data | Selection mode when recorded, selected IDs, denominator, unknown starts, clean count, rate and ranking |
| attempt_evidence | structured data | Selected race fields used by the evaluation, captured at evaluation time |

Saved evidence remains unchanged if the original race records are later edited. It does not record every race
condition or make selected attempts representative or comparable.

## Relationships

- A `CarConfiguration` can be used in many `Experiments` and `Races`.
- An `Experiment` can produce many `Races`; each race uses one configuration.
- A `PolicyVersion` can be used by many `Experiments` and `Races`; a policy version may name an earlier parent version.
- A `SetupEvaluation` records many `SetupMeasurements` and may produce one `SetupRecommendation`.
- A `SetupRecommendation` may be confirmed by a `Race`; candidate setups are not considered verified until race evidence exists.
- An agent-driven `Race` has one linked `ControlConfirmation`; a manual or owner-driven race may have none.
- A `Race` contains many `DrivingDecisions` and `RoadFeatureObservations`.
- A `RoadFeatureObservation` may reference the `DrivingDecision` that responded to it.
- `RoadFeatureObservations` from different races are compared by `route_distance`, `lane` and `kind` to test
  whether layouts repeat between runs.
- `GameCatalogue` is versioned independently so later discovery does not rewrite the evidence for earlier experiments.

## Invariants and validation

1. A race is a clean run only when `game_verified` is true, `hits_taken = 0`, `status = ended` and `end_reason` is
   `reached_cambridge` or `charge_empty`. Only clean runs are successes.
2. Results are ranked as the leaderboard ranks them: the greater `distance_completed` first; for equal distance,
   the shorter `duration_seconds`.
3. Classification: every attempt that is not a clean run is `fast_unsuccessful`. A clean run is
   `successful_optimised` when it equals or beats the best clean run recorded before it, and
   `successful_inefficient` otherwise.
4. A race with a hit, or an interrupted, invalid, unverified or incomplete race, is never a success and never the
   best verified result.
5. `end_reason = reached_cambridge` requires `distance_completed >= target_distance`. Ended races require a
   result distance, an end time and a positive duration; end time cannot precede start time. If a hit-abandoned
   race has no result screen, preserve it as `interrupted` with `end_reason = ended_after_hit`, partial
   `final_state` and the reason. Do not invent a result or mark it game-verified.
6. Counts (hits taken, lane changes, successful avoidances, training runs) are non-negative integers.
7. Rates and shares (`clean_run_rate`, `drafting_share`) are in the inclusive range 0 to 1. Include every started
   attempt in the evaluation set when calculating clean-run rate. Drafting share requires sufficient timestamped
   observations; unknown is not zero. With no started attempts, clean-run rate is unknown.
8. Every decision references an existing race; every race references an existing configuration.
9. An unverified feature effect is stored as unknown, not as a claimed benefit. A predicted strip lane is used for
   planning only after observations from recorded runs show that the layout repeats.
10. Authentication secrets, cookies, tokens, and browser profile contents are never stored in these entities.
    Other drivers' names are never stored; leaderboard benchmarks hold numbers only.
11. Frame evidence is a local file reference with bounded retention; frames are not stored as database blobs.
12. A setup evaluation reads only visible measurements for free setup options. The currently observed option matrix has 3 power-delivery choices, 3 aerodynamics choices and 3 tyres/chassis choices (27 combinations); do not infer missing values or include unbought development in a recommendation.
13. Controlled setup tests are not predictions of race distance. A recommendation remains provisional until it is evaluated against verified race results, and its report must expose the ranking method and measurement trade-offs.
14. A setup evaluation records the originally fitted configuration and whether it was visibly restored. A candidate is not left fitted unless the owner explicitly approves it.
15. Agent-driven input requires a separate owner confirmation for that run, in addition to organiser permission and automated-run enablement. Only Up, Down and Space are authorized. The confirmation is linked to the run when it starts and is released when the run ends, is withdrawn, or the game window loses verified Windows foreground status; no input is sent when the grant is absent or released.
16. The confirmed window must be identified from native Windows foreground state; Playwright page focus/visibility alone is insufficient because CDP focus emulation can report focus while the window is covered.
17. The current offline setup comparison accepts development evidence under `component_settings.development_levels`
    as a mapping of the five observed names to non-negative integer levels. It excludes missing, unknown or
    different levels and measurements with unknown or preview development status; legacy records remain unknown.
