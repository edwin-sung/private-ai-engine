# Tasks: Formula E Racing Agent

**Input**: [spec.md](./spec.md), [plan.md](./plan.md), [research.md](./research.md),
[data-model.md](./data-model.md), and [quickstart.md](./quickstart.md).

**Destination**: All implementation and task updates are in `C:\github\private-ai-engine`. The earlier
`C:\github\EDMFoundation.worktrees\formula-e-racing-agent` worktree is read-only source material.

**Status**: The prior worktree reported T001-T014 complete and 31 offline tests passing. The selected files have
been copied into this repository, where the 31 migrated tests and one new unknown-metric regression test pass.
Previous task IDs are historical references only.

**Tests and safety**: For new or changed behavior, inspect existing coverage, write focused offline tests first,
confirm they fail, and then implement. Migrated tests are existing regression tests, not new red-phase tests.
Never use the live game in CI. Never automate authentication, access game internals or APIs, store credentials,
or buy development. Live game control or scored runs require organiser permission, owner enablement, per-run
consent and the other gates in [plan.md](./plan.md); keep them disabled otherwise. Any live setup change requires
owner approval and a safe, verified restoration path. Tests use synthetic frames and mocked boundaries.

## Phase 1: Setup and migration

**Purpose**: Bring forward the existing package without carrying runtime data or modifying the source worktree.

- [X] T001 Copy the previous worktree's `FormulaERacingAgent/pyproject.toml`, `FormulaERacingAgent/uv.lock`, `FormulaERacingAgent/.gitignore`, and `FormulaERacingAgent/README.md` into `FormulaERacingAgent/`; preserve the root `README.md`.
- [X] T002 Copy only the previous worktree's `FormulaERacingAgent/src/formula_e_agent/` source and `FormulaERacingAgent/tests/` test files into the matching paths in `FormulaERacingAgent/`; exclude `.venv`, `__pycache__`, `.pytest_cache`, `*.egg-info`, browser profiles, captures, databases, logs and authentication data.
- [X] T003 Run the existing offline tests in `FormulaERacingAgent/tests/`, verify CLI help and version from `FormulaERacingAgent/src/formula_e_agent/__main__.py`, and check `FormulaERacingAgent/uv.lock`; create a local environment or restore dependencies only if the validation reports missing tools or packages.
- [X] T004 Reconcile migrated package, foundation and catalogue behavior against the earlier T001-T014 checkpoint and update `FormulaERacingAgent/README.md` and `specs/001-formula-e-racing-agent/quickstart.md` only for behavior verified in this repository.

**Checkpoint**: The existing read-only package and its offline regression tests run in private-ai-engine. No game
is opened, no input is sent and no completion is inferred solely from the old worktree.

## Phase 2: Foundational safeguards

**Purpose**: Verify shared persistence and default-deny behavior before further features.

- [X] T005 Inspect and run the migrated schema, foreign-key, reopen and unknown-value tests in `FormulaERacingAgent/tests/unit/test_database.py` and `FormulaERacingAgent/tests/unit/test_repository.py`; report gaps before modifying the schema.
- [X] T006 Inspect and run the migrated default-disabled, owner-enable, organiser-permission, stale-frame, terminal-state and hit tests in `FormulaERacingAgent/tests/unit/test_run_guard.py`; explicitly record any gaps against [plan.md](./plan.md).

**Checkpoint**: Existing database and run-guard behavior is verified offline. New consent and foreground
requirements remain open under US4.

**Foundational gaps**: The database tests cover initialization, foreign keys, reopen, catalogue round-trips and
unknown race metrics. The schema does not enforce clean-only success classification and does not yet contain
the setup-evaluation or control-confirmation entities. The guard checks a supplied visibility
flag, but cannot independently verify native window identity, obtain or revoke per-run consent, or release held
keys. Address those gaps with the focused tests and implementation in US2, US4 and US5 before enabling control or
reporting results.

## Phase 3: User Story 1 - Catalogue the game and car (P1, MVP)

**Goal**: Describe visible screens, controls, rules, car options and energy settings without handling credentials
or buying development.

**Independent test**: Mock signed-in and failed-auth browser pages and compare catalogue output and persistence
with known visible data; unavailable or hidden values must not become fabricated facts.

- [X] T007 [US1] Verify migrated browser attachment, visible authentication failures and credential-free behavior using `FormulaERacingAgent/tests/unit/test_session.py` and `FormulaERacingAgent/src/formula_e_agent/browser/session.py`.
- [X] T008 [US1] Verify migrated visible catalogue, configuration persistence and CLI behavior using `FormulaERacingAgent/tests/unit/test_catalogue.py`, `FormulaERacingAgent/tests/unit/test_repository.py`, and `FormulaERacingAgent/tests/unit/test_cli.py`; document any missing game screens or settings.
- [ ] T009 [US1] Add focused failing mocked-page tests for any catalogue gaps found in T008, including multiple owner-selected screens and explicit unavailable values, in `FormulaERacingAgent/tests/unit/test_catalogue.py` and `FormulaERacingAgent/tests/unit/test_cli.py`.
- [ ] T010 [US1] Close evidenced catalogue gaps without unsafe live navigation in `FormulaERacingAgent/src/formula_e_agent/browser/session.py`, `FormulaERacingAgent/src/formula_e_agent/perception/game_state.py`, and `FormulaERacingAgent/src/formula_e_agent/__main__.py`; persist only visible, curated facts.
- [ ] T011 [US1] Under owner supervision, compare the catalogue with a manual walkthrough of the visible game screens and record coverage and inaccessible items in `FormulaERacingAgent/README.md`; do not control a race, purchase development, or record other drivers' names.

**Partial T009-T010**: Offline tests and implementation now cover known navigation labels, combining
owner-selected screen snapshots, categories with no recognized facts, selected guide control and goal text,
the route length from the visible race HUD and recognized displayed Setup selections. Missing Setup selections
are reported explicitly; displayed selections are not assumed to be fitted. The visible guide reader also
recognizes the previously observed surge-strip and slipstream screens and reports unobserved mechanics; hidden,
changed or incomplete guide screens do not supply those facts. Mocks and an isolated synthetic Edge page cover
visibility, but live catalogue output has not been compared. The observed pre-run screen takes precedence over the Garage
navigation label; running-state recognition remains incomplete and must not be used to enable driving.
Component levels, full option descriptions and complete scoring details remain missing; live catalogue coverage
needs confirmation before the tasks can be completed. A supervised read-only inspection covered Garage
Performance and Setup and the first two guide screens, but did not compare live command output (T011).
The text-based catalogue detector no longer treats generic charge and distance text as evidence of a running
race; an otherwise unrecognized screen remains unknown.

**Checkpoint**: The offline catalogue is functional; live coverage is reported only after T011 is actually done.

## Phase 4: User Story 2 - Controlled car setup experiments (P2)

**Goal**: Record visible measurements for the free setup combinations, recommend a provisional setup and compare
controlled experiments without spending development budget.

**Independent test**: Mock the Garage and runs to check all 27 combinations, measured units, missing data,
provisional reasoning, owner approval, restoration on failure, and distance-first experiment ranking.

### Tests

- [X] T012 [P] [US2] Write failing tests for visible fitted/candidate measurement parsing, all 27 combinations, units, missing values and separate development-tier previews in `FormulaERacingAgent/tests/unit/test_setup_measurements.py`.
- [ ] T013 [P] [US2] Write failing tests for explainable provisional recommendations, incomplete measurements and verified-run confirmation in `FormulaERacingAgent/tests/unit/test_setup_recommender.py`.
- [X] T014 [P] [US2] Write failing mocked tests for preview versus saved choices, explicit approval, restoration on failure or cancellation, and restoration verification in `FormulaERacingAgent/tests/unit/test_setup_evaluation.py`.
- [ ] T015 [P] [US2] Write failing tests for single-variable comparisons, poor-setup retest rationale, experiment persistence and verified distance/time ranking in `FormulaERacingAgent/tests/unit/test_experiments.py`.

### Implementation

- [ ] T016 [US2] Add setup evaluation, measurement and recommendation entities, constraints and persistence in `FormulaERacingAgent/src/formula_e_agent/persistence/database.py` and `FormulaERacingAgent/src/formula_e_agent/persistence/repository.py`.
- [ ] T017 [US2] Read the Garage's visible option labels, values, units and controlled measurements, separating fitted, candidate and unfitted development previews in `FormulaERacingAgent/src/formula_e_agent/experiments/runner.py`.
- [ ] T018 [US2] Implement preview-first evaluation, owner approval before temporary saved changes, original-setup restoration on failure or cancellation, and visible restoration verification in `FormulaERacingAgent/src/formula_e_agent/experiments/runner.py`; do not purchase development.
- [X] T019 [US2] Implement an explainable, provisional comparison of observed measurements without inventing distance predictions or accepting missing data as zero in `FormulaERacingAgent/src/formula_e_agent/experiments/setup_recommender.py`.
- [ ] T020 [US2] Implement single-variable experiment selection, explicit repeat rationale and configuration/race links in `FormulaERacingAgent/src/formula_e_agent/experiments/runner.py` and `FormulaERacingAgent/src/formula_e_agent/persistence/repository.py`.
- [ ] T021 [US2] Expose setup evidence, provisional recommendation and experiment summaries in `FormulaERacingAgent/src/formula_e_agent/__main__.py`, with no fitting without owner approval.

**Partial T016**: Local persistence stores setup evaluations, individual fitted or candidate measurements and
recommendation records. It rejects verified recommendations without a clean, game-verified race for the same
configuration, and protects that evidence from invalidation until the recommendation is downgraded. That check
does not prove a setup outperformed alternatives: confirmation is an explicit caller-supplied assertion and the
comparative verified-run evaluation is not implemented. Offline tests cover reopening, references, numeric values,
preview provenance, migration and immutable original evaluation and recommendation evidence. Setup-restoration verification remains unimplemented.

**T012 and partial T017**: Offline helpers enumerate combinations from caller-supplied free-option labels, report
observed versus unobserved configurations and parse controlled-test cells for the three observed acceleration,
top-speed and charge-use labels. A read-only table reader is tested with mocks and an isolated synthetic Edge
page; it has not been verified against the live game or exposed by the CLI. Recognized cells can be stored
atomically, while unknown cells are reported to the caller. Tests cover the three-by-three-by-three matrix,
fitted/candidate and caller-supplied development-preview provenance, units and unknown formats. A seen
configuration is not proof that its measurements are complete. Preview status is stored but must be supplied
by the caller. No setup selection or changes are implemented.
The offline `setup-coverage` command maps measurement-linked configurations to a caller-supplied option matrix,
reports recorded and unobserved combinations, and identifies configurations with missing or out-of-matrix
choices. A mapped record may be incomplete or an unfitted preview; the matrix itself is not game-verified.

**T019 and partial T013/T021**: An offline Pareto comparison and `compare-setups` CLI expose controlled-test
trade-offs, exclusions and recorded evaluation coverage. They require the original and each compared
configuration to have matching known fitted development levels, reject preview/unknown development observations,
and report incomplete or conflicting data. This only ranks the supplied subset on three tests; it does not
produce a verified race recommendation or measure tow, strip, impact or lane-change effects.
Contradictory records sharing a measurement ID are rejected, including conflicting configuration, value, role or
preview status; identical repeated records are accepted. This guards directly supplied sequences, while
database-backed comparisons already use uniquely keyed records.

**T014 and partial T018**: An injected, mocked setup-evaluation workflow checks the original and selected candidates,
requires explicit approval before temporary saved changes, and verifies restoration even after failures or
cancellation. Unexpected changes outside its expected state stop evaluation without deliberately overwriting
them, including unexpected states during a failed or mismatched candidate apply. The check is not atomic and
cannot detect changes away from and back to the same values. The preview-only mode requires independently verified read-only preview behavior, which is not yet
established. No live adapter or CLI is connected, and persistence and real Garage restoration remain unverified.

**Partial T015/T020**: An offline selector enumerates one-dimension changes from caller-supplied free options and
skips caller-identified poor combinations unless a nonempty retest reason is supplied. Poor classifications are
not yet derived from verified race evidence. A selected proposal and its rationale can be persisted as a planned
experiment after checking its values against the stored baseline and validating an optional policy reference.
The offline `plan-experiment` command accepts caller-supplied free options and an explicit poor-status assertion,
requiring a retest reason when the candidate is classified as poor; it does not verify those assertions.
An offline command links existing race records only when their stored configuration matches the snapshotted
baseline or single-variable candidate and their policy references match; older proposals lacking the full
configuration snapshot are rejected. This does not establish that the setup was fitted, apply a setup or run
an experiment. The offline `experiment-summary` command reports existing race links; links alone do not prove
a controlled comparison. The offline `create-experiment-candidate` command records a candidate configuration
after validating the snapshot, without fitting it or starting a race. Poor classification from race evidence
remains open.
The offline clean-result ranking can be restricted to linked races using an experiment filter; excluded races
remain visible and an experiment link is not proof of comparable conditions.

**Checkpoint**: All setup and experiment behavior is verified offline; actual setup changes and real runs remain
separately gated. The recommendation is not a verified race prediction.

## Phase 5: User Story 3 - Read the racing situation (P3)

**Goal**: Describe fresh frames and visible HUD values, including lanes, obstacles, other cars, trails and strips,
without controlling the game.

**Independent test**: Replay synthetic or permitted annotated frames and mocked HUD values; verify object tracking,
stale-frame rejection, unknown readings and measured perception rate.

### Tests

- [ ] T022 [P] [US3] Write failing tests for visible HUD readings, image-only fallback when page text is unavailable, hidden indicators, unavailable values and pause/result/finish screens in `FormulaERacingAgent/tests/unit/test_hud.py`.
- [ ] T023 [P] [US3] Write failing tests for lane and object recognition, player position, trails, strips, association and contact-time estimates on synthetic frames in `FormulaERacingAgent/tests/unit/test_recognizer.py`.
- [X] T024 [P] [US3] Write failing tests for bounded newest-frame selection, viewport-to-canvas cropping and rejecting frames aged 100 ms or more in `FormulaERacingAgent/tests/unit/test_frame_source.py`.

### Implementation

- [ ] T025 [US3] Implement a bounded CDP screencast source, frame acknowledgements, timestamping and scaled track-canvas cropping in `FormulaERacingAgent/src/formula_e_agent/capture/frame_source.py`.
- [ ] T026 [US3] Parse visible HUD, status chips, pause/result/finish screens and run telemetry, including image-only fallback when page text is unavailable, without interpreting missing values as zero in `FormulaERacingAgent/src/formula_e_agent/perception/hud.py`.
- [ ] T027 [US3] Recognize the player, three lanes, cars, obstacle classes, trails, surge strips and lane hints from frames in `FormulaERacingAgent/src/formula_e_agent/perception/recognizer.py`.
- [ ] T028 [US3] Associate objects across fresh frames and calculate approach speed, collision estimates and observation confidence in `FormulaERacingAgent/src/formula_e_agent/perception/game_state.py`.
- [ ] T029 [US3] Measure perception on synthetic or permitted annotated frames in `FormulaERacingAgent/tests/`, reporting the SC-003 accuracy target of at least 95% and SC-010 rate target of at least 30 updates per second separately from the prior capture-only measurements.

**Partial T025**: A bounded frame buffer, viewport-scaled crop and observation-only CDP stream with frame
acknowledgements are tested offline and on an isolated synthetic Edge page. CDP swap timestamps were sometimes
ahead of the local wall clock, so observations expose receipt time and the optional swap timestamp without
claiming a capture age. Capture-clock validation, integration, and a trustworthy under-100-ms control gate
remain open; the stream must not be used to authorize driving.

**Partial T022/T026**: Offline tests and a synthetic Edge page cover observed charge/power, velocity and run-time
text formats, visible status indicators, and pause/result/finish overlays. The observed paired distance/route-total
text format is also parsed offline; conflicting pairs remain unknown. The result reader parses the observed
verification and telemetry formats from the visible result panel; duplicates, malformed values and conflicting
verification remain unknown. It does not bind results to a race. Conflicting or unavailable readings remain
unknown. The specific observed "Battery empty in Calais" heading and 0% explanation yield charge-empty
evidence even with a hit or pending verification. This was checked against
the permitted recorded result text. The visible "Wrecked at sea, Calais to Dover" floating-cargo collision
is also recognized as a hit-ending, without inventing its telemetry hit count. The observed "Wrecked in Calais"
traffic-cone collision is likewise recognized as a hit-ending; other endings and conflicting or repeated end
descriptions remain unknown. These observations do not
classify or update a race. An unrecognized screen is never
classified as running. Live HUD/result comparison, route position,
image-only fallback and the remaining screen tests are not implemented or verified.

**Partial T023/T028**: Offline tests cover associating caller-supplied detections by kind, lane and bounded
displacement, reporting ambiguous matches as unknown, and estimating horizontal motion and time to the player's
front-x alignment for approaching objects. The calculation rejects changed frame geometry and timestamps at least
100 ms old. It does not verify capture timestamps, estimate collision likelihood or establish observation
confidence, and is not connected to driving.

**Partial T023/T027**: Experimental image heuristics report possible cones, tyre stacks, striped barriers and visible surge-strip segments
using caller-calibrated lane boundaries; an empty result does not mean the road is clear. Synthetic tests cover
scaling, lane boundaries, invalid inputs, green text/hints and association with the motion helper. With the earlier
cone threshold, on six selected track clips from the same owner-driven run used for calibration, 17 hand-marked cones matched with no extra
candidates, both at original size and after resizing. On nine selected clips from that run, four unobscured
strips matched, one obscured strip was missed, and four no-strip/hint frames produced no candidates, at both
sizes. Seven hand-marked striped barriers in eight selected calibration clips matched with no extra candidates
at both sizes. An earlier tyre heuristic missed all 13 hand-marked examples in six selected clips when resized
to 748 by 350 pixels; resizing removed interior highlights from some surviving contours and fragmented others.
A two-threshold heuristic matched 13 of 13 marked stacks at original size and after resizing, with no
extra or ambiguous candidates in those clips or five selected no-tyre clips. These are not independent accuracy
measurements, and they do not establish safe recognition. A further selected frame from the same run had five
marked stacks: all five matched at original size and three after resizing, with no extra or ambiguous candidates.
On nine selected track crops from a different owner-supplied gameplay recording, the earlier cone saturation
threshold matched none of 22 approximately hand-marked cones. Lowering the threshold to 80 matched 18,
missed four and produced no extra or ambiguous candidates. At saturation 70, all 22 matched; in nine additional
regularly spaced frames from that recording, all 25 approximately marked cones matched, also with no extra or
ambiguous candidates. These use a same-lane horizontal overlap threshold of 0.3. Both samples informed tuning;
they are not independent validation and do not establish accuracy or a safe lane.
On 12 previously saved track crops, the current threshold matched 26 of
28 approximately marked cones and missed one visible and one partly obscured cone, with no extra or ambiguous
candidates at the same overlap threshold. Their provenance and independence are unverified; this small check
does not establish representative accuracy.
An experimental width check recovered the visible miss on those crops but introduced three extra candidates;
it was not adopted. The remaining partly obscured miss and false-positive risks still require broader evidence.
The offline `inspect-player` command searches a caller-supplied same-scale template and reports bounded,
suppressed appearance candidates without claiming player identity or lane. Given caller-supplied lane edges,
it additionally maps a single non-truncated reported match wholly contained in a lane to a candidate lane;
otherwise it reports unknown. Suppression may hide nearby candidates and this is not verified player-lane
recognition. On four selected clips from the same run, a template cropped from one of them with a threshold
of 0.8 gave lane 3 for two lane-3-looking examples, unknown for a lane-1-looking car whose template crossed
the top lane boundary, and unknown for a car between lanes. This is not an independent accuracy sample.
A template from one of six selected
clips and a caller-selected correlation threshold of 0.8 produced four player-looking matches, two misses and no
extra candidates at both original size and after resizing the clips and template; the sample comes from the same
run and is not independent. Complete tyre-stack and barrier
recognition, player identification and lane tracking, other objects, trails and hints remain unimplemented, and
the detectors are not connected to driving. The `inspect-frame` CLI command runs the
experimental detectors on an owner-selected local track crop without opening the game or database; it reports
the unknown capture age, unimplemented observations and an explicit safety warning.

**Partial T029**: `evaluate-perception` scores supplied complete-moment annotations against supplied
observations; unknown components count in the denominator, and obstacle-lane and indicator misses and false
positives are reported separately for known components. A 95% sample score is not proof of SC-003: the command
does not run perception or verify annotation provenance, independence or representative sampling. Player-lane
recognition and independent annotated measurements are still missing. SC-010 perception throughput during a
run and per-action freshness remain unmeasured.
The offline `measure-detector` command additionally runs one selected experimental detector on annotated track
crops, reporting unique same-lane horizontal-overlap matches, misses, extra candidates and ambiguous matches.
The offline `measure-player` command compares template candidates with caller-supplied player boxes using
two-dimensional overlap and reports matches, misses, ambiguous cases and false candidates. A truncated
player frame has unknown match status, and truncated false-candidate counts are lower bounds. It does not
validate annotations, sample independence, player identity, lane, SC-003 or SC-010. When supplied lane
edges and manual lane labels, it also compares candidate lanes, counting a candidate on a different object as
incorrect rather than crediting its lane, and reports unknown or inapplicable cases separately.
On three selected clips from the original calibration run, using a caller-selected horizontal overlap threshold
of 0.3, the earlier tyre detector matched three marked stacks with no extra candidates or ambiguous matches;
resizing those clips to 748 by 350 pixels produced three misses. The subsequent two-threshold calibration
results are described above. These non-independent samples are not perception accuracy measurements and do not
validate the matching threshold. Neither command establishes SC-003 or SC-010.
The offline `benchmark-frame` command times all four experimental detectors on a repeatedly processed decoded
image, after one warmup. It excludes capture, decoding, other perception and actions; its rate is not the SC-010
perception rate during a run and cannot establish action freshness or authorize driving.
On two selected 1199-by-490 crops from the same owner-driven recording, simultaneous local invocations with
30 measured repetitions each reported 77.8 and 79.4 frames per second respectively using the earlier batch-only
timer. These are isolated detector timings under shared load, not independent samples or live end-to-end
throughput measurements. The command now also reports per-pass timing bounds and counts of passes taking at
least 100 ms; those do not measure capture age or action freshness. A later single-process check of one of
those crops reported 83.1 frames per second over 30 repeated passes, with a maximum detector pass of 12.81 ms
and none at least 100 ms. This single repeated crop does not establish a representative or end-to-end rate.

**Checkpoint**: Perception is validated offline; unmeasured accuracy or throughput is reported as unverified, not
inferred from screencast frame rate.

## Phase 6: User Story 4 - Guarded autonomous driving (P4)

**Goal**: Drive only with verified native foreground focus, explicit run-scoped owner consent and all other safety
gates, stopping safely on hits and terminal or uncertain states.

**Independent test**: A mocked lifecycle verifies each permission independently, window identity and focus,
explicit consent, fresh frames, input mapping, immediate stop and key release, and decision persistence.

### Tests

- [X] T030 [P] [US4] Write failing tests for native foreground activation and window/process identity, including denied activation and focus loss, in `FormulaERacingAgent/tests/unit/test_window_focus.py`.
- [X] T031 [P] [US4] Write failing tests for run-scoped owner consent naming the window and Up/Down/Space, denial, dismissal, timeout and revocation in `FormulaERacingAgent/tests/unit/test_owner_consent.py`.
- [X] T032 [P] [US4] Write failing tests for guarded key mapping, held-key release, stale frames and no input on pause or result screens in `FormulaERacingAgent/tests/unit/test_actions.py`.
- [X] T033 [P] [US4] Write failing tests for predicted lane/jump choices, obstacle avoidance and unsafe adjacent lanes in `FormulaERacingAgent/tests/unit/test_planner.py`.
- [X] T034 [P] [US4] Write failing mocked lifecycle tests for all independent permissions, focus/consent loss, hits, unknown restart behavior, interruption and decision records in `FormulaERacingAgent/tests/integration/test_driving_loop.py`.

### Implementation

- [ ] T035 [US4] Implement native Windows foreground activation and fail-closed game-window/process identity verification in `FormulaERacingAgent/src/formula_e_agent/control/window_focus.py`; never rely on emulated browser focus.
- [ ] T036 [US4] Implement explicit per-run owner confirmation, withdrawal and persisted confirmation/release records in `FormulaERacingAgent/src/formula_e_agent/control/owner_consent.py` and `FormulaERacingAgent/src/formula_e_agent/persistence/repository.py`.
- [ ] T037 [US4] Extend `FormulaERacingAgent/src/formula_e_agent/control/run_guard.py` to require organiser permission, enabled automation, fresh frames, foreground identity, owner consent and safe running state for every action; revoke and release on loss.
- [ ] T038 [US4] Implement guarded Up, Down and Space actions and held-key release in `FormulaERacingAgent/src/formula_e_agent/control/actions.py`; never send Space to a result screen.
- [X] T039 [US4] Implement an avoid-first predictive lane/jump planner in `FormulaERacingAgent/src/formula_e_agent/strategy/planner.py`.
- [ ] T040 [US4] Connect perception, guarded actions, decisions, terminal classification and fail-closed hit handling in `FormulaERacingAgent/src/formula_e_agent/experiments/runner.py`; do not enable automatic restart until its behavior and permission are verified.
- [ ] T041 [US4] After organiser permission and owner approval only, verify keyboard delivery, restart behavior and the baseline clean-run rate over at least 20 attempts against SC-004 in `FormulaERacingAgent/README.md`; otherwise record these outcomes as blocked.

**Checkpoint**: Offline control remains disabled by default; live claims require T041's external prerequisites and
observations. Every run requires new consent.
The owner reported that automated keyboard play is permitted; no organiser reference is recorded here. This
statement does not satisfy the remaining perception, timing, window-identity or per-run consent gates and has
not enabled driving.

**Partial T037**: The offline guard now additionally requires explicit caller-supplied native-foreground,
run-scoped-consent and capture-freshness assertions. These booleans do not themselves verify the native window,
obtain or revoke consent, prove capture time, or release keys. A separate sequential mock integration checks
recorded consent and native identity, but the other assertions remain caller-supplied.

**T030 and partial T035**: A Windows native probe and mocked identity checks fail closed on foreground, handle,
process, executable path, title, visibility, minimized or cloaked state; identity is rechecked before returning.
An activation request requires a caller-supplied authorization assertion and rechecks the pinned identity before
and after the native call. This assertion is not a recorded grant. Process-image lookup was also checked against
the local Python process. The probe and activation have not been validated on the game window or bound to the game
tab. A mockable sequential wrapper uses the probe with the guard; a successful check is only a snapshot and cannot
alone authorize a subsequent key press. The wrapper's optional activation requires its matching recorded grant,
rechecks consent after activation, revokes on denial or withdrawal, and refuses repeated requests or refocusing
after input begins. These checks are not atomic and the wrapper is not connected to the game.
The wrapper reads supplied safety facts before verifying foreground identity and rechecking recorded consent. It adds
the safety-check duration to a valid supplied frame age and stops on a backwards monotonic clock. This prevents
the check itself from hiding an already-stale reading, but cannot verify the supplied age or capture time, track
time after the check, or make the checks atomic with input.
Extreme integer frame ages are denied as stale or invalid without converting them to floating point; the mock
wrapper releases held keys and records consent withdrawal on such a denial.

**T031 and partial T036**: A mockable consent request names the run, window and Up/Down/Space controls, warns
about scored starts and result-screen Space, accepts only
an explicit affirmative response before the deadline, binds the grant to the run and full window identity, and
supports one-way release. An offline wrapper persists confirmation before returning a grant and revokes before
recording a release; failed release writes are explicit and retryable without reactivating the grant. Timestamp
comparisons are timezone-aware, and initialized database connections protect linked race start times. Persisted
records are not reusable grants. The synchronous adapter must enforce its own timeout. A sequential mock wrapper
revokes consent before attempting key release on detected safety denial, safety-read failure or explicit stop,
then records the release. An invalid stop reason also triggers a safety stop and is reported. No real confirmation UI or
continuous focus-loss monitoring is implemented; this is not connected to driving.

**T033/T039**: An isolated avoid-first planner accepts caller-supplied lane-clearance, safe-entry,
collision-time and jump evidence, plus measured maneuver durations. It stops on unknown or conflicting facts,
prefers a clear adjacent lane, and only proposes a jump when all jump facts are explicit and a surge strip is
known absent. These are synthetic inputs: the current detectors cannot establish those facts, no maneuver
durations are verified, and the planner is not connected to input or the game.

**T032 and partial T038**: A mockable key boundary maps lane/jump actions to Up/Down/Space, checks the supplied
guard on each request, releases held keys when a check fails and retries uncertain releases. When an input or
safety failure and its cleanup both fail, both errors are reported without discarding the pending release.
Safety denial, invalid action or input/release failure permanently stops that boundary, even if supplied
state later recovers; failed releases can still be retried. It does not revoke consent or enforce a new run.
It has no live keyboard adapter or automatic focus/consent monitoring; callers must actively refresh it,
so it cannot satisfy immediate stop requirements or authorize driving.
The separate recorded-consent wrapper combines these mockable pieces and preserves both input and recording
failures, but cannot ensure focus or consent remains valid atomically until input is delivered.

**T034 and partial T040**: A deterministic offline lifecycle applies the supplied safety context before the planner
and latches a stop after denial, an uncertain plan, interruption or an evaluation error. Integration tests cover
the independent guard gates and no resumption within that lifecycle. It does not send keys, refresh observations,
monitor focus or consent, classify terminal races, or restart the game. An optional offline wrapper records each
successfully evaluated step as a proposal and ordinary evaluation exceptions as failed evaluations, re-raising
the original exception. It latches a stop on recording failure and reports both errors if evaluation and
recording fail. The repository can complete a decision outcome once, with finite numeric validation, UTC timestamps
and transaction-safe writes. These records are not connected to live input.
An offline simulation now joins the lifecycle, consent wrapper and decision persistence with a built-in
in-memory keyboard. It requires a running race record, records simulated, blocked or stopped outcomes and
latches on interruption, guard denial, hits or recording failures. Its observations and safety facts are supplied by the caller; it does not validate game
perception or capture freshness, continuously monitor the game, send real input, or classify terminal races.
Unknown frame ages can be stored without substituting a value; they continue to deny driving. Existing standard
databases are migrated transactionally while preserving decision rows, links, indexes and triggers.

**B1 offline slice (T025, T026, T035-T038, T040; still partial)**: These pieces are tested offline and are not
connected to the game or to real input.
- `capture/freshness.py` bounds a frame's age as time since receipt plus a calibrated worst-case capture latency.
  It reports the age as unverified unless a calibration of at least 30 samples, none above 50 ms, matches the
  stream scope and has not expired; the CDP swap timestamp is ignored. The 30-sample and 50 ms limits are
  conservative engineering bounds, not specification values. No live calibration has been run.
- `perception/running_state.py` reports a running game only while the HUD run time advances (stall window 500 ms,
  untested live); overlays, partial HUDs, regressions and clock faults reset the evidence. The first observation is
  never running, so a loop must warm the tracker up before stepping the lifecycle.
- `control/safety_context.py` assembles the guard's facts and fails closed on a missing HUD, unverified or invalid
  frame age, non-boolean gates and a hit count that is not an observed integer. Nothing yet observes hits during a
  run, so `hits_taken` stays caller-supplied.
- `control/keyboard.py` is a SendInput adapter for Up, Down and Space. It confirms delivery only when the OS
  accepts every event and has no check of its own, so it may only be used behind the guarded wrappers. It has not
  been run against the game.
- `control/watchdog.py` releases held keys if the loop misses a 250 ms deadline (untuned). `GuardedInput` is
  thread-safe for this, and `OfflineControlSimulation` can use the watchdog: a missed deadline raises
  `LoopStalledError`, latches a stop and records the consent release.
- `experiments/finalisation.py` classifies a verified result into an ended, invalid or pending outcome and records
  it on a running race, or marks the race interrupted. Missing or conflicting evidence is invalid, never guessed.
  Verified hit endings are stored but never rank.
Still open before any live input: a live capture-latency calibration, live validation of the running state, a
perception source for run hits, window-probe validation on the game, and per-run consent with an organiser
reference. T025, T026, T035-T038 and T040 stay unticked until those are met.

**Live-session harness (supports B5; no task ticked)**: Observe-only tooling that shortens a supervised sitting. It
sends no input and starts no race.
- `capture/calibration.py` and `browser/live_checks.py` time a page-change marker through the real CDP screencast and
  build a `CaptureLatencyCalibration`; any timeout makes it unverified. The marker is a pointer-transparent overlay
  that needs `--allow-page-overlay`. A calibration is only valid in the process that measured it. It was exercised
  against a local Edge page the tests own (40 of 40 samples, median about 16 ms), never against the game.
- `control/window_check.py` pins the foreground Edge window by title text, process and handle, then reports
  repeated re-verification. `perception/running_check.py` samples the visible HUD, summarises dropouts, run-time
  regressions and an owner-stated expectation, and records a timeline that can be replayed offline with another
  stall window.
- `clock.py` is now the single clock for frame ages, deadlines and stall windows. On Windows Python 3.12
  `time.monotonic_ns` ticks every 15.6 ms, which the real-browser check showed hides small latencies and can make a
  frame look no newer than its request.
- CLI: `check-window`, `check-capture-latency`, `check-running-state` and `replay-running-state` (see the
  quickstart). None of these closes T011, T017, T018, T025, T026, T035-T038, T040, T041, T046 or T055; the checks
  have not been run on the game, hit perception is missing and the organiser reference and per-run consent remain.

## Phase 7: User Story 5 - Learn from recorded runs (P5)

**Goal**: Version driving policies and compare clean-run rate and verified results using reproducible local data.

**Independent test**: Feed fixed attempts to two policy versions and verify denominators, ancestry, history and
exclusion of hit, invalid, interrupted and unverified runs.

- [X] T042 [P] [US5] Write failing policy-version, reproducible evaluation, clean-run denominator and persistence tests in `FormulaERacingAgent/tests/unit/test_policy_metrics.py`.
- [ ] T043 [US5] Persist policy ancestry, training runs and clean-run metrics in `FormulaERacingAgent/src/formula_e_agent/persistence/repository.py`.
- [X] T044 [US5] Evaluate policy versions from recorded attempts, counting every started attempt in the denominator, in `FormulaERacingAgent/src/formula_e_agent/experiments/runner.py`.
- [X] T045 [US5] Produce policy-history and progress reports in `FormulaERacingAgent/src/formula_e_agent/reporting/summaries.py` and expose them in `FormulaERacingAgent/src/formula_e_agent/__main__.py`.
- [ ] T046 [US5] When authorised run evidence exists, evaluate the final policy on at least 20 attempts against the SC-005 90% clean-run target in `FormulaERacingAgent/README.md`; otherwise report the target as unverified.

**T042/T044/T045**: An offline evaluator and `evaluate-policy` command accept an explicit set of stored
attempt IDs or all recorded attempts for one policy and configuration. Every known started attempt, including hits, interruptions and
invalid or unverified runs, contributes to the denominator. A missing or unparseable start leaves the rate
unknown. With `--save`, the evaluator records a point-in-time snapshot of selected race facts, evaluation and
rule version and selection mode; `policy-history` lists saved snapshots and the selected policy's ancestry.
The evaluation command reports whether the selected sample has at least 20 known-start attempts and reaches
the 50% baseline or 90% final clean-run thresholds; an unknown rate yields unknown checks. These are sample
arithmetic, not proof of SC-004 or SC-005.
Older snapshots retain an unknown selection mode. All-recorded mode includes
unknown starts and does not establish that all actual attempts were recorded. The evaluator does not demonstrate
learning or establish that the attempts are representative or satisfy SC-005.
The offline `compare-policy-snapshots` command replays and compares two selected saved evaluations, rejecting
inconsistent evidence, different configurations or route targets, and unsupported methods. It reports explicit
unknowns and exposes a time delta only for equal best distances. Matching records do not establish comparable
conditions; displayed policy metadata is current, not captured at evaluation time.
The offline `policy-progress` command replays configuration-filtered snapshots across policy ancestry in
evaluation-time order, including sample-specific clean-run rate, best results and clean verified averages.
It exposes unknowns and individual targets, but does not establish comparable conditions, a trend or learning.

**Partial T043**: Policy metadata, training-run count and parent references can be saved and loaded locally.
Parents must already exist and have an earlier timezone-aware creation timestamp. Evaluation snapshots preserve
the selected race facts as they were when evaluated, including unknown rates, without updating aggregate policy
fields. This does not establish that a policy has actually learned or improved.

## Phase 8: User Story 6 - Optimise the whole run (P6)

**Goal**: Combine measured tactics, setup and policy evidence, ranking clean verified results by distance then
time and full-route finishes by fastest time.

**Independent test**: Fixed recorded runs establish measured tactic effects, layout-repeatability fallback and
distance-first ranking while excluding hit, incomplete and unverified results from full-route best time.

- [X] T047 [P] [US6] Write failing tests for measured drafting/strip tactics, setup-specific lane changes and no-hit priority in `FormulaERacingAgent/tests/unit/test_tactics.py`.
- [ ] T048 [P] [US6] Write failing tests for route-layout repeatability and visible-only fallback in `FormulaERacingAgent/tests/unit/test_layout_model.py`.
- [X] T049 [P] [US6] Write failing tests for clean verified distance/time ranking and fastest full-route finishes in `FormulaERacingAgent/tests/unit/test_result_ranking.py`.
- [X] T050 [US6] Implement measurable owner-guided tactics and safe setup-conditioned lane changes in `FormulaERacingAgent/src/formula_e_agent/strategy/tactics.py`; do not treat unmeasured features as beneficial or jump surge strips.
- [ ] T051 [US6] Persist road-feature observations and expose layout predictions only after repeatability is demonstrated in `FormulaERacingAgent/src/formula_e_agent/strategy/layout_model.py` and `FormulaERacingAgent/src/formula_e_agent/persistence/repository.py`.
- [ ] T052 [US6] Combine avoid-first decisions, measured drafting/strip tactics and confirmed layout predictions in `FormulaERacingAgent/src/formula_e_agent/strategy/planner.py`.
- [X] T053 [US6] Compare clean verified policy/configuration results by distance then time, keeping the fastest verified full-route result separately, in `FormulaERacingAgent/src/formula_e_agent/experiments/runner.py`.
- [ ] T054 [US6] Report tactic evidence, leaderboard snapshot, best clean result and policy trends in `FormulaERacingAgent/src/formula_e_agent/reporting/summaries.py`.
- [ ] T055 [US6] When authorised comparable run evidence exists, evaluate SC-006's 10% distance or full-route time improvement against the baseline in `FormulaERacingAgent/README.md`; otherwise report the target as unverified.

**Partial T054**: The offline `rank-races` command reports recorded clean verified results and exclusions, with a
separate fastest full-route finish. The offline `road-feature-evidence` command reports saved observations and
optional effects with race context, without claiming causation or benefit. It does not establish tactic evidence
or report leaderboard snapshots or complete policy trends.
Comparisons reject mixed target distances; matching targets alone do not prove comparable race conditions.
The offline `compare-sample-improvement` command replays two selected policy snapshots, including different
configurations, and reports the 10% distance or full-route time arithmetic for clean verified results. It
reports unavailable evidence as unknown and does not establish SC-006, fitted setups or comparable conditions.

**Partial T051**: Road-feature observations and optional measured effects can be saved and read locally, with
finite-value validation and same-race validation for linked decisions. The offline `compare-layouts` command reports
unique kind/lane/distance matches, ambiguous or unmatched records and unknown lanes using a caller-supplied
tolerance. Missing observations do not establish feature absence, and equal race targets do not establish
comparable conditions. This does not establish causation or repeatability, produce predictions or connect
observations to perception or driving.

**T047/T050**: `plan_tactic` takes the no-hit planner's decision and leaves any avoidance move untouched; only on a
hold does it choose between riding a confirmed trail, waiting in the next strip's lane and leaving the trail late for
the strip. Every tactic is off until switched on, a jump is proposed only as a caller-supplied, setup-specific
lane-change style and never with the strip in the car's lane, and each decision is labelled so its effect can be
measured. The owner's late-lead timing comes from caller-supplied samples, ignored below a minimum sample count. The
module is called only by `plan_drive` in the planner (partial T052) and is not connected to the driver, the owner's
vault is not modelled because what triggers it is unresolved (his runs show when the popup appears, not why), and no
tactic benefit is established (FR-011).

**Partial T052**: `plan_drive` in the planner runs the no-hit planner first and returns any avoidance or stop
unchanged; only on a hold does it pass the caller-supplied tactic facts and settings to `plan_tactic` and return its
labelled decision. Without that context the result is the no-hit decision, and every tactic is off until switched on.
It is pure and offline. Layout predictions are not connected: none exist yet (T048 and T051 are open), route-layout
repeatability is not established, and a supplied prediction is rejected, so planning uses visible facts only. The
driver is not connected: nothing yet builds strip and trail facts from perception, and `OfflineDrivingLifecycle` still
calls the no-hit planner alone. No tactic benefit is established (FR-011).

## Phase 9: Polish and validation

- [ ] T056 Update `FormulaERacingAgent/README.md` and `specs/001-formula-e-racing-agent/quickstart.md` to reflect implemented commands, migration status, measured results and actual permission gates.
- [ ] T057 Run the complete offline suite in `FormulaERacingAgent/tests/` and validate applicable documented commands in `specs/001-formula-e-racing-agent/quickstart.md` without opening the game.

## Dependencies and execution order

- T001-T004 migrate and verify the prior implementation; T005-T006 confirm the foundation before story work.
- US1 depends on migration and foundation. T011 is a separately supervised manual check, not an automated test.
- US2's measurement and recommendation tests can run with mocks after US1; real setup changes require approval,
  and real race comparisons depend on a permitted US4 driver.
- US3 depends on US1 session support; frame/HUD tests can be developed independently of setup evaluation.
- US4 depends on US3. Offline controller work can proceed without organiser permission; live input and restarting
  remain blocked until the external permission, owner consent and verified behavior gates are met.
- US5 depends on US4 run records. US6 depends on US2, US4 and US5; layout predictions need repeatability evidence.
- Polish follows the selected stories. T011, T041, T046 and T055 are not prerequisites for offline development;
  they remain open or blocked until their manual/live prerequisites are met.
- Within each new-code story, write and fail tests before implementation. `[P]` marks distinct files with no
  incomplete mutual dependencies; shared `runner.py`, `repository.py`, `planner.py` and CLI edits are sequential.

## Execution batches for the open tasks

Tasks keep their IDs and checkboxes. Each batch is implemented in one pass per module, writing the failing tests
and the implementation together, and a task is ticked only when its own acceptance text is met.

| Batch | Tasks | Why merged | Gate |
|-------|-------|-----------|------|
| B1 Live-readiness slice | T025, T026, T035, T036, T037, T038, T040 | One chain (frame age, running state, window identity, consent, continuous monitor, key delivery, runner) currently joined only by caller-supplied booleans | Offline mocks only; no real input. Offline modules are done (see "B1 offline slice"); the live checks move to B5 |
| B2 Perception completion | T022, T023, T027, T028, T029 | `recognizer.py`, `game_state.py` and `validation.py` change together; tests and detectors share fixtures | Independent annotated frames needed for SC-003 claims |
| B3 Evidence closure | T009, T010, T013, T015, T016, T020, T021, T043 | All edit `runner.py`, `repository.py`, `database.py` and `__main__.py`, which must be sequential | After B1 |
| B4 Optimisation | T047, T048, T050, T051, T052, T054 | Pure functions over stored road-feature and race evidence; file-disjoint from B1 and B2 | Predictions only after repeatability evidence |
| B5 Supervised live session | T011, T017, T018, T041, T046, T055 | One owner-present sitting covers every live check instead of six | Owner present, organiser reference, per-run consent. The observe-only harness for the window, latency and running-state checks is built and tested offline plus against a local Edge page (see "Live-session harness"); it has not been run on the game |
| B6 Polish | T056, T057 | Single documentation and validation pass | After the others |

B2 and B4 may run alongside B1 because they share only `__main__.py`, whose edits stay sequential. B1 is first
because it removes the blockers to supervised driving.

## Parallel examples

- US1: T007 and T008 examine different browser and catalogue/CLI test paths after migration; keep any subsequent
  shared-file edits sequential.
- US2: T012-T015 can be authored independently; T017, T018 and T020 all modify `runner.py` and must be sequential.
- US3: T022-T024 can be authored independently; after their contracts are established, T025 and T026 use separate
  modules, followed by recognition and tracking integration.
- US4: T030-T034 can be authored independently; implement focus, consent, guard and actions before the lifecycle.
- US5: T042 is a single focused suite; do not parallelize edits to shared persistence, runner or CLI files.
- US6: T047-T049 can be authored independently; integrate tactics and layout into the planner afterward.

## Implementation strategy

1. Migrate and validate T001-T006, preserving the original worktree and unrelated private-ai-engine changes.
2. Verify and close US1 gaps as the read-only MVP; do not assume historical completion proves local behavior.
3. Implement US3 perception offline, then US4 guarded control in mocks. US2 setup measurements and comparisons
   can progress independently with mocks; real experiments require the applicable owner and organiser gates.
4. Add US5 metrics and US6 optimisation from recorded evidence, then finish the offline and documentation checks.
5. Treat live validation and all measurable outcome targets as pending until their exact evidence exists.
