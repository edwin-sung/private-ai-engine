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
are reported explicitly; displayed selections are not assumed to be fitted. The observed pre-run screen takes precedence over the Garage
navigation label; running-state recognition remains incomplete and must not be used to enable driving.
Component levels, full option descriptions and complete scoring details remain missing; live catalogue coverage
needs confirmation before the tasks can be completed. A supervised read-only inspection covered Garage
Performance and Setup and the first two guide screens, but did not compare live command output (T011).

**Checkpoint**: The offline catalogue is functional; live coverage is reported only after T011 is actually done.

## Phase 4: User Story 2 - Controlled car setup experiments (P2)

**Goal**: Record visible measurements for the free setup combinations, recommend a provisional setup and compare
controlled experiments without spending development budget.

**Independent test**: Mock the Garage and runs to check all 27 combinations, measured units, missing data,
provisional reasoning, owner approval, restoration on failure, and distance-first experiment ranking.

### Tests

- [ ] T012 [P] [US2] Write failing tests for visible fitted/candidate measurement parsing, all 27 combinations, units, missing values and separate development-tier previews in `FormulaERacingAgent/tests/unit/test_setup_measurements.py`.
- [ ] T013 [P] [US2] Write failing tests for explainable provisional recommendations, incomplete measurements and verified-run confirmation in `FormulaERacingAgent/tests/unit/test_setup_recommender.py`.
- [ ] T014 [P] [US2] Write failing mocked tests for preview versus saved choices, explicit approval, restoration on failure or cancellation, and restoration verification in `FormulaERacingAgent/tests/unit/test_setup_evaluation.py`.
- [ ] T015 [P] [US2] Write failing tests for single-variable comparisons, poor-setup retest rationale, experiment persistence and verified distance/time ranking in `FormulaERacingAgent/tests/unit/test_experiments.py`.

### Implementation

- [ ] T016 [US2] Add setup evaluation, measurement and recommendation entities, constraints and persistence in `FormulaERacingAgent/src/formula_e_agent/persistence/database.py` and `FormulaERacingAgent/src/formula_e_agent/persistence/repository.py`.
- [ ] T017 [US2] Read the Garage's visible option labels, values, units and controlled measurements, separating fitted, candidate and unfitted development previews in `FormulaERacingAgent/src/formula_e_agent/experiments/runner.py`.
- [ ] T018 [US2] Implement preview-first evaluation, owner approval before temporary saved changes, original-setup restoration on failure or cancellation, and visible restoration verification in `FormulaERacingAgent/src/formula_e_agent/experiments/runner.py`; do not purchase development.
- [ ] T019 [US2] Implement an explainable, provisional comparison of observed measurements without inventing distance predictions or accepting missing data as zero in `FormulaERacingAgent/src/formula_e_agent/experiments/setup_recommender.py`.
- [ ] T020 [US2] Implement single-variable experiment selection, explicit repeat rationale and configuration/race links in `FormulaERacingAgent/src/formula_e_agent/experiments/runner.py` and `FormulaERacingAgent/src/formula_e_agent/persistence/repository.py`.
- [ ] T021 [US2] Expose setup evidence, provisional recommendation and experiment summaries in `FormulaERacingAgent/src/formula_e_agent/__main__.py`, with no fitting without owner approval.

**Partial T016**: Local persistence now stores setup evaluations and individual fitted or candidate measurements,
including units, descriptions and incomplete/interrupted evaluation status. Focused offline tests cover reopening,
references, numeric values and immutable original evaluation evidence. Measurement capture, development-preview
separation, recommendation records and setup-restoration verification are not implemented.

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
text formats, visible status indicators, and pause/result/finish overlays. Conflicting or unavailable readings
remain unknown, and an unrecognized screen is never classified as running. Live HUD comparison, route position,
result telemetry, image-only fallback and the remaining screen tests are not implemented or verified.

**Partial T023/T028**: Offline tests cover associating caller-supplied detections by kind, lane and bounded
displacement, reporting ambiguous matches as unknown, and estimating horizontal motion and time to the player's
front-x alignment for approaching objects. The calculation rejects changed frame geometry and timestamps at least
100 ms old. It does not verify capture timestamps, estimate collision likelihood or establish observation
confidence, and is not connected to driving.

**Partial T023/T027**: Experimental image heuristics report possible cones, striped barriers and visible surge-strip segments
using caller-calibrated lane boundaries; an empty result does not mean the road is clear. Synthetic tests cover
scaling, lane boundaries, invalid inputs, green text/hints and association with the motion helper. On six selected
track clips from the same owner-driven run used for calibration, 17 hand-marked cones matched with no extra
candidates, both at original size and after resizing. On nine selected clips from that run, four unobscured
strips matched, one obscured strip was missed, and four no-strip/hint frames produced no candidates, at both
sizes. Seven hand-marked striped barriers in eight selected calibration clips matched with no extra candidates
at both sizes. These are not independent accuracy measurements. Complete barrier recognition, player, lanes,
other objects, trails and hints remain unimplemented, and the detectors are not connected to driving. The `inspect-frame` CLI command runs the
experimental detectors on an owner-selected local track crop without opening the game or database; it reports
the unknown capture age, unimplemented observations and an explicit safety warning.

**Checkpoint**: Perception is validated offline; unmeasured accuracy or throughput is reported as unverified, not
inferred from screencast frame rate.

## Phase 6: User Story 4 - Guarded autonomous driving (P4)

**Goal**: Drive only with verified native foreground focus, explicit run-scoped owner consent and all other safety
gates, stopping safely on hits and terminal or uncertain states.

**Independent test**: A mocked lifecycle verifies each permission independently, window identity and focus,
explicit consent, fresh frames, input mapping, immediate stop and key release, and decision persistence.

### Tests

- [ ] T030 [P] [US4] Write failing tests for native foreground activation and window/process identity, including denied activation and focus loss, in `FormulaERacingAgent/tests/unit/test_window_focus.py`.
- [ ] T031 [P] [US4] Write failing tests for run-scoped owner consent naming the window and Up/Down/Space, denial, dismissal, timeout and revocation in `FormulaERacingAgent/tests/unit/test_owner_consent.py`.
- [ ] T032 [P] [US4] Write failing tests for guarded key mapping, held-key release, stale frames and no input on pause or result screens in `FormulaERacingAgent/tests/unit/test_actions.py`.
- [ ] T033 [P] [US4] Write failing tests for predicted lane/jump choices, obstacle avoidance and unsafe adjacent lanes in `FormulaERacingAgent/tests/unit/test_planner.py`.
- [ ] T034 [P] [US4] Write failing mocked lifecycle tests for all independent permissions, focus/consent loss, hits, unknown restart behavior, interruption and decision records in `FormulaERacingAgent/tests/integration/test_driving_loop.py`.

### Implementation

- [ ] T035 [US4] Implement native Windows foreground activation and fail-closed game-window/process identity verification in `FormulaERacingAgent/src/formula_e_agent/control/window_focus.py`; never rely on emulated browser focus.
- [ ] T036 [US4] Implement explicit per-run owner confirmation, withdrawal and persisted confirmation/release records in `FormulaERacingAgent/src/formula_e_agent/control/owner_consent.py` and `FormulaERacingAgent/src/formula_e_agent/persistence/repository.py`.
- [ ] T037 [US4] Extend `FormulaERacingAgent/src/formula_e_agent/control/run_guard.py` to require organiser permission, enabled automation, fresh frames, foreground identity, owner consent and safe running state for every action; revoke and release on loss.
- [ ] T038 [US4] Implement guarded Up, Down and Space actions and held-key release in `FormulaERacingAgent/src/formula_e_agent/control/actions.py`; never send Space to a result screen.
- [ ] T039 [US4] Implement an avoid-first predictive lane/jump planner in `FormulaERacingAgent/src/formula_e_agent/strategy/planner.py`.
- [ ] T040 [US4] Connect perception, guarded actions, decisions, terminal classification and fail-closed hit handling in `FormulaERacingAgent/src/formula_e_agent/experiments/runner.py`; do not enable automatic restart until its behavior and permission are verified.
- [ ] T041 [US4] After organiser permission and owner approval only, verify keyboard delivery, restart behavior and the baseline clean-run rate over at least 20 attempts against SC-004 in `FormulaERacingAgent/README.md`; otherwise record these outcomes as blocked.

**Checkpoint**: Offline control remains disabled by default; live claims require T041's external prerequisites and
observations. Every run requires new consent.

## Phase 7: User Story 5 - Learn from recorded runs (P5)

**Goal**: Version driving policies and compare clean-run rate and verified results using reproducible local data.

**Independent test**: Feed fixed attempts to two policy versions and verify denominators, ancestry, history and
exclusion of hit, invalid, interrupted and unverified runs.

- [ ] T042 [P] [US5] Write failing policy-version, reproducible evaluation, clean-run denominator and persistence tests in `FormulaERacingAgent/tests/unit/test_policy_metrics.py`.
- [ ] T043 [US5] Persist policy ancestry, training runs and clean-run metrics in `FormulaERacingAgent/src/formula_e_agent/persistence/repository.py`.
- [ ] T044 [US5] Evaluate policy versions from recorded attempts, counting every started attempt in the denominator, in `FormulaERacingAgent/src/formula_e_agent/experiments/runner.py`.
- [ ] T045 [US5] Produce policy-history and progress reports in `FormulaERacingAgent/src/formula_e_agent/reporting/summaries.py` and expose them in `FormulaERacingAgent/src/formula_e_agent/__main__.py`.
- [ ] T046 [US5] When authorised run evidence exists, evaluate the final policy on at least 20 attempts against the SC-005 90% clean-run target in `FormulaERacingAgent/README.md`; otherwise report the target as unverified.

## Phase 8: User Story 6 - Optimise the whole run (P6)

**Goal**: Combine measured tactics, setup and policy evidence, ranking clean verified results by distance then
time and full-route finishes by fastest time.

**Independent test**: Fixed recorded runs establish measured tactic effects, layout-repeatability fallback and
distance-first ranking while excluding hit, incomplete and unverified results from full-route best time.

- [ ] T047 [P] [US6] Write failing tests for measured drafting/strip tactics, setup-specific lane changes and no-hit priority in `FormulaERacingAgent/tests/unit/test_tactics.py`.
- [ ] T048 [P] [US6] Write failing tests for route-layout repeatability and visible-only fallback in `FormulaERacingAgent/tests/unit/test_layout_model.py`.
- [ ] T049 [P] [US6] Write failing tests for clean verified distance/time ranking and fastest full-route finishes in `FormulaERacingAgent/tests/unit/test_result_ranking.py`.
- [ ] T050 [US6] Implement measurable owner-guided tactics and safe setup-conditioned lane changes in `FormulaERacingAgent/src/formula_e_agent/strategy/tactics.py`; do not treat unmeasured features as beneficial or jump surge strips.
- [ ] T051 [US6] Persist road-feature observations and expose layout predictions only after repeatability is demonstrated in `FormulaERacingAgent/src/formula_e_agent/strategy/layout_model.py` and `FormulaERacingAgent/src/formula_e_agent/persistence/repository.py`.
- [ ] T052 [US6] Combine avoid-first decisions, measured drafting/strip tactics and confirmed layout predictions in `FormulaERacingAgent/src/formula_e_agent/strategy/planner.py`.
- [ ] T053 [US6] Compare clean verified policy/configuration results by distance then time, keeping the fastest verified full-route result separately, in `FormulaERacingAgent/src/formula_e_agent/experiments/runner.py`.
- [ ] T054 [US6] Report tactic evidence, leaderboard snapshot, best clean result and policy trends in `FormulaERacingAgent/src/formula_e_agent/reporting/summaries.py`.
- [ ] T055 [US6] When authorised comparable run evidence exists, evaluate SC-006's 10% distance or full-route time improvement against the baseline in `FormulaERacingAgent/README.md`; otherwise report the target as unverified.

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
