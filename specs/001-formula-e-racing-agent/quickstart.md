# Developer Quickstart: Formula E Racing Agent

**Feature**: [spec.md](./spec.md)  
**Status**: The package and read-only catalogue were migrated from the earlier EDMFoundation worktree. The
offline suite, CLI help/version and locked dependency setup have been verified in private-ai-engine; the
catalogue command has not yet been checked against the live game here.

## Prerequisites

- Windows desktop with Python 3.12 and Microsoft Edge Stable installed.
- `uv` installed and available on `PATH` for creating the project environment.
- AVEVA account access to the game. The project owner completes sign-in and MFA interactively.
- Confirmation from the game's organisers that automated play is allowed, including ending a run after a hit and
  restarting, before any game input is enabled. Every run is verified, saved and counted on the leaderboard.
- The owner stays present and keeps the dedicated game window visible and in the foreground while the agent is
  attached. A per-run owner confirmation is also required before the agent may control the window.

## Create the development environment

From the repository root:

```powershell
Set-Location .\FormulaERacingAgent
uv sync --python 3.12 --extra dev
```

The lock file and package manifest define the dependencies. Do not install PyTorch or Stable-Baselines3 in the
initial environment; those are deferred until the rule-based baseline is measured.

## Run offline checks

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Unit tests use synthetic or explicitly permitted recorded frames and mocked browser/input boundaries. They do
not open the live game or require AVEVA sign-in.

The read-only catalogue recognizes the observed surge-strip and slipstream guide screens only when visible
and fully matched. Its `unobserved_guide_mechanics` output names missing or changed screens; this has been
checked with mocks and an isolated synthetic Edge page, not with the live catalogue command.

The CDP screencast source is currently observation-only and is not exposed by the CLI. Its receipt time and
optional frame-swap timestamp do not establish capture age; synthetic Edge frames sometimes reported swap
timestamps ahead of the local wall clock. Do not use these observations to authorize driving. Track geometry
and viewport scaling must also be verified by the caller.

The partial HUD reader recognizes documented charge/power, velocity, run-time and paired route-distance text formats and visible
status and pause/result/finish indicators. Missing or conflicting values remain unknown; the reader itself does not identify a
running state (the separate `RunningStateTracker` does so only while the run time advances). The catalogue's text-based screen detector also leaves an otherwise unrecognized screen unknown;
charge and distance text alone do not prove a running race. The offline-tested result reader parses observed verification and telemetry text only from the visible
result panel; an observed verification message is not proof of association with a recorded race. Image-only fallback,
route-stop position and live HUD/result comparison remain outstanding. Neither reader is exposed by the CLI.
The result parser also recognizes the specifically observed "Battery empty in Calais" heading with the 0%
explanation as charge-empty evidence, and the observed "Wrecked at sea, Calais to Dover" floating-cargo
collision as a hit-ending. These are separate from verification and the telemetry hit count. Other endings
remain unknown; the observation does not classify or update a saved race.

Setup evaluation, individual measurement and recommendation records can be persisted locally. A verified
recommendation requires a clean game-verified race for the same configuration, but this alone does not establish
comparative performance; verification is an explicit caller assertion. Live Garage measurement capture and
restoration verification are not yet implemented.

The offline experiment selector can record a single-variable proposal and its rationale as a planned experiment,
checking the stored baseline choices and optional policy reference. This does not verify that the baseline was
fitted, apply the candidate, start a race, or derive poor-setup classifications from race evidence.
To create a local proposal, prepare a JSON manifest using the actual saved baseline ID and caller-observed free
option labels, for example:

```json
{
  "baseline_configuration_id": "BASELINE_ID",
  "options": {
    "power_delivery": ["Balanced", "Attack"],
    "aerodynamics": ["Balanced"],
    "tyres_and_chassis": ["Balanced"]
  },
  "candidate": {
    "power_delivery": "Attack",
    "aerodynamics": "Balanced",
    "tyres_and_chassis": "Balanced"
  },
  "candidate_previously_poor": false,
  "rationale": "Compare the power-delivery choice"
}
```

`candidate_previously_poor` is a required caller assertion, not an automatic assessment. If true, include a
nonempty `retest_reason`; if false, omit it. An optional `policy_version_id` must already exist locally. The
option labels and classification are not verified against the game or race evidence. Then run:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent plan-experiment proposal.json
.\.venv\Scripts\python.exe -m formula_e_agent experiment-summary EXPERIMENT_ID
.\.venv\Scripts\python.exe -m formula_e_agent create-experiment-candidate EXPERIMENT_ID
.\.venv\Scripts\python.exe -m formula_e_agent link-experiment-race EXPERIMENT_ID RACE_ID
```

The candidate command records a local proposal only; it validates the baseline snapshot but does not fit the
configuration, verify that the baseline was fitted, or start a race.
The link command changes only the local database. It requires the race's stored configuration to match the
snapshotted baseline or its single-variable candidate, and its policy reference to match the experiment.
It refuses to reassign a race or use a proposal lacking the complete baseline snapshot. Recorded links and
status do not prove a setup was fitted or that a controlled comparison occurred. Completed and invalid
experiments cannot be changed through this command.
No setup changes are made by this storage layer.
To report setup records against a caller-supplied option matrix, save the `options` object from the example
above as a standalone JSON object in `options.json`, then run:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent setup-coverage EVALUATION_ID options.json
```

The report lists combinations with at least one stored measurement record, combinations with no mapped record,
the associated configuration and measurement IDs, saved measurement details and provenance, and configurations
whose choices cannot be mapped. The
option matrix is caller-supplied; the command does not verify that options are free or available. A recorded
combination does not prove measurements are complete, fitted, non-preview or comparable, and an unmapped
configuration must not be interpreted as absent. When measurements exist, the report also includes the
provisional controlled-test comparison, including ignored and excluded records; otherwise its comparison status
is `no_measurements`. The comparison uses the entire evaluation, including configurations that could not be
mapped to the supplied matrix.
An offline cell parser recognizes the observed acceleration, top-speed and charge-use formats, preserving raw
text and reporting unsupported or missing values. Its development-preview flag is caller-supplied and persisted;
unknown and unfitted-preview measurements are excluded from comparisons.
A read-only table reader and atomic measurement recorder have been tested with mocked data and a synthetic Edge
page only. The reader is not exposed by the CLI and has not been verified against the live game.
An injected evaluation workflow tests approval and restoration with a mock adapter only; preview behavior has not
been verified in the live Garage, and no live setup-changing adapter is available. The mocked restoration
check rejects unexpected states even if applying a candidate fails, but it is not atomic and cannot detect
changes away from and back to the same values.

To compare saved measurements for an existing evaluation without connecting to the game:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent compare-setups EVALUATION_ID
```

The command reports a provisional Pareto frontier, dominated and excluded configurations, and ignored measurements.
It requires the original and compared configurations to contain matching known fitted development levels in
`component_settings.development_levels`, with integer values for Pace, Range, Regen, Slipstream and Resilience.
It compares only acceleration, top speed and clear-air charge use; it does not predict race results or choose
among incomparable trade-offs. Missing evidence is reported rather than inferred. Reading an older database may
add nullable measurement-provenance columns; existing values remain unknown.

To rank existing locally recorded results without connecting to the game:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent rank-races
.\.venv\Scripts\python.exe -m formula_e_agent rank-races --configuration CONFIGURATION_ID --policy POLICY_VERSION_ID
.\.venv\Scripts\python.exe -m formula_e_agent rank-races --experiment EXPERIMENT_ID
```

All filters are optional and combine by intersection. The report ranks clean, ended, game-verified races with known start and end times by
distance then time, lists excluded records and separately reports the fastest full-route finish. No qualifying
result produces `no_clean_results` and exit code 2. Mixed target distances are rejected; equal targets do not
establish that game versions, route conditions or other circumstances are comparable. An experiment link does
not prove that the linked races were controlled or representative.

To compare saved road-feature records from two races, choose an appropriate distance tolerance in game-km:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent compare-layouts RACE_ID_1 RACE_ID_2 --tolerance-km 1
```

The tolerance is an example, not a calibrated threshold. A match does not establish repeatability; a missing
record does not prove a feature was absent. The report is not suitable for driving.

To inspect a race's recorded road-feature observations and optional effects:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent road-feature-evidence RACE_ID
```

The report includes race context and saved evidence references. An empty list or missing effect does not establish
absence or zero, and recorded effects do not establish causation, benefit or a safe driving tactic.

To evaluate a fixed, owner-selected set of stored attempts, or all recorded attempts for a policy and configuration:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent evaluate-policy POLICY_ID CONFIGURATION_ID RACE_ID_1 RACE_ID_2
.\.venv\Scripts\python.exe -m formula_e_agent evaluate-policy POLICY_ID CONFIGURATION_ID RACE_ID_1 RACE_ID_2 --save
.\.venv\Scripts\python.exe -m formula_e_agent evaluate-policy POLICY_ID CONFIGURATION_ID --all-attempts --save
.\.venv\Scripts\python.exe -m formula_e_agent policy-history POLICY_ID
.\.venv\Scripts\python.exe -m formula_e_agent policy-progress POLICY_ID CONFIGURATION_ID
.\.venv\Scripts\python.exe -m formula_e_agent compare-policy-snapshots BASELINE_SNAPSHOT_ID CANDIDATE_SNAPSHOT_ID
.\.venv\Scripts\python.exe -m formula_e_agent compare-sample-improvement BASELINE_SNAPSHOT_ID CANDIDATE_SNAPSHOT_ID
```

Each selected ID must belong to that policy and configuration. `--all-attempts` cannot be combined with selected
IDs; it includes every matching record at evaluation time, including those with unknown start times. It cannot
establish that every actual attempt was recorded. The report includes the evaluated IDs and counts all
known started attempts, including hits, invalid and interrupted runs. If a start time is unknown or invalid, the
rate is unknown and the command exits with code 2. Selecting only successful attempts would bias the result; this
command rejects mixed route targets but does not establish that the selection is complete, representative or
meets the 20-attempt targets. The `sample_targets` fields check the minimum 20 known-start attempts and the
50% baseline and 90% final thresholds on the selected sample; they are unknown if the rate is unknown and do
not verify SC-004 or SC-005. By default evaluation does not save a snapshot; `--save` records the selected race
facts, evaluation, selection mode, rule version and UTC time. Even an unknown rate is saved when requested, while still returning
exit code 2. `policy-history` lists the policy ancestry and stored snapshots for that policy; they preserve evidence after race records change, but
do not establish comparable conditions or learning. Snapshot creation fails explicitly if evidence contains
non-finite numbers. Older snapshots report an unknown selection mode in comparison and progress reports. The
recorded selection mode does not independently prove that every actual attempt was captured.

The comparison command re-evaluates the saved attempt evidence and rejects inconsistent snapshots, different
configuration IDs, different known route targets and unsupported or different evaluation methods. Its deltas
are candidate minus baseline: rate in fractions, distance in the recorded game units, and time in seconds.
The best-time delta is available only when both best distances match. Empty samples or unknown results remain
unknown. Matching IDs and targets do not prove that the setup or conditions were comparable; the chosen samples
may overlap or be biased. Policy metadata and training-run counts in the report are current, not historical
snapshot values.

`compare-sample-improvement` accepts different configurations and replays the saved evidence, rejecting
different known route targets and unsupported or inconsistent snapshots. It compares the best clean verified
distance, or the fastest clean verified full-route time when both samples contain a finish, against 10%.
Missing results and a zero baseline distance make the result unknown. The reported threshold is sample
arithmetic, not proof of SC-006: selections, fitted configurations and comparable conditions are not verified.

`policy-progress` replays saved snapshots for the selected configuration across the specified policy's ancestry,
in evaluation-time order. It includes the target distance and sample-specific clean-run rate, ranking, mean
verified distance and mean time for clean full-route finishes. Missing results stay unknown. It fails on malformed
or unsupported snapshots rather than silently dropping them. The samples can overlap or have different targets
and conditions; a chronological listing does not establish a trend or learning. Policy metadata is current.

The motion-association helper currently operates only on caller-supplied detections and capture timestamps. It
reports ambiguous matches as unknown and rejects stale or geometrically inconsistent frames. A horizontal
front-alignment estimate is not a collision prediction, and timestamps supplied by the observation-only
screencast have not been verified for control. Experimental heuristics find possible cones, tyre stacks, striped barriers and
visible surge-strip segments when supplied calibrated lane boundaries, but cannot establish that an empty lane is safe.
An obscured strip was missed in the small recorded sample. A two-threshold tyre heuristic matched 13 of 13
hand-marked stacks in six calibration clips at original size and after resizing to 748 by 350 pixels,
with no extra or ambiguous candidates in those clips or five selected no-tyre clips. The earlier heuristic
missed all 13 resized stacks. This is not an independent accuracy measurement; other recognition and driving
integration remain outstanding. A further selected frame from the same run contained five marked stacks;
all five matched at original size and three after resizing, with no extra candidates.

To inspect possible player-like appearances in an offline track crop:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent inspect-player C:\path\to\track.png C:\path\to\player-template.png --threshold 0.8
```

Provide a non-uniform, same-scale image crop as the template. The command reports normalized-correlation
scores and image-pixel bounding boxes, suppressing nearby matches within half a template width and height and
returning at most ten candidates; `truncated` reports if more were found after suppression. The example
threshold is not calibrated. Rescaling, overlays, jumping and different appearances can cause misses, and
other objects can match. The result cannot establish player identity, lane, frame age or safety; do not use it
for driving. Do not put private frames or templates in the repository.

Optionally add `--lane-edges TOP DIVIDER1 DIVIDER2 BOTTOM` using four ordered image-pixel boundaries.
The output includes `candidate_lane` only for one non-truncated reported match whose entire template box is
within one lane; otherwise it is `null`. Suppression can hide nearby candidates, the template may include
background, and a jumping or lane-changing car can cross a boundary. This is a geometric hypothesis, not
proof of player identity or lane, and must not be used for driving.

To compare player-appearance candidates with annotated crops without opening the game:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent measure-player C:\path\to\player-sample.json --threshold 0.8 --overlap 0.5
```

The UTF-8 sample uses paths absolute or relative to the sample file. Each frame has a unique ID and either
one manually annotated player box as `[left, top, right, bottom]` in image pixels (right and bottom exclusive),
or `null` when the player is known to be absent:

```json
{
  "template": "player-template.png",
  "frames": [
    {"id": "frame-001", "image": "frame-001.png", "player": [100, 260, 200, 300]},
    {
      "id": "frame-002",
      "image": "frame-002.png",
      "player": [100, 260, 200, 300],
      "lane_edges": [257, 320, 386, 455],
      "expected_lane": 1
    }
  ]
}
```

Use the same image scale for the template and every frame. The report compares full boxes using the supplied
two-dimensional intersection-over-union threshold and lists candidate indices that overlap or do not overlap
the annotation. Multiple overlaps are ambiguous; if candidates are truncated, the match status is unknown
and false-candidate counts are lower bounds. `absent` means the supplied annotation asserts the player is
absent, not that the detector proved absence. Suppressed candidates are not counted.
For lane scoring, supply both `lane_edges` and the manually labelled `expected_lane` (1 to 3) on a frame
with a player box. On a frame where the player is known absent, set `player` and `expected_lane` to `null`.
The optional lane result reports `correct` only when the candidate overlaps the annotated player and its
lane matches; a wrong candidate or lane is `incorrect`, a missing or ambiguous lane is `unknown`, and an
absent-player annotation is `not_applicable`. False candidates are still reported separately for such frames.
Thresholds, annotation
quality, independent sampling and representative coverage are not verified; this does not establish SC-003,
SC-010, player identity or lane, or authorize driving.

To score a previously prepared offline sample without opening the game:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent evaluate-perception C:\path\to\moments.json
```

The UTF-8 JSON file is a nonempty array of moments, for example:

```json
[
  {
    "id": "moment-001",
    "expected": {"player_lane": 2, "obstacle_lanes": [1, 3], "indicators": ["DRAFTING"]},
    "observed": {"player_lane": null, "obstacle_lanes": [1], "indicators": ["DRAFTING"]}
  }
]
```

Use unique IDs, lane numbers 1 to 3, unique lane and indicator arrays, and consistent exact indicator text.
Annotations must be complete; `null` is allowed only for unknown observed components, while an empty array
means known absence. Every moment counts in the accuracy denominator and is correct only when all three
components match. The report separately counts misses and false positives for known obstacle-lane and indicator
sets; these count lane/indicator values, not individual objects. Unknown components do not count as misses or
false positives. IDs for incorrect and unknown moments are included. Invalid or duplicate data is rejected.
The sample's 95% threshold result is arithmetic only: the command does not run perception, verify annotations,
sampling independence or representativeness, establish SC-003, or measure SC-010 update rate or action freshness.
Do not use the report for driving or put private recordings, credentials or session data in the repository.

To run one experimental detector against annotated local track crops:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent measure-detector C:\path\to\detector-sample.json --overlap 0.3
```

The UTF-8 sample identifies one detector and includes every visible instance of that kind in each selected
frame. Image paths are absolute or relative to the JSON file; coordinates and lane edges are in pixels of the
referenced image. For example:

```json
{
  "kind": "possible_cone",
  "frames": [
    {
      "id": "frame-001",
      "image": "frame-001.png",
      "lane_edges": [257, 320, 386, 455],
      "annotations": [{"lane": 1, "left_x": 200, "right_x": 221}]
    }
  ]
}
```

Supported kinds are `possible_cone`, `possible_barrier`, `possible_tyre_stack` and
`possible_surge_strip_segment`. Annotate the visible strip segment rather than an inferred full strip.
An empty `annotations` array asserts that the selected kind is absent in that frame. Use unique frame IDs and
calibrate lane edges for each image. The report includes annotations, candidates and zero-based indices for
unique matches, missed annotations, false-positive detections and ambiguous annotations/detections. A match
requires the same lane and horizontal interval intersection-over-union of at least `--overlap`, which must be
greater than 0 and at most 1. A many-to-one or one-to-many overlap is ambiguous, not a match, miss or false
positive. The example threshold is not calibrated; select it before evaluation and document its justification.
The report covers only the selected class, assumes the annotations are exhaustive, does not verify provenance or
independence and is not whole-moment SC-003 accuracy, SC-010 throughput, or evidence that a lane is safe.

The offline avoid-first planner requires explicit lane-clearance, safe-entry, collision and jump evidence, as well
as measured maneuver times. These inputs are not provided by the experimental detectors; do not connect its
decisions to game input without independently validated perception, timing and all control safeguards.
The recorded-consent wrapper accounts for elapsed safety-check time in the supplied frame age, but does not
verify that age or the capture timestamp, and its checks are not atomic with input.
An offline lifecycle applies the caller-supplied guard before planning and latches a stop on denial, unknown
planning facts, interruption or evaluation error. It is not a continuous monitor and does not send keys or
verify consent, focus or freshness. An optional offline wrapper records successfully evaluated steps as proposals,
not delivered actions; ordinary evaluation exceptions are recorded as failures and re-raised. If recording also
fails, both errors are reported and the lifecycle remains stopped. Decision outcomes can be completed once.
Do not include credentials, session data or personal information.
The separate mockable key boundary reports both an input/safety failure and a failed release, keeping an
uncertain release pending for retry. A safety denial, invalid action or input/release failure permanently
stops that boundary; later safe-looking inputs cannot resume it. This does not revoke consent or establish a
new run, and the boundary is not a continuous monitor on its own (the loop watchdog is a separate, unconnected piece).
An offline sequential wrapper combines that boundary with recorded run consent and a native-window probe.
On a detected safety denial, safety-read failure or explicit stop it revokes consent before attempting key
release, then records the release. Its optional, one-time window activation verifies recorded consent before
and after the request, and stops on denial or withdrawal. The consent prompt names the run and controls and
warns that Space starts a scored run and must not be pressed on the result screen. Cleanup failures are
reported and can be retried. Focus is only checked at
call time, other safety facts remain caller-supplied, and
there is no atomic focus/consent-to-input guarantee or continuous monitor, and the SendInput adapter has not been
used with the game. It must not
be used to authorize driving.
An offline control simulation connects the proposal lifecycle and that wrapper using only an in-memory
keyboard. It records outcomes as simulated, blocked or stopped, never as delivered game actions. Caller-supplied
observations and safety facts, point-in-time focus checks and simulated events do not establish live-control
safety. It requires a running race record, supports explicit interruption, can optionally use the loop watchdog
(`watchdog_deadline_ns`, `start_watchdog`, `close`), and cannot restart or drive the game.
The offline live-readiness building blocks are `capture.freshness` (calibrated frame age),
`perception.running_state` (running only while the run time advances; warm it up before stepping the lifecycle),
`control.safety_context.build_safety_context` (fail-closed assembly of the guard facts),
`control.keyboard.SendInputKeyboard` (an unconnected SendInput adapter that must only sit behind the guarded
wrappers), `control.watchdog.LoopWatchdog` (releases held keys after a missed 250 ms deadline) and
`experiments.finalisation` (classifies a verified result and finalises or interrupts a running race). Their limits,
calibration thresholds and deadlines are untested against the game; a live calibration, running-state check,
run-hit perception and window-probe validation are still required.
Unknown frame ages can be recorded as null; they never authorize control. Opening a database with the standard
older decision schema migrates it transactionally, preserving existing records and schema objects. An unsupported
custom decision schema fails explicitly and must be inspected before retrying.
Road-feature records are also available offline, including optional supplied effects and same-race decision links.
An offline comparison reports unique matches, unmatched records, ambiguous matches and unknown lanes across two
races using a caller-supplied distance tolerance. It does not infer that a feature was absent, establish comparable
conditions, infer causation or establish repeatable layouts. It is not connected to perception or control.

## Inspect an offline track crop

With an owner-permitted image already cropped to the track, run from `FormulaERacingAgent`:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent inspect-frame C:\path\to\track.png --lane-edges 257 320 386 455
```

Supply the four lane boundaries in the image's own pixel coordinates: road top, first divider, second divider,
and road bottom. The values above are only an example for a particular 1199-by-490 crop; inspect and calibrate
each image geometry rather than assuming they apply. The command emits JSON with possible cones, tyre stacks, striped barriers
and strip segments, the supplied geometry, unknown capture age, unimplemented observations and a safety warning. It does
not open the browser, access the game, save the image or send input. The output is not suitable for driving.

To time the same four experimental detectors on that decoded image:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent benchmark-frame C:\path\to\track.png --lane-edges 257 320 386 455 --iterations 100
```

The command performs one warmup, then measures 1–1000 repetitions with a monotonic clock. It reports elapsed
time, batch-average processing time and frames per second for the four detectors only. It also reports minimum
and maximum individual detector-pass times and how many passes took at least 100 ms; the batch average includes
timing and loop overhead. Repeating one image is not a
representative run; capture, decoding, player/HUD recognition, tracking, action processing and frame age are
excluded. Neither the rate nor the per-pass count establishes the SC-010 threshold or authorizes driving.

## Verify game access

1. Start the dedicated Edge profile with a local debugging port. Keep the profile folder outside the repository:

   ```powershell
   & "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --remote-debugging-port=9222 `
     --user-data-dir=C:\Git\Temp\formula-e-edge-profile --no-first-run --new-window https://game.agenticengineering.aveva.com/
   ```

2. If the window redirects to AVEVA sign-in, complete sign-in and MFA yourself in that window.
3. Start the application. It attaches to `http://127.0.0.1:9222`, finds the game tab and continues only after it
   confirms that the game interface is showing.
4. If the page remains at sign-in or shows an error, the application must stop and show the visible failure.
   The owner should complete sign-in in the dedicated browser window and retry. Do not provide passwords, tokens
   or MFA codes to the application or store them in the repository.
5. Re-verify access when the session expires or a new browser profile is used.
6. Close the dedicated Edge when finished, because any local process can use its debugging port.

The browser profile is dedicated to this project, persists only on the local workstation and is excluded from
version control. Treat it as sensitive because it contains authenticated session data.

## Supervised live-readiness checks

These four commands prepare a supervised session. They only observe: none sends a key, clicks, starts or restarts a
race, or authorizes driving. Run them from `FormulaERacingAgent` with the game loaded in the dedicated Edge window.
Exit code 0 means the check passed, 1 means it ran and failed, 2 means it could not run or its options were refused.

1. **Window identity.** Click the game window, then run it with the text its title must contain:

   ```powershell
   python -m formula_e_agent check-window --title-contains "<text from the game window title>"
   ```

   It waits `--start-delay-seconds` (default 5) so you can bring the window to the foreground, pins that Edge
   window by process and handle, then re-verifies it `--samples` times. It never activates a window, never repeats
   the title of a window it rejects, and does not show that the page inside is the game.
2. **Capture latency.** On a screen with no race in progress:

   ```powershell
   python -m formula_e_agent check-capture-latency --allow-page-overlay
   ```

   This times the page's own screencast by briefly covering the page with a magenta marker that ignores the pointer,
   then removing it. The flag is required because it temporarily changes what the page shows; nothing in the page is
   read. The figures measure page change to frame arrival, not monitor display lag. A calibration lives in one
   process's clock, so a driving process must measure its own at start-up; this command shows whether the stream is
   fast and steady enough (at least 30 samples, none above 50 ms, no timeouts) and what the distribution looks like.
3. **Running state.** Watch the HUD while you run or stop the game yourself, once with each expectation:

   ```powershell
   python -m formula_e_agent check-running-state --expect not_running --duration-seconds 10
   python -m formula_e_agent check-running-state --expect running --duration-seconds 15 --output running.json
   ```

   It reports how the tracker classified each HUD reading, including dropouts after the first running sample and
   run-time regressions. `--output` records the readings to a new file and never overwrites one.
4. **Tuning offline.** Re-judge a recording with another stall window without touching the game:

   ```powershell
   python -m formula_e_agent replay-running-state running.json --stall-ms 750 --expect running
   ```

The default stall window (500 ms) and watchdog deadline (250 ms) are untuned, and these checks do not perceive hits
taken, supply an organiser reference or grant per-run consent. Live driving stays disabled until all of them are met.
Frame ages, deadlines and stall windows all use `formula_e_agent.clock.now_ns` (a high-resolution clock): on Windows
Python 3.12, `time.monotonic_ns` only ticks every 15.6 ms.

## Catalogue visible game information

With the game loaded in the dedicated Edge window, run from `FormulaERacingAgent`:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent catalogue
```

The command reads rendered page text only, prints and saves a filtered catalogue, and never sends input. The
default database is `%LOCALAPPDATA%\FormulaERacingAgent\agent.sqlite3`. If it reports an authentication error,
follow the owner-mediated sign-in steps above; the application does not enter credentials or MFA.

After selecting another screen yourself, run `.\.venv\Scripts\python.exe -m formula_e_agent catalogue --append
<catalogue_id>` with the previous output's ID. This saves a new combined snapshot; use its ID for the next screen.
`unobserved_categories` lists categories with no recognized facts, not a completeness guarantee.
`unobserved_setup_categories` lists setup dimensions without a recognized displayed selection in the combined
snapshot. A displayed choice may be an unsaved candidate; previous snapshots may no longer be current.
The catalogue recognizes the guide's lane/jump mappings and distance-first goal when matching text is visible;
it does not yet extract component levels, full option descriptions or complete scoring rules. Live command
coverage is unverified.

## Planned setup evaluation

The offline comparison described above is provisional; live Garage collection is not implemented yet. The planned
evaluation will read the Garage's visible controlled-test measurements for each of the 27 free combinations of
Power delivery, Aerodynamics, and Tyres and chassis. It will
show the evidence and trade-offs in a provisional recommendation; the game explicitly says these tests do not
predict race distance. Verified race results, not the controlled measurements alone, determine whether a setup
is actually better.

The Garage's candidate preview should be used without fitting when possible. If inspecting a candidate changes a
saved choice, the evaluation must capture the original setup, require owner permission before temporarily
changing it, restore the original settings, and verify that restoration. A recommendation is fitted only after
the owner approves it. Development tiers are never changed or purchased.

## Stage order

1. Catalogue the game screens, car setup, controls, route, scoring and leaderboard rule under owner supervision,
   reading only what the page shows.
2. Read and record the Garage's setup measurements and produce a provisional recommendation, without buying
   development or leaving a candidate setup fitted.
3. Validate screen capture, HUD reading, native foreground-window identification and stale-frame handling offline
   or with observation only. Do not send live keyboard input in this stage.
4. Before each permitted driven run, the application brings the Edge game window forward and asks the owner in a
   native confirmation dialog to approve control of that named window and screen for the run, listing the
   Up/Down/Space keys. After the owner confirms, the application restores the game window to the foreground and
   verifies native Windows foreground state. It sends no input if focus cannot be verified; it stops and releases
   keys on focus loss, revoked consent, stale frames, pause, hit or terminal state.
5. After organiser permission is confirmed, test a fixed configuration with the transparent rule-based driver and
   the owner's tactics. On a hit, the driver abandons the run (FR-028); verify the restart control's behaviour
   before allowing automatic restarts.
6. Record race, decision and road-feature data in local SQLite; compare controlled setup experiments; measure each
   tactic; check whether layouts repeat between runs.
7. Add advanced learning only after the baseline and environment reset behavior are measurable.

Run-outcome milestones from the 26 Nov 2026 leaderboard snapshot: pass Dover (1,240 km), reach at least
1,475.378 km, reach Cambridge (1,480 km), then finish in under 143.0 s. These are reference benchmarks, not
guaranteed future ranks.

## Live-test boundaries

Live-game checks require a signed-in owner session, organiser permission, automated-run enablement, a visible
frontmost game window and the owner watching. The owner must confirm each run separately. They do not run in CI.
Every run the agent starts is verified, saved and counted, so:

- Never send input on the result screen, where Space starts another scored run.
- Use the native Windows foreground-window check; Playwright page focus and visibility are not sufficient because
  CDP focus emulation can report the page focused even when its window is covered.
- Stop input immediately and release held keys when the game loses foreground focus or the owner withdraws
  confirmation. A subsequent run requires a new owner confirmation.
- Restart after a hit only in sessions where automated runs are enabled and the restart behaviour has been
  verified. If the result screen already shows or the safe restart path is unknown, request owner intervention.
- Never read, patch or call game internals or game APIs.
- Never spend development budget.

Keep captured evidence, databases and browser profile data out of source control. Stop a run when
authentication, frame freshness, capture confidence or input delivery is uncertain.
