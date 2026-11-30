# Formula E Racing Agent – Autonomous Learning & Optimisation

An autonomous AI agent that learns to play the browser-based Formula E racing game at
<https://game.agenticengineering.aveva.com/>.

The agent interacts with the real game, learns the car configuration and track characteristics,
optimises electric energy usage and develops a racing strategy through observation,
experimentation and repeated races.

> **Goal:** complete the full race distance specified by the game in the shortest possible time.
> A fast run that crashes before the finish is **not** a successful result.
>
> **Working goal (confirmed by the owner on 26 Nov 2026):** reach the furthest distance on the game's route while
> taking the least time. This is how the game's leaderboard ranks runs: furthest route distance first, with a
> faster time breaking a tie. Runs in which the car is hit are not successful results. See
> [Driving strategy](#driving-strategy).

## Status

The isolated Python package, local SQLite schema, preliminary disabled-by-default safety guard, and read-only
catalogue command have been migrated to private-ai-engine and pass offline tests. The catalogue has not yet
been checked against the live game from this repository. Complete track perception, native window-focus checks, per-run
consent and driving are not implemented. No automated race-control input has been sent; live driving remains gated on
organiser permission and explicit owner enablement. See the
[feature specification](../specs/001-formula-e-racing-agent/spec.md),
[technical plan](../specs/001-formula-e-racing-agent/plan.md), and
[developer quickstart](../specs/001-formula-e-racing-agent/quickstart.md).

The text-based catalogue screen detector does not establish that a race is running: charge and distance
text alone are insufficient evidence. Unknown screens cannot authorize input.

The capture foundation includes a newest-frame buffer that rejects frames aged 100 ms or more when supplied a
verified monotonic capture time, plus a scaled track crop. A separate CDP screencast source provides
observation-only frames and has been tested on an isolated synthetic Edge page. It exposes receipt time and the
optional CDP swap timestamp, not a verified capture age. It is not integrated into the CLI or an autoplay loop
and cannot authorize driving until capture freshness is independently verified.

The offline run guard requires caller-supplied foreground, run-consent and capture-freshness assertions. It
does not independently verify them, revoke consent or release keys; it is not connected to game control.
A separate Windows native identity probe and activation request have mocked tests but have not been validated
against or bound to the game window. Activation checks identity before requesting foreground and checks it again
afterwards. The activation helper requires an explicit authorization argument, not a verified consent record;
neither check is atomic with activation or a later action, and neither can authorize driving.
An offline consent helper can save a run- and window-bound confirmation before returning a mocked grant, and
revoke it before recording a release. A failed release write leaves the in-memory grant revoked and can be
retried. Persisted records are audit evidence, not reusable grants. The database timestamp safeguards require
connections initialized with the package's database helper. No real confirmation UI is connected.
An isolated mocked input boundary checks supplied safety state and releases tracked keys on failed checks; it
reports both the original failure and any release failure, retaining uncertain releases for retry. A denied
check, invalid action or input/release failure permanently stops that boundary, even if supplied state recovers.
It does not revoke consent, enforce a new run, monitor focus or consent automatically, or provide a live keyboard
adapter.
An additional mockable sequential wrapper combines the recorded grant, a native-window probe and the key
boundary. On a detected safety denial, safety-read failure or explicit stop it revokes the grant before
attempting key release, then records the release. Failed cleanup and recording are reported and can be retried.
An invalid stop reason also triggers a safety stop and is reported as an error.
Its activation request checks the matching recorded grant before and after the focus request, stops on denial
or withdrawal, and cannot be repeated or used to reacquire focus after input begins. These checks are sequential,
not atomic with the native request.
The wrapper reads caller-supplied safety facts before checking foreground identity and rechecking recorded consent, and
conservatively adds the elapsed safety-check time to a valid supplied frame age. A backwards clock fails closed.
This only accounts for elapsed time since the check began; it does not verify the supplied age, capture time,
or freshness after the check.
It checks focus only at the time of each call,
relies on caller-supplied screen, freshness and other safety facts, and cannot guarantee atomic focus or consent
checks before a key press. It has no continuous monitoring or live keyboard adapter and must not authorize driving.
An offline lifecycle applies the guard before the avoid-first planner and permanently stops that simulated run
after a denied check, unknown forecast, interruption or evaluation error. It only returns proposed decisions;
it has no keyboard, game connection, continuous monitor or real consent integration.
An offline control simulation combines this planner, recorded consent and mocked window checks with an
in-memory keyboard that cannot send real keys. It requires a running race record, records proposals and explicitly
simulated, blocked or stopped outcomes, and stops on a hit, interruption, denied check or recording failure. Its safety facts and observations
are caller-supplied; this is not a live-control loop or evidence of safe driving.
An optional offline wrapper records successfully evaluated lifecycle steps as **proposals**, not delivered
actions. It records ordinary evaluation exceptions as failed evaluations and re-raises them; if recording also
fails, both errors are reported. A recording failure stops that lifecycle.
Decision outcomes can be completed once. This is not a live driving loop. Unknown frame ages remain unknown
in stored records and never authorize input. Do not put credentials, session data or personal information in
decision records.
Road-feature observations and supplied measurements can also be saved locally and linked to a decision from
the same race. Storage does not establish that a feature caused an effect or that a route layout repeats;
the offline `compare-layouts` command identifies unique kind/lane/distance matches and reports ambiguity using a caller-supplied
tolerance. Missing observations do not mean a feature was absent, and matching route lengths do not prove
comparable conditions. Layout prediction and driving integration remain unimplemented.
The offline `road-feature-evidence` command reports saved observations, their optional recorded effects and
race context. Missing effects remain unknown; recorded effects do not establish causation or a safe tactic.

Local storage supports setup-evaluation records, individual fitted/candidate measurements and recommendation
records. A recorded verified recommendation must reference a clean game-verified race using the same setup;
this is a necessary evidence check, not proof that the setup outperformed alternatives. The caller must assess
comparative results and explicitly set the status. Live Garage measurement capture and restoration verification
are not yet implemented.
Offline helpers enumerate caller-supplied free setup options and track observed combinations without claiming
their measurements are complete. They also parse the three observed controlled-test formats, preserving raw
text, unavailable values and caller-supplied preview status. A read-only table reader and atomic recorder have
been tested on mocked data and a synthetic Edge page, not against the live Garage. No helper changes the game.
The offline `setup-coverage` command compares recorded configuration choices against a caller-supplied option
matrix and lists unmapped records. An observed combination has at least one measurement record, not necessarily
complete, fitted or non-preview measurements.
An injected setup-evaluation workflow has mocked tests for approval, restoration and cancellation, but has no
live Garage adapter. It refuses to restore when the observed setup differs from both its previous and in-flight
candidate states; this check is not atomic and cannot detect changes away from and back to the same values.
Preview mode must not be used until its read-only behavior is independently verified.
An offline selector proposes one-variable setup changes and accepts explicit reasons to retest combinations the
caller identifies as poor. A proposal can be recorded as a planned experiment after checking its values against
the stored baseline setup, with its rationale and optional policy reference. This does not verify the baseline
was fitted, apply the candidate, start a race, or derive poor classifications from race evidence. The offline
`plan-experiment` command records a proposal from caller-supplied free options and a candidate, requiring an
explicit poor-status assertion and a reason for retesting a poor candidate. These assertions are not verified;
see the feature quickstart for its JSON manifest. The offline
`create-experiment-candidate` command records the proposed single-variable configuration locally after validating
the stored baseline snapshot. It does not fit the configuration or start a race. The offline
`link-experiment-race` command associates existing race records only when their stored configuration and policy
match the experiment snapshot; older proposals without that snapshot cannot be linked this way. The
`experiment-summary` command reports the stored experiment and linked race identifiers. These links do not prove
the configuration was fitted or the race conditions were controlled.
The offline `compare-setups` CLI compares saved observations on three controlled tests, excluding unknown or
unfitted development previews and configurations without matching known development levels. Its Pareto frontier
is provisional and does not predict race performance or account for all driving trade-offs.

The offline `rank-races` command reports stored clean verified races by distance, then time, and separately
identifies the fastest verified full-route finish. It reports excluded records and rejects mixed route targets.
It can filter by experiment, configuration and policy; matching targets and experiment links do not prove that
conditions are comparable. No race results are invented.
The offline `evaluate-policy` command evaluates explicitly supplied attempt IDs, or `--all-attempts` for every
recorded attempt of one policy and configuration. Every known started attempt contributes to the denominator,
even after a hit or interruption; unknown start times leave the rate unknown. It does not establish that the
database contains every actual attempt, that the data is representative, or that the policy has learned.
Its sample-target fields check at least 20 known-start attempts and the 50% baseline and 90% final clean-run
thresholds; they remain unknown when the rate is unknown. These arithmetic checks do not verify SC-004 or SC-005.
With `--save`, it stores the evaluation, selection mode, selected race facts and rule version as a point-in-time snapshot;
`policy-history` lists snapshots and the policy's ancestry. Later edits to race records do not change saved evidence. This does not capture
all race conditions or establish that snapshots are comparable. Policy metadata, training-run counts and parent
references can also be stored and reloaded locally; learning is not implemented. Older snapshots without selection
metadata report an unknown selection mode. The stored mode is not independent proof that all actual attempts were recorded.
The offline `compare-policy-snapshots` command compares two explicitly chosen saved evaluations, replaying their
evidence and rejecting different configuration IDs, route targets or evaluation methods. It reports rate and
best-distance differences, and a best-time difference only when both best distances are equal. Unknown values
remain unknown. Samples may overlap or be biased; matching IDs and targets do not establish comparable conditions.
Policy metadata in the report is current, not a snapshot of training-run counts at evaluation time.
The offline `compare-sample-improvement` command compares clean verified results from two saved samples,
including different configurations. It reports the sample's distance improvement, or fastest full-route time
improvement when both samples finish, against the 10% arithmetic threshold. Missing results and a zero
baseline distance remain unknown. This does not establish comparable conditions or verify SC-006.
The offline `policy-progress` command replays the saved evaluations for one configuration across a policy's
ancestry in evaluation-time order. Each sample includes its target, clean-run rate, ranking, average verified
distance and average full-route finish time; missing results remain unknown. Samples may overlap, use different
route targets or have incomparable conditions, so the timeline does not establish a performance trend.

An offline-tested HUD reader recognizes the documented charge/power, velocity, run-time and paired route-distance
formats, visible status indicators and pause/result/finish overlays. The HUD parser itself does not infer a running state;
a separate offline tracker reports one only while the HUD run time keeps advancing (see below). Live
comparison, route-stop position and image-only fallback are not yet implemented or verified. A separate offline-tested
reader parses the observed result panel's verification message and telemetry only while the panel is visible; missing
or ambiguous values stay unknown. A verification message is not proof that the result belongs to a recorded race.
It also recognizes the specifically observed "Battery empty in Calais" result and 0% explanation as
charge-empty evidence, and the observed "Wrecked at sea, Calais to Dover" floating-cargo collision as a
hit-ending. These are separate from verification and the telemetry hit count. Other endings remain unknown,
and the observation does not classify or update a saved race. It also recognizes the observed "Wrecked in
Calais" traffic-cone collision result as a hit-ending; conflicting result descriptions remain unknown.
Neither reader is connected to the CLI or driving loop.

An isolated avoid-first planner has synthetic tests for lane, collision and jump forecasts. It cannot infer safe
lanes from missing detections and is not connected to the game or keyboard; its required safety evidence and
maneuver durations have not been verified.

A set of offline-tested building blocks prepares the live-control chain without connecting any of it to the game
or to real input:

- `capture/freshness.py` bounds a frame's age as time since receipt plus a calibrated worst-case capture latency,
  and reports the age as unverified without a current, matching calibration of at least 30 samples at or below 50
  ms. These limits are engineering bounds, not specification values, and no live calibration has been run.
- `perception/running_state.py` reports a running game only while the HUD run time advances; the first
  observation is never running, so a loop must warm it up before stepping the lifecycle. Its 500 ms stall window has
  not been tested on the game.
- `control/safety_context.py` combines those facts into the guard's context and fails closed on anything missing.
  There is no perception source for hits taken during a run, so that count stays caller-supplied.
- `control/keyboard.py` is a SendInput adapter for Up, Down and Space. It injects into whatever window is in the
  foreground and performs no checks itself, so use it only behind the guarded wrappers.
- `control/watchdog.py` releases held keys when the driving loop misses a 250 ms deadline; the offline simulation
  can use it and then raises a stalled-loop error. The deadline is untuned.
- `experiments/finalisation.py` records a verified result as an ended race, or marks the race invalid or
  interrupted when evidence is missing or conflicting. It is not connected to the CLI.

Live driving stays disabled until a live latency calibration, live running-state validation, run-hit perception,
window-probe validation, an organiser reference and per-run owner consent are all in place. The supervised checks
that produce that evidence are `check-window`, `check-capture-latency --allow-page-overlay`, `check-running-state`
and `replay-running-state`; they only observe, and the quickstart lists the order to run them in.
All age and deadline arithmetic uses `clock.now_ns` (`time.perf_counter_ns`), because on Windows Python 3.12
`time.monotonic_ns` only ticks every 15.6 ms, which hid sub-tick latencies.

An offline-tested motion helper can associate unambiguous, caller-supplied detections across two fresh,
same-sized frames and estimate horizontal speed and time to align with the player's front x-coordinate. It does
not establish capture freshness, predict collisions or authorize control. An experimental image heuristic
identifies possible cones, tyre stacks, striped barriers and visible surge-strip segments using manually calibrated lane boundaries. It is not
complete: missing candidates do not mean the road is clear, and no driving decisions use it. An earlier cone
threshold matched 17 hand-marked cones in six selected clips from the calibration run. On nine selected crops
from a different owner-supplied recording, the earlier threshold missed all 22 approximately marked cones;
at saturation 80, it matched 18 and missed four. At saturation 70, it matched all 22, and matched 25 approximately
marked cones in nine additional regularly spaced frames from that recording, with no extra or ambiguous
candidates in either sample at a same-lane horizontal overlap threshold of 0.3. These small, same-recording
samples were used to select the threshold; they are not independent validation.
On 12 further previously saved track crops, the current threshold matched 26 of
28 approximately marked cones, missing one visible cone and one partly obscured by the player; there were no
extra or ambiguous candidates at the same overlap threshold. Their provenance and independence are unverified;
this small check does not establish
representative accuracy or that missing candidates imply a clear lane.
An experimental width check recovered the visible miss but introduced three extra candidates in those crops;
it was not adopted.
In nine selected clips from the earlier run, it
matched four unobscured strips, missed one obscured strip, and produced no candidates in four no-strip/hint
frames. In eight selected clips from that run, seven hand-marked striped barriers matched with no extra
candidates. Results for those classes were the same for resized copies. On six selected tyre calibration clips
and five selected no-tyre clips from the same run, a two-threshold heuristic matched 13 of 13 marked stacks at
original size and after resizing to 748 by 350 pixels, with no extra or ambiguous candidates in this
sample. The earlier single-threshold heuristic missed all 13 of these resized examples. These are calibration
samples, not independent accuracy measurements. On a further selected frame from the same run with five marked
stacks, all five matched at original size and three after resizing, with no extra candidates. Broader accuracy remains
unmeasured.
Use the offline `inspect-frame` command described in the
[developer quickstart](../specs/001-formula-e-racing-agent/quickstart.md) to inspect a local track crop without
connecting to the game.
The separate offline `inspect-player` command searches for a caller-supplied same-scale appearance template.
On six selected clips from the same run, a template taken from one of them and a caller-selected correlation
threshold of 0.8 produced four player-looking matches and missed two, with no extra candidates. This is not an
independent measurement; resizing both the clips and template produced the same counts. The tool cannot
establish player identity, lane or safety. With caller-supplied lane edges, it also reports a possible lane
only when one non-truncated appearance candidate lies wholly within a lane; this remains a hypothesis, not a
verified player lane. In four selected clips from the same recording, it returned lane 3 for two clips,
unknown for a lane-1-looking car whose template crossed the top boundary, and unknown for a car between
lanes. The template and thresholds were chosen using this recording, not an independent sample.
The offline `measure-player` command compares appearance candidates with caller-supplied player boxes using
two-dimensional overlap. It reports missed and ambiguous annotations, false candidates and truncation without
establishing identity, sample independence, perception accuracy or driving safety. Optional lane annotations
also score candidate lanes as correct, incorrect or unknown without crediting a match to the wrong object.
The offline `evaluate-perception` command scores caller-supplied annotated moments and observations, including
unknowns, lane misses and false positives. It does not run the detectors or verify sample provenance and does
not establish SC-003 or measure SC-010; see the quickstart for the input format.
The separate `measure-detector` command runs one experimental detector on annotated local track crops and
reports unique interval matches, misses, false positives and ambiguous matches. It does not establish
whole-moment accuracy, sample independence, capture freshness or the perception update rate.
The offline `benchmark-frame` command times repeated execution of the four experimental detectors on a single
decoded image. Its processing rate excludes capture, decoding and the rest of perception and control; it does
not establish SC-010 or authorize driving. Per-pass minimum, maximum and counts at or above 100 ms describe
detector execution only, not the age of an observation used for an action.

The live game was probed read-only on 26 Nov 2026: its rules, on-screen readings, frame-capture rates and
leaderboard, plus one run driven by the owner. The [research notes](../specs/001-formula-e-racing-agent/research.md)
hold the details. No automated input has been sent to the game: automated play waits until the game's organisers confirm
that it is permitted and the remaining technical and per-run safety gates are met. The owner has reported that
automated keyboard play is permitted; an independent organiser reference has not been supplied.

## Objectives

1. **Understand the car** – investigate the garage/configuration area: components, specifications, current levels and upgrade options.
2. **Optimise performance** – find which parameters most affect speed, acceleration, handling, energy consumption and race time.
3. **Understand energy management** – learn how electric energy is consumed, recovered and balanced over a race.
4. **Understand the track** – recognise obstacles, road features, opportunities and advantageous sections.
5. **Optimise racing strategy** – finish the full distance as fast as possible without crashes, delays or wasted energy.

## Learning the car configuration

The planned agent will explore every available car aspect, its specifications, current level, available
upgrades, performance implications and any dependencies between settings. Each experiment records:

- initial car specifications and selected component levels
- selected energy-management options
- race distance completed and total race time
- energy consumption
- crashes or failed attempts

Successful configurations are retained; combinations that performed poorly are not retested unless further
experimentation is justified. The aim is the best combination of setup **and** energy management for the whole
race, not maximum speed at every moment.

In the live game, development levels cost budget earned from real Agentic Engineering usage, so they are the
owner's decision. The agent experiments only with the free, reversible setup (power delivery, aerodynamics, tyres
and chassis) and never spends budget.

## Learning the race environment

The agent starts with screen capture and computer vision. Where the game exposes reliable state through the
browser it may use that as an additional observation source, but it must retain the ability to interpret the game
visually so it does not depend on one implementation of the game.

The live game shows its readings (charge, speed, distance, status chips) as page text and draws the road on a
canvas; see [Planned game observation](#planned-game-observation). Reaching the game needs the owner's
AVEVA sign-in; if sign-in or authentication fails, follow
[Game access and authentication](#game-access-and-authentication).

It should learn to identify:

- the three racing lanes and the player's position
- other vehicles, obstacles and hazards (types, lanes, approach speed, danger distance)
- road markings, features and changing road conditions
- distance travelled, remaining distance, speed and energy level
- which road features or lanes are genuinely beneficial (measured, not assumed)

Objects are tracked across frames to estimate movement and predict collisions. The agent plans several seconds
ahead rather than reacting only to the current screen.

## Autonomous driving

The game is controlled by keyboard. The agent must be able to:

- switch between the three lanes
- jump over obstacles where appropriate
- hold a safe racing line and avoid collisions
- select actions from predicted obstacles and available opportunities

In the live game, W or Up and S or Down change lane, and Space jumps (Space also starts a run). The agent sends
keys only while a run is in progress, never on the result screen (where Space starts another scored run), and
only after the game's organisers confirm that automated play is permitted.

## Roadmap

| Stage | Name | Deliverable |
|-------|------|-------------|
| 1 | Game understanding | Structured description of the game, configuration options and mechanics |
| 2 | Car configuration learning | Car configuration knowledge base and an initial optimised setup |
| 3 | Visual recognition | Vision system that can describe the current racing situation |
| 4 | Autonomous driving | Agent that completes autonomous racing attempts with a simple strategy |
| 5 | Reinforcement learning | Agent that improves its driving decisions through experience |
| 6 | Full race optimisation | Best combined setup, energy strategy and driving behaviour |

Reinforcement-learning technique (Q-learning, deep RL or PPO) is chosen based on the complexity of the game and
the quality of the available observations.

## Performance measurement

The primary metric is **total race time for a completed full-distance race**. Few cars can reach the finish yet,
so results are ranked as the game's leaderboard ranks them: the furthest verified distance first, then the
shorter run time. For runs that reach Cambridge, this is the total race time. Supporting metrics:

| Metric | Purpose |
|--------|---------|
| Total race time | Primary optimisation objective once the car reaches Cambridge; breaks ties between equal distances |
| Race completion | How the run ended: reached Cambridge, ran out of charge, or ended after a hit |
| Distance travelled | The verified distance; the first ranking measure until the car reaches Cambridge |
| Average speed | Measures overall pace |
| Energy consumed / remaining | Measures energy efficiency and strategy; includes charge at route stops such as Dover |
| Number of collisions | Hits taken; the target is zero |
| Number of lane changes | Evaluates driving efficiency |
| Successful obstacle avoidance | Measures obstacle handling |
| Slipstream and surge strips | Share of time drafting, strips taken versus seen, and best chain |
| Car configuration | Connects setup to performance |

Attempts are classified as *fast but unsuccessful*, *successful but inefficient*, or *successful and optimised*,
and the best successful race is always recorded. Only clean runs (verified by the game, car never hit) can be
successful; the [data model](../specs/001-formula-e-racing-agent/data-model.md) gives the exact rules.

## Experience database

The planned SQLite records cover experiments and races:

- **Car configurations** – identifier, development levels and setup choices, energy settings, date
- **Race results** – race and configuration identifiers, distance, how the run ended, whether the game verified it, time, average speed, energy, hits taken, the game's run telemetry, final state
- **Driving decisions** – game state, lane, nearby obstacles, opportunities, tactic, selected action, outcome, reward/penalty
- **Road features** – kind, lane and route distance of surge strips, slipstream trails and hazards, and their measured effect; used to test whether layouts repeat between runs
- **Learning history** – training runs, policy/model version, average and best verified result, clean-run rate, trend over time

## Technical architecture

Initial implementation in Python. The live probe changed several of the brief's proposals; the
[technical plan](../specs/001-formula-e-racing-agent/plan.md) has the reasons.

| Component | Proposed technology | Planned for v1 |
|-----------|---------------------|----------------|
| Browser interaction | Playwright / browser automation | Playwright for Python, attached over CDP to the owner's dedicated Edge |
| Screen capture | MSS | CDP screencast of the page, cropped to the track; MSS is not needed |
| Game readings | – | HUD, status chips and result screen read as page text |
| Image processing | OpenCV | OpenCV and NumPy |
| Keyboard control | PyAutoGUI or browser input | Playwright keyboard input, after automation permission |
| Learning engine | PyTorch | Rule-based driver first; PyTorch deferred |
| Reinforcement learning | Stable-Baselines3 / PPO | Deferred until reset and repeatability can be measured |
| Experience database | SQLite | SQLite (Python standard library) |
| Data analysis | Pandas | Not needed for v1 |
| Monitoring dashboard | Streamlit | Formatted command-line report; dashboard deferred |

## Read-only catalogue command

After starting the dedicated Edge session and completing sign-in yourself, run this from the
`FormulaERacingAgent` directory:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent catalogue
```

The command attaches to the local Edge debugging endpoint, reads rendered page text, and prints a filtered
catalogue of recognized screens, controls, route facts, and car options. It saves that catalogue to
`%LOCALAPPDATA%\FormulaERacingAgent\agent.sqlite3`. It does not enter credentials, send game input, or store
leaderboard driver names. On an authentication or access error it stops and asks the owner to resolve sign-in
manually; follow [Game access and authentication](#game-access-and-authentication).

To collect another screen, select it yourself and run `catalogue --append <catalogue_id>` using the ID from the
previous output. This saves a new combined catalogue without changing the prior snapshot. Repeat with the new ID.
The output lists categories with no recognized facts under `unobserved_categories`; an empty list does not mean
that a category is complete. The catalogue recognizes selected navigation labels, route facts including the race
HUD's route length, and the guide's lane/jump mappings and distance-first goal when matching text is visible.
It also recognizes the observed surge-strip and slipstream guide screens only when those screens are visible
and their complete text matches; missing or changed screens are listed in `unobserved_guide_mechanics`. This
coverage is tested with mocks and an isolated synthetic Edge page, not yet against the live catalogue command.
On the Setup screen it records recognized displayed selections, not every collapsed dropdown option, and lists
categories not recorded in `unobserved_setup_categories`. A displayed selection may be an unsaved candidate,
not the fitted setup. Combined facts may be historical and do not establish the current configuration.
The catalogue does not yet extract component levels, full option descriptions or the complete scoring rules,
and its command output has not yet been compared with the live game in this repository.

A supervised UI inspection confirmed the Garage Performance and Setup tabs and the first two guide screens.
It did not change the setup, purchase development or start a race. This partial walkthrough is not the
catalogue-to-game comparison required for T011.

## Design principles

- **Learn before optimising** – understand the game and car before complex optimisation.
- **Experiment systematically** – change parameters in a controlled way so effects can be measured.
- **Measure actual performance** – never assume a configuration or strategy helps without testing it.
- **Learn from failure** – every collision or unsuccessful race is data.
- **Consider the complete race** – optimise the whole distance, not individual sections.
- **Balance speed and energy** – a fast start is not necessarily the fastest overall race.
- **Preserve successful discoveries** – store configurations and strategies that work.
- **Improve continuously** – use history to guide future experiments.

## Success criteria

The finished system can visit and understand the configuration interface, read car specifications, learn how
upgrades affect performance, optimise energy usage, observe the racing environment, recognise obstacles and
rewarding road features, drive autonomously by keyboard, learn from hundreds of attempts, and improve both car
setup and driving strategy.

Success is the **fastest verified completion of the full race distance**, not the longest survival time. Until
the car can reach Cambridge, progress is measured the way the leaderboard ranks runs: the furthest verified
distance, then the shorter time. Runs in which the car is hit never count as successes.

## Game rules (observed 26 Nov 2026)

Read from the game's own text and one run driven by the owner. Details are in the
[research notes](../specs/001-formula-e-racing-agent/research.md).

- **Route**: 1,480 game-km from Milan to Cambridge with 9 stops; the Dover stop is at 1,240 km.
- **Ranking**: the leaderboard ranks each driver's best eligible run by the furthest route distance, and a faster
  time breaks a tie. Results span the whole season, and there are season prizes.
- **Every run counts**: the game registers each run with its server, then verifies and saves it ("Run verified
  and saved").
- **Charge**: at 0 % the car rolls to a stop and the run ends. Surge strips recharge the car only when it drives
  over them on the ground. Strips taken in a row build a chain that boosts each charge, and jumping over a strip
  counts as a miss and breaks the chain. Downhill sections recover charge.
- **Slipstream**: following a car in the same lane, with the car's nose on the blue strip behind it, uses less
  charge (DRAFTING shows). There is no tow in the last car length behind the other car.
- **Hits**: a hit uses a spare hit, costs about 5 % charge and about 100 km/h, and resets the chain. With no
  spare hit left, the next hit ends the run. A stock car has no spare hits.
- **Jumps**: a jump clears static objects and sometimes cars; a clean jump over a car shows VAULTED and gives a
  small charge bonus.
- **Garage**: development levels (Pace, Range, Regen, Slipstream, Resilience) are bought with budget. Setup is
  free and reversible: power delivery, aerodynamics, and tyres and chassis, each with the game's own measurements.

## Driving strategy

The owner's driving guidance (26 Nov 2026) is the starting strategy. The agent measures each tactic before relying
on it:

1. **Never take a hit.** A run with a hit is abandoned. When automated runs are enabled, the agent uses the game's
   "Restart run" control only after its behaviour is verified; otherwise it stops sending input and asks the owner
   to end the run. If the result screen already shows, it sends no input there.
2. **Ride the trails.** Spend as much time as possible in other cars' slipstream: nose on the blue strip, but out
   of the last car length.
3. **Wait in the next strip's lane.** Learn where green surge strips come and be in that lane early. The agent
   first checks whether layouts repeat between runs.
4. **Trail, then change lane late and quickly**, so the car drives over the whole strip.
5. **Adapt lane changes to the setup.** If the setup minimises tow drag, jump more while changing lanes;
   otherwise tow more. The agent compares both for each aerodynamics option; the mapping of "tow drag" to the
   options still needs confirmation. Never jump over a surge strip.

Leaderboard benchmarks, read on 26 Nov 2026 (numbers only; no driver names are recorded):

| Benchmark | Distance | Time |
|-----------|----------|------|
| 1st of 647, the only finisher | 1,480 km | 143.0 s |
| Fastest listed run at 1,400 km or more (9th; not a finish) | 1,475.538 km | 140.1 s |
| 10th | 1,475.378 km | 160.6 s |
| 13th | 1,212.081 km | 96.9 s |
| Owner's best (16th) | 1,206.305 km | 94.5 s |

Places 13 to 25 all stopped short of Dover, between 1,197.691 and 1,212.081 km. Targets, in order:

1. Pass Dover (1,240 km).
2. Reach the top 10 (at least 1,475.378 km).
3. Reach Cambridge.
4. Beat 143.0 s.

These are snapshot benchmarks, not guaranteed future ranks or theoretical performance limits. The 140.1 s run
did not finish; 143.0 s is the observed full-route benchmark. The board shows current development, not the setup
or development used for the run, and does not establish whether a run was hit-free. Test driving and free setup
first; the development required to finish remains unverified.

### Validation status

- **SC-003 and SC-010: unverified.** Independent perception accuracy, in-run throughput and action freshness
  have not been established; offline detector timings do not establish them.
- **SC-004: blocked.** Keyboard delivery, restart behaviour and the baseline clean-run rate over at least
  20 attempts have not been verified.
- **SC-005: unverified.** No authorised final-policy evaluation establishes 90% clean runs over at least
  20 attempts.
- **SC-006: unverified.** No authorised comparable results establish a 10% distance or full-route time
  improvement over the baseline.

Live driving and restart remain disabled pending the documented permission, consent and safety gates.

## Planned game observation

The following describes the planned perception and control pipeline, not the current catalogue implementation:

- **Readings as page text**: the HUD (charge, power, speed, run time, distance, route position), the status chips
  (for example DRAFTING, SPARE HIT, LOW CHARGE), the pause panel and the result screen are ordinary page text. The
  agent reads them about every 100 ms, without OCR.
- **Motion from a screencast**: the road, cars, obstacles, slipstream trails and surge strips are drawn on a
  canvas. The agent reads them from a screencast of the page (84 to 93 frames per second), cropped to the track.
  At 300 km/h an object takes about 1.9 s to move from the right edge to the player's car.
- **Tracking and prediction**: objects are matched from frame to frame in each lane. Their screen speed is
  calibrated against the speed shown in the HUD, which gives the time until each object reaches the player's car,
  several seconds ahead.
- **Stop conditions**: the agent acts only on frames under 100 ms old while the HUD is updating. It stops on a
  pause, on the result screen or when frames stop arriving.
- **Attach side effect**: while Playwright is attached, the page reports itself visible and focused even when its
  window is covered, so the game keeps running. Keep the window visible so the owner can watch, and disclose this
  effect to the organisers.
- **No game internals**: the agent never reads, patches or calls the game's code or APIs. It uses only what the
  page shows.

## Game access and authentication

The game is hosted at <https://game.agenticengineering.aveva.com/> and may redirect to AVEVA Microsoft Entra
sign-in. Browser access to the site is not confirmed until the game itself loads; a successful network
connection or seeing the sign-in page is not enough. The owner starts a dedicated Microsoft Edge profile with a
local debugging port (launch command in the [quickstart](../specs/001-formula-e-racing-agent/quickstart.md)), and
the agent attaches to it.

If the browser lands on a sign-in page or reports an authentication error:

1. Stop automated game interaction and report that authentication is required. Do not retry credentials, automate
   sign-in or MFA, store credentials, or attempt to bypass the identity provider.
2. Open the game in the dedicated Microsoft Edge profile and ask the project owner to sign in through the normal
   AVEVA flow, completing any MFA or security prompts themselves.
3. After the owner confirms sign-in, revisit or refresh the game URL in that same browser profile. Confirm that the
   game title and playable game interface load, rather than treating the identity-provider page as success.
4. If the browser remains on sign-in or displays an error, report the visible error and stop. Ask the owner to
   resolve account, MFA, access-policy or session issues with the appropriate AVEVA support channel; do not
   circumvent access controls.
5. Once access is restored, continue using the authenticated browser session. If the session expires, repeat this
   owner-mediated sign-in process.

Never put passwords, MFA codes, tokens or other authentication secrets in project files, logs or experiment
records. The agent's ability to reach the game must be re-verified after a fresh browser profile or expired
session. Close the dedicated Edge when finished, because any local process can use its debugging port.

## Troubleshooting

| Symptom | Cause and action |
|---------|------------------|
| The game shows "Start your run" and nothing moves | The game never starts a run by itself. Start it yourself; the agent starts runs only when automated runs are enabled. |
| The game stops moving when its window is covered | Without an attached Playwright session, a covered Edge window pauses the game. Keep the window visible. |
| A sign-in page or an authentication error appears | Follow [Game access and authentication](#game-access-and-authentication). |
| Sign-in stops at "Let's keep your account secure" | Microsoft Entra needs MFA set-up. The owner completes it, then continues in the dedicated Edge profile. |
| The agent cannot connect to `127.0.0.1:9222` | Edge was started without the debugging port, or the dedicated profile was already open when the launch command ran (Edge then ignores the port). Close every window of the dedicated profile and relaunch it with the quickstart command. |
| The result screen says "or press space to retry" | Space starts another scored run. Press it only if you want another run; the agent never sends input on this screen. |
