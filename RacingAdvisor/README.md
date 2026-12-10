# Browser Racing Game RL Harness

A Python reinforcement-learning harness for the AVEVA Agentic Engineering Grand Prix browser game. It reads the visible HUD and rendered canvas, and exposes the game as a Gymnasium environment for Stable-Baselines3.

## Where this copy came from

This folder holds the rule-based advisor and everything it has learnt, moved here from the `llm-evaluation-harness` repository at its commit `9e448d9` (3 Dec 2026), so it can be run and tuned from this repository alone. Run every command from this folder: `config.py` reads and writes the relative `logs/` and `models/` folders. The tracked state is listed under [Repository files](#repository-files); `logs/telemetry/` and the other run logs stay local and out of git. The browser sign-in profile is outside the repository, in `%LOCALAPPDATA%\llm-evaluation-harness\playwright-profile` (`config.PROFILE_DIR`), and is shared with the harness copy; sign in once per machine with `auth_setup.py`.

## Fair play and live runs

This is a prototype; its leaderboard and rewards are test data, not real prizes. Keep automated runs transparent; this project does not disguise automation, deliberately fail selected runs, or inspect/reverse-engineer the game's obfuscated code. The harness reads visible UI text and canvas pixels only.

`BrowserRacingEnv` refuses to start any race unless `allow_live_runs=True`. The `train.py` and `evaluate.py` commands also require `--allow-live-runs`; each has a default one-run cap (`--max-runs` or `--runs`) to prevent accidental launches. `probe.py` is read-only and never clicks Start.

Each intentional Start or Restart click authorizes exactly one game-host `POST /api/runs/start`.
An unexpected start request is blocked before transmission and ends that run with an environment error: the batch abandons the run through the game's restart prompt (closing the browser only if there is none) and goes on to its next run, giving up after 5 such errors in a row. The game's modal quick start guide (`#fc-guide`), which can pop up mid-run and take the keys, is shut with its own Close button at each look of the camera.
Before driving, the race stage is made programmatically focusable so Space cannot activate a
previously focused restart button. This safeguard also applies when in-page restart is disabled.

Clicking Start sends a run-start request to the game's server (seen in telemetry about 0.9 s after the click), and the game says runs in a registered season are paid automatically. `--stop-before-end` closes the browser before the game shows a result, but it cannot undo that start request, so every live run may still be recorded server-side.

Live runs also have a time limit. `evaluate.py` and `train.py` close the browser when the run's HUD timer reaches 134 s with the run still going (`--hard-stop-s`; 0 turns it off), so a run that has not finished by then never reaches the finish or a result. Runs that finish or end earlier are left to the game. The run-start request has been sent by then, as with `--stop-before-end`.

## Quick start: the autoplay that goes furthest

Instructions for a person or a coding agent who wants to run the best autoplay found so far. Read "Fair play and
live runs" above first: every run is a real, server-recorded game run.

**What the strategy is.** The best autoplay is the rule-based advisor (`--policy heuristic`), not the PPO model in
`models/`. Its rules are the defaults in `strategy.py` (`AdvisorParams`), which `evaluate.py` switches into
strips-and-trails-only mode for every heuristic run (see "Driving strategy"). No trained file or saved tuning is
needed: do not pass `--adaptive-heuristic` or `--tuned-heuristic`, which load older tuning from
`logs/advisor-learning.csv`.

**How far it gets.** On 8–9 Dec 2026, 24 of 194 runs in this mode reached 1,479–1,480 km of the 1,480 km route
(`logs/evaluation.csv`, `model` ending `+strips-trails-only`, with or without `+manual-vault`). Two finished, the
best in 134.92 s. Most of the others were closed at their first hit or strip warning by the `--stop-on-*` options
those batches used, so expect several attempts per full-distance run. A clean run is at
about 1,470 km by 126 s and finishes at about 134.9–135.6 s. Its finish time depends mostly on how many strips the
game spawns within reach after about 60 s, which the car cannot control.

**One-time setup** (Windows PowerShell, from this `RacingAdvisor` folder; needs Python 3.10+ and Google Chrome):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests   # every test should pass
.\.venv\Scripts\python.exe auth_setup.py                    # a person signs in, then closes the window
.\.venv\Scripts\python.exe probe.py                         # read-only: checks the saved sign-in reaches the game
```

An agent must leave the sign-in step to the person: it opens a normal browser window for a Microsoft Entra
sign-in, which the agent must not complete, automate or share (see "Manual browser sign-in"). Use
`auth_setup.py --channel msedge` where Edge is the managed browser.

**Run it** (no one at the keyboard):

```powershell
.\.venv\Scripts\python.exe evaluate.py --policy heuristic --allow-live-runs --runs 1 --early-post-strip-jump --hard-stop-s 0
```

- `--hard-stop-s 0` is required to go the full distance. The default 134 s hard stop closes the browser before the
  line, because every finish so far took longer than 134 s.
- `--early-post-strip-jump` jumps a short obstacle straight after a strip's end. Every run counted above used it.
- Raise `--runs` to play several attempts in a row. Each starts in a fresh browser.
- Optional: `--mute` (no sound) and `--telemetry` (per-run captures under `logs/telemetry/`, local only).
- Leave out `--stop-on-hit`, `--stop-on-missed-strip`, `--stop-on-strip-warning`, `--stop-before-standstill-s` and
  `--stop-before-end` when the aim is distance. They close the browser early, so the game never records how far
  the run went.
- Leave out `--leg2-vault` / `--learn-leg2-vault` / `--fuzzy-leg2-vault`. They are an experiment with no measured gain yet.
- With a person at the keyboard doing the vaults, add `--manual-vault --manual-trail-assist` (see
  `--manual-vault`). The person presses a lane key into a rival car's lane and back while the car is in the air
  from one of the advisor's jumps. Click the game window's title bar first, and do not close it mid-run.

**Check that it is running the right strategy.** At start-up `evaluate.py` prints a line beginning `Autoplay:
strips and trails only.`. After each run it prints `Run N: <outcome>, distance=... km, time=... s`. Every run adds a
row to `logs/evaluation.csv`, whose `model` column should read
`heuristic+early-post-strip-jump+steady-lanes+no-vault+strips-trails-only`, with `+manual-vault` (and the person's
other flags) when a player helps. Outcome `finished` is a full-distance run. `ended` means the game ended it first
(no spare hits left, or charge gone and the car stopped), and `error` is an environment problem.

## Game observations and actions

The game is a three-lane race from Milan to Cambridge (1,480 km). The objective is to reach the greatest distance; elapsed time breaks leaderboard ties. Charge drains during a run, while strips and drafting can replenish it. Hits consume spare hits, and a chain builds from consecutive strips. The visible controls are W/Up and S/Down to change lane, Space to jump, and M to mute.

| Action | Key | Effect |
| --- | --- | --- |
| 0 | — | Stay in the current lane |
| 1 | Up | Move up a lane |
| 2 | Down | Move down a lane |
| 3 | Space | Jump |

The observation is a Gymnasium `Dict`:

| Key | Shape / type | Contents |
| --- | --- | --- |
| `frames` | `(4, 64, 128)`, `uint8` | Four stacked grayscale crops from the visible game canvases |
| `hud` | `(7,)`, `float32` | Normalized charge, speed, spare hits, chain, drafting, downhill, and distance progress |
| `lanes` | `(31,)`, `float32` | Per lane (top to bottom): obstacle and charge-strip levels in near/mid/far zones, drafting-trail level, nearest-obstacle and nearest-strip proximity; then a one-hot player lane and a "lane geometry detected" flag |

The reward favors forward progress and charge gains, penalizes lost spare hits and unnecessary inputs, and gives a finish bonus that rewards faster times. A run ends when the visible result panel appears or the route distance is reached. Episodes are truncated after 3,000 steps.

Training and evaluation both use a 350 ms minimum gap between non-neutral key actions, while observations are still sampled at the configured 100 ms step interval. This prevents rapid repeated key presses and gives lane changes/jumps time to read clearly. The visible browser window shows an `AUTOMATED DEMO` status label with the current action; the RL action space and policy remain unchanged.

## Driving strategy

**Autoplay plays strips and trails only (owner decision).** With `--policy heuristic`, the advisor always rides
green strips to their end, dodges or jumps obstacles to reach the finish, and has no middle-lane preference: with
no trail in sight it holds its lane. Until the first strip of the run is in sight it follows no trail (chasing one at
the start left 20 of 80 runs on 8 Dec 2026 two lanes from the first strip, boxed in). After that it moves into a
trail's lane as early as it safely can, with no lane hold, to draft it for longest; a trail two lanes away is reached
through the middle lane when that stays clear. It skips a trail two lanes from the next strip (the soonest one in
sight, or with none in sight, the lane where the next one most likely appears), as leaving it would need a two-lane
move. From a trail's lane, including one the player moved into by hand, it
leaves for a strip one lane away so as to be lined up 0.4 s before the strip (`strip_trail_exit_lead_s`), and for
one two lanes away as soon as the move works: last-moment exits met a cone at the strip's front and lost the strip
in 10 of those 80 runs. It jumps a cone to stay in its lane only if nothing follows there for 1.0 s after landing
(`trail_stay_clear_s`); otherwise it changes lane early, as a jump followed at once by a lane change and second
jump caused 24 of that day's 37 hits.
For two rival cars in a row, this is the lane of the second car's trail too. It drafts a rival's trail until the
last safe dodge whenever a neighbouring lane is projected clear for it; boxed in, it leaves as early as before.
It makes no vaults, air vaults, post-strip rival jumps or double-car trail moves: the player does every vault and
the double-car trail by hand. The one opt-in exception is `--leg2-vault` (owner decision: vault in the second leg
only, as the ferry resets charge to about 70% at about 1,239 km whatever came before): from 1,240 km, a jump off a
strip with a rival car passing beside the car also steers over it (`strip_vault_from_km`, the single post-strip
vault: one arrow 50 ms after the jump, and back if the original lane is safer), never with another strip in sight.
`--learn-leg2-vault` picks each run's arrow gap (no vault as the control, 50, 80 or 110 ms) by UCB1 from
`logs/leg2-vault-learning.csv`, scored by the charge at 124.5 s (both strip spawn paths have the same 11
second-leg strips by then; a stop in the second leg before it scores 0). In 207 such runs (9 Dec 2026) only 2 vaults
were sent, so `--fuzzy-leg2-vault` instead takes more risk to find the vault window: each run samples the arrow gap
(30-140 ms), how late the rival may come beside the car (0-300 ms after the arrow), how far ahead it must still be at
the jump (0-100 ms: a car slightly ahead that the car passes over in about 0.56 s of air, not one exactly alongside),
how long before landing it must
have passed (0-80 ms) and how soon after landing a strip in sight may arrive (0-500 ms; a farther strip no longer
rules the vault out), then samples near the five best-scoring vaulting runs 70% of the time once 20 runs have
vaulted. Each row also counts why every vault chance was taken or not (`vault_checks`).

`--feed-loop` (with `--leg2-vault` and all three of `--stop-on-hit`, `--stop-on-strip-warning` and
`--stop-on-missed-strip`) widens this into a feedback loop over the whole run. Each run samples its jump and
lane-change timing (strip jump lead, minimum jump lead, strip and landing clearances, jump rise, late strip switch,
lane enter/leave times, strip and rival exit margins), its trail choices (how close a rival may be to join its trail,
when to leave it, how long before the next strip, how much an early trail is worth, and trails one or two lanes
away), whether it vaults in the second leg, whether it vaults the opening post-strip jumps (the first three up to
30 km, `strip_vault_opening_count`, from the start rather than after 14 s, as the manual runs did at about 1, 3 and
25-27 km every time). For an opening rival that is still alongside at landing, it sends two timed lane changes in
the air and lands one lane beyond that rival, as in the manual run, only when that landing lane is clear. The loop
also samples the vault window above (shared by both). With second-leg vaults on, it also plays
the manual runs' double-car pattern from the ferry (1,239 km) on: a post-strip vault goes only into a rival pair's
lane (front car within 1.6 s of the rear one, `strip_vault_pair_gap_s`) over the rear car, with no return key; the car
then drafts between the two and jumps out over the front car (`auto_double_trail`, now also with
`strip_trail_only`, where a strip in sight no longer stops that jump if it arrives after the landing plus the strip
clearance), the jump timing searched as `trail_jump_lead_ms` (-50 to 150). In the 5 manual runs, 20 of 46 second-leg
strips were followed by a trail within 0.6 s: the arrow back 0.18 s after the jump, drafting from about 0.39 s after
the strip for about 0.5 s, then the jump and an arrow out about 0.23 s later. Autoplay took 0 of 14. The trail choices are there because the 5
manual runs of 10 Dec 2026 drafted 0.3-0.85 s before nearly every strip and left the trail 0.50 s before it, while
autoplay drafted 0.06-0.25 s in under half the gaps and left 0.62 s before the strip; by the 12th strip the manual
runs held about 1.4% more charge. Since a run ends at its first hit or missed or partial strip, only timing up to
that point counts. Each run is scored by the distance it reached plus half its charge then, or 1480 plus 10 per
second under 134 s if it finished, and logged to
`logs/feed-learning.csv`. For the first 30 runs, 70% of runs sample near values read off those 5 manual runs
(`FEED_MANUAL_PRIOR`: both vault kinds on, the first arrow 0.21 s after the jump, allowing a rival to reach the
player's side up to 0.03 s before takeoff, and the last lane change 0.46 s before a strip), not near earlier
autoplay tuning; the vault arrow is searched over 30-350 ms.
After 30 runs, 70% of runs sample near one of the five best in the log. The game's short pauses
(0.15-0.19 s at about 901 km and 1,274-1,295 km) are now taken out of the planning clock: `freeze_tolerance_s` is
0.06 s, down from 0.25 s.

With `--manual-vault --manual-trail-assist`, the player's keys are watched; the
advisor drops any plan they overlap and sends nothing until the player's jump or lane change is over, with one
exception: once the player's lane change is done and a second jump can be taken, a short obstacle coming in the
car's lane is still jumped at the last safe moment (a vault often lands in front of a cone). While a strip is in
sight (or being passed) in a lane other than the car's, including during the player's keys, jumps follow that
strip's lane (owner decision: a missed strip ends the run anyway). The first obstacle after the strip in its
lane is jumped from the strip's end, wherever the car is, and a jump for another lane is held if the car would
still be in the air or re-arming when that jump is due. Optional
moves then hold off the player's chosen lane for the usual 1.5 s. In this mode, no lane key is
sent while the lane being entered has an obstacle beside the car from entering it until `lane_land_clear_s`
(0.05 s) after the lane change; in the air, only what is still there at landing counts. A move onto a strip has
the car out of its lane at least `strip_exit_margin_s` (0.10 s) before the next obstacle there (owner decision:
ferry runs on 8 Dec 2026 left about 0.05 s before a cone and hit it). Such a move is replaced
by a jump of a short obstacle in the car's own lane, or by staying put if the own lane stays clear for a lane
change. On a strip, it starts that dodge at least 0.18 s before the last safe moment. If every neighbouring lane is
blocked and a short cone will hit before the strip can be cleared, it jumps and gives up the strip rather than take
the hit. A longer lane-landing margin (0.2 s) refused the move-then-jump onto the opening strip and missed it. Only
if neither a safe move nor a jump is possible is the move still made. A cone lost from sight in a look gap of up to 0.6 s is kept as passing
the car if its projected gap has reached the hide gap, even if last seen farther away. The vault and double-car
options (`--strip-vault`, `--side-vault-s`, `--opening-vault-s`, `--single-strip-vault`, `--quick-strip-keys`,
`--unattended-vault`, `--auto-double-trail`, `--auto-trail-jump-lead-s`, `--vault-key-gap-ms`, `--vault-land-far`,
`--vault-strip-margin-s`, `--air-trail`, `--trail-jump-exit`) are refused; their code is kept but switched off
(`AdvisorParams.strip_trail_only`). Paragraphs below describing those options are kept for the record. The
`model` suffix is `+strips-trails-only`. `--early-post-strip-jump` is still accepted: it times the jump over a
short obstacle in the car's own lane after a strip (5 ms after estimated full-strip clearance), but its jump
for an adjacent rival is switched off in this mode. `--steady-lanes` and `--no-vault` are accepted but change
nothing, as this mode always applies them.

Current priority order (owner clarification, 3 Dec 2026):

1. **Ride green strips completely, grounded.** Never jump while on a strip, even to avoid an otherwise
   unavoidable hit. A jump after it must wait for the measured end plus the full-pickup clearance. If that
   leaves less than the usual 80 ms jump lead, attempt the jump immediately at full clearance while at least
   50 ms (half the jump rise time) remains before the obstacle. Such tight-gap attempts may still be too late
   to clear the cone and are recorded as `post-strip jump: tight gap`. If even that window is unavailable,
   take a safe adjacent-lane escape where possible; otherwise stay grounded.
   A visible strip with no measured end does not grant permission to jump. With `--stop-on-hit`, an actual
   hit still closes the browser; this rule does not proactively close a run.
2. **Hold long drafting trails and jump obstacles in the same lane when safe.** The active gameplay options
   `--trail-stay-jump`, `--trail-cone-jump` and `--steady-lanes` favour this over unnecessary lane changes.
   A jump must still have a safe landing or escape; rival cars themselves are not ordinary jumpable obstacles.
3. **Vault only when it costs neither a strip nor sustained drafting.** With `--manual-vault`, the player
   supplies the quick midair lane keys; the advisor supplies safe jumps and reads the landing lane.

For a trail followed by a strip in an adjacent lane, draft as long as a safe late switch still permits the
whole strip. Jump within the trail first only if there is enough room to benefit and still make that full
pickup, whether switching in the air or after landing. The modeled landing must be strictly before the strip;
even a few milliseconds is permitted, without an extra frame-sized buffer. A jump-and-return plan can move
one or two lanes in the air before a close rival, keeping the configured rival margin. For a clear grounded
return, `--trail-late-switch-s 0.005` targets lining up 5 ms before the strip; obstacles may require an earlier
switch. These tight timings depend on camera and timing estimates and do not guarantee a full pickup in a live
run. If a jump would cost the full strip, favour the strip. A blocked jump is recorded as
`strip hold: jump blocked`; it does not consume the advisor's jump or key cooldown.

With `--trail-reach-lanes 2`, a visible strip in the current edge lane no longer automatically rules out a
two-lane detour to a clear far-edge trail. The advisor checks the outbound middle lane, trail occupancy and
planned return through the middle lane, and only takes the detour when it can line up before the strip and
gain enough drafting time. With `--trail-cone-jump`, it can also enter a trail with a cone ahead when the
existing jump planner finds a safe jump and return to the whole strip. It checks the crossing, jump timing,
landing and return against the obstacles visible at that look; newly appearing obstacles can change the plan.
Before a strip comes into view, `--trail-stay-jump` or `--steady-lanes` can also join a visible cone-blocked
trail when the entry and the planned jump, landing or escape are clear.

The findings below describe how the original advisor evolved; later options and the priority order above
supersede its older preference for dodging over jumping.

With `--manual-vault --telemetry`, future runs also save game-control evidence under `inputs` in each telemetry
JSON. Only trusted ArrowUp, ArrowDown and Space keydown/keyup events in the game's top page are observed;
editable fields, browser shortcuts, other hosts and other keys are excluded. The observer never consumes keys.
This is not a global keyboard logger.

Each event has a recorder-relative timestamp, repeat flag and indices of the surrounding captured looks.
Automated key commands have start/end intervals. Same-key events overlapping those intervals, including clock
alignment uncertainty, are labelled `automation-window`: they cannot distinguish an automated key from a
simultaneous manual key. Other events are `manual-candidate`, not proof of intent or a successful vault.
Clock uncertainty, dropped events and unavailable capture are reported explicitly. No extra browser calls
are made per key unless `--manual-trail-assist` is enabled; otherwise the buffer is read once before closing the page.

These are demonstrations for review, not automatic parameter updates. Review candidate interventions against
the adjacent captures, HUD outcomes, strip completion and surrounding automated keys before proposing a
context-specific correction. Do not copy failed or ambiguous interventions or relax strip priority.
Older telemetry without `inputs` cannot reliably reconstruct physical key timing.

Before autoplay became strips-and-trails only, with `--manual-vault --manual-trail-assist`, the advisor held the first strip's lane beside a recognized
double-car trail, then jumps a short obstacle in that same lane after the strip clears. This first jump is timed
for the obstacle, not the adjacent cars; if no suitable obstacle is detected, it does not jump just for a car.
The player handles vaulting and all lane changes, enters the trail, drafts between the cars, and supplies the
return jump to the original lane. After the first jump, the advisor sends no competing jump or lane keys during
the maneuver, even if a rival measurement disappears or another strip becomes visible.
After the player returns and lands, the advisor resumes strip and obstacle planning, avoiding optional trail
detours, centering and vault arrows until the following strip pickup. If the player never enters, the wait
expires after the tracked pair passes. Pair detection depends on visible camera observations and is not guaranteed.
Omit `--unattended-vault` and `--auto-double-trail` for this manual mode: unattended mode disables the handover,
and automatic double-trail control remains a separate experiment.
The option requires a visible heuristic run. It reads trusted gameplay key events during the run to synchronize the
lane tracker; a missing observer, dropped events or ambiguous overlap with an automated key ends the run with an error.
For visible manual-vault or manual-start runs, the harness brings the game page forward before each start or restart
and checks that it has focus. If the operating system prevents focus, the start is refused and an error is reported.

With `--manual-vault --manual-trail-assist --telemetry --quick-strip-keys`, an experiment adds out-and-back lane keys to an existing
post-strip obstacle jump when an adjacent rival is measured, targeting 5 ms from jump to the first arrow and a
random 102–112 ms between the two arrows on each run, after the first downhill and before 1,200 km (an approximate
first-leg boundary). It can also send two same-direction keys when leaving a distant trail for a strip on the first
leg, including before the downhill but not during it. Each run randomly chooses one target gap from
101–112 ms; `--quick-cross-gap-ms` overrides it with a fixed target for testing. This opt-in experiment is an exception to
`--manual-vault`'s normal rule that the player sends the vault lane keys. Its planner still requires reaching the strip
in full; a short trail benefit is enough. Actual key timings are recorded in telemetry and can exceed 5 ms because
of browser and operating-system scheduling. Rapid events do not prove that the game applied both lane changes or
awarded a vault. The planner leaves extra time to confirm the actual lane and, if necessary, attempt a normal
correction before the strip arrives. Automated control waits for two matching camera lane readings after a fast
sequence; failure to confirm the lane stops the run with an error.

Use `--quick-trail-crossing` instead of `--quick-strip-keys` to enable the same rapid trail-to-strip crossings
without automatic post-strip vault arrows. The manual double-trail handover is unchanged. The planner can take a
shorter detour to a trail two lanes from a strip, but still requires a route to the whole strip. Cone-trail jumps
remain subject to the existing `--trail-cone-jump` safety and full-strip checks. Combined with `--steady-lanes`,
an explicitly set `--trail-join-hold-s` also applies to optional trail joins, allowing quicker trail joining while
retaining the preference for jumping obstacles, except after an automatic fallback move to the middle.

With `--early-post-strip-jump`, a jump for a short obstacle after a strip targets 5 ms after estimated full-strip
clearance, including the existing clearance buffer. It waits longer if needed to avoid landing on the obstacle or
until the jump re-arms, and still refuses to jump before an unfinished strip. For a recognized manual double-car
maneuver, this timing applies to the first own-lane obstacle jump, while the player handles the return jump.
Outside that maneuver, in manual-vault mode, the same option also jumps after a measured
strip when a tracked long obstacle (a likely rival) is nearby in an adjacent lane, even without a cone ahead.
In strips-and-trails-only autoplay (the current default), only the own-lane obstacle timing applies; neither the
double-car jump nor the adjacent-rival jump is made.
It targets 5 ms after buffered clearance, but skips the jump if the key cannot reach the game within 150 ms of
clearance, the strip end is unknown, or the own-lane landing and upcoming-strip checks reject it. With manual
trail assistance it yields control to the player during that single-rival jump; no vault arrow is sent. It does not interrupt
a recognized manual double trail or the subsequent-strip focus. Actual timing and rival identification depend on vision and scheduling
and are not guaranteed.

Add `--single-strip-vault` to try an automatic arrow toward a measured adjacent rival 50 ms after an existing
post-strip obstacle jump. The advisor compares the next obstacle arrivals after landing in the original and
target lanes. If the original lane's next obstacle comes later, it sends a return arrow after the same gap,
provided the return completes before landing, the original lane leaves time to re-arm and jump again,
and the existing vault landing/stray-lane checks and upcoming-strip checks pass. Otherwise it keeps one arrow.
It starts at HUD time 14 s and stops at 1,239 km;
these approximate the requested car and ferry boundaries, not exact detection. It requires manual trail
assistance and telemetry, can be combined with `--quick-trail-crossing`, and cannot be combined with
`--quick-strip-keys`. It requires estimated strip clearance by the jump rather than a HUD pickup update, which can
arrive afterward. The target lane must be predicted clear at landing and not contain a conflicting strip;
these estimates do not guarantee safety or a vault bonus. Manual double-trail entry and exit are unchanged.
Near-simultaneous manual jump and lane inputs have also produced visible lift and lane changes; a 100 ms wait
is not a universal requirement. Use `--vault-key-gap-ms` to compare jump-to-arrow targets from 5 to 350 ms;
the default remains 50 ms. The same target applies to conditional return arrows and automatic trail exits.
For example, `--vault-key-gap-ms 100` sends jump, arrow at +100 ms, and a conditional return at +200 ms.
Actual input timing and the camera-confirmed lane are recorded; neither proves a vault bonus.
Add `--unattended-vault` to skip waiting for manual double-trail entry during this experiment while retaining
input tracking. It requires `--single-strip-vault`.

With `--auto-double-trail --unattended-vault`, the single post-strip vault also runs from approximately
Calais (1,239 km), and an already-joined trail can be held until a jump and single-arrow exit into a safe
neighbour. After jumping over the rear car into the cars' lane, the advisor holds that lane through landing
and drafting, then jumps at roughly one measured front-car length behind the front car's rear.
`--auto-trail-jump-lead-s` shifts that distance-based target earlier or later, from -50 to 300 ms
(default -30 ms, slightly later). The car must still be at least half risen when it reaches the rival.
The exit arrow uses `--vault-key-gap-ms` (5 ms for the near-simultaneous experiment).
This uses visible trail and rival measurements, not guaranteed double-car classification or a confirmed vault bonus.
Strip priority and landing checks remain in effect.

During the approximate ferry crossing (1,199–1,239 km), airborne two-lane strip plans require long obstacles
in the middle and destination lanes to be clear for an extra 150 ms around the crossing. The destination is
checked again before the second key. This experimental margin is not a measured ferry hitbox or a guarantee of
clearance; unknown HUD distance leaves the normal planner in effect.

With `--manual-start`, the advisor sends no steering or jump keys during the opening. The player drives and
presses **H** after the desired vaults and landing; after two matching camera lane readings, the advisor takes
over. The harness does not count or confirm manual vault rewards. The normal hit, standstill and 134-second
stops still apply during the manual opening. Combine with `--manual-vault --telemetry` to record controls and
continue cooperative vaulting after handover. This option requires the heuristic policy and a visible browser.

`strategy.py` encodes what was learned from two recorded runs of the prototype (a best run of about 1,245 km and a poorer run of about 1,196 km, 1080p at 30 fps; HUD values and charge were read with OCR). Two runs are anecdotal, not statistics, and OCR counts were noisy, so treat the numbers as indicative.

| Finding | Evidence | Rule it became |
| --- | --- | --- |
| Charge economy separated the runs | Best run: about 17 charge strips (chain up to x12), about 97 points regained, reached Calais. Poorer run: about 6 strips, about 36 points, ran out of charge about 4 km short | Chase strips; the shaper rewards chain growth |
| A drafting trail is only a small bonus | Drafting time was similar (5-7%) and the drain while drafting (about 1.6-1.8 %/s) was close to normal (about 1.8 %/s) | The current advisor boosts safe trail lanes throughout the route, but still prefers a strip and avoids a trail that is not safely reachable |
| Lane discipline | The best run hubbed around the middle lane; both runs changed lane about 55-58 times a minute | Hold a lane (1.5 s minimum), avoid reversing a lane change within 2 s, slight middle-lane bias; change lane without an obstacle only to line up a strip in reach, or to join a safe rival trail |
| Obstacles | Cones, tyres and debris end a run once spare hits are gone | Leave a lane whose near zone holds an obstacle, preferring the neighbour with a strip |
| Jumps | Jump rates were similar and a jump is a rare action | Prefer a lane change; jump only when no neighbour is clear |
| Jump timing | Telemetry of one harness run: the three hits that followed a jump came after presses 0.36-0.59 s ahead of the obstacle, so the car landed on it; presses 0.28-0.38 s ahead of small cones cleared them. A jump is off the ground about 0.1 s after the key and lands 0.55-0.7 s after it | Press when the car will be in the air as the obstacle arrives and land after it has passed, aiming for the middle of that window; squeeze past obstacles too long to clear (rival cars) |
| Strips and trails | Review of the harness's own runs: it changed lane or jumped part-way along strips and left drafting trails early. Over 43 later runs, a full pickup (green text) followed 1 of 209 strips left by a key that reached the game within 0.05 s after the strip's end had passed the front of the car, 35 of 86 left 0.05-0.10 s after it, and all 61 left later | Ride a strip until 0.10 s after its end has passed the front of the car; stay in or behind a trail until the last safe moment, leaving earlier only for a strip |
| Mission priorities | User direction: ride every green strip in full; draft rival cars' trails as much as possible, switching very late to a strip in another lane (later still across two lanes); favour a strip over a trail beside or level with it, and go to a strip's lane when only obstacles are in the way; jump the obstacle after a strip at the last moment; keep hits low | Order of decisions: ride the current strip to its end, line up for the soonest strip in any lane that can be ridden in full (up to two lane changes, timed against the obstacles on the way), then join a safe rival trail, otherwise move toward the likely next strip lane. Obstacles are avoided throughout |

How it is used:

- **Observation:** the `lanes` features above. Pixels are classified from the visible track canvas only (strip = green hue, including its "+" icon; trail = translucent light blue; obstacle = any other solid pixel, except the small red warning marker); no hidden game state is read. Lane rows come from the white divider lines on the background canvas each frame, with the last good detection as a fallback. Obstacles under the floating text beside the car are not looked for. The player's lane is voted from the car's shadow, and `PlayerLaneTracker` follows it from the harness's own lane keys, letting vision override only when it disagrees for several looks in a row.
- **Reward shaping (training):** small terms from `config.STRATEGY_WEIGHTS`: chain growth and drafting in a clear lane (bonus), jumps, unneeded jumps, quick reversals, steering into a blocked lane and obstacles in the lane ahead (penalties), and a bonus for leaving a blocked lane. They are small next to the progress, hit and finish rewards. Disable them with `python train.py ... --no-strategy-shaping`.
- **Rule-based advisor:** `StrategyAdvisor` applies the rules above directly. `ObstacleTracker` follows the nearest obstacle in each lane, measures how fast it closes (rival cars close more slowly than the road scrolls) and keeps obstacles that have slipped under the floating text until they have passed, so the advisor knows when each obstacle is beside the car in every lane. The advisor also remembers when each strip reaches the car and when its end passes it, because a strip beside the car is hard to see.
  - **Lining up for a strip:** for every strip in another lane within reach, it tries key times in 10 ms steps. The lane being left must be clear until 0.03 s after the key reaches the game, and the lane being entered must have nothing beside the car 0.15 s after it. A middle lane crossed on the way must be clear for the whole crossing; the second key goes one 0.35 s key cooldown after the first and is re-checked before it is pressed. The strip's lane must let the car ride the whole strip; a cone before the strip in that lane may be jumped if the car lands before the strip arrives. Plans with the fewest jumps win, then the soonest strip, so a strip always beats a trail. From open road the car moves at the first workable moment. From a rival car's trail it drafts until the last one, lining up 0.08 s before the strip (in strips-and-trails-only autoplay, 0.4 s, and at the first workable moment for a strip two lanes away), or up to 0.10 s after its front reaches the car when it cannot make it sooner.
  - **Riding and leaving:** normally, no key leaves a strip until 0.10 s after its end has passed the front of
    the car. A cone after the strip is then jumped as late as is safe: the key reaches the game 0.10 s before
    the cone, and never later than 0.08 s before it. If those bounds conflict, the advisor may take a safe lane
    escape but never a strip-clipping jump, even if a hit is otherwise unavoidable. Keys are timed within a
    step: the environment holds a key back by the advisor's `press_delay_s`.
  - **Otherwise:** it joins a safe rival trail and drafts it until the last safe moment. It leaves a lane about 1 s before an obstacle for a free neighbour, or at the last safe moment when in a trail. With nothing in sight, it moves toward the lane where the next strip most often appears after the last one.

  Timings come from recorded telemetry and are starting points. Run the advisor as a baseline with `python evaluate.py --policy heuristic --allow-live-runs --runs 1`; no model is needed, and runs are logged the same way as a model's.

Because the observation gained a `lanes` key, models saved before it cannot be loaded with `--resume` or `evaluate.py`; retrain them.

### Advisor results on live runs

Each batch was three runs of `python evaluate.py --policy heuristic --allow-live-runs --runs 3 --stop-before-end --telemetry`. Every one registered a run start on the server. Results vary widely between runs on the same code, so a three-run batch shows a trend at best.

| Runs | Change | Distance (km) | Hits | Lane changes |
| --- | --- | --- | --- | --- |
| 8-10 | Speck filter; rivals never jumped; scroll outliers rejected | 901 / 800 / 599 | 2 / 2 / 3 | 50 / 41 / 27 |
| 11-13 | Chains of cones seen behind the nearest one | 595 / 598 / 900 | 4 / 3 / 1 | 35 / 43 / 45 |
| 14-16 | Higher strip value and reach | 862 / 828 / 810 | 1 / 2 / 2 | 41 / 46 / 46 |
| 17-19 | No unforced lane change except for a strip in reach | 901 / 599 / 618 | 1 / 3 / 3 | 34 / 37 / 38 |
| 20-22 | Historical policy: trails behind rival cars preferred in the first half of the route | 741 / 599 / 524 | 2 / 4 / 4 | 42 / 40 / 35 |
| 23-25 | Leave a rival's trail at the first free lane | 900 / 599 / 599 | 2 / 4 / 3 | 38 / 33 / 35 |
| 26-28 | Plan for the next cone while one is passing beside the car | 713 / 814 / 595 | 2 / 2 / 4 | 37 / 45 / 30 |
| 29-31 | Never squeeze into a lane where a rival car comes next | 598 / 815 / 598 | 4 / 2 / 3 | 40 / 50 / 31 |

What the telemetry showed:

- **Charge ran out first** in most good runs. They stopped at 3% charge with spare hits left. Drain is about 1.6%/s. A strip gives about 1.7% at chain 1-2 and about 2.5% at chain 3-4.
- **Only jumps and hits break the chain.** Over six runs, 11 of the 15 chain losses followed a jump and 4 followed a hit. Lane changes kept the chain in 139 of 146 cases.
- **"Clipped it" means the car left a strip too early.** The dark-green "+N% CHARGE" text appears only after a full pickup; a partial one shows amber "+2% - clipped it" instead. Leaving as the strip's end passed the front of the car clipped it almost every time (see "Strips and trails" above). The car must stay until 0.10 s after that, and until the strip's end is 16 px past the front of the car (`strip_clear_px`): the same at racing speed (160 px/s), but 0.19-0.21 s for the slow strips just after the start, which a 0.10 s wait clipped at 77-85 px/s (run 203437Z). While the car speeds up, each look also times a strip ahead earlier than the one before; the advisor takes every remembered strip still due in a lane for the one now in sight there (it is always the nearest), so these older timings do not linger as phantom strips that rule out the jump after the real one. Joining late is fine: cars lined up 0.1-0.25 s after a strip's front had reached them still got the green text when they stayed to its end.
- **Lane changes are hit only by obstacles close to the car.** Over 2,688 isolated lane changes in 99 runs, an obstacle in the lane being left hit the car only if it reached the car within about 0.03 s after the key reached the game. One in the lane being entered hit only if it was still beside the car about 0.15 s after the key.
- **Timing needs a fine clock.** On Windows, `time.monotonic()` ticks every 15.6 ms, which added about ±8 ms of noise to every timing. The harness uses `time.perf_counter()` instead.
- **Strip lanes follow a pattern.** They mostly alternate between the edge lanes through the middle lane. The advisor counts these lane-to-lane transitions and pre-positions toward the most likely next lane.
- **The "+N% CHARGE" text is not a strip.** The text that floats above the car after a pickup is dark green (value up to about 0.72) and was once counted as a strip in the lane above. Strips are about RGB (74, 222, 128), so a strip pixel now needs a value of at least 0.78. With this fix, recorded strip capture rose from about 45% to about 80%.
- **The first strip at about 5.8 s is often missed.** When it is two lanes away, the middle lane's cone and a cone just after the strip leave too little time at the slow start speed (64-80 px/s, where a cone is too long to jump).
- **Trails behind rival cars are short and risky.** Rivals close at 88-128 px/s against 120-184 px/s of scroll, so the car catches a rival about a second after joining its trail. With cones in both other lanes, it is cornered, and a rival is too long to jump.
- **Most remaining hits are forced.** They come from cones about 0.4 s apart in one lane (too close for two jumps) while the other lanes hold cones or a rival.

### Later live runs (2 Dec 2026)

The owner asked for runs to be played to the end instead of being closed before the game registers a result, so on 2 Dec 2026 the advisor ran without `--stop-before-end`. `logs\evaluation.csv` holds 87 rows for that day and 29 of them are finishes; the best is 134.95 s, 0.32 s slower than the owner's best on the leaderboard (134.63 s, read from his recording). The longer write-up, with the analysis of the hits, is `specs\001-formula-e-racing-agent\evidence\harness-test-runs-2026-12-02\README.md` in the `private-ai-engine` repository. Times are HUD run time.

| Batch | Starts (UTC) | Runs | Finished | Best | Mean of finishes |
| --- | --- | --- | --- | --- | --- |
| Closed by the harness at a hit, a missed strip or a stop | 01:48-02:09 | 11 | 0 | | |
| First campaign, plain `heuristic` (`--tuned-heuristic`) | 02:10-02:34 | 10 | 3 | 135.65 s | 137.95 s |
| 40-run loop, plain `heuristic` | 03:11-05:01 | 35 | 15 | 134.95 s | 137.75 s |
| 40-run loop, `+trail-rival0.05` | 04:09-04:20 | 5 | 3 | 135.60 s | 137.37 s |
| Interleaved arm A, plain `heuristic` | 09:55-10:32 | 8 | 3 | 137.87 s | 140.62 s |
| Interleaved arm B, `+ground-long34` | 10:09-10:23 | 6 | 5 | 135.02 s | 137.07 s |
| Interleaved arm C, `+jump-lead0.10` (rolled back) | 10:36-11:07 | 6 | 0 | | |
| Setback-stop checks, closed at the first setback | 12:02-13:03 | 6 | 0 | | |

- **Finishing follows hits.** In the 40-run loop (18 finishes, mean 137.69 s) 9 of 9 runs without a hit finished, 7 of 12 with one hit, 1 of 13 with two and 1 of 6 with three or more; one hit costs about 4.6 s. That is a reading of a table, not a controlled comparison.
- **Interleaved arms.** A and B ran in turns, C after them. B finished 5 of 6 runs against 3 of 8 for A (Fisher exact, two-sided p = 0.138): not shown to help, so `--ground-long-px` stays opt-in (its runs averaged 0.83 hits against 2.25 for A, not tested). C sent the jump over the obstacle after a strip 0.10 s earlier (`jump_lead_margin_s`, aimed at the barrier hits at 901 km) and ended all 6 runs with the battery empty at 1,162-1,197 km (72.7-80.05 s), with strip capture of 60-81 % (mean 71.2 %) against 98.5 % for A and 98.6 % for B (finishes B against C, p = 0.015). It was rolled back: the parameter and its flag are gone from `strategy.py` and `evaluate.py`, and the files as they were are in `tmp\` (`*.bak-pre-rollback-jump-lead`); why it lost strips was not examined. The plain runs of that morning finished 3 of 8 against 15 of 35 in the loop (p = 1.0), so nothing points to the game or the machine having drifted.
- **Registration.** Every run starts with `POST /api/runs/start`. All 29 finishes and 24 of the 41 ended runs (the game showed a result short of the line) end with `POST /api/events` right after a fetch of `/data/full-charge-config.json`; the other 17 ended runs and all 17 runs closed by the harness have none. After the 10 s dwell, 40 of the 41 ended runs read "Run verified and saved." and one still read "Verifying...". The panel text of the finished runs is empty, and whether the leaderboard lists a finish was not checked. Runs closed at a setback did not move the game's RUNS counter, which read 189 before and after each of the two groups of setback-stop checks.

### Vaults

A green "VAULTED +0.2%" label (+0.2 % charge, about 0.09 s of driving at 2.2 %/s) pops up over the car when it passes a rival car in a certain way. The owner's three finishing runs show 28 of them in 181 jumps (A 9 in 60, B 10 in 57, C 9 in 64), at about the same game times in different runs (18 of the 28 have another within 0.4 s in one of the other runs, at 8 times from 7.7 to 131.6 s), so the layout seems to decide where a vault can happen. His recipe, and the standing direction for the advisor: follow behind a car's trail, take the full green strip, move to the lane next to the other car, jump, move into the car's lane in the air and quickly back to the free lane beside it. Vault side by side by changing lane quickly, never over a car from behind. The numbers below were read from his recording by scripts that are in a Copilot session folder, not in either repository; their definitions are in `specs\001-formula-e-racing-agent\evidence\owner-finish-runs-2026-11-30\README.md` in the `private-ai-engine` repository, and the key and speed readings come from video at 16 frames per second.

| Closest lane of a rival car overlapping the car during the flight | Jumps | With a label |
| --- | --- | --- |
| none | 91 | 5 (5 %) |
| the car's own lane | 29 | 6 (21 %) |
| the next lane | 34 | 15 (44 %) |
| two lanes away | 27 | 0 |

The lane is taken at each frame of the flight, so a lane key in the air counts. A label belongs to a jump when it first shows from 0.2 s after the jump key to 0.6 s after the landing: 25 of the 28 labels do (one of them to two jumps, so 26 jumps have a label) and 3 belong to none.

- **When the label comes.** About when the car lands: a median of 0.62 s after the jump key (quartiles 0.58 and 0.80 s, 25 labels) and 0.06 s after the landing computed from the speed (16 of 25 within 0.15 s). When a rival car at most one lane away passed the car completely during the flight, a label followed 5 of the 6 passes that came 0.5 s or more after the jump key and 1 of the 12 earlier ones (0 of 2 under 0.2 s, 0 of 2 at 0.2-0.3 s, 0 of 3 at 0.3-0.4 s, 1 of 5 at 0.4-0.5 s, 4 of 4 at 0.5-0.7 s, 1 of 2 from 0.7 s).
- **Lane keys.** A lane key came between the jump key and 0.7 s later in only 5 of the 25 jumps with a label, against 58 of all 181 jumps, so the data do not show a lane key in the air to be required.
- **Speed.** The HUD speed shows no step at any label: the 8 early ones (7.7-35.4 s, 242-408 km/h) keep their acceleration, the 16 at 82-122 s are at 436-445 km/h and move by at most 2 km/h from 0.6 s before to 2.5 s after, where a boost could hardly show, and the 4 at the end (131.6 s in all three runs, 134.95 s in B) fall in the slowing at the end of the run. The data neither show nor exclude a speed gain.
- **The advisor.** Vaulting is the last of its decisions, taken only when nothing else is going on and no strip is in sight (`_may_vault`). No `vault` event appears in any of the 669 runs saved by 2 Dec 2026, while 172 "air steer" events do (strip-chasing lane keys in the air). Replaying the 40 newest runs open loop gave 3.4 vault chances per run, every one with a strip in the car's own lane about to reach it; `--vault-strip-margin-s` at 0, 0.1 and 0.25 s unlocked none, and a live check at 0.1 s (2 runs) had no vault. `vault_attempts` over-counts (every first lane key in the air: 68 of the 87 runs of 2 Dec); `vaults` counts the vaults the advisor started.
- **Air vault (`air_vault`, on by default from 2 Dec 2026).** The owner's way, taken from his run B at 6.80 s (Space, Down 0.06 s later, Up 0.47 s after the Space, the label as the rival dropped behind at about the landing): a jump the advisor makes anyway, nearly always over a cone, becomes a vault when a rival car is beside the car in a neighbouring lane while the car can be over that lane. The key into the rival's lane goes `vault_lane_key_s` (0.12 s) after the jump key and the key back `vault_back_s` (0.16 s) before the landing, 0.40 s after the jump key at 418 km/h; the rival has to be beside the car for at least `vault_overlap_s` (0.05 s) while the car is over its lane and clear it by `vault_pass_s` (0.3 s) after the latest landing. Replaying saved runs, every vault chance of the older rule was ruled out by the rival itself counting as an obstacle in its lane at the landing, by the 0.33 ± 0.05 s timing window, or by a strip in sight; the air vault drops all three for the rival it crosses. It is still ruled out by anything else in the car's own lane until 0.5 s after the landing (the next key cannot come sooner than the 0.35 s key cooldown after the key back), by anything in the rival's lane or the lane beyond the car's own where a lost lane key would land the car, and by a strip that the car could steer onto from the air but no longer reach in full after the key back. `AdvisorParams(air_vault=False)` goes back to the older rule. Unit-tested only: not yet tried in a live run.- **Not established.** What triggers the label (the owner's description is the working hypothesis; the numbers above are correlations); whether the advisor's jumps ever earn one, because the harness has no detector for the green labels; whether `vault_target_s` (0.33 s) is right, as the passes that earned a label came 0.5 s or more after the jump key in 5 of 6 cases, which may make it 0.17-0.2 s early; and how to vault without losing a strip pickup (a jump while a strip passes loses the chain; the owner accepts a clipped strip, +2 %, to vault).

### Floating labels over the car

Labels drawn on the track canvas over the car show in the lane capture, in the columns left of `TEXT_CLEAR_X`. Only the amber ones are detected (`vision_utils.warning_text_lines`; recall 100 of 100 checked warnings over 663 saved runs).

| Text | Colour | Width (of 256 columns) | Meaning |
| --- | --- | --- | --- |
| a pickup, charge and chain | green | about 25 | a full strip pickup |
| "VAULTED +0.2%" | green | 30-36 | a vault |
| "SHORE POWER -50%" | green | 39-40 | the wide label at about 1,240 km, where the charge jumps; not a strip |
| "+2% - clipped it" | amber | 30-32 | a strip left too early (partial pickup) |
| "MISSED STRIP / CHAIN LOST" | amber | 44-49 | a strip passed without being ridden |
| "AIRBORNE / CHAIN LOST" | amber | not measured | a jump while a strip passed |
| "N HITS LEFT" over "CONTACT" | amber | 22-30 | a hit; ignored for 40 steps after a hit |

## Requirements and setup

- Python 3.10 or later
- Google Chrome (or Microsoft Edge)
- A signed-in game account

Create and activate a virtual environment, then install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Manual browser sign-in

Microsoft Entra sign-in may require a passkey or Authenticator prompt that an isolated Playwright browser cannot complete. Use the installed browser and a dedicated local profile for the one-time manual sign-in:

1. Run `python auth_setup.py` from this folder.
2. Complete sign-in yourself in the opened browser.
3. When the game is available, close the browser window to save its profile.
4. If your managed browser is Edge, run `python auth_setup.py --channel msedge`.

The profile is stored outside the repository in the current user's local application data directory. It contains sensitive sign-in state: do not copy it into the repository or share it. This setup does not bypass organization sign-in or conditional-access requirements.

## Read-only probe

The probe checks whether the saved profile can reach the game, reads visible HUD values and the lane view (player lane, detected dividers, per-lane obstacle/strip/trail levels), and saves an enlarged grayscale preview plus a colour-coded lane classification (obstacle red, strip green, trail cyan). It does not start a run:

```powershell
python probe.py
```

Pass `--headed` to show the browser, `--frame-out PATH` to choose another frame image path, or `--lanes-out PATH` for the lane classification image.

## Training and evaluation

These commands start automated runs against the prototype. Both commands default to a one-run limit; no race starts unless the explicit flag is supplied. Training shows the browser by default, including the automated-action label; use `--headless` to hide it.

Train PPO (default) or DQN:

```powershell
python train.py --allow-live-runs --max-runs 1 --algo ppo --timesteps 200000
```

Continue from a saved model with `--resume models\model.zip` (it must have been trained with the same observations; see "Driving strategy"). Use `--headless` only when you no longer need to watch the browser. Checkpoints and the final model go under `models\`; Monitor and TensorBoard logs go under `logs\`.

Evaluate a trained model, or the rule-based advisor:

```powershell
python evaluate.py models\racing_ppo_final.zip --allow-live-runs --runs 1 --algo ppo
python evaluate.py --policy heuristic --allow-live-runs --runs 1
```

Evaluation results are appended to `logs\evaluation.csv` with an `automated` field, and driving metrics (hits and what preceded them, jumps, lane changes, strips cut short, trails left early, strip pickups, strips passed beside the car, strip capture %, charge gained, drafting time and a mission score) to `logs\driving-metrics.csv` (`--metrics-log`). The mission score is `10 × strip pickups + 3 × drafting seconds − 10 × hits`. `vault_attempts` counts every lane key first pressed in the air, strip-chasing air steers included, so it over-counts vaults; `vaults` counts the vaults the advisor itself started. Strips passed counts strips seen alongside the car in any lane, so the capture % is approximate. If a log's columns change, the file is rewritten under the new header with blank values in older rows. Increase `--max-runs` or `--runs` only when you intend to run that many episodes.

For heuristic-only experiments, `--adaptive-heuristic` makes a bounded adjustment to strip/trail priorities after every run, writes the used and next parameters to `logs\advisor-learning.csv`, and carries the next settings into later batches. When strip capture falls below 85% it raises the strip value (up to 5.0) and reach (up to 3.5 s), shortens the hold before a move toward the likely next strip lane (0.2-0.5 s), and lines up slightly earlier when leaving a trail for a strip (0.05-0.15 s before it); three or more hits lengthen that hold. The trail value is always kept at least 0.5 below the strip value. Saved settings are restored within the same bounds, and strip timings saved before the strip planner (which meant something else) are dropped. This is an online rule-based tuner, not Stable-Baselines model training; each individual run is noisy, and changes are deliberately small and bounded.

Optional run flags:

- `--stop-before-end` (`evaluate.py` and `train.py`): close the browser once no spare hits are left, charge is at or below 3%, or the car is within 60 km of the finish, so the game never shows a result. The margin is wide because the last stretch covers about 55-60 km per second. The run start is still sent to the server (see "Fair play and live runs").
- `--hard-stop-s SECONDS` (`evaluate.py` and `train.py`): close the browser once the HUD run timer shows this many seconds with the run still going, so a slow run can never finish. The default is 134; 0 turns it off. Every finish recorded so far took longer (the best was 134.95 s), so with the default the advisor as it stands is closed before the line. A run that finishes or ends (charge gone, no spare hits) before then is left to the game, as is a finish or result already on screen at the limit. The timer moves about 0.13 s between steps, so in the last 0.6 s before the limit the harness reads it every 8 ms, between key presses and in the step pause, and closes the browser in that step. On a local test page in Chrome the page's own timer was 0.005-0.019 s past the limit when the page stopped; a page that stalls its main thread for a while cannot be stopped sooner than the stall (a 0.5 s stall overshot by 0.23 s). The run is logged as outcome `hard-stop` with its distance and time, its telemetry reason is `hard-stop`, and the next run opens a fresh browser. The run start is still sent to the server (see "Fair play and live runs").
- `--result-dwell-s SECONDS` (`evaluate.py`): when a run ends or finishes (so without `--stop-before-end`), keep the page open this long so the result panel stays visible, then print the panel's text. The default, 0, reloads for the next run straight away, which leaves the panel on screen for a moment only.
- `--stop-before-standstill-s SECONDS` (`evaluate.py`): close the browser this long before a run whose charge is gone would coast to a stop, so the game never ends it, and start the next run in a fresh browser. Off by default; try 0.5. A run with 0 % charge slows at a steady rate (14-79 km/h per second over 41 saved coasts), and the game shows its result as the HUD speed reaches 0, so the harness measures how fast the speed fell over the last 0.5 s of the coast and closes once the speed divided by that rate is within the margin. A strip that brings charge back ends the coast, and a hit starts it afresh. Within 0.4 s of the stop the pauses read the HUD every 8 ms, as for the hard stop. A finish or result already on screen is left to the game. The run is logged as outcome `standstill-stop`, with that telemetry reason.
- `--keep-open-on-finish` (`evaluate.py`): after a finished run, start no more runs and leave the browser open on the game's result until its window is closed by hand; the batch then ends.
- `--leg2-vault` and `--learn-leg2-vault` (`evaluate.py`, heuristic; need `--manual-trail-assist` and `--telemetry`): second-leg-only autoplay vaults on post-strip jumps from 1,240 km, and the per-run UCB1 choice of their arrow gap, logged one row per run to `logs/leg2-vault-learning.csv` (arm, outcome, whether the run reached 1,240 km, charge at 124.5 s, vaults sent, reward). `--fuzzy-leg2-vault` (with `--leg2-vault`, not with `--learn-leg2-vault`) samples the riskier vault window run by run instead and adds `enter_slack_ms`, `min_lead_ms`, `land_clear_ms`, `strip_clear_ms` and `vault_checks` to each row.
- `--stop-on-hit`, `--stop-on-missed-strip`, `--stop-on-strip-warning` (`evaluate.py`): close the browser at a run's first setback and go on to the next run, so a run that has gone wrong is not played on until the car slows to a stop. A hit is a spare hit used up on the HUD (outcome `hit`). A missed strip is the HUD strip chain resetting, which a deliberate jump also does (outcome `missed-strip`). A strip warning is amber text over the car, "+2% - clipped it", "MISSED STRIP / CHAIN LOST" or "AIRBORNE / CHAIN LOST", read from the pixels of the lane capture (outcome `strip-warning`); amber text within 40 steps of a hit is that hit's own label and is ignored. The run start is still sent (see "Fair play and live runs"), but the game's RUNS counter stayed at 189 through every setback stop. Over 663 saved runs the text detector recalled 100 of 100 checked warnings, and a live check closed 3 runs at a hit and 1 at a strip warning.
- `--stop-at-last-hit` (`evaluate.py`): cut a run off once the HUD shows "NEXT HIT ENDS IT" (no spare hits left), so the game never ends it with a final hit, while charge, finishes and earlier hits are left alone. Logged as outcome `last-hit`; with `--restart-in-page` the next run starts in the same window. Off by default.
- `--restart-in-page` (`evaluate.py`): keep one browser window for the whole batch. A run cut off early (any setback stop, `--stop-before-end`, the hard stop or the standstill stop) is paused with the game's own "Restart run" button under the track (`#fc-restart`) instead of closing the browser, and the next run starts from that prompt's confirm button (`#fc-restart-confirm`); a run the game ended itself is restarted with the same two clicks. With `--manual-start`, the harness holds the paused prompt ("PAUSED | PRESS H TO START THE NEXT RUN") and clicks confirm only once H is pressed (reopening the prompt if the key press closed it), because the confirm starts the next run at once: in the first 10-run batch without this hold (4 Dec 2026), all 10 runs were hit 3.5-7 s in, 8 of them before any key was pressed. If the prompt does not appear, the browser is closed or the page reloaded as before. In a live check (4 Dec 2026) the paused run sent nothing, and the confirm sent `POST /api/runs/start` and the new run began at once, with no "Start your run" prompt in between. Off by default.
- `--ground-long-px PIXELS` (`evaluate.py` with `--policy heuristic`): when nothing clears an obstacle at least this long (30 to 60 px), stay on the ground instead of jumping as it arrives. Rival cars are 26-29 px and the ferry boat at Calais 37-38 px; jumps over the boat came down on the crate behind it, so 34 keeps the advisor off it. Off by default; the `model` suffix is `+ground-long34`.
- `--vault-strip-margin-s SECONDS` (`evaluate.py` with `--policy heuristic`): vault a rival car with a strip in sight as long as no strip is in the way of the vault, 0 to 0.5 (see "Vaults"). Off by default; the `model` suffix is `+vault-strips0.1`. It is expected to change nothing: replaying 40 saved runs found no extra vault at any margin.
- `--side-vault-s SECONDS` (`evaluate.py` with `--policy heuristic`): with nothing else to do, jump without a lane key so that a rival car passing in a neighbouring lane stops overlapping the car this long after the landing (-0.05 to 0.2), and time cone jumps the same way where the cone still clears with 0.03 s to spare; logged as `side vault` events. Off by default; the `model` suffix is `+side-vault0.06`. One live run at 0.06 (2 Dec 2026, 17:19) did worse than the run before it without the flag: 1475 km against 1477 km at the 133 s hard stop, 3 hits against 1, 33 of 35 strips against 35 of 35, and no vault in either.
- `--trail-join-hold-s SECONDS` (`evaluate.py` with `--policy heuristic`): join a rival's trail in a neighbouring lane as soon as this long after the last lane change (0.3 to 1.5), even back the way the car came, instead of after 1.5 s, or 2.0 s for a reversal. With `--steady-lanes`, the hold is skipped for a safe trail appearing after an automatic fallback move to the middle. Off by default; the `model` suffix is `+trail-join0.6`.
- `--manual-vault` (`evaluate.py` with `--policy heuristic`): a player at the keyboard makes the vaults by hand, pressing the lane key into the lane of a rival car beside the car and the key back while the car is in the air from one of the advisor's jumps. The advisor then sends no vault keys of its own (no air vault or keyed vault), only the jumps, though it still steers onto a strip from the air where only that reaches it in full (15 of the 23 lane keys sent in the air over 5 replayed runs). Hand-pressed keys never reach the lane tracker's reckoning, so from 0.05 s after the landing (worked out from the speed) until 0.6 s after it, two looks in a row of the camera (about 0.1-0.2 s) settle which lane the car landed in, instead of the five needed otherwise, and the advisor carries on from there. Looks of the camera in the last 0.3 s of the flight count toward those, with one look more, so a landing lane seen in the air is taken at the first look on the ground, before the advisor sends a key from the lane the jump left (the cause of 7 of the 19 hits in a 20-run batch). Press the vault keys only in the air: a key pressed by hand on the ground still needs the five looks to be noticed. With `--side-vault-s`, it also jumps as rival cars pass beside the car where that is safe, which gives the hand-made vaults more chances. Off by default; the `model` suffix is `+manual-vault`. Click the game window's title bar before pressing keys, and do not close the window during a run: that counts as an environment error.
- `--opening-vault-s SECONDS` (`evaluate.py` with `--policy heuristic`, needs `--side-vault-s`): up to this run time (0 to 30), a cone in the car's lane with a rival car passing in a neighbouring lane is jumped beside the rival instead of dodged, the way the owner vaults the first rival at 6.7-6.8 s (all three of his runs) and the second at about 12.0-12.2 s (two of them). Where the side-vault timing of `--side-vault-s` has the rival clear the car just after the landing, the car stays in its lane until the jump is due, then jumps, logged as `side vault ... opening`; while a long object beside the car has not yet been seen for the three looks a rival needs, the car waits in its lane as long as a dodge is still in time; and once it has stayed for a cone, it jumps that cone (as a dodge would) when a dodge comes too late, even if the rival is lost from sight. Ruled out where the jump would cross a strip in the car's lane. Replaying the openings of the 20-run batch of 3 Dec 2026, the dodge that took the place of a vault beside a rival changed to a stay in 3 runs, and to a stay before the same jump in a fourth and in the restarted opening of one of the three; 3 others did not change (in one of them, at 5.2 s, the rival was still 1.2 s ahead). In the next live batch of 20 runs at 14 (3 Dec 2026, with `--manual-vault`, `--side-vault-s 0.06`, `--stop-on-hit` and the lane options), 6 reached the 134 s hard stop with no hit, against 2 of 20 in that batch, and none hit within the 14 s (the earliest hit came at 17.1 s), against 10 within the first 8 s; the clean runs were no faster (1,479 km at 132.62-133.02 s). Off by default; the `model` suffix is `+opening-vault14`.
- `--ahead-cone-cost SCORE` (`evaluate.py` with `--policy heuristic`): count every cone or piece of debris in sight ahead in a lane (anything short enough to jump, so not rival cars) against the lane by this much (0 to 1.5). A dodge then picks the lane with fewer cones down the line, a trail is joined in the lane where fewest come, and with nothing else to do the car moves to a free neighbour with fewer cones that scores `switch_margin` (1.0) better, never away from the lane where the next strip most likely appears. Without it, the zone danger alone compares lanes, and that is capped per zone however many cones it holds. Off by default; the `model` suffix is `+ahead-cone0.5`.
- `--trail-reach-lanes {1,2}` (`evaluate.py` with `--policy heuristic`): how many lane changes away a rival's trail is still drafted (default 1). At 2, a car in an edge lane with no trail beside it steps into a free middle lane toward a trail in the far edge lane (and normally joins it after the trail-join hold), and on the way to a strip two lane changes from a trail, the car drafts the trail first and crosses both lanes as late as still lines it up for the strip, rather than waiting in the strip's lane. The `model` suffix is `+trail-reach2`.
- `--trail-cone-jump` (`evaluate.py` with `--policy heuristic`): drafting a rival's trail with a strip coming in another lane, the car otherwise leaves the trail before a cone in it and waits in the strip's lane. With this, it jumps the cone at the last safe moment (the key reaches the game `strip_jump_lead_s`, 0.10 s, before it) and stays in the trail, then switches late from there, in the air or once landed. It does so only when a plan from that jump still lines the car up for the same strip in full and sends its key at least `detour_draft_s` (0.3 s) later, and the trail lane is clear from the landing until the car is out of it with the rival-exit margin to spare. On a scripted road (cone at 1.6 s, strip at 2.4 s), the car stays in the trail about 0.6 s longer and is lined up 0.06 s before the strip. Each such jump is logged as a `trail cone jump` event. Off by default; the `model` suffix is `+trail-cone-jump`.
- `--strip-jump-commit-s SECONDS` (`evaluate.py` with `--policy heuristic`): a timed jump (off a strip at its end, over a cone in a trail, after a cornered-exit hop or a landing, or over a cone with no neighbour free) whose key is due less than this (0 to 0.5) after the earliest one is sent from this look, delayed within the step, rather than left to a later look whenever that is at least 1.5 steps away (with no neighbour free, whenever a later look would be nearer the middle of the window of clean jumps). The game hitches at the same places on the course (about 902 and 1,371 km), and the look after such a wait can come 0.17-0.24 s late off a stale frame: in the 20-run batch of 3 Dec 2026, 3 of 446 waits were followed by such a look, and 2 of those ended on the cone (055808Z and 060015Z, at about 119.4 s). Replaying their telemetry at 0.3, both jump from the earlier look, with the key delayed 0.26 and 0.19 s; over the 20 runs 306 decisions change, with no measurable difference in near misses. Off by default; the `model` suffix is `+jump-commit0.3`.
- `--cornered-exit` (`evaluate.py` with `--policy heuristic`): with a rival car coming in the car's own lane (too long to jump and, with `--ground-long-px`, shorter than that, so not the ferry boat at Calais), no neighbour free and no strip plan that leaves the rival `rival_exit_margin_s` (0.15 s) to spare, the car hops into a neighbouring lane ahead of a cone there at the last look that still can, logged as `hop exit`, unless it can get into that lane behind the cone with that margin to spare. It jumps the cone at least `sequence_gap_s` (0.18 s) after the lane key, aimed at the middle of the window of clean jumps and after any strip in that lane has passed, logged as `hop jump`. A squeeze into a lane only to jump what comes next there likewise jumps `sequence_gap_s` after its lane key rather than after the key cooldown (0.35 s). In the 20-run batch of 3 Dec 2026, 3 hits came of a rival car reading 0.14 s closer than a look earlier: at 903 km in 055700Z and 060403Z, and after a trail detour in 062245Z, where the squeeze came 0.03 s too late. Replaying that batch's telemetry, the option changes only those three looks (hop exits at about 59.45 s, the squeeze at 17.56 s); with the car put in the hop lane from then on, the hop jump follows the lane key by 0.18 s or more and lands before the strip in that lane. A limit on trail detours was not added for 062245Z: 1 of the batch's 63 detours ended in a hit, and nothing told it apart from the others. Off by default; the `model` suffix is `+cornered-exit`.
- `--trail-stay-jump` (`evaluate.py` with `--policy heuristic`): drafting a rival's trail with a cone or debris coming next in it and no strip to line up for, the car otherwise leaves the trail before the cone. With this, it stays in the trail and jumps the cone, its key reaching the game in the middle of the window of clean jumps, logged as `trail stay jump`. It lands in the trail if the trail lane is clear from the landing for a last-moment dodge with `trail_rival_margin_s` (else `rival_exit_margin_s`) to spare; early in the run such a jump is timed for an opening vault instead where one can be. Otherwise (debris mostly lies 0.2-0.3 s in front of the rival car), it leaves the trail in the air: the jump is logged as `trail stay jump, out N` and the lane key as `trail air exit N`, which reaches the game at least `sequence_gap_s` (0.18 s) after the jump key, as late as still takes the car out of the lane before what follows the cone, into a neighbour clear until `exit_clear_s` (0.8 s) after the landing. If neither works, the other rules take over (`trail stay dropped`). The HUD keeps showing drafting in the air (86 of 86 looks within 0.2 s after the trail cone jumps of 3 Dec 2026). Replaying that day's 20-run batch, with the car driven in a simulated lane from each trail stay: 80 jumps, 68 landing in the trail and 12 leaving it in the air, with 0.42 s more in the trail lane per jump on average than without (0.58 s over 20 jumps in the earlier 20-run batch). The lane keys that left a trail with a cone next, other than for a strip, fell from 23 to 7; strips still come first, so strip plans left it 52 times (57 without). One landing overlapped what the jump cleared by 0.05 s (at 900 km in 061120Z), across the game hitch there; the live car jumped the same cone 0.03 s sooner without a hit. With `--manual-vault`, press no vault keys in the air after a `trail stay jump, out N`: the advisor sends its own lane key then. Off by default; the `model` suffix is `+trail-stay-jump`.
- `--vault-land-far` (`evaluate.py` with `--policy heuristic`, experiment): make an air vault where either the car's own lane or the rival's lane is clear to land in, and land in whichever has its next obstacle further away, staying over the rival's lane to land in front of it where that lane is the clearer. Off by default; the `model` suffix is `+vault-land-far`.
- `--air-trail` (`evaluate.py` with `--policy heuristic`, experiment): in the air with no strip within `strip_reach_s` (3 s), steer into a neighbouring lane onto a rival car's trail (one-lane moves only), logged as `air trail N D` (lane, planned drafting in seconds). The key goes out in the air. The trail lane must be clear from when the car is over it until the rival, which must come at least `air_trail_min_s` (0.3 s) later and `lane_change_s` after the landing. A neighbour must let the car hop out before the rival: clear, clear behind what is in it, or with a cone it can still jump. From the landing on, that hop (`hop exit` / `hop jump`, needs `--cornered-exit`) is tried at every look, before the rival is close enough for the other rules; in the first batch (4 Dec 2026, 231154Z–233307Z) those left it too late and jumped the rival head-on, 2–5 hits a run. It follows the air key by `sequence_gap_s`, not the key cooldown. This targets the rival pairs from the ferry on (about 5 a run in 225109Z, 225331Z and 224626Z). The second rival of each pair comes about 1.1 s after the first, with a cone level with it in both other lanes, and its trail used to lie empty while the car jumped the cone beside it. Now the car drafts that trail where it is one lane away, then jumps the neighbour's cone beside the rival, which can air vault it. Off by default; the `model` suffix is `+air-trail`.
- `--no-vault` (`evaluate.py` with `--policy heuristic`): disables general advisor vaults (`AdvisorParams(vault=False)`); jumps timed for a rival car passing beside the car (`--side-vault-s`) still go ahead, as does the independently enabled `--strip-vault` experiment. In 100 runs on 5 Dec 2026, 20 of the 46 hits came within 1.5 s of an advisor vault ("vault N on jump"), most of them at about 88 s just after the ferry. Off by default; the `model` suffix is `+no-vault`.
- `--strip-vault` (`evaluate.py` with `--policy heuristic`, experiment): within one second after the HUD reports a strip pickup, once the strip is clear, attempt a jump and a quick adjacent-lane-and-return sequence over a measured rival, subject to strip and landing safety checks. It is independent of `--no-vault` and logged as `strip vault N`; an attempt does not confirm a vault bonus. After the first lane key the next observation is requested early, leaving time to recheck safety and schedule the return key. Keys retain a 100 ms minimum gap, and browser overhead can make the actual interval longer. Off by default; the model suffix is `+strip-vault`.
- `--trail-jump-exit` (`evaluate.py`, requires `--policy heuristic --air-trail --cornered-exit`): after a detected strip pickup and a jump into a neighbouring air trail, jump and steer into a clear adjacent lane before the tracked rival arrives. It requires a measured rival and no nearby strip; otherwise the existing exit rules apply. This is a jump-and-exit, not a confirmed vault. Off by default; logged as `trail rival jump` and `trail air exit`, with `+trail-jump-exit` in the model name. The existing `--stop-on-missed-strip` treats any chain reset as a missed strip, including one caused by a jump.
- `--steady-lanes` (`evaluate.py` with `--policy heuristic`): prefer staying in the current lane and jumping cones
  or debris to early dodges or two-lane crossings when no strip needs a switch. Reuses the trail-stay planner's
  landing and escape checks (and its `trail stay jump` / `trail air exit` event names), including outside trails;
  it does not try to jump rival cars or override necessary escapes. While drafting, jumps keep the drafting boost.
  Moves solely for fewer cones ahead or an unseen predicted strip are suppressed. Optional trail joins use the
  normal minimum hold (1.5 s) and reversal hold (2 s), overriding `--trail-join-hold-s` unless
  `--quick-trail-crossing` is also enabled; the far-trail reachability check uses the same hold. After an
  automatic fallback move to the middle, a newly visible safe trail can instead be joined once the lane change
  and key cooldown permit. Visible strip
  plans, trail detours toward them, emergency dodges and their timed
  crossings remain higher priority and may still require rapid lane changes. Existing scoring still chooses
  between safe adjacent lanes when a move is needed. If no visible strip or trail plan takes priority, it moves one
  safe lane toward the middle when outside it, to keep either edge reachable with one lane change. Off by default;
  the `model` suffix is `+steady-lanes`.
  First live check (3 Dec 2026, telemetry `20261203T142003Z`): 46 lane changes, 84 jumps, no hits and all 35
  encountered strips collected, against 84 lane changes, 78 jumps, no hits and 36/36 strips in the preceding
  clean run. Both stopped at 1,479 km at 134 s; drafting fell from 17.67 s to 15.27 s. This verifies fewer lane
  changes in that run, not a speed or drafting gain; the runs are not a controlled same-layout comparison.
- `--page-diagnostics` (`evaluate.py` with `--telemetry`): save browser timing entries (long tasks, resource timings without query strings, frame gaps over 100 ms) with the telemetry, to see what the page was doing during its stalls. It reads no game state and sends nothing.
- `--telemetry` (`evaluate.py`): save per-step track captures, lane features, actions, HUD readings and request paths under `logs\telemetry\` for offline review and timing calibration.
- `--manual-only` (`evaluate.py`, heuristic, visible browser): you drive every run and the harness sends no keys. H never hands over to autoplay; with `--restart-in-page`, H starts the next run. With `--telemetry` your keys are logged, so `--record-video` plus `slowmo.py` shows them as `you` marks. Example: `.\.venv\Scripts\python.exe evaluate.py --policy heuristic --allow-live-runs --runs 5 --manual-only --restart-in-page --hard-stop-s 0 --telemetry --record-video`. The browser opens at the same 1440x900 viewport and pixel ratio 1 as autoplay, so the race canvas is 396 px tall in both; do not zoom (Ctrl +/-) or resize the window. If the canvas size changes, the harness warns once (press Ctrl+0). Lane bands are scaled by the background canvas, whose rows hold the lane dividers: the 5 manual runs of 10 Dec 2026 logged a 554 px race canvas, which put every lane band about one lane too high in their replays.
- `--record-video` (`evaluate.py` with `--telemetry`, visible browser only): record the browser window to a `.webm` under `logs\videos\` and note in each run's telemetry where the run starts in the video. Then `python slowmo.py` (latest run, or pass a telemetry `.json`; `--rate 0.5` to change the starting speed) writes and opens an HTML player beside the video. The player starts at 0.75x and marks each key at its time: `auto` for autoplay keys, `you` for your keys (with `--manual-vault`), plus the advisor's notes. It also has frame stepping and jump-to-next-key. Only the recording is slowed; the game runs at normal speed. Recording adds CPU load, so it may add some lag. The first time, install Playwright's video helper with `.\.venv\Scripts\python.exe -m playwright install ffmpeg`.
- `--adaptive-heuristic` (`evaluate.py` with `--policy heuristic`): update the heuristic's strip and trail priorities after each run and persist tuner state across invocations.
- `--trail-rival-margin-s SECONDS` (`evaluate.py` with `--policy heuristic`): when leaving a rival car's trail for a strip, be out of the lane this long before the rival reaches the car, instead of `rival_exit_margin_s` (0.15 s); 0 to 0.15. This margin, not `--trail-late-switch-s`, sets the time of most trail exits: the default sends the key about 0.27 s before the rival arrives, and the owner's finishing runs left about 0.13-0.19 s later. Off by default; the `model` column of the logs gets a `+trail-rival0.05` style suffix so batches can be told apart.
- `--trail-late-switch-s SECONDS` (`evaluate.py` with `--policy heuristic`): when leaving a rival car's trail for a strip, line the car up this long before the strip's front instead of `strip_late_switch_s`; negative lines it up after the front, down to -0.1. It only moves a switch that the rival car does not already time, so with the default rival margin it changes few exits. Off by default; the `model` suffix is `+trail-late-0.05` style.

## Tests

Run the local unit tests without opening a browser or starting a race. Coverage includes HUD parsing, frame processing, lane perception, the strategy advisor and shaper, reward/outcome logic, run guards, the hard stop, action pacing, and restoring saved advisor tuning:

```powershell
python -m unittest discover -s tests
```

## Repository files

| File | Purpose |
| --- | --- |
| `config.py` | Game URL, visible selectors, action keys, frame settings, rewards, and training defaults |
| `auth_setup.py` | Opens the persistent browser profile for manual sign-in |
| `vision_utils.py` | Parses visible HUD values and processes grayscale frames |
| `browser_env.py` | Guarded Gymnasium environment and reward/outcome logic |
| `strategy.py` | Lane perception, lane/scroll/obstacle trackers, rule-based `StrategyAdvisor`, reward `StrategyShaper` and `DrivingMetrics` |
| `telemetry.py` | Per-run telemetry recorder used by `--telemetry` |
| `slowmo.py` | Slow-motion HTML player for runs recorded with `--record-video` |
| `probe.py` | Read-only browser, canvas and lane-view probe |
| `train.py` | Guarded Stable-Baselines3 training |
| `evaluate.py` | Guarded evaluation (model or heuristic) and CSV logging |
| `tests/` | Unit tests for parsing, lane perception, strategy, rewards, outcomes, and live-run guards |
| `logs/advisor-learning.csv` | Tuner state: the strip/trail priorities used and adjusted by every `--adaptive-heuristic` run; `--tuned-heuristic` and `--adaptive-heuristic` start from its last row |
| `logs/advisor-parameters.csv`, `logs/driving-metrics.csv`, `logs/evaluation.csv` | Priorities, driving metrics and outcomes of every run so far |
| `models/racing_ppo_final.zip` | PPO model saved by `train.py` on 28 Nov 2026; `--policy heuristic` does not use it |

The key timings (jump, lane keys, landing, vaults) are not learnt: they are the `AdvisorParams` defaults in `strategy.py`, measured from telemetry and the owner's recorded finishes. Everything else under `logs/` and `models/` stays out of git, including `logs/telemetry/` (1.3 GB by 2 Dec 2026).

## Known limitations

- Observed in a short pilot: a run ends with a result panel ("WRECKED IN ..."), which the harness detects as `ended`, and the panel text is printed by `evaluate.py`. The harness restarts by reloading the page; the panel's own retry button/Space retry is not used. A finished (full-route) run is detected from the HUD distance reaching the route length, not from a panel, and 29 runs on 2 Dec 2026 were; the panel text read after a finish is empty, so what the game's finish screen shows, and whether the leaderboard lists the finish, were not checked.
- The page sometimes stops drawing frames. The 26 runs saved with `--page-diagnostics` hold 19 stalls of the look loop (a step between looks over 0.4 s, normally 0.12 s), of 0.41-2.45 s, 0.73 per run. Every one coincided with a gap of 0.3 s or more between the page's animation frames and only 5 with a main-thread long task that long, so the page itself stopped producing frames; what stops it is not established. The HUD clock advances 0.36-0.39 s in the step after a stall (0.27 s after the 2.45 s one), against 0.12 s normally. 3 of the 19 were followed by a hit within a second, against 0.8 % of all 23,747 steps between looks, and keys were not the trigger (8 of the 19 had a key within 0.25 s of the stalled step, against 40.9 % of all steps). The link between a stall at about 120 s and a hit, seen in the earlier runs (see the write-up above), did not repeat.
- Key delivery and the frame crop during play have only been checked indirectly (the agent moved and the run progressed); inspect a headed run before relying on them.
- Canvas readback can be blocked by browser origin restrictions. If that happens, the probe uses a screenshot of the track canvas as a fallback; verify the saved preview before training.
- RL training is sample-inefficient and each interaction takes real time. Start with a low run cap and short training budget.
- Lane perception and the advisor's timing were checked against one recorded race (`--telemetry`) by replaying it offline. That replay is open-loop: it shows what the advisor would have pressed at each recorded frame, not where the car would then have gone. Unverified: the car's hitbox (the jump window assumes the whole car sprite must clear the obstacle), the jump's rise time for late presses, whether rival cars are solid (they are avoided like obstacles), what the small red marker signals (it is ignored, not avoided), the exact strip colour and alpha (estimated from video), and whether a jump costs charge. The advisor and shaping weights are hand-set starting points; compare `--policy heuristic` and trained results before trusting them.
