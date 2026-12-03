# Research: Formula E Racing Agent

**Feature**: [spec.md](./spec.md)  
**Date**: 2026-11-26

## Decisions

### Browser ownership and authentication

- **Decision**: The owner starts a dedicated Microsoft Edge Stable profile with a local debugging port, signs in
  to AVEVA in that window (including MFA) and keeps the window visible. The application attaches with Playwright
  for Python (`connect_over_cdp("http://127.0.0.1:9222")`), uses the existing game tab and stops with an explicit
  authentication error if the game interface is not showing. Launch command (profile folder outside the
  repository):

  ```text
  "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --remote-debugging-port=9222
    --user-data-dir=C:\Git\Temp\formula-e-edge-profile --no-first-run --new-window https://game.agenticengineering.aveva.com/
  ```

- **Evidence (26 Nov 2026, read-only)**: Playwright 1.65.2 attached to the signed-in game in about 105 ms, found
  the game tab, read the HUD with locators and `page.evaluate`, and disconnected without closing the browser or
  ending the session.
- **Rationale**: The owner, not the application, handles sign-in, and the session stays in the dedicated profile
  between application runs. Attaching over the Chrome DevTools Protocol (CDP) is Chromium-only and documented as
  lower fidelity than a Playwright-launched browser, which is acceptable for Edge and for what the agent needs:
  page reading, screenshots, a CDP session for the screencast and keyboard input.
- **Attach side effect**: on attach, Playwright sends `Emulation.setFocusEmulationEnabled {enabled: true}` to the
  page (verified in the installed driver). While attached, the game tab reports `visibilityState = visible` and
  `document.hasFocus() = true` even when its window is covered or minimised, so the game keeps rendering instead
  of pausing. Without the attach, a covered window reports `hidden` and the game loop stops. `navigator.webdriver`
  stayed `false` and no page globals were added. Consequences: keep the window visible so the owner can watch;
  do not use `visibilityState` as a stop condition; disclose the effect to the organisers when asking for
  permission.
- **Alternatives considered**: Playwright `launch_persistent_context` with the `msedge` channel and a dedicated
  profile (untested fallback: unknown whether AVEVA sign-in survives a relaunch; its default switches disable
  background and occluded-window throttling; whether the game sees `navigator.webdriver = true` is untested);
  attaching to an everyday browser profile (rejected: exposes unrelated sessions); saving storage state
  (rejected: can contain impersonation-capable cookies and headers).
- **Security boundary**: Do not automate password entry or MFA. Do not store browser state, cookies, tokens or
  secrets in the repository or experiment records. The debugging port listens on localhost only, but any local
  process can attach while that Edge runs: use the port only with the dedicated profile, never with an everyday
  profile, and close that Edge when finished. Keep the profile outside the repository and treat it as sensitive.
- **Sources**: [Playwright `connect_over_cdp`](https://playwright.dev/python/docs/api/class-browsertype#browser-type-connect-over-cdp);
  [Playwright `launch_persistent_context`](https://playwright.dev/python/docs/api/class-browsertype#browser-type-launch-persistent-context);
  [Playwright authentication guidance](https://playwright.dev/python/docs/auth);
  [CDP `Emulation.setFocusEmulationEnabled`](https://chromedevtools.github.io/devtools-protocol/tot/Emulation/#method-setFocusEmulationEnabled).

### Observation: game state and frames

- **Decision**: Read exact values from the page's visible HUD text and read the moving track from a CDP
  screencast of the page.
  - **HUD** (about every 100 ms, `page.evaluate` or locators): charge % and power (kW), velocity, run time,
    distance, route position, status chips identified by CSS class (`is-surge`, `is-draft`, `is-downhill`,
    `is-integrity`, `is-integrity is-critical`, `is-armed`, `is-coast`, `is-finish`), the pause overlay
    (`#fc-pause`) and the result and finish panels (`#fc-result`, `#fc-finish`). Chips stay in the DOM when
    hidden, so check visibility.
  - **Frames**: `Page.startScreencast` through a Playwright CDP session, cropped to the track canvas
    (`#fc-track`; scenery is on `#fc-background`). Act on the newest frame and drop stale frames.
  - **Evidence**: clipped full-resolution screenshots of the track canvas.
- **Measurements (26 Nov 2026)**:

  | Measure | Result |
  |---------|--------|
  | Screencast during an owner-driven run, window visible | 93 fps over 88.5 s; interval p50 8.3 ms, p90 16.7 ms, max 100 ms |
  | Screencast through the Playwright CDP session | 84 fps on the game; 98-100 fps on a local test page in front, covered or minimised |
  | HUD read | `page.evaluate` p50 1.0 ms on the result screen; about 7 ms per read during a run |
  | Clipped track screenshot | 45-73 ms (about 15-18 fps), occasional outliers up to 0.8 s |
  | Covered window, raw CDP only (no focus emulation) | `hidden`, animation stalled, 1 screencast frame in 4 s |

- **Rationale**: The HUD is ordinary page text, so values are exact without OCR. The track is drawn on a canvas,
  so objects must be read from images. The screencast is pushed by the browser at display rate and runs no code
  in the game's page. In-page canvas readback (`getImageData`) works but runs code in the game's page, so it is
  avoided.
- **Layout**: the track canvas size depends on the page layout (1199×490 during the recorded run, 1184×554
  later; the difference matches a scrollbar). Measure its rectangle at the start of every run. Screencast frames
  are scaled (800×729 for a 1265×1153 viewport), so map the crop through the reported viewport size.
- **Alternatives considered**: MSS desktop capture (adds focus, DPI and occlusion failure modes and gives no exact
  values; not needed because the game is entirely inside the page); OCR of the HUD (unnecessary); periodic
  screenshots as the main stream (15-18 fps, so objects move about 30 px between images at 300 km/h).
- **Sources**: [CDP `Page.startScreencast`](https://chromedevtools.github.io/devtools-protocol/tot/Page/#method-startScreencast);
  [Playwright `CDPSession`](https://playwright.dev/python/docs/api/class-cdpsession);
  [Playwright screenshots](https://playwright.dev/python/docs/screenshots).

### Controls

- **Decision**: Keep Playwright keyboard input scoped to the game tab, but require three independent gates before
  sending it: organiser permission, the owner's automated-run setting and an explicit confirmation for the
  individual run. The confirmation names the game window and the permitted Up, Down and Space keys. Before any
  input, bring the dedicated Edge game window to the Windows foreground and verify its native foreground handle
  and process identity; verify foreground status again before each action. Release held keys and revoke the
  confirmation on focus loss, owner withdrawal, terminal state or safety stop.
- **Status**: untested. No input has been sent to the game.
- **Run-state rules (observed)**: the game never starts a run by itself; a run starts with the Start button or
  Space. On the result screen Space starts another run ("press space to retry"). The controller therefore sends
  keys only while a run is in progress and frames are fresh, and never on the result, pause or garage screens.
- **Rationale**: Browser input stays within the attached page, but the verified foreground window is an
  independent safety condition: Playwright's CDP attach emulates page focus even while the OS window is covered.
  Windows foreground activation can be denied or interrupted, so activation is best-effort and must be followed
  by a native verification; failure means no input. Windows `SendInput` is focus- and integrity-sensitive and can
  fail under UIPI, so it is not the initial control path.
- **Sources**: [Playwright input](https://playwright.dev/python/docs/input);
  [Microsoft SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput).

### Garage setup measurements and recommendation

- **Evidence (owner-provided Setup screenshot, 26 Nov 2026)**: the page offers Power delivery, Aerodynamics, and
  Tyres and chassis choices, with a fitted-versus-candidate comparison. The visible example uses Endurance, Tow,
  and Agile and shows 0-180 km/h in 4.400 s, steady top speed of 353.6 km/h, and clear-air charge use of 997 J/m.
  The page describes additional controlled tests for tow (40 m centre gap), strip (14 m) and impact (one traffic
  cone). It explicitly says these are controlled tests, not predictions of race distance. Saved free setup choices
  apply to the next run.
- **Decision**: Capture the visible labels, values, units, option descriptions and fitted/candidate status for all
  27 combinations (3 x 3 x 3) of the currently observed free setup choices. Prefer the page's candidate preview
  without fitting. If selecting candidates changes the saved setup, snapshot the original options and require
  explicit owner approval for the evaluation; restore the original options afterward and verify restoration.
  Never change development tiers or spend budget.
- **Recommendation**: Produce a transparent, provisional multi-objective recommendation from the observed
  measurements. Show the relevant acceleration, speed, charge-use, tow, strip and impact trade-offs and why the
  candidate fits the distance-first objective. Do not convert controlled tests into claimed distance or time
  predictions. Only verified race outcomes can confirm the recommendation; revise the ranking from recorded
  outcomes rather than inventing measurement weights.
- **Remaining uncertainty**: exact values for the other candidate combinations and the page's behavior when
  previewing versus fitting them have not been captured. The comparison method must preserve observed values and
  allow incomplete evaluations without manufacturing data.

### Perception and driving

- **Decision**: Implement staged OpenCV-based recognition and a deterministic rule-based controller first. Record
  sample frames and decisions for review. Add PyTorch only if hand-labelled evidence shows that heuristic
  recognition is insufficient. Defer Stable-Baselines3 until the game can be represented as a stable,
  resettable Gymnasium environment and a baseline has produced enough trusted observations.
- **Visual model (from the recorded run)**: a side-scrolling scene with three lanes split by dashed white lines
  (centres at about y 280, 340 and 405 in a 490 px canvas). The player car stays at a fixed x on the left
  (about 310-420 px). Objects scroll right to left at about 470 CSS px/s at 300 km/h, so they take about 1.9 s
  from the right edge to the player. Classes: cones, tyre stacks, striped barriers, other cars (each with a
  translucent blue slipstream zone behind it) and green surge strips. The game also draws hints: a red ▼ above the
  next hazard in the player's lane, green "LANE n ↑/↓" guidance labels, floating texts and toasts.
- **Tracking and prediction**: associate objects per lane by nearest x; derive px/s from frame timestamps;
  calibrate px/s against HUD velocity with static objects; car closing speed is player speed minus car speed;
  time to contact is gap divided by closing speed.
- **Driving priorities (from the rules and the recorded run)**: avoid every hit (a hit costs the spare hit, 5 %
  charge, about 100 km/h and the surge chain); keep the surge chain (strips about every 3.4 s, +2-3 % charge
  each); draft when safe; jump only static objects or cars it can clear; never jump a surge strip. The owner's
  driving tactics below refine these priorities.
- **Rationale**: The specification requires learning through repeated experience, but the live game is external:
  every reset is a new run that the game's server verifies and counts, and runs play out at wall-clock speed.
  Training an RL policy against the live browser would be slow, difficult to reproduce and hard to validate.
  Stable-Baselines3 requires a Gymnasium-style environment and current releases require Python 3.10+ and
  PyTorch 2.8+.
- **Alternatives considered**: Start immediately with deep reinforcement learning (for example PPO). Defer
  because it would add heavy dependencies and obscure whether failures come from perception, control or the
  learning algorithm.
- **Sources**: [Stable-Baselines3 custom environments](https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html);
  [Stable-Baselines3 installation requirements](https://stable-baselines3.readthedocs.io/en/master/guide/install.html).

### Driving tactics (owner guidance, 26 Nov 2026)

- **Decision**: Build the owner's guidance into the rule-based controller as separate tactics that can be switched
  on and off, in the priority order below. Measure each one with the run telemetry before relying on it (FR-011).
  1. **No hits.** A hit costs the spare hit, 5 % charge, about 100 km/h and the surge chain, and a stock car's
     first hit ends the run. A run with a hit is unlikely to improve on the best, so the owner's rule is to end
     it on the first hit and start again (FR-028). The game's "Restart run" control (in the control bar and the
     pause panel) has not been exercised, so treat it as potentially starting the next run at once. The controller
     may use it only when another automated run is allowed. Otherwise it stops sending input and asks the owner
     to end the run. Before
     relying on either path, confirm how "Restart run" records the abandoned run and whether it starts the next
     run immediately.
  2. **Ride the trails.** Spend as much time as possible in the blue slipstream strip behind other cars. The
     game's guide: "Follow a car in your lane to catch a tow and use less charge at speed ... Get your nose onto
     the blue strip behind the car. In the last car length behind it there is no tow." The DRAFTING chip
     (`is-draft`) confirms a tow. The player cannot brake, so closing speed limits each tow: stay until just
     before the last car length, then leave the lane or jump.
  3. **Wait in the next strip's lane.** The owner finds the layouts predictable. Learn where green surge strips
     come (lane and route distance) and be in that lane before the strip arrives. The game's green "LANE n ↑/↓"
     labels are a cross-check. The result screen advises "Neither replaces collecting strips", and it reported
     Surge strips 20 / 20 for the recorded run.
  4. **Trail, then a quick, late lane change to take the whole strip.** When convenient, stay in a car's trail and
     change lane just before the strip arrives, so the car drives over all of it. In the recorded run DRAFTING
     showed about 0.6 s before most chain increments, which fits this pattern. This needs the measured
     lane-change time and the strip's on-screen length (the garage's controlled tests use a 14 m strip).
  5. **Adapt lane changes to the setup.** Owner's example: if the setup minimises tow drag, jump more while
     changing lanes; otherwise tow more while changing lanes. The game describes the Tow aerodynamics option as
     "15% more open-air drag, but 18 percentage points more drag reduction in a safe tow". With Tow, every second
     out of a trail costs more. Which option "minimises tow drag" (Low drag or Tow) is to be confirmed with the
     owner. For each aerodynamics option (Balanced, Low drag, Tow), compare jump-assisted and tow-assisted lane
     changes, and keep the better one. Never jump over a strip: the game counts it as a miss and breaks the
     chain.
- **Measured from the owner's three finishing runs (30 Nov 2026)**: keys, strip episodes and timings are in
  `evidence/owner-finish-runs-2026-11-30/`. At 420 km/h and over, the owner left a trail for a strip about 0.38 s
  before the strip's centre (median of 11, with 7 earlier exits at 1.4-2.8 s) and an open lane about 0.83 s before
  (median of 28), and pressed jump about when the centre passed (median 0.03 s after, for the 22 of 33 jump keys
  within 0.5 s of it). 14 of 77 taken strips had a VAULTED popup from 0.2 s before to 3.0 s after the crossing
  (median 1.34 s); the 28 popups in 181 jumps and what was beside the car at each are in that folder, and what
  triggers them is not established. Three runs by one driver, timed to 1/16 s: use them as starting values and
  measure each (FR-011), not as proof that they help.
- **Advisor test runs (2 Dec 2026)**: the harness advisor finished 29 of 87 runs (best 134.95 s against the owner's
  134.63 s). In its 40-run loop finishing followed the hits (9 of 9 runs without a hit finished, 7 of 12 with one,
  2 of 19 with two or more), and 19 of the 56 hits fell between boarding the Calais ferry and leaving Dover. Opt-in
  changes tried later (a trail margin, a ground-long rule, a jump-lead margin that was rolled back) were not shown to
  beat the plain advisor. The numbers, the causes that are only hypotheses and the changes made are in
  `evidence/harness-test-runs-2026-12-02/README.md`.
- **Advisor test runs with hand vaults (3 Dec 2026)**: two batches of 20, the owner pressing the vault keys in the air
  during the advisor's jumps, each run closed at its first hit or at 134 s. With an opt-in opening vault (stay in the
  lane and jump a cone beside the first rivals instead of dodging it, up to 14 s) 6 of 20 runs reached 134 s with no
  hit, against 2 of 20 without it, and none hit within 14 s, against 10 within 8 s. They were not faster: 1,479 km at
  132.62-133.02 s, which on the 2 Dec finishes means about 134.8-135.4 s at the line, against the owner's 134.63 s.
  Hand keys pressed on the ground caused about half of the hits without the opening vault; the 14 hits with it have
  six causes in the advisor's own keys, its lane reading or a page stall, with fixes proposed for four of them. Details
  and scripts in `evidence/harness-test-runs-2026-12-03/README.md`.
- **Rationale**: Drivers whose current cars show 66-72 % have recorded 1,475-1,477 km, compared with the owner's
  1,206 km (see Leaderboard benchmarks). This motivates testing driving and free setup first, but does not prove
  which development or setup produced those runs. The recorded hit, missed-strip rule and tow description
  identify charge-saving tactics to measure.
- **Measurements per run**: hits (target 0); share of time drafting; strips taken versus strips seen, and whole
  versus partial strips; best chain; lane-change duration; charge and distance at fixed route points (for example
  Calais, and the Dover stop at 1,240 km); run time. The result screen already reports some of these as on-screen
  text (see Game facts).
- **Layout check (early, from recorded runs)**: compare strip, car and hazard positions by route distance across
  runs. If they repeat, store a route layout map and plan from it; otherwise plan from what is visible (about
  1.9 s ahead) plus the LANE hints. Result (2 Dec 2026, six harness runs, 15 pairs): strip positions repeat (238 of
  775 combinations, 30.7 %, have a strip another run rode within 0.05 km, against about 0.2 % for random positions)
  but lanes do not (41 of 119 matched pairs, 34.5 %, in the same lane; 33 % by chance). A stored map could give where
  strips and hazards are, not which lane, so the lane still has to come from what is visible. Details in
  `evidence/owner-finish-runs-2026-11-30/README.md` ("Layout").
- **Alternatives considered**: avoidance alone does not explicitly optimise strip collection or slipstream;
  compare it with the proposed tactics rather than assuming its achievable distance. Learning the tactics from
  scratch with RL would require an unestablished training and reset process.

### Experiment storage and reporting

- **Decision**: Use Python's standard-library SQLite for local experiment history. Store structured configuration,
  race, decision and learning records in tables. Store optional image evidence as files and retain paths and
  metadata in SQLite. Begin with SQL/CSV summaries; add Pandas or Streamlit only when usage demonstrates a need.
- **Rationale**: SQLite is an embedded database designed for local application data and experimental analysis.
  This project has one operator on one workstation, so a client/server database is unnecessary. The runtime
  database and captures stay on local disk; do not put them in Git. Frames are large: the 88.5 s recorded run
  produced 4,563 screencast JPEGs (210 MB), so keep sampled evidence and labelled sets only, with a retention
  limit. The result panel's run telemetry (charge drawn and regenerated, surge strips, best chain, hits taken,
  regen %, running time, execution %) is stored with each race.
- **Alternatives considered**: Server database (unnecessary operational complexity), JSON-only logs (weak
  relational querying and referential integrity), and storing image blobs in SQLite (unnecessary database growth).
- **Sources**: [SQLite appropriate uses](https://sqlite.org/whentouse.html);
  [SQLite Write-Ahead Logging](https://sqlite.org/wal.html).

### Project isolation and tests

- **Decision**: Keep the application in `FormulaERacingAgent/` as one Python package. Use pytest with unit tests
  for perception, strategy and persistence, based on synthetic or explicitly permitted recorded frames. Keep
  live game checks opt-in and out of CI.
- **Rationale**: The feature is a standalone local tool in private-ai-engine. Offline fixtures make tests
  deterministic and avoid dependence on AVEVA SSO or the live game.
- **Source**: Project specification and the earlier EDMFoundation worktree; the owner selected private-ai-engine
  as the implementation destination.

## Game facts verified live (26 Nov 2026)

Sources: the game's Quick start guide, garage screens, HUD, leaderboard and one owner-driven run recorded read-only
(88.3 s running time, 1,195.321 km, ended "Battery empty in Calais").

- **Route and scoring**: 1,480 game-km from Milan to Cambridge with 9 stops. The leaderboard ranks the furthest
  route distance first, and a faster time breaks a tie; results span the whole season, and there are season
  prizes. A run ends when charge runs out (the car rolls to a stop) or when the car is hit with no spare hit left.
  The guide says "Only a fully developed car can complete the route", but see the leaderboard benchmarks below.
- **Verification**: the observed completed run showed "Run verified and saved" and incremented the owner's run
  count. Treat every started run as a live, potentially scored attempt; verification of an abandoned run is
  untested. The agent never reads, patches or calls game internals or game APIs.
- **Garage**: development tiers (Pace, Range, Regen, Slipstream, Resilience) are bought with budget earned from
  real Agentic Engineering usage, so they are owner decisions. Setup is free and reversible: Power delivery
  (Balanced, Endurance, Attack), Aerodynamics (Balanced, Low drag, Tow), Tyres and chassis (Balanced, Agile,
  Durable), each with the game's own measurements (0-180 km/h, top speed, charge use in J/m).
- **Setup preview**: the owner-provided Garage screenshot confirms a fitted/candidate comparison and shows the
  controlled acceleration, steady-speed and clear-air charge-use measurements described above. The screenshot
  labels Tow as 15% more open-air drag but 18 percentage points more drag reduction in a safe tow. Its notes say
  the controlled tests are not distance predictions. Treat the displayed numerical example as one observation,
  not as a universal value for other cars or setup combinations.
- **Mechanics**: surge strips recharge only on the ground and consecutive strips build a chain; jumping a strip
  breaks it. Slipstream needs the car's nose on the blue zone behind a car in the same lane. A jump clears static
  objects and sometimes cars; the owner's vault (a jump beside a car, never over it from behind) shows VAULTED
  +0.2 %. Downhill sections recover charge. Controls are W or Up, S or Down, and Space (jump; also starts a run).
- **Recorded run**: 0 to 197 km/h in 5 s, top speed about 370 km/h; run time equals wall-clock time; charge
  drained about 1.4 %/s at speed; strips came about every 3.4 s at +2-3 % each and the chain reached ×15; one
  tyre-stack hit used the spare hit, cost 5 % charge, cut speed from 367 to 270 km/h and reset the chain. The
  LOW CHARGE chip shows below about 15 %; at 0 % the HUD shows EMPTY / ROLLING TO STOP.
- **Result screen**: after the run the game showed "Run verified and saved", the end reason, the distance, the
  gap to the next stop ("44.679 km short of DOVER", so Dover is at 1,240 km) and to the owner's best, and a "Run
  telemetry" block: energy drawn and regenerated (7,478 kJ and 2,824 kJ), Surge strips 20 / 20, Best chain 15,
  Hits taken 1, Regen 38 %, Running time 88.3 s and Execution 97 %. It ends with "or press space to retry", so
  Space on this screen starts a new scored run. The agent reads this block as on-screen text for its per-run
  metrics.

## Additional owner-provided recording (26 Nov 2026)

The 121-second recording was sampled locally at selected timestamps; it was not copied into the repository.
The samples are descriptive evidence, not a measured comparison of tactics or a complete annotation.

- At 12 s, the Setup screen displays Endurance, Tow and Agile. Its descriptions state that Endurance has 20%
  less power and draw; Tow has 15% more open-air drag but 18 percentage points more drag reduction in a safe tow;
  and Agile has 20% quicker lane changes but 8 percentage points less impact absorption. These are displayed
  setup descriptions, not measured effects on this run or proof of the fitted setup.
- At 84 s, road traffic, tyre stacks, cones and a lane hint are visible together. At 108 s, the scene has changed
  to the Calais-to-Dover ferry: boats and buoy-like markers appear on water, and the HUD says "BOAT POWER" and
  "NO DRAIN AT SEA". Road-lane appearance and obstacle detectors must not be assumed valid there.
- At 118 s, the result screen shows a rock collision used the last hit, 1,233.577 km, 6.423 km short of Dover,
  and a run time of 100.38 s. It is still showing verification in progress at that sampled instant. This hit run
  is not a clean success, regardless of its distance.

The recording does not by itself quantify lane-change cost, drafting benefit or strip benefit. Compare timestamped
observations and controlled, verified runs before assigning tactic weights or claiming causation.

## Leaderboard benchmarks (read 26 Nov 2026)

Read once at 10:54 UTC from the leaderboard text already in the page, without any click. Only numbers were kept;
no driver names are recorded. The game's rule: "Best eligible runs under the current rules. Furthest route
distance first; faster time breaks a tie. Results span all days of the season, not just today." The "Current car"
column shows each driver's development level today, not the level used for the run. 647 drivers are listed for
the November-December 2026 season. This is a snapshot of best listed results, not all attempts or a theoretical
minimum time. The board does not establish the run's setup or whether it meets this project's zero-hit rule.

| Place | Reached | Time | Current car |
|-------|---------|------|-------------|
| 1 (only finisher) | 1,480 km, Finished | 143.0 s | 80 % |
| 2 | 1,479.108 km | 142.1 s | 78 % |
| 6 | 1,477.373 km | 141.8 s | 72 % |
| 9 | 1,475.538 km | 140.1 s | 80 % |
| 10 | 1,475.378 km | 160.6 s | 66 % |
| 11 | 1,439.142 km | 153.9 s | 66 % |
| 12 | 1,374.76 km | 149.1 s | 70 % |
| 13 | 1,212.081 km | 96.9 s | 70 % |
| 16 (owner's best) | 1,206.305 km | 94.5 s | 72 % |
| 25 | 1,197.691 km | 87.8 s | 64 % |

Distance bands: 11 runs reached 1,400 km or more, 12 reached 1,300 km or more, 17 reached 1,200 km or more, and
45 reached 1,000 km or more.

- **Dover is the first milestone.** Places 13 to 25 all stopped between 1,197.691 and 1,212.081 km, short of the
  Dover stop at 1,240 km; the recorded run also ran out of charge in Calais. No run stopped between 1,240 and
  1,300 km among the listed best results, and all listed results beyond Dover reached at least 1,374 km.
  This does not show the cause of other drivers' run endings. Aim to reach Dover with charge left.
- **Test driving and free setup before development.** Current cars at 66-72 % accompany results of
  1,475-1,477 km, and the only finisher's current car shows 80 %. These are useful comparators, not evidence of
  the development required to finish: historical car levels and setups are unknown. Do not infer a development
  threshold from the board or spend budget to match it.
- **Time breaks distance ties.** Listed results past Dover took 140.1-160.6 s; listed results near Calais took
  82.5-96.9 s. The 140.1 s run did not finish, so it is not a full-route time target. These are different runs,
  not matched route splits: subtracting their times cannot establish the finisher's time over the last 280 km.
  Measure route splits within each run rather than extrapolating from the first 1,200 km.
- **Targets, in order**: pass Dover (1,240 km, which also beats 13th place's 1,212.081 km); reach at least
  1,475.378 km (the snapshot's top-10 threshold); reach Cambridge (1,480 km); then beat the observed finisher's
  143.0 s. These are reference targets, not promises of a future leaderboard place.

## External precondition and remaining uncertainty

- **Automation permission**: not confirmed, and the game's text has no statement on automated play. The
  leaderboard and prizes make it material, and every run the agent starts would be verified, saved and counted.
  Obtain confirmation from the organisers before any agent input. A script named `test-drive.js` suggests a
  non-scored test drive may exist; ask whether it may be used for agent testing. Also ask whether ending a run
  after a hit and restarting is acceptable, since each restart adds a scored run.
- **Goal**: confirmed by the owner on 26 Nov 2026: reach the furthest distance while taking the least time. This
  matches the leaderboard rule (furthest route distance first; faster time breaks a tie), so the agent ranks runs
  the same way. The development needed to reach Cambridge remains unverified (see Leaderboard benchmarks).
- **Still unknown**: whether native Windows foreground activation can reliably identify and raise the dedicated
  Edge game window; whether Playwright keyboard input reaches the game; whether setup candidate previews alter
  the fitted choice; how "Restart run" records the abandoned
  run (verified, saved, counted?), whether it starts a new run immediately, and which key opens the pause panel
  (the game pauses itself when its window is hidden); whether strip, car and hazard layouts repeat by route
  distance across runs; the best measurement trade-off for race results (to be established through verified runs);
  what the result screen's Execution percentage measures; what triggers VAULTED (the owner's runs show when it
  appears, not why); the meaning of the TWIN REPLAY label; whether sign-in survives a relaunch of the dedicated
  profile.

## Risks to validate early

1. **Auth/session**: the owner-mediated sign-in must complete in the dedicated Edge profile; session expiry must
   stop the run and request owner action.
2. **Window control**: Playwright can report the page focused even when covered. Validate native foreground
    detection and fail-closed behavior with mocks; verify live activation only with the owner present and after
    organisers permit automation.
3. **Keyboard**: capture is validated; verify that Playwright keyboard events reach the game, in a non-scored mode
    or after permission, before building the controller.
4. **Game permission**: confirm automation is permitted before sending any input, and disclose the attach effect.
5. **Unintended runs**: every started run is scored. Gate all input on the run state, and never press Space on the
   result screen.
6. **Visual drift**: the track canvas size changes with layout; measure it each run, detect low-confidence
   recognition and stop rather than act on uncertain state.
7. **RL suitability**: only add an RL framework after reset, reward, episode termination and repeatability are
   known and testable.
8. **Layout predictability**: waiting in the next strip's lane assumes the layouts repeat. Test it on recorded
   runs before building a route layout map; until then, plan only from what is visible.
9. **Restarts create scored runs**: ending a run after a hit and starting another may add a saved, scored run
   each time. Confirm how "Restart run" behaves and that the organisers accept it before enabling restart after a
   hit.
10. **Setup preview safety**: candidate setup exploration must not leave the live car in an unintended configuration.
     Record and verify the original fitted setup, use preview-only controls where possible, and stop if restoration
     cannot be confirmed.
