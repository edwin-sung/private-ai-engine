# Feature Specification: Formula E Racing Agent

**Feature Branch**: `001-formula-e-racing-agent`  
**Created**: 2026-11-26  
**Status**: Draft (updated 2026-11-26 with live-game findings)  
**Input**: User description: "Build an autonomous agent that learns to play the browser-based Formula E racing game at https://game.agenticengineering.aveva.com/. The agent explores the car configuration (garage), learns electric energy management, recognises the track, obstacles and rewarding road features, drives autonomously with keyboard controls, learns from repeated races, and completes the full race distance in the shortest possible time. Full brief: [README.md](../../README.md)."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Understand the game and catalogue the car (Priority: P1)

The project owner points the agent at the game and completes any required AVEVA sign-in or MFA in the browser. The agent then explores every screen and menu, works out how a race starts and ends, and produces a structured description of the game: its screens, keyboard controls, race distance, scoring, and every car component with its specification, current level and available upgrade levels, including all energy-management options.

**Why this priority**: Every later stage depends on knowing what the game offers and how it is scored. It delivers value on its own as a reusable knowledge base and needs no driving capability.

**Independent Test**: Run the exploration against the live game and compare the produced catalogue with a manual walkthrough of the same game. Every screen, control, car component and energy option found manually appears in the catalogue.

**Acceptance Scenarios**:

1. **Given** the game is reachable and no prior knowledge exists, **When** the owner completes any required sign-in and the agent completes its exploration, **Then** it outputs a structured description covering screens and menus, race start and finish conditions, keyboard controls, race distance and scoring rules.
2. **Given** the browser remains on an identity-provider page or reports an authentication error, **When** the agent detects that the game did not load, **Then** it stops and reports the visible failure without entering credentials or attempting to bypass sign-in.
3. **Given** the garage or car configuration area, **When** the agent inspects it, **Then** the catalogue lists each component, its specifications, current level and available upgrade levels, and any dependencies between settings.
4. **Given** the energy-management options, **When** the agent inspects them, **Then** each option and the setting values it exposes are recorded.
5. **Given** development tiers that cost the owner's budget, **When** the agent catalogues them, **Then** it records their levels and prices without buying anything.

---

### User Story 2 - Find the best car setup through controlled experiments (Priority: P2)

The agent changes car configurations in a controlled way, races with each, and records the outcome. It uses only the free, reversible setup options; buying development is the owner's decision. It compares results, keeps successful setups, avoids re-testing combinations that already performed poorly, and reports which parameters matter most and which interact.

**Why this priority**: Setup and energy strategy drive how far and how fast a run goes, so a good baseline setup is needed before driving can be optimised. It can be evaluated with even a basic driving routine.

**Independent Test**: Run a fixed series of single-parameter experiments with a consistent driving routine and verify that each experiment has a complete record and that the reported ranking of configurations matches the recorded verified results.

**Acceptance Scenarios**:

1. **Given** a baseline configuration, **When** the agent changes one parameter and completes a race, **Then** the result stores the initial specifications, selected levels, energy options, distance completed, total time, energy used, any hits and the run summary the game reports.
2. **Given** results for several configurations, **When** the agent selects the next experiment, **Then** it skips combinations already shown to perform poorly unless it records a reason for re-testing.
3. **Given** a set of completed experiments, **When** the owner asks for a summary, **Then** the agent reports the best successful configuration so far and the parameters with the largest measured effect on verified distance, race time and energy use.
4. **Given** the Setup page shows the game's controlled measurements for the fitted setup and a candidate setup, **When** the agent evaluates the free setup options, **Then** it records the measurements for every available option combination and recommends the combination expected to give the furthest distance in the shortest time, showing the measurements and the reasoning behind it.
5. **Given** a recommendation that recorded runs have not yet confirmed, **When** the agent reports it, **Then** it marks the recommendation as unconfirmed, because the game states that its measurements are controlled tests and not predictions of race distance.
6. **Given** the agent has finished reading candidate setups, **When** the owner has not approved a recommendation, **Then** the fitted setup is the same as before the agent started.

---

### User Story 3 - Describe the live racing situation from the screen (Priority: P3)

While a race is running, the agent reads the game screen as often as the display updates and produces a continuously updated description of the situation: the three lanes, the player's lane, other vehicles, obstacles and hazards, road features, distance travelled and remaining, speed, energy level and status indicators (for example surge chain, slipstream, downhill recovery, spare hits and low charge). It tracks objects across frames to estimate movement and approaching collisions. Browser-exposed game state may supplement what it sees, but visual interpretation must keep working without it.

**Why this priority**: Reliable perception is required for driving, but it can be validated by observation alone, with no control of the car.

**Independent Test**: Record a race, annotate a sample of moments by hand, and compare the agent's descriptions with the annotations for lane positions, obstacle presence and indicator readings.

**Acceptance Scenarios**:

1. **Given** a running race, **When** the agent observes a moment, **Then** it reports the player's lane, the lane and type of each visible obstacle or vehicle, and the current distance, speed and energy readings.
2. **Given** an obstacle approaching over several moments, **When** the agent tracks it, **Then** it reports its approach speed and the estimated time until it reaches the player's position.
3. **Given** game-state information is unavailable, **When** the agent runs, **Then** it still produces the same situation description from what is visible on screen.
4. **Given** a running race, **When** the agent reads each new screen update, **Then** it reports every visible obstacle, green surge strip and other car's slipstream trail with its lane and distance ahead.

---

### User Story 4 - Drive a full run autonomously (Priority: P4)

Before it drives, the agent brings the game window to the front and asks the owner to confirm that it may take control of the game window and screen for the duration of the run, using only the Up and Down arrow keys to change lane and Space to jump. Using these keyboard controls, the agent switches lanes, jumps obstacles and holds a safe line so that the car is never hit and the run ends by running out of charge or by reaching Cambridge. A hit costs charge, speed and the surge chain, so a run with a hit is unlikely to give the best result: the agent abandons it, and starts a new run only when automated runs are enabled. It plans several seconds ahead and does not move into a lane that is clear now but will be blocked, and it records each decision with its outcome.

**Why this priority**: A clean autonomous run is the first point where the project produces a valid, verified result and the foundation for learning-based improvement.

**Independent Test**: Start a run with a fixed configuration and let the agent drive without help while the owner watches. The attempt is a pass if it is a clean run (see Definitions). The clean-run rate is measured over a fixed number of attempts.

**Acceptance Scenarios**:

1. **Given** a race has started, **When** an obstacle will occupy the player's lane within the planning horizon, **Then** the agent changes lane or jumps so that no collision occurs, where avoidance is possible.
2. **Given** the adjacent lane is clear now but an obstacle will arrive there before the car can pass, **When** the agent chooses an action, **Then** it does not move into that lane.
3. **Given** any completed or failed attempt, **When** the attempt ends, **Then** each decision, its situation and its outcome are stored and the attempt is classified by how it ended: reached Cambridge, ran out of charge, ended after a hit, or invalid.
4. **Given** a run has ended and the game shows its result screen, **When** the agent finishes recording, **Then** it sends no input, because pressing jump there starts another run.
5. **Given** the car is hit during a run, **When** the agent detects the hit, **Then** it records the run as ended after a hit and, if automated runs are enabled, ends the run with the game's own controls and starts a new one; otherwise it stops sending input and asks the owner to end the run.
6. **Given** automated runs are enabled, **When** the agent is about to start a run, **Then** it first brings the game window to the front, tells the owner which window and keys it will control and for how long, and sends no input until the owner confirms.
7. **Given** the owner has confirmed control, **When** the run ends, the owner withdraws confirmation, or the game window is no longer in front and visible, **Then** the agent stops sending input and releases control; the next run needs a new confirmation.

---

### User Story 5 - Improve driving through repeated experience (Priority: P5)

The agent uses its recorded observations, actions and outcomes from many races to improve its decisions. Over a series of attempts the clean-run rate and the verified result improve, and the owner can see this history by model or policy version.

**Why this priority**: Learning from experience is the project's central aim, but it builds on a working driving agent and a populated experience history.

**Independent Test**: Compare a fixed number of attempts by the first version of the agent with the same number by a later version under the same car configuration. The later version has a higher clean-run rate or a better average verified result.

**Acceptance Scenarios**:

1. **Given** a body of recorded decisions and outcomes, **When** a new learning run completes, **Then** a new versioned policy is stored with its average and best verified result and its clean-run rate.
2. **Given** two policy versions, **When** the owner compares them, **Then** the history shows their number of training runs and the change in performance between them.

---

### User Story 6 - Optimise the whole run for the best verified result (Priority: P6)

The agent jointly tunes car setup, energy management, lane choice, obstacle avoidance, jump timing, use of beneficial road features (such as other cars' slipstream trails and green surge strips) and pacing to achieve the best verified result: the furthest verified distance in the shortest time, ranked as the game's leaderboard ranks runs (furthest distance first; a faster time breaks a tie). It measures the real effect of road features and does not assume they help. Runs in which the car is hit are never reported as successes, and the best verified result is always kept.

**Why this priority**: This delivers the final goal, building on all earlier stories.

**Independent Test**: Run a fixed number of attempts with the final configuration and policy. The best verified result is better than the best result of the Story 4 agent with its baseline setup, and every reported best result is backed by a stored record of a clean run.

**Acceptance Scenarios**:

1. **Given** an attempt in which the car was hit after reaching a very high speed, **When** results are reported, **Then** it is classified as fast but unsuccessful and is excluded from the best-result record.
2. **Given** a clean run, **When** its record is stored, **Then** it is classified as either successful but inefficient or successful and optimised, with the game's verification and the evidence needed to check its result.
3. **Given** a road feature or lane that looks advantageous, **When** the agent evaluates it, **Then** it uses it only if recorded measurements show an improvement in the overall race result.

---

### Edge Cases

- The game page fails to load, disconnects or freezes mid-race: the attempt is marked invalid, the cause is recorded, and the agent can resume with a new attempt without corrupting existing records.
- An attempt is interrupted before the race ends: its partial data is kept but never counted as a completed race.
- The game layout, colours or speeds change between sessions: the agent reports lowered confidence rather than driving on misread information.
- An indicator or race metric is unavailable or uncertain: the agent reports it as unavailable rather than substituting zero or a successful result.
- Two obstacles in adjacent lanes require a lane change followed by a jump: the agent plans the sequence in advance.
- An energy strategy that is fast at the start would run out of energy too early: the agent weighs the result of the whole run, not early speed.
- The same configuration gives noticeably different results across attempts: results are compared over multiple attempts before a configuration is declared better or worse.
- A configuration is rejected or unavailable (for example, an upgrade the player cannot select): the agent records the constraint and continues with other options.
- The agent's keyboard input is not received by the game (for example, the game window loses focus): the agent detects that no action took effect and recovers or stops the attempt.
- The game shows its result screen, where the jump key starts another run: the agent sends no input there, so it never starts a run unintentionally.
- The game pauses, or its display stops updating during a run: the agent stops sending input and marks the attempt interrupted.
- The car's development is not enough to complete the route: the agent pursues the furthest verified distance and reports that completing the route depends on development the owner controls.
- The car is hit: the run is unlikely to give the best result, so the agent abandons it as FR-028 describes.
- Surge-strip and obstacle layouts may or may not repeat between runs: the agent relies on a learned layout only where recorded runs confirm it, and otherwise reacts to what it sees.
- The owner does not confirm control, or another window comes in front of the game during a run: the agent sends no input, or stops sending it, and marks an interrupted run invalid.
- Selecting a candidate option on the Setup page saves it straight away for the next run: after reading the measurements, the agent restores the setup that was fitted before, unless the owner approved a recommendation, and checks that the fitted measurements match the originals.
- The Setup page offers an unfitted preview of a development tier the owner has not bought: the agent may read the preview but bases its recommendation on fitted development and reports the preview separately for the owner's decision.

## Requirements *(mandatory)*

### Definitions

- **Run**: one attempt in the game, from its start to the game's result screen. This specification also calls it a race.
- **Verified result**: the distance and run time the game verified for a run. Results are ranked as the game's leaderboard ranks them: the furthest distance first, with a faster time breaking a tie, so among runs that reach Cambridge the faster one is better.
- **Clean run**: a run the game verified in which the car was never hit; it ended by running out of charge or by reaching Cambridge.

### Functional Requirements

- **FR-001**: After the project owner completes any required AVEVA sign-in and MFA in the browser, the system MUST open and interact with the Formula E racing game at the official game address and navigate its screens and menus without further manual help.
- **FR-002**: The system MUST produce a structured description of the game covering screens, race start and finish, keyboard controls, race distance and scoring.
- **FR-003**: The system MUST catalogue every car component, its specifications, its current level, its available upgrade levels and any dependencies between settings.
- **FR-004**: The system MUST catalogue every energy-management option and record how each affects energy use, acceleration and top speed.
- **FR-005**: The system MUST run controlled configuration experiments and record, for each, the initial specifications, selected levels, energy options, distance completed, total race time, energy consumption, any hits or failure, and the run summary the game reports.
- **FR-006**: The system MUST retain configurations with good results and avoid repeating configurations that performed poorly unless it records a reason.
- **FR-007**: The system MUST identify the three racing lanes, the player's lane and position, other vehicles, obstacles and hazards, road features, distance travelled, remaining distance, speed, energy level and status indicators during a race.
- **FR-008**: The system MUST interpret the game from its visible display, and MAY use game-state information exposed by the browser as an additional source without depending on it.
- **FR-009**: The system MUST track objects across successive moments and estimate their movement, approach speed and likelihood of collision.
- **FR-010**: The system MUST classify obstacle types and determine for each whether it can be avoided by a lane change, by a jump, or both.
- **FR-011**: The system MUST measure the effect of road features and lanes on race time, speed and energy, and MUST NOT treat a feature as beneficial without recorded evidence.
- **FR-012**: The system MUST control the car only through the game's keyboard controls, supporting lane switching and jumping.
- **FR-013**: The system MUST plan actions using the predicted positions of obstacles, other cars and surge strips over the next several seconds, and any recurring layout confirmed by earlier runs, not only the current display.
- **FR-014**: The system MUST record, for every decision, the observed situation, the chosen action, the reason where available, the outcome, and the resulting reward or penalty.
- **FR-015**: The system MUST improve its driving decisions from recorded experience across many races and keep a versioned history of each learned policy.
- **FR-016**: The system MUST optimise car setup, energy management, lane selection, lane-change technique, obstacle avoidance, jump timing, road-feature use and pacing together to achieve the best verified result: the furthest verified distance in the shortest time, ranked furthest distance first with a faster time breaking a tie.
- **FR-017**: The system MUST classify each attempt as fast but unsuccessful, successful but inefficient, or successful and optimised, and MUST count only clean runs as successes; a run in which the car was hit, or that is invalid or not verified by the game, is never a success.
- **FR-018**: The system MUST persist, for every race, its identifier, configuration identifier, total distance, how it ended, whether the game verified it, total time, average speed, energy used, collisions, number of lane changes, successful obstacle avoidances, the run summary the game reports and final state.
- **FR-019**: The system MUST persist every car configuration with its identifier, component specifications and levels, energy settings and the date of the experiment.
- **FR-020**: The system MUST persist learning history: number of training runs, policy version, average and best verified result, clean-run rate and performance over time.
- **FR-021**: The system MUST report the best verified result, including its configuration and policy version, and keep evidence sufficient to check it.
- **FR-022**: The owner MUST be able to view current progress and historical results, including clean-run rate and best verified result over time, without reading raw records.
- **FR-023**: The system MUST handle load failures, disconnects, interrupted attempts, a paused or frozen game display and lost keyboard focus without corrupting stored records and MUST mark such attempts as invalid.
- **FR-024**: If the game does not load because sign-in is required or has failed, the system MUST stop and report the visible authentication state without entering or storing credentials, automating MFA, changing account-security settings, or attempting to bypass access controls.
- **FR-025**: The system MUST start a run only when the owner has enabled automated runs, and MUST NOT send input outside a running race; in particular, it MUST NOT press the jump key on the result screen, where it starts another run.
- **FR-026**: The system MUST NOT read, modify or call the game's internal code, stored data, network services or run-verification mechanism. It observes only what the game shows on screen.
- **FR-027**: The system MUST NOT spend the owner's budget or buy car development. It MAY change only the free, reversible setup options.
- **FR-028**: When the car is hit, the system MUST stop pursuing that run and record it as ended after a hit. If automated runs are enabled, it MUST end the run with the game's own controls and start a new run; otherwise it MUST stop sending input and ask the owner to end the run.
- **FR-029**: Before each run it drives, the system MUST bring the game window to the front and obtain the owner's explicit confirmation to take control of that window and screen for the duration of the run. The confirmation request MUST name the window and the keys used (Up and Down arrows to change lane, Space to jump). The system MUST NOT send input before confirmation, and MUST stop sending input and release control when the run ends, when the owner withdraws confirmation, or when the game window is no longer in front and visible. This confirmation is in addition to FR-025 and to the organisers' permission.
- **FR-030**: During a run, the system MUST read the game screen as often as the display updates. It MUST detect obstacles, green surge strips and other cars' slipstream trails in every reading, and MUST base each action only on a recent reading.
- **FR-031**: The system MUST read every controlled measurement that the Setup page shows for the fitted setup and for candidate setups, for every available combination of the free setup options. Examples are the 0-180 km/h time, steady top speed, clear-air charge use, and the tow, strip and impact tests described in the page's notes. The system MUST record each measurement with the option descriptions the page shows.
- **FR-032**: From the recorded setup measurements and the owner's driving tactics, the system MUST recommend the free setup expected to give the furthest verified distance and then the shortest time, and show the measurements and reasoning behind the recommendation. The recommendation is unconfirmed until recorded runs confirm it (FR-011). The system MUST fit a recommended setup only with the owner's approval; otherwise it MUST restore the setup that was fitted before it started.
- **FR-033**: The system MUST explicitly report unavailable or uncertain observations and metrics; it MUST NOT substitute zero or a successful result for missing data.
- **FR-034**: The system MUST retain experiment records locally and MUST NOT send them to unrelated services.

### Key Entities *(include if feature involves data)*

- **Game Description**: The structured knowledge of the game: screens, controls, race distance, scoring and how a race starts and ends.
- **Car Configuration**: A complete car setup, with an identifier, component specifications and levels, energy-management settings and experiment date. Referenced by every race.
- **Car Component**: A configurable part of the car, with its specifications, current level, available upgrade levels and dependencies on other components.
- **Race**: One run, with its configuration, policy version, how it ended, whether the game verified it, distance, total time, average speed, energy used, hits taken, the game's run summary, final state and classification.
- **Driving Decision**: A single action in a race, with the observed situation (lane, nearby obstacles, opportunities), the chosen action, the outcome and the reward or penalty. Belongs to a Race.
- **Road Feature Observation**: A measured record of a road feature or lane (for example a surge strip or another car's slipstream trail), where on the route it appeared, and its effect on speed, energy or time. Used to decide whether a feature is beneficial and whether layouts repeat between runs.
- **Policy Version**: A versioned set of learned driving behaviour, with its training runs, its average and best verified result and its clean-run rate.
- **Learning History**: The time-ordered record of policy versions and their performance, used to show improvement.
- **Setup Measurement**: One controlled measurement the Setup page reports (for example 0-180 km/h time, top speed or charge use per metre) for a combination of free setup options, with its unit and whether it was the fitted setup or a candidate.
- **Setup Recommendation**: A recommended free setup with the measurements and reasoning behind it, whether the owner approved it, and whether recorded runs have confirmed it.
- **Control Confirmation**: The owner's confirmation that the agent may control the game window and keys for one run, with when it was given and when control was released.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The game description and car catalogue cover 100% of the screens, controls, car components and energy-management options found in a manual walkthrough of the game.
- **SC-002**: After setup, the agent completes exploration and runs a full series of configuration experiments without manual intervention, and every experiment has a complete stored record.
- **SC-003**: At least 95% of sampled race moments are described correctly (player lane, obstacle lanes and indicator readings) when compared with a hand-annotated sample.
- **SC-004**: The baseline autonomous driver produces clean runs in at least 50% of a set of at least 20 attempts.
- **SC-005**: After the learning stage, at least 90% of a fixed set of at least 20 attempts under the final configuration are clean runs.
- **SC-006**: The best verified result is at least 10% better than the baseline driver's best with its baseline configuration: 10% more verified distance while either result falls short of Cambridge, or a 10% shorter time when both reach it.
- **SC-007**: Every reported best result corresponds to a stored clean run that the game verified. No run in which the car was hit, and no interrupted, invalid or unverified attempt, appears as a success.
- **SC-008**: The owner can identify the best configuration, the best verified result, and the trends in clean-run rate and verified result across policy versions in under 2 minutes using the progress view.
- **SC-009**: Hundreds of race attempts can be recorded and compared across configurations and policy versions without loss or corruption of existing records.
- **SC-010**: During a run, the agent reads the screen at least 30 times per second, and every action is based on a reading less than 100 ms old.
- **SC-011**: In 100% of driven runs, no input is sent before the owner's confirmation or after control is released, and the fitted setup is unchanged after a setup evaluation the owner did not approve.
- **SC-012**: When full-distance clean runs exist, the best full-distance race is the fastest of those verified runs; incomplete runs do not qualify for the full-distance best time.

## Assumptions

- The game runs in a normal desktop browser and may require AVEVA Microsoft Entra sign-in. The project owner completes sign-in and any MFA through the normal browser flow; the agent does not automate authentication or store credentials. Access and any usage limits must be confirmed before repeated experiments, and the organisers' permission is needed before the agent sends any game input, because the game verifies, saves and counts every run.
- Observed on 26 Nov 2026: the controls are W or Up, S or Down, and Space (jump; Space also starts a run); the route is 1,480 game-km from Milan to Cambridge with 9 stops; the game shows run time and distance; a run ends when charge runs out or when the car is hit with no spare hit left; the game's server verifies, saves and counts every run; and the leaderboard ranks the furthest route distance first, with a faster time breaking a tie. The first user story confirms and completes these facts.
- A result is the distance and time the game itself reports and verifies. A run the game does not verify is invalid.
- Reading the text the game shows on screen (for example status indicators and the result summary) is allowed. Reading the game's internal code, stored data or network traffic is not. Visual interpretation of the track is required, because the game draws the track only as an image.
- The numeric targets in the success criteria (95% perception accuracy, 50% and 90% clean-run rates, 10% improvement, 20-attempt samples) are proposed starting values because the brief gives none. They can be revised once the game's real difficulty is known from User Story 1.
- The agent runs on a single machine with a visible game window, and the owner watches while the agent drives. Running several games in parallel is out of scope for the first version.
- **Goal** (confirmed by the owner on 26 Nov 2026): reach the maximum distance while minimising the time taken. This matches the leaderboard's ranking. Completing the route may depend on car development, which the owner controls; until the car can complete it, the agent pursues the furthest verified distance.
- Car development tiers are bought with budget earned from real Agentic Engineering usage, so buying them is the owner's decision. The agent changes only the free setup options.
- Observed on the Setup page on 26 Nov 2026: the free, reversible setup options are Power delivery, Aerodynamics, and Tyres and chassis, and saved choices apply to the next run. Each option shows its trade-off; for example, Tow gives 15% more open-air drag but 18 percentage points more drag reduction in a safe tow. A "Try it before you fit it" panel compares the fitted and candidate setups on the game's own controlled tests: 0-180 km/h, steady top speed and clear-air charge use (J/m). The panel's notes also describe tow, strip and impact tests. The game states that these are controlled tests, not predictions of race distance. These measurements replace guessing which aerodynamics option minimises tow drag.
- The owner's confirmation in FR-029 is given per run through the agent, which records it. The agent uses the screen and keyboard only for the game window it has brought to the front, and only while a run is in progress.
- The owner's driving guidance of 26 Nov 2026 is the starting driving strategy: follow other cars' slipstream trails as much as possible; learn the layouts and wait in the lane where the next green surge strip will come; when convenient, stay behind a car's trail and change lane quickly to take the whole strip; never hit an obstacle; and adapt lane changes to the car setup. The effect of each tactic is measured before it is relied on (FR-011); the no-hit rule is enforced by FR-028.
- Specific techniques for perception, control and learning are not fixed by this specification. They are chosen in the planning phase based on the game's complexity and the quality of the available observations.
- The proposed technology list in the project brief (a Python implementation with browser automation, screen capture, image processing, a deep-learning and reinforcement-learning library, a local database and a dashboard) is treated as planning input, not a requirement of this specification.
- Implementation lives in the `FormulaERacingAgent` folder of the private-ai-engine repository. The earlier EDMFoundation worktree is a reference source, not the implementation destination.
- The owner is the project's sole operator in the first version, and no multi-user or access-control features are required.
