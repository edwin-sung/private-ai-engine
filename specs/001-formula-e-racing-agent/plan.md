# Implementation Plan: Formula E Racing Agent

**Branch**: `001-formula-e-racing-agent` | **Date**: 2026-11-26 | **Spec**: [spec.md](./spec.md)
**Input**: Feature specification from `specs/001-formula-e-racing-agent/spec.md`

## Summary

The project has moved from the earlier EDMFoundation worktree to this private-ai-engine repository. The previous
worktree's package, source, tests and documentation were copied into `FormulaERacingAgent/`, excluding virtual
environments, caches, captures, profiles, databases and credentials. The 31 migrated offline tests plus one
unknown-metric regression test, CLI help and version, and lockfile check pass here. Catalogue coverage and the additional control safeguards still require the work in
[tasks.md](./tasks.md). Do not modify the earlier worktree.

Build an isolated Python desktop application that first catalogues the live game and car, then captures and
interprets game frames, drives with a transparent rule-based strategy, and records experiments and races in a
local database. The owner launches a dedicated Edge profile with a local debugging port and completes AVEVA
sign-in and MFA manually; the application attaches to it with Playwright, reads exact values from the game's
on-page HUD text and processes the newest track screencast frames as they arrive. Before each driven run, the
application requests the owner's explicit, run-scoped permission to control the named game window, brings that
window to the Windows foreground, and verifies native foreground-window state before every action. Loss of
foreground focus, owner consent, fresh frames or a safe game state immediately denies further input. Organiser
permission remains a separate prerequisite.

The owner confirmed the goal on 26 Nov 2026: reach the furthest distance on the game's 1,480 game-km route while
taking the least time. This matches the leaderboard, which ranks the furthest route distance first and breaks ties
on time. The leaderboard sets the milestones (see [research.md](./research.md)):

1. Pass the Dover stop at 1,240 km; places 13 to 25 all stopped short of it.
2. Reach at least 1,475.378 km (top 10).
3. Reach Cambridge.
4. Beat the only finisher's 143.0 s.

The board shows current development, not the car used for each run; its distances and times are snapshot
benchmarks, not proof of a required development level or achievable minimum time. Test driving and free setup
first, without spending development budget. The starting strategy is the owner's driving guidance:

- Ride other cars' slipstream trails.
- Wait in the lane of the next surge strip.
- Change lane late and quickly to take the whole strip.
- Adapt lane changes to the aerodynamics setup.
- Never take a hit. A run with a hit is abandoned, and a new one starts only when automated runs are enabled.

Begin with observable, reproducible rules and controlled experiments. Defer neural perception and reinforcement
learning until recorded results demonstrate a need and a testable simulator or sufficiently reliable reset loop
exists. See [research.md](./research.md) for technology decisions and the live measurements behind them,
[data-model.md](./data-model.md) for stored records, and [quickstart.md](./quickstart.md) for the developer
workflow. Evaluate the 27 combinations of the three free setup dimensions from the Garage's displayed controlled
measurements, then provide an explainable, provisional recommendation. Those measurements are not race-distance
predictions; verified race outcomes remain the authority for setup ranking.

## Technical Context

**Language/Version**: Python 3.12 (available on the target Windows workstation)  
**Primary Dependencies**: Playwright for Python, attached over CDP to the owner-launched Microsoft Edge Stable, with a Playwright CDP session for the page screencast; OpenCV and NumPy for frame processing; pytest for tests. MSS is not needed because the game is entirely inside the page. PyTorch and Stable-Baselines3 are deferred.  
**Storage**: Local SQLite via Python's standard library; optional frame evidence stored as files and referenced by path. Keep database and frame data on local disk.  
**Testing**: pytest; synthetic/recorded-frame unit tests and mocked browser/input tests. Live-game checks are manual, explicitly enabled smoke tests and never run in CI.  
**Target Platform**: Windows desktop with Microsoft Edge Stable and a visible game window  
**Project Type**: Single-user Python desktop automation application with a command-line entry point  
**Performance Goals**: Meet the specification's perception and run-outcome targets. The measured CDP screencast delivers 84-93 fps while the game window is visible; process the newest frame updates as available, target at least 30 perception updates per second, and never act on frames 100 ms old or older. HUD reads take about 7 ms during a run, and objects are visible about 1.9 s before reaching the player at 300 km/h. A proposed 50 ms frame-to-action budget remains a measurement target after permitted keyboard delivery is tested. Run outcomes, in order: zero hits per counted run; pass Dover (1,240 km); reach at least 1,475.378 km; reach Cambridge (1,480 km); then finish in under 143.0 s.  
**Constraints**: Owner-mediated AVEVA SSO/MFA only; do not automate sign-in or persist credentials/tokens. Keep the dedicated browser profile and runtime data outside version control and outside the source tree where practical; close the dedicated Edge when finished because any local process can use its debugging port. Do not send game input until the organisers confirm automation is permitted, the owner enables automated runs, and the owner gives a separate explicit confirmation for that run. Name the game window and Up/Down/Space controls in the confirmation. The Windows foreground state must be checked natively; Playwright focus emulation makes page focus and visibility unreliable indicators. Keep the owner present and the game window visibly in front. Stop input immediately on focus loss, withdrawn consent, stale frames, pause, or terminal screen; release any held key. Never press Space on the result screen, where it starts another scored run. On a hit, abandon the run: use the game's "Restart run" control only when another automated run is allowed, otherwise stop sending input and ask the owner to end the run. Read only visible game information, never game internals or APIs, and never spend development budget. Setup evaluation may inspect only free/reversible options; do not leave a candidate fitted without owner approval, and restore the original fitted setup if evaluation changes it. Live service and account are not CI dependencies. One visible browser/game instance in v1.  
**Scale/Scope**: One operator, one local machine, three lanes, runs on the game's 1,480 game-km route, and hundreds of recorded attempts. The application is scoped to `FormulaERacingAgent/` in private-ai-engine.

## Constitution Check

The repository has no constitution. The read-only AVEVA organisational principles are used for this check.

| Principle | Gate |
|-----------|------|
| Research over speculation | **Pass** — the game was probed live and read-only: rules, garage, HUD structure, capture rates and the Playwright attach behaviour are recorded in [research.md](./research.md) from one owner-driven recorded run and direct measurement; dependency guidance was researched. |
| Plan-first with checklists | **Pass** — specification and quality checklist exist before implementation. This plan is the authorized planning artifact; implementation is a separate phase. |
| Deterministic validation | **Pass** — pure perception/strategy/data logic will have deterministic tests; live browser checks are opt-in and separate. |
| Test-driven quality gates | **Pass** — implement requirements with focused tests first; no live service dependency in unit tests. |
| Test coverage analysis | **Pass** — inspect project tests before adding tests; extend the project test suite as it is established. |
| Single source of truth documentation | **Pass** — the spec is authoritative for behavior; this plan records design decisions; the project README remains the overview and links to feature artifacts. |
| Documentation verification | **Pass with follow-up** — game access, rules, scoring and the leaderboard's tie-break rule, leaderboard benchmarks, garage options, HUD values, the result screen's run telemetry, screencast and screenshot rates and the attach side effect were verified on 26 Nov 2026. Keyboard delivery, the VAULTED display, how "Restart run" records an abandoned run, whether layouts repeat between runs, and automation permission remain to be verified before implementation relies on them. |
| Self-documenting clean code | **Pass** — use clear names, small responsibility-focused modules, and no inline code comments. |

**Live-automation gate**: obtain confirmation from the game's organisers or applicable game terms that automated
gameplay is permitted, including ending a run after a hit and restarting, before sending game input. Disclose that
every agent run is verified and counted, and that attaching Playwright makes the page report itself visible and
focused. Until permission is confirmed, implementation and testing may proceed offline with mocks or permitted
captures; live exploration remains owner-operated and read-only.

## Project Structure

### Documentation (this feature)

```text
specs/001-formula-e-racing-agent/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── checklists/requirements.md
└── spec.md
```

### Source Code (project folder)

```text
FormulaERacingAgent/
├── README.md
├── pyproject.toml
├── .gitignore
├── src/
│   └── formula_e_agent/
│       ├── __init__.py
│       ├── __main__.py
│       ├── browser/
│       │   └── session.py
│       ├── capture/
│       │   └── frame_source.py
│       ├── perception/
│       │   ├── hud.py
│       │   ├── game_state.py
│       │   └── recognizer.py
│       ├── control/
│       │   ├── actions.py
│       │   ├── window_focus.py
│       │   ├── owner_consent.py
│       │   └── run_guard.py
│       ├── strategy/
│       │   ├── planner.py
│       │   ├── tactics.py
│       │   └── layout_model.py
│       ├── experiments/
│       │   ├── runner.py
│       │   └── setup_recommender.py
│       ├── persistence/
│       │   ├── database.py
│       │   └── repository.py
│       └── reporting/
│           └── summaries.py
└── tests/
    ├── unit/
    │   ├── test_owner_consent.py
    │   ├── test_window_focus.py
    │   └── test_setup_recommender.py
    ├── integration/
    └── fixtures/
```

`browser/session.py` attaches to the owner-launched Edge over CDP, finds the game tab, reports authentication
state without handling credentials, and measures the track canvas rectangle at the start of each run.
`capture/frame_source.py` runs the CDP screencast, crops frames to the track, keeps only the newest frame and
reports its age; clipped screenshots are taken only as evidence. `perception/hud.py` reads the HUD values, status
chips, pause overlay, result/finish panels and the result screen's run telemetry from the page's visible text.
`control/window_focus.py` brings the dedicated game window to the foreground and verifies the native Windows
foreground handle and browser process; it fails closed if it cannot prove that the correct game window is frontmost.
`control/owner_consent.py` requests a clear, run-scoped Yes/No confirmation naming the game window, the exact
Up/Down/Space controls and that control lasts only for this run. After an affirmative response, the application
returns the game to the foreground and verifies it before starting; dismissal, timeout or failed focus means no
input. The run-scoped grant is revoked at termination or focus loss, and held keys are released.
`control/run_guard.py` allows key presses only
while the owner grant, organiser permission, automated-run setting, foreground window, running screen, fresh frame
and no-hit state all remain valid; it never lets Space reach the result screen. On a hit it applies the abandon
rule (FR-028). `strategy/tactics.py` implements the owner's tactics as
separate rules that can be switched on and off: avoid, ride a trail, wait in the next strip's lane, late lane
change, and jump- or tow-assisted lane change chosen by the aerodynamics setup. `strategy/planner.py` chooses each
action from those tactics in priority order, with no hits first. `strategy/layout_model.py` records strip, car and
hazard positions by route distance and predicts the next strip's lane only after recorded runs show that layouts
repeat. Perception, strategy and persistence remain independent of live browser code so their tests can run
offline against recorded frames and HUD samples. The initial progress view is a formatted CLI report; a web
dashboard is deferred until the CLI proves insufficient. Runtime databases, captures, browser profile data and any
authentication state are excluded from Git. `experiments/setup_recommender.py` compares the Garage's displayed
controlled measurements for every free-option combination using a transparent, distance-first Pareto/rule-based
ranking; it labels recommendations provisional, records the evidence and reasoning, and relies on verified runs
to establish actual performance. A candidate preview is used where available; if reading a candidate requires
changing a saved choice, the original is captured and restored unless the owner approves the recommendation.

**Structure Decision**: one Python package under `FormulaERacingAgent/src/formula_e_agent`, with tests alongside
the project and design documents under the existing feature `specs/` directory, all in private-ai-engine.

## Phase 0: Research

See [research.md](./research.md). Decisions are settled for the initial architecture and were checked against the
live game on 26 Nov 2026 (read-only probes, a Playwright attach test, one owner-driven recorded run and the
leaderboard). The live game's automation permission remains an external precondition, not an assumption.

Open items to settle early, before the stages that depend on them:

- Native foreground activation and identity matching for the dedicated Edge game window; keyboard delivery is
  also untested and must be verified before control.
- How "Restart run" records an abandoned run, whether it starts the next run immediately, and which key pauses the
  game: needed before the abandon rule is enabled. If a hit already ended the run or the safe restart path is
  unverified, keep the no-input-on-result-screen rule and request owner intervention.
- Whether strip, car and hazard layouts repeat by route distance across runs: needed before the layout model is
  used for planning.
- Lane-change duration and the on-screen strip length: needed for late lane changes.
- Whether every candidate setup can be previewed without saving it as the fitted setup; if not, require owner
  approval before temporarily changing a free setup, verify the original values and restore them after inspection.
- Calibrated weights for ranking trade-offs among acceleration, speed, charge use, tow/strip tests and impact
  absorption: initially expose a provisional Pareto/rule-based recommendation and refine it only from verified runs.
- What the result screen's Execution percentage measures.

## Phase 1: Design

- [data-model.md](./data-model.md) defines the game catalogue, configuration experiments, races, decisions,
  observations and policy history, plus setup evaluations/measurements/recommendations and per-run control grants.
- [quickstart.md](./quickstart.md) describes the isolated Windows development setup, owner-mediated sign-in,
  setup evaluation boundaries and the per-run foreground/consent gates.
- No `contracts/` directory is required: v1 is a single-user local application with no public API or external
  service contract.
- No `.github/copilot-instructions.md` exists in the worktree, so there is no existing agent-context pointer to
  update. Do not create a repository-wide instruction file as part of this feature.

## Post-Design Constitution Check

**Pass** — the design preserves offline deterministic tests, isolates live-game access behind an opt-in
integration boundary, and keeps authentication secrets and runtime data out of source control. The automation
permission gate remains mandatory before the control/experiment stages.

## Complexity Tracking

No constitution violations or additional projects require justification.
