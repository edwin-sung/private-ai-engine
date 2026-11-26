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

The CDP screencast source is currently observation-only and is not exposed by the CLI. Its receipt time and
optional frame-swap timestamp do not establish capture age; synthetic Edge frames sometimes reported swap
timestamps ahead of the local wall clock. Do not use these observations to authorize driving. Track geometry
and viewport scaling must also be verified by the caller.

The partial HUD reader recognizes documented charge/power, velocity and run-time text formats and visible
status and pause/result/finish indicators. Missing or conflicting values remain unknown; it does not identify a
running state. Image-only fallback, route position, result telemetry and live HUD comparison remain outstanding.
The reader is not exposed by the CLI.

Setup evaluation and individual measurement records can be persisted locally. Garage measurement capture,
development-preview separation, recommendation persistence and restoration verification are not yet implemented;
no setup changes are made by this storage layer.

The motion-association helper currently operates only on caller-supplied detections and capture timestamps. It
reports ambiguous matches as unknown and rejects stale or geometrically inconsistent frames. A horizontal
front-alignment estimate is not a collision prediction, and timestamps supplied by the observation-only
screencast have not been verified for control. Experimental heuristics find possible cones, striped barriers and
visible surge-strip segments when supplied calibrated lane boundaries, but cannot establish that an empty lane is safe.
An obscured strip was missed in the small recorded sample. Other object recognition and driving integration
remain outstanding.

## Inspect an offline track crop

With an owner-permitted image already cropped to the track, run from `FormulaERacingAgent`:

```powershell
.\.venv\Scripts\python.exe -m formula_e_agent inspect-frame C:\path\to\track.png --lane-edges 257 320 386 455
```

Supply the four lane boundaries in the image's own pixel coordinates: road top, first divider, second divider,
and road bottom. The values above are only an example for a particular 1199-by-490 crop; inspect and calibrate
each image geometry rather than assuming they apply. The command emits JSON with possible cones, striped barriers
and strip segments, the supplied geometry, unknown capture age, unimplemented observations and a safety warning. It does
not open the browser, access the game, save the image or send input. The output is not suitable for driving.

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

The setup recommender is not implemented yet. Once available, it will read the Garage's visible controlled-test
measurements for each of the 27 free combinations of Power delivery, Aerodynamics, and Tyres and chassis. It will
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
