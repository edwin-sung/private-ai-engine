# Analysis scripts for the harness runs of 3 Dec 2026

These scripts produced most of the numbers quoted in [Harness test runs, 3 Dec 2026](../README.md): the per-run
summaries of the two batches, the finish-gap estimate, the wall-clock offsets, the replays of the opening and of the
keys before each hit, the jumps after strips and the rejected tracker change.

They were written for that analysis. They are not part of the product code and have no tests beyond the reproduction
checks listed below. Eight were copied from the Copilot session in which the analysis was done, changed only in how
they find folders (`analysis_paths.py`); `finish_gap.py` and `wall_offset.py` were written while the note was checked,
and `batch_diff.py` and `decide_trace.py` while the fixes for A and B were worked out.

## What the scripts read

Everything comes from the advisor folder, [RacingAdvisor](../../../../../RacingAdvisor/README.md) at the root of this
repository by default (see "Settings"), where the advisor and its logs were moved from the harness repository
`C:\github\llm-evaluation-harness`. The scripts only read it.

- `logs\telemetry\<stem>.json` and `.npz`: HUD readings, key events and notes, and the 256x96 capture with lane and
  scroll at every look. A stem is the UTC start time of a run, for example `20261203T054913Z`; the note writes
  `054913Z`. Scripts take a stem prefix, so `20261203T06` means every run started from 06:00 to 06:59 UTC. The
  telemetry is not tracked in git (the advisor's `.gitignore` ignores `logs\*`), so it has to be on the disk.
- The advisor: `config.py`, `strategy.py`, `evaluate.py`, `vision_utils.py` and `logs\advisor-learning.csv`. The replay
  scripts run it, so their results, and the call sites `name@N` they print, are tied to the harness `strategy.py` of
  commit `58dfff1` (`batch_diff.py` and `decide_trace.py`: of commit `d4f4e51`). The `strategy.py` in `RacingAdvisor`
  has changed since, so its call sites differ.
- `lead_times.py` in [../../harness-test-runs-2026-12-02/scripts](../../harness-test-runs-2026-12-02/scripts/README.md):
  the replay scripts and `render_frames.py` import `live_canvas_height` from it. The two evidence folders must stay
  side by side.

## Running

- Interpreter: the advisor's virtual environment, `C:\github\private-ai-engine\RacingAdvisor\.venv\Scripts\python.exe`
  (the harness one, `C:\github\llm-evaluation-harness\.venv`, before the move).
- Set `PYTHONIOENCODING=utf-8` and `OMP_NUM_THREADS=1`.
- Start a script from any working directory.
- Run them at low priority and one at a time, and never while a live batch is playing: the replays take a core from the
  game.

```powershell
$py = 'C:\github\private-ai-engine\RacingAdvisor\.venv\Scripts\python.exe'
$s  = 'C:\github\private-ai-engine\specs\001-formula-e-racing-agent\evidence\harness-test-runs-2026-12-03\scripts'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'   # python started from this shell inherits it
& $py "$s\opening_batch_stats.py" 20261203T054 20261203T055 20261203T06
```

## Settings

| Variable | Default | What it is |
|---|---|---|
| `HARNESS_DIR` | `RacingAdvisor` at the root of this repository | Advisor folder: logs, telemetry and the advisor (the harness repository `C:\github\llm-evaluation-harness` before the move) |
| `ANALYSIS_CACHE`, `ANALYSIS_OUT` | `cache`, `out` next to the scripts | Defined by `analysis_paths.py` as in the 2 Dec folder; no script here writes to them |
| `LANE_OPTS` | unset | `hit_keys.py`, `hit_view.py`: any value adds the lane options of the two batches |
| `OPENING` | unset | `hit_keys.py`, `hit_view.py`, `opening_replay.py`: adds `--opening-vault-s` with this value (14 for the opening batch) |
| `AT` | unset | `hit_view.py`: end the listing at this wall time instead of at the first hit |
| `COMPACT` | unset | `opening_replay.py`: print only the looks with a key, a recorded key, a rival beside the car or a traced call |
| `FROM_T` | 0 | `opening_replay.py`: skip looks before this wall time (only without `COMPACT`) |

`analysis_paths.py` holds the only default path and puts the advisor folder, this folder and the 2 Dec scripts folder
on `sys.path`.

The replays use the options of the live batches written into the scripts, not read from the runs: `ground_long_px` 34,
`manual_vault`, `side_vault_s` 0.06 and, where noted, the lane options (`trail_join_hold_s` 0.6,
`trail_rival_margin_s` 0.05, `trail_late_switch_s` 0, `ahead_cone_cost` 0.5, `trail_reach_lanes` 2, `trail_cone_jump`).
`opening_replay.py` and `strip_jump_stats.py` always add the lane options; `hit_keys.py` and `hit_view.py` only with
`LANE_OPTS`.

## The scripts

"Time" is wall-clock at low priority with `OMP_NUM_THREADS=1` on the machine of the analysis.

| File | Computes | Supports (note section) | Time |
|---|---|---|---|
| `opening_batch_stats.py` | Per run: end, first hit, run time at 1,470/1,478/1,479 km, opening notes | Lookback batch, opening batch table | <1 s |
| `finish_gap.py` | Finished runs: run time at 1,479 km, at the last reading and the gap | In short: 2.15-2.18 s, 134.8-135.4 s | <1 s |
| `wall_offset.py` | Wall time minus run time per run: start, end, rises | Data and conventions, cause E | <1 s |
| `hit_keys.py` | Replayed keys in the 3 s before each hit, with the call chain | Causes of the hits (all), lookback causes | ~2 s a run |
| `hit_view.py` | Look by look before a hit: obstacles seen and tracked windows per lane | Causes A, B, D, E, F (windows and times) | ~2 s |
| `render_frames.py` | PNG of captures with the lane classification beside them | Causes C and D, lookback hand keys | ~1 s |
| `opening_replay.py` | Opening look by look: rivals and cones tracked, strips, key, side-vault checks | The opening vault: why and replay | ~2 s |
| `strip_jump_stats.py` | Every `_jump_after_strip` jump matched to a key, with lead and hits after | Late jumps after strips: 598, 8 | minutes |
| `tracker_sim2.py` | Lane tracker with and without fix (a), compared with the settled lane | Fix (a), rejected: 27,709 looks, 10, 4 | minutes |
| `batch_diff.py` | Each run replayed with the batch options and with extra options side by side: the looks where the key or its delay differ, and a count by note | Fixes for A and B: 306 decisions change | ~2 s a run |
| `decide_trace.py` | One run look by look in a wall-time window: key, lead times, obstacle lengths, trails and strips per lane, and what the main helpers of `_decide` returned; `force=T:L` puts the car in lane L from wall time T on | Fixes for A and B: refined causes, hop and squeeze times | ~2 s |
| `analysis_paths.py` | Folders and `sys.path` | - | - |

## Commands

```powershell
# Per-run summaries of the lookback and opening batches
& $py "$s\opening_batch_stats.py" 20261203T050 20261203T051 20261203T054 20261203T055 20261203T06

# Time from 1,479 km to the line in every finished run (all 29 are on 2 Dec)
& $py "$s\finish_gap.py" 20261202 20261203

# Wall-clock offsets and stalls
& $py "$s\wall_offset.py" 20261203T05 20261203T06

# Keys before each hit of the opening batch, and one run look by look
$env:LANE_OPTS = '1'; $env:OPENING = '14'
& $py "$s\hit_keys.py" 20261203T054
& $py "$s\hit_keys.py" 20261203T055
& $py "$s\hit_keys.py" 20261203T06
& $py "$s\hit_view.py" 20261203T060513Z 1.6
$env:AT = '61.18'; & $py "$s\hit_view.py" 20261203T062441Z 1.2; Remove-Item Env:AT
Remove-Item Env:OPENING
& $py "$s\hit_keys.py" 20261203T050          # lookback batch: LANE_OPTS only
& $py "$s\hit_keys.py" 20261203T051
Remove-Item Env:LANE_OPTS

# Looks 1022 to 1034 of 061344Z (its hit is look 1034), three times their size
& $py "$s\render_frames.py" 20261203T061344Z 1022 1034 "$env:TEMP\frames.png" 3

# The opening of a lookback run without and with the opening vault, up to 14 s of run time
$env:COMPACT = '1'
& $py "$s\opening_replay.py" 20261203T051414Z 14
$env:OPENING = '14'; & $py "$s\opening_replay.py" 20261203T051414Z 14; Remove-Item Env:OPENING
Remove-Item Env:COMPACT

# Jumps after strips and the tracker change (minutes each)
& $py "$s\strip_jump_stats.py" 20261203T04 20261203T050 20261203T051 20261202T18 20261202T19
& $py "$s\tracker_sim2.py" 20261202T18 20261202T19 20261203T04 20261203T050 20261203T051

# The fixes for A and B: decisions that change over the opening batch, and the hop exit of 060403Z
& $py "$s\batch_diff.py" 20261203T054,20261203T055,20261203T06 strip_jump_commit_s=0.3
& $py "$s\decide_trace.py" 20261203T060403Z 59.3 59.6 cornered_exit=True
```

`render_frames.py` takes `<stem> <first look> <last look> <out.png> [scale]`; a look's index is its position in the
`.npz` arrays. To find the looks of a moment, compare the wall times that `hit_view.py` prints with the `t` array of
the `.npz`.

## Reproduction checks

Run on 3 Dec 2026 against the harness at commit `58dfff1`:

- `opening_batch_stats.py`: the 8 runs that reached the stop are 050456Z, 050802Z and the six of the opening batch;
  the latter reach 1,470 km at 126.03-126.10 s, 1,478 km at 130.97-131.08 s and 1,479 km at 132.62-133.02 s.
- `finish_gap.py`: `29 finished runs: gap min 2.15 median 2.74 max 5.52 s`.
- `wall_offset.py`: in the opening batch only 062441Z has a step, `59.73->59.85 +0.55`.
- `hit_keys.py 20261203T060513Z` (with `LANE_OPTS` and `OPENING`): the hit at `t=93.56`, after
  `93.44 UP   from lane 2 v=437.0  _decide@1372`.
- `tracker_sim2.py` on the five prefixes above: `{'looks': 27709, 'differs_total': 46, 'differs_settled': 6,
  'jumps_early_settled': 6, 'differs_WRONG': 4, 'jumps_early_WRONG': 4}`. A first run at 05:15 UTC on 3 Dec, while the
  lookback batch was still playing, printed the same ten jumps with `'looks': 25806`.

Run on 3 Dec 2026 at 12:27 UTC against `RacingAdvisor` at commit `b3af4e2`, after the move:

- `batch_diff.py` with the opening batch and `strip_jump_commit_s=0.3`: 392 changed looks in 43 s, ending
  `{'commit': 291, 'other': 83, 'trail cone jump': 15, ...}`; the commits and the trail cone jumps (291 + 15) add up
  to the 306 decisions of the note.
- `decide_trace.py 20261203T060403Z 59.3 59.6 cornered_exit=True`: `59.46 lane=2 UP` with the note `hop exit` and
  `_hop_exit->1`.

## Known differences and limits

- A replay follows the recorded captures, so it drifts from the live run after a key the advisor would not send now or
  after a key pressed by hand. `strip_jump_stats.py` keeps only jumps that a recorded jump key follows within 0.25 s.
- `strip_jump_stats.py` has no `OPENING` setting, so it was run only on batches without the opening vault.
- `opening_replay.py` takes its time limit as HUD run time and prints wall times.
- Hand keys are not recorded. Every statement about a hand key comes from the captures, not from a script.

## Numbers without a script

- The causes of the hits in the lookback batch (hand keys on the ground, a key before the landing of a hand vault, a
  hand DOWN before a jump after a strip, a vault that landed on a rival, not settled): read from captures rendered with
  `render_frames.py` and the keys from `hit_keys.py`, by eye. The same holds for the lane the car really was in under
  the popup in 061344Z (cause C) and for the cones around the landing in 054913Z (cause D).
- Strips and drafting per run (the "Strips" and "Drafting" columns) and the side vaults, from
  `logs\driving-metrics.csv` (`timestamp` is the end of the run):

  ```powershell
  Import-Csv C:\github\private-ai-engine\RacingAdvisor\logs\driving-metrics.csv |
    Where-Object { $_.timestamp -ge '2026-12-03T05:49' -and $_.timestamp -lt '2026-12-03T06:30' } |
    Select-Object timestamp, outcome, distance_km, strip_pickups, strips_passed, drafting_s, vaults, side_vaults
  ```

- The owner's jump and popup times in "The opening vault" are read from `keys_run*.csv` (Space keys, `est_game_s`)
  and `episodes_run*.csv` (`t_cross + vault_dt`) in
  [owner-finish-runs-2026-11-30](../../owner-finish-runs-2026-11-30/README.md), which come from his video recording.
- The owner's best of 134.63 s is the game's leaderboard.
