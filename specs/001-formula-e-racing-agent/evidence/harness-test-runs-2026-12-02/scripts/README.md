# Analysis scripts for the harness runs of 2 Dec 2026

These scripts produced most of the numbers quoted in two evidence notes of this specification:

- [Harness test runs, 2 Dec 2026](../README.md): finishes, hits, stalls and the registration of runs.
- [Owner finish runs, 30 Nov 2026](../../owner-finish-runs-2026-11-30/README.md): the advisor against the owner's
  timing ("Timing against the owner's") and the layout of the strips ("Layout").

They were written for that analysis. They are not part of the product code and have no tests beyond the reproduction
checks listed below. They were copied from the Copilot session in which the analysis was done; the only change is how
they find folders (`analysis_paths.py`, new). No computation, threshold, filter or printed output was altered.

Not every quoted number has a script here. Some figures of the later runs (the arm tables, the setback-stop checks and
parts of the stall diagnostics) came from short throwaway checks that were not kept, and the owner note's vault
figures come from the video recording. "Numbers without a script" lists them.

## What the scripts read

Everything comes from the advisor folder, [RacingAdvisor](../../../../../RacingAdvisor/README.md) at the root of this
repository by default (see "Settings"). The advisor, its tests and `logs\` were moved there from the harness repository
`C:\github\llm-evaluation-harness`, which during this analysis was a git repository with one commit in which only
`README.md` was tracked; the code and the tests were untracked and `logs\` was ignored. The scripts only read it.

- `logs\telemetry\<stem>.json` and `.npz`: HUD readings, key events and requests, and the 256x96 capture with lane and
  scroll at every look. A stem is the UTC start time of a run, for example `20261202T031124Z`; the notes write
  `031124Z`. Scripts that take stems need the full form.
- `logs\evaluation.csv` and `logs\driving-metrics.csv`: one row per run (`tally.py`, `loop_timing.py`,
  `reg_evidence.py`, `reg_ended.py`).
- The advisor: `config.py`, `strategy.py`, `evaluate.py`, `vision_utils.py` and `logs\advisor-learning.csv`. The replay
  scripts run it, `lead_times.py` and `rival_margin.py` use its lane and obstacle reading, and `rival_margin.py` takes
  the design margin of 0.24 s from the default `AdvisorParams()`. The call sites `name@N` in the harness note are line
  numbers of this `strategy.py`. The results are therefore tied to the harness as it was on 2 Dec 2026; the
  `strategy.py` in `RacingAdvisor` has changed since, so its line numbers differ.
- `episodes_run{A,B,C}.csv` in `../../owner-finish-runs-2026-11-30`: the owner's strips, read by `layout_compare.py`
  and so by the two layout scripts.

## Running

- Interpreter: the advisor's virtual environment, `C:\github\private-ai-engine\RacingAdvisor\.venv\Scripts\python.exe`
  (the harness one, `C:\github\llm-evaluation-harness\.venv`, before the move).
- Set `PYTHONIOENCODING=utf-8` and `OMP_NUM_THREADS=1`. The first keeps redirected output safe, the second stops numpy
  from spreading over every core.
- Start a script from any working directory; the command lines below do not depend on it.
- The commands are written for PowerShell 7. Its `>` writes UTF-8, which `ferry_chain_summary.py` reads; Windows
  PowerShell 5.1 writes UTF-16 there.
- Run them at low priority and one at a time, and never while a live campaign is playing: the CPU-bound ones take
  cores from the game.

```powershell
$py = 'C:\github\private-ai-engine\RacingAdvisor\.venv\Scripts\python.exe'
$ev = 'C:\github\private-ai-engine\specs\001-formula-e-racing-agent\evidence'
$s  = "$ev\harness-test-runs-2026-12-02\scripts"
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'   # python started from this shell inherits it
& $py "$s\rival_pred_noise.py"
```

## Settings

| Variable | Default | What it is |
|---|---|---|
| `HARNESS_DIR` | `RacingAdvisor` at the root of this repository | Advisor folder: logs, telemetry and the advisor (the harness repository `C:\github\llm-evaluation-harness` before the move) |
| `ANALYSIS_CACHE` | `cache` next to the scripts | Lane and obstacle arrays built from the telemetry |
| `ANALYSIS_OUT` | `out` next to the scripts | Files the scripts generate (the rows JSON files below) |

`analysis_paths.py` reads them once, holds the only default path and puts the advisor folder and this folder on
`sys.path`. The folders `cache` and `out` are created when a script first writes to them and are listed in `.gitignore`.

- Caches: `lanes2_<stem>.npz` and `obst_<stem>.npz`, built from the telemetry the first time a script needs them. For
  the 60 runs this takes about 3 min in `lead_times.py` and about 2.5 min in `rival_margin.py`; afterwards a run takes
  about 1 s. `rival_pred_noise.py` builds missing ones too. They depend on the lane reading in the harness
  `strategy.py`, so delete them if that code changes.
- `lead_times.py` and `rival_margin.py` overwrite `lead_times_rows.json` and `rival_margin_rows.json` in `ANALYSIS_OUT`
  on every run. Nothing reads them back. Give a run on a subset its own `ANALYSIS_OUT` (see the arm B commands).

## The scripts

Time is wall-clock at low priority with `OMP_NUM_THREADS=1`; "a / b" is an empty cache / a built cache. Heavy: yes =
CPU-bound over every run (minutes, replays the advisor); first run = heavy only while the cache is built; no = seconds.
Section names are shortened.

### For the harness note

| File | Computes | Supports | Time | Heavy |
|---|---|---|---|---|
| `tally.py` | Runs per arm since the loop: counts, finish times | 2 Dec by batch: table, finish lists | <1 s | no |
| `loop_timing.py` | Look-step pace and stalls per ten loop runs | 2 Dec by batch: pace, stalls, finishes | <1 s | no |
| `finish_margin.py` | Charge at 1,400 km and coast to the line | 2 Dec by batch: 4.3-8.2 s, 8.0-9.6 % | <1 s | no |
| `hits_vs_finish.py` | Finish rate by hits; late hits | Finishing and hits: table, 8 of 22, 2 of 18 | <1 s | no |
| `hit_effect.py` | Speed, chain and charge around each hit | Finishing and hits: effect of a hit | <1 s | no |
| `loop_hit_zones.py` | Hits of the 40-run loop by run time | By stage of the route: 56 hits, table | <1 s | no |
| `advisor_replay.py` | Advisor replay over the captures | Replay check, By the rule, Jumps, Lanes | 3 s a run | yes |
| `evade_fallback.py` | Last-resort jumps and hits after | Last-resort jump: 24 jumps, 18 hits | minutes | yes |
| `ferry_chains.py` | Calais boarding: key call chains per run | Calais boarding: first-jump table | minutes | yes |
| `ferry_chain_summary.py` | Tallies the output of `ferry_chains.py` | Calais boarding: first-jump table | <1 s | no |
| `ferry_replay_new.py` | Replays one run, keys in a time window | Calais boarding, 901-903 km: replays | 3 s | no |
| `stall_hit_by_mark.py` | Stalls at the 60 s and 120 s marks, hits | The stall: table of 22 stalls | <1 s | no |
| `stall_vs_nostall.py` | Hits with and without a stall at 120 s | The stall: 9 of 13 against 2 of 37 | <1 s | no |
| `stall_windows.py` | Request bursts against stalls (earlier sample) | The stall: 51 of 51, 0 of 207 | 2 s | no |
| `stall_timing.py` | Stall length per mark (earlier sample) | The stall: 0.55-0.83 s, median 0.65 s | 2 s | no |
| `catchup_stats.py` | Scroll after a stall (earlier sample) | The stall: 0.37 s, 56 px against 24 | 18 s | no |
| `reg_evidence.py` | Config and events requests at the end of a run | Registration: 21, 15, 14, 36 pairs | <1 s | no |
| `reg_ended.py` | Per run: outcome, events requests, config time | Registration: 15 of 29 ended runs | <1 s | no |

`advisor_replay.py` takes a stem prefix and a mode: `check` (default), `crashes`, `table`, `partition`, `jumps` or
`all`. Its docstring lists only the first three. "Replay check" is the figure under "Data and conventions".
`ferry_replay_new.py`, `evade_fallback.py` and `ferry_chains.py` replay every run from look 0 whatever window they
print, so the last two are heavy.

### For the owner note

| File | Computes | Supports | Time | Heavy |
|---|---|---|---|---|
| `lead_times.py` | Lane and jump keys against `t_cross` | Timing: 321, 469, 644 of 680 | 3 min / 1 s | first run |
| `rival_margin.py` | Rival margin of drafting exits | Timing: 512, 227, 0.268, 0.114 s | 2.5 min / 1 s | first run |
| `rival_pred_noise.py` | Drift of the predicted rival arrival | Timing: 872 and 3,228 looks, 2.4 % | 1 s | no |
| `layout_fraction.py` | Strips with a counterpart in other runs | Layout: 238 of 775, 44.9 %, 67.4 % | <1 s | no |
| `layout_lanes.py` | Same-lane share of the matched strips | Layout: 119 pairs, 41 in the same lane | <1 s | no |
| `layout_compare.py` | Strip arrivals of owner and advisor runs | Layout: helper, no number | <1 s | no |

`rival_margin.py` also gives the arm B margin (0.168 s) and `lead_times.py` the arm B drafting lead (0.472 s) when run
on the five arm B stems. `analysis_paths.py` is the shared settings module, not a script to run.

### For the later runs (arms, stalls, boarding)

Eleven scripts were added for the later sections of the harness note ("Interleaved arms and setback stops", "Calais
boarding", "The last-resort jump", "The stall at about 120 s" and "Later runs with page diagnostics"). Each was run
once over the 87 runs of 2 Dec (prefix `20261202`). The five that replay the advisor over every run take about 4
minutes each; run them one at a time. The notes quote only part of what they print, so "What they printed" below
lists the rest.

| File | Computes | Supports | Time | Heavy |
|---|---|---|---|---|
| `jump_sites.py` | Hits after each jump key, by call site and lead | Not quoted | 4 min | yes |
| `lastresort_len.py` | Length of the object at each `_evade` jump | Last-resort jump: lengths | 4 min | yes |
| `clip_study.py` | Jump key time against the end of the strip beside the car | Arm C: key timing | 4 min | yes |
| `margin_cost.py` | Where a 0.10 s earlier jump key would fall | Arm C: key timing | 4 min | yes |
| `boarding_scene.py` | Boat and crate, the car's air state, hits | Calais boarding: 8 hits | 4 min | yes |
| `boarding_scene_summary.py` | Tallies the JSON of `boarding_scene.py` | Calais boarding: 8 hits | <1 s | no |
| `page_diagnostics_stalls.py` | Stalls against long tasks, requests | Page diagnostics: 5 of 19 stalls | 1 s | no |
| `stall_bursts.py` | Burst sizes at 60 s and 120 s; stalls at 60 s | The stall: 7 at 60 s | 3 s | no |
| `stall_start.py` | Stall start and length against the events request | Not quoted | 2 s | no |
| `stall_situation.py` | Obstacles and hits around each stall | The stall: table of 22 stalls | 73 s | yes |
| `page_diagnostics_check.py` | Page recorder on a local test page | Harness README, page recorder | 5 s | no |

The scripts that import `ferry_replay_new.py` (the six heavy ones above, and `evade_fallback.py` and `ferry_chains.py`
from the harness-note table) print five lines first: "0 runs replayed", the replay check "recorded 0, replay
reproduced exactly 0 (0.0 %)" for MOVE UP, MOVE DOWN and JUMP, and "replay emitted 0 keys in all". Importing the module
runs the replay check on an empty selection. `ferry_replay_new.py` prints the same lines before its own replay. Ignore
them.

What they printed over the 87 runs, beyond what the notes quote (call sites as in the current `strategy.py`, see "Known
differences and limits"):

- `jump_sites.py`: 5,602 jump keys that the replay reproduced, by call site, with the hits after them (early: a drop of
  `spare_hits` within 0.35 s of the look, late: 0.35-1.0 s). `_evade@1554` 2,762 keys (1 early, 7 late),
  `_jump_after_strip@1654` 1,972 (7, 0), `_landing_jump@1745` 740 (7, 16), `_chain_jump@1582` 97 (3, 4) and
  `_evade@1572` 31 (0, 22).
- `lastresort_len.py`: the tracker's length of the object in the car's lane at every jump decided inside `_evade`.
  `_evade@1554`: 2,766 jumps of 5-14 px (median 7), none of 34 px or more. `_chain_jump@1582`: 98 jumps of 5-10 px
  (median 7). `_evade@1572`, the last resort: 32 jumps of 4-38 px (median 28), 11 of them of 34 px or more. The 32
  lengths are 4, 6, 8, 15, 20, 22 (4 times), 26, 28 (9), 29 (2), 37 (2) and 38 (9), so any threshold from 30 to 36 px
  selects the same 11 jumps; the setting of interleaved arm B was 34 px. Keeping the stems up to `050111Z` leaves the
  note's 24 jumps, 8 of them of 30 px or more.
- `clip_study.py`: 1,972 episodes with a strip beside the car that ended in a jump (the `_jump_after_strip@1654` jumps).
  It compares the moment the key reaches the game (key time plus `input_latency_s`, 0.04 s) with the moment the end of
  the strip passed the car's front (`clear_at` minus `strip_clear_s`, 0.10 s). Median +0.100 s (quartiles 0.09, 0.10
  and 0.10); 1,867 episodes (94.7 %) between +0.06 and +0.15 s; 26 (1.3 %) before +0.06 s, 20 of them 0.20-0.39 s
  before. The chain rose within 0.4 s before to 0.8 s after the key in 1,944 of the 1,954 episodes without a chain
  reset (99.5 %); the other 18 had a reset, all between +0.06 and +0.15 s. None of the 26 early keys was followed by
  a reset, and 25 of them rose.
- `margin_cost.py` (margin 0.10 s): 5,136 calls, 2,016 episodes ending in a jump. The margin would move the key
  earlier by 0.007-0.220 s (median 0.094 s). It printed "clipping with defaults: 926", "clipping with margin 0.10:
  1952" and "strips newly clipped by the margin: 1026". Its JSON has the same offsets as `clip_study.py` for the 1,972
  episodes with a strip at both looks: median +0.100 s with the defaults against +0.002 s with the margin; below 0 s
  in 24 against 929 episodes; below +0.06 s in 26 (1.3 %) against 1,845 (93.6 %). "Clipping" there means that the
  key arrives before the end of the strip plus the 0.10 s clearance, not that a strip was seen lost: of the 926
  default episodes counted as clipping, 12 had a chain reset and 908 rose (98.1 %), against 6 resets and 1,036 rises
  (99.0 %) among the other 1,046. What a key at the moment the strip's end passes the car does to the strip was not
  tested; the corpus has only 6 default episodes between -0.15 and +0.06 s.
- `boarding_scene.py`: the boat and the crate behind it, found at the first look at HUD 77.75 s or later (0.5 s before
  the boat edge), against the car's lane and air state and the hits within -0.5 to +1.6 s of the boat edge:
  "recordings 87; boat found: 76; no boat at the reference look: 3; errors 0" (8 recordings ended before 79 s). The
  air state is a model, not a measurement: the car counts as clear of the ground from 0.14 s to 0.57 s after a
  recorded jump key. `boarding_scene_summary.py` tallies the JSON by the car at the boat (`boat:ground`: on the ground
  for 0.1 s or more of the boat window in the boat's lane; `boat:air`: otherwise in the air for 0.1 s or more;
  `boat:off`: in another lane) and at the crate: `boat:air` 8 runs, 5 with a hit; `boat:ground` 17 runs, 4 with a
  hit; `boat:off` 51 runs, 1 with a hit. The 5 hit runs of `boat:air` all had the car on the ground at the crate; the
  other 3 had no hit. The 10 runs with a hit are the note's 8 (`021317Z`, `021828Z`, `032136Z`, `041500Z`, `042012Z`,
  `042619Z`, `044502Z`, `045053Z`) and 2 later ones (`100246Z`, `103145Z`).
- `page_diagnostics_stalls.py`: 26 runs with a page record; 19 stalls, 5 with an overlapping long task (median 0.685 s,
  0.556-0.714 s; the stalled steps have a median of 0.739 s) and 14 without; no long task of 0.3 s or more in a run
  without a stall. The request that finished just before each of the 5 long tasks, 0.001-0.008 s earlier (median 0.002
  s): `/api/events` 3, `/api/leaderboard` 2. The 57 `/api/leaderboard` fetches took a median 0.14 s, 90th percentile
  2.15 s, longest 7.22 s.
- `stall_bursts.py`: 667 recordings with a HUD clock. Of the 2 Dec runs that reached 63 s, 9 had a burst of 5 requests
  at 60 s, 74 a burst of 3 and 2 none. The 9 are listed with their stalls: 7 stalled (`021049Z`, `032708Z`, `034307Z`,
  `034822Z`, `035130Z`, `041739Z`, `042857Z`) and 2 (`095734Z`, `102319Z`) did not; no burst of 3 requests was
  followed by a stall. At 123 s the 67 runs of 2 Dec that reached it had 16 bursts of 5 requests, 50 of 3 and 1 none;
  the script lists no stalls for that mark.
- `stall_start.py`: 80 stalls (steps over 0.4 s) whose look before the gap lies within -1 to +2 s of an `/api/events`
  request after 20 s, over all 667 recordings. That look is a median 0.272 s after the request (0.164-1.786 s), the
  look after the gap 0.945 s (0.828-2.607 s), and the stalled step lasts 0.537-0.828 s (median 0.655 s). The note's
  0.55-0.83 s and 0.65 s come from the earlier sample of `stall_timing.py`.
- `stall_situation.py`: 22 stalls, 12 with a hit from 0.5 s before the stalled step to 3 s after it. It reproduces the
  note's table (see the third check below); the replayed advisor had no obstacle window in any lane around the look
  before the stall (-0.25 to +1.6 s) at 21 of the 22 stalls, the exception being `020522Z`.
- `page_diagnostics_check.py`: a local page on 127.0.0.1 in a headless browser with a temporary profile, never the
  game. A busy loop in the page, printed as running between recorder 3.068 and 3.468 s, appeared as a long task of
  0.35 s at 3.127 s and a frame gap of 0.342 s at 3.135 s, both inside that window within 50 ms. The capture took
  0.006 s, the clock offset was 1.9919 s with a round trip of 0.0014 s, the three resources (a beacon, an XHR and a
  fetch) were listed by host and path, no query string leaked and no iframe resource was kept.

## Commands

Owner note:

```powershell
& $py "$s\lead_times.py"
& $py "$s\rival_margin.py"
& $py "$s\rival_pred_noise.py"
$six = '031124Z','031354Z','031626Z','031905Z','032136Z','032438Z' | ForEach-Object { "20261202T$_" }
& $py "$s\layout_fraction.py" @six
& $py "$s\layout_lanes.py" 0.05 @six          # and 1, then 2, for the wider tolerances
& $py "$s\layout_compare.py" 70 $six[0] $six[1]

# arm B: the five runs with --trail-rival-margin-s 0.05, with their own rows files
$env:ANALYSIS_OUT = "$s\out\armB"
$armB = '040956Z','041228Z','041500Z','041739Z','042012Z' | ForEach-Object { "20261202T$_" }
& $py "$s\lead_times.py" @armB
& $py "$s\rival_margin.py" @armB
Remove-Item Env:\ANALYSIS_OUT
```

Harness note, light scripts:

```powershell
& $py "$s\tally.py"                 # since 2026-12-02T03:11; give 2026-12-02T02:10 for the first campaign too
& $py "$s\loop_timing.py"
& $py "$s\finish_margin.py"
& $py "$s\hits_vs_finish.py" 20261202T031100Z 20261202T051500Z
& $py "$s\hit_effect.py"
& $py "$s\loop_hit_zones.py"
& $py "$s\stall_hit_by_mark.py" 20261202
& $py "$s\stall_vs_nostall.py" 20261202
& $py "$s\reg_evidence.py"
& $py "$s\reg_ended.py"
& $py "$s\stall_windows.py"
& $py "$s\stall_timing.py"
& $py "$s\catchup_stats.py" 0.5
```

Harness note, heavy scripts (see "Known differences and limits" before relying on their totals):

```powershell
& $py "$s\advisor_replay.py" 20261202 check    # also crashes, table, partition, jumps, all
& $py "$s\evade_fallback.py" 20261202
New-Item -ItemType Directory -Force "$s\out" | Out-Null
& $py "$s\ferry_chains.py" 20261202 > "$s\out\ferry_chains.txt"
& $py "$s\ferry_chain_summary.py" "$s\out\ferry_chains.txt"
& $py "$s\ferry_replay_new.py" 20261202T042619Z 76.5 78.9
```

Harness note, later runs (the first five replay the advisor over every run and take about 4 minutes each; the JSON
files are written to `out`, which these scripts do not create):

```powershell
New-Item -ItemType Directory -Force "$s\out" | Out-Null
& $py "$s\jump_sites.py" 20261202 "$s\out\jump_sites.json"
& $py "$s\lastresort_len.py" 20261202 "$s\out\lastresort_len.json"
& $py "$s\clip_study.py" 20261202 "$s\out\clip_study.json"
& $py "$s\margin_cost.py" 20261202 0.10 "$s\out\margin_cost.json"
& $py "$s\boarding_scene.py" 20261202 "$s\out\boarding.json"
& $py "$s\boarding_scene_summary.py" "$s\out\boarding.json"
& $py "$s\page_diagnostics_stalls.py"
& $py "$s\stall_bursts.py"
& $py "$s\stall_start.py"
& $py "$s\stall_situation.py"
& $py "$s\page_diagnostics_check.py"      # a local page in a headless browser, never the game
```

## Reproduction checks

Made on 2 Dec 2026 with 643 captures and 645 rows in `evaluation.csv` (newest run `20261202T050111Z`), from another
working directory, one script at a time. "Same" means every quoted number was printed unchanged. A second pass ran
the owner-note and light-script command blocks of this file as written and printed the same text again.

| Script | Quoted in the notes | Result |
|---|---|---|
| `lead_times.py` | 60 runs, 1,497 episodes, 863 at 420+ km/h, 321 / 0.577 s, 469 / 0.956 s, 644 of 680 | same |
| `rival_margin.py` | 512 drafting exits, 227 long rivals, median 0.268 s, short objects 0.114 s | same |
| `rival_pred_noise.py` | 3,228 looks; 872 at 0.3-0.6 s: p99 0.043 s, max 0.057 s; 2.4 % over 0.05 s | same |
| `lead_times.py` arm B | 23 drafting strips, median 0.472 s | same |
| `rival_margin.py` arm B | 18 long-rival exits, median 0.168 s (0.157-0.200) | same |
| `layout_fraction.py` | 238 of 775 (30.7 %) against 0.2 %; 44.9 % against 1.7 %; 67.4 % against 7.0 % | same |
| `layout_lanes.py` | 119 pairs, 41 same lane (34.5 %); 77 of 223 at 1 km; 95 of 262 (36.3 %) at 2 km | same |
| `tally.py` | Batch table; 21 finish times; finishes per five: 4, 1, 2, 3, 3, 3, 1, 1 | same |
| `loop_timing.py` | Median 0.119 s per ten; p95 0.128-0.130 s; stalls per run 0.50, 0.50, 0.30, 0.40 | same |
| `finish_margin.py` | Charge empty at 1,477-1,478 km; coast 4.3-8.2 s; 8.0-9.6 % at 1,400 km | same |
| `hits_vs_finish.py` | 9/9, 7/12, 1/13, 1/6 finished; 8 of 22; 2 of 18; means 135.43 s and 140.05 s | same |
| `hit_effect.py` | 56 hits; speed 434 -> 336 km/h (57-370); chain 15 -> 0; final-stretch speeds | same |
| `loop_hit_zones.py` | 56 hits in 31 of 40 runs; stage table | same |
| `stall_hit_by_mark.py` | 22 stalls in 21 runs; 7, 14 and 1 by mark; 10 of 14 hit at 120 s | same |
| `stall_vs_nostall.py` | 9 of 13 runs with a stall hit, 2 of 37 without; control windows 4, 4, 0, 1, 3, 0 | same |
| `reg_evidence.py` | 21 finished and 15 ended with events; 14 and 11 without; 36 pairs, median 0.019 s | same |
| `reg_ended.py` | Per-run table behind the 15 and 14 | same, counted |
| `ferry_replay_new.py` | `042619Z`: jump at 78.03 s, boat window 0.23-0.61 s, crate window 0.55-0.77 s | same |
| `stall_windows.py` | 51 of 51 five-request bursts stalled, 0 of 207 with three | 54 of 55, 0 of 219 |
| `stall_timing.py` | 0.55-0.83 s, median 0.65 s | same range and median |
| `catchup_stats.py` | 0.37 s further on; scroll 56 px against about 24 | 0.37 s; 57 px against about 22 |

The last three rows are the earlier sample that the harness note marks as not re-run; the capture set has grown since.

A later check, with 669 captures and 671 rows in `evaluation.csv` (87 runs of 2 Dec), ran the scripts whose output the
runs of the interleaved arms had changed:

- `reg_evidence.py` printed 29 finished and 24 ended runs with config and events requests, 17 ended and 17
  harness-closed runs without, and 53 pairs with a median of 0.019 s (maximum 0.124 s); its 87 runs match the 87 rows
  of 2 Dec in `evaluation.csv`. These are the figures of "Registration of runs" in the harness note.
- `tally.py` printed 47 `heuristic` runs since 03:11, 18 of them finished (best 134.95 s, mean 138.23 s). They are
  the 35 plain runs of the loop (15 finished, best 134.95 s, mean 137.75 s, as in the note) and 12 later ones: 8 of
  arm A (3 finished) and 4 of the setback-stop checks (none). Its other arm rows: `+trail-rival0.05` 5 runs, 3
  finished (best 135.60 s); `+ground-long34` 6 runs, 5 finished (best 135.02 s); `+jump-lead0.10` 6 runs, none
  finished; `+vault-strips0.1` 2 runs, none finished. The "vault" column is `vault_attempts` from
  `driving-metrics.csv`, not the number of vaults the advisor started.
- `page_diagnostics_stalls.py` printed 26 runs with a page record and 19 stalls, 5 of them with an overlapping long
  task and 14 without, and no long task of 0.3 s or more in a run without a stall (see "Later runs with page
  diagnostics" in the harness note).

A third check, on the same 669 captures and 671 rows, ran the scripts of "For the later runs (arms, stalls, boarding)"
and `evade_fallback.py` over the 87 runs of 2 Dec, from another working directory, one at a time (about 4 minutes for
each of the five replay scripts). The output of the first group is listed above; the rest:

- `evade_fallback.py` as copied printed "last-resort jumps: 2766" and 12 hits, not the note's 24 jumps and 18 hits (see
  the limits below). With `_evade@1572` in place of `_evade@1554` in its line 39 it printed 32 jumps and 23 hits over
  the 87 runs, and for the stems up to `050111Z` (the first 61 runs) exactly the note's 24 jumps and 18 hits: by lead
  2/1, 17/12, 4/4 and 1/1, by length 8 jumps and 4 hits for 30 px or more and 16 and 14 below (rival cars 7 and 6,
  short barriers 7 and 6, other 2 and 2). The 8 jumps of 30 px or more are the 8 that `lastresort_len.py` lists for
  those stems.
- `stall_situation.py` printed 22 stalls: the note's 7 at about 60 s (median 0.65 s, largest 0.68 s, none followed by a
  hit within 0.8 s) and 14 at about 120 s (median 0.67 s, largest 0.72 s, 10 followed by a hit within 0.8 s), and one
  later stall at 119.42 s (`101239Z`, no hit). The note's other stall (1.57 s at 1,251 km) follows no events request
  and is not selected.
- `stall_bursts.py` found 9 runs with a burst of 5 requests at 60 s, 7 of them with a stall: the same 7 runs as the
  stalls at about 60 s above.
- `boarding_scene.py` found 10 runs with a hit from 0.5 s before to 1.6 s after the boat's edge: the note's 8 (6 of
  them in the loop) and 2 later ones.

## Known differences and limits

- Not every heavy script was run over all runs. `advisor_replay.py`, `ferry_chains.py` and `ferry_chain_summary.py` were
  compiled and run on an empty selection to check the paths and imports only. Of `ferry_replay_new.py` one real replay
  was made (`042619Z`, see the checks). The totals they support (replay check, "By the rule that was acting", "Jumps",
  "Lane changes", the first-jump table of "Calais boarding", "901-903 km") are not reproduced from this folder.
  `evade_fallback.py` and the scripts of "For the later runs" were run over all 87 runs (see the third check).
- Call-site labels: the replay scripts print `name@N` from the harness `strategy.py` as it is now, and the labels move
  when that file is edited. The notes use the labels of the file as it was when the first 61 runs were replayed. Opt-in
  options added after that moved the sites by 16 lines above the two lines of the `ground_long_px` rule (lines 1569-1570
  of `strategy.py`) and by 18 lines below them. The sites that the notes and the later scripts name:

  | In the notes | Now | What the key does |
  |---|---|---|
  | `_evade@1538` | `_evade@1554` | Ordinary jump: no lane is free, one jump clears the obstacle |
  | `_evade@1550` | `_evade@1566` | Lane change into a lane in which to jump what comes next |
  | `_evade@1554` | `_evade@1572` | Last resort: be in the air as the obstacle arrives |
  | `_chain_jump@1564` | `_chain_jump@1582` | Jump the first cone of a chain, to land as soon as it has passed |
  | `_jump_after_strip@1636` | `_jump_after_strip@1654` | Jump the obstacle after a strip at the last safe moment |
  | `_landing_jump@1727` | `_landing_jump@1745` | Next jump in the air, timed for the cone coming next |

  The other sites of the notes (`_decide`, `_follow`, `_cross`, `_air_steer`) were not mapped. `_evade@1554` now names
  the ordinary jump, not the last-resort one, so a script that reads the old label picks up the wrong jumps.
- `evade_fallback.py` picks the last-resort jumps by the label `_evade@1554` (line 39 and the docstring). As copied,
  with the harness `strategy.py` as it is now, it printed "runs scanned: 87  last-resort jumps: 2766" and 12 hits. The
  file here is as it was copied; the third check used a scratch copy with `_evade@1572` in line 39.
- `lastresort_len.py` and `evade_fallback.py` measure the length differently: the first takes the tracker's length of
  the object in the car's lane, the second the first obstacle of that lane in the look (`len px`). They differ for 6 of
  the 32 last-resort jumps: `022910Z` at 121.48 s (28 and 6 px), `023138Z` at 59.40 s (28 and 6), `032136Z` at 118.83 s
  (29 and 6) and 120.42 s (28 and 6), `044502Z` at 78.82 s (22 and 5) and `100246Z` at 78.97 s (22 and 5). None is 30 px
  or more in either column, so both give the same 11 jumps of 30 px or more (8 in the first 61 runs). The note's length
  table follows `evade_fallback.py`.
- `ferry_chain_summary.py` strips the `@N` from the call chains and groups by function name; only a heading it prints
  reads `_evade@1554`. The docstring of `margin_cost.py` describes the option `jump_lead_margin_s`, which was removed
  from the harness again; the script works out the key times itself from calls of `_jump_after_strip`.
- `boarding_scene.py` takes the car's air state from a model (airborne from 0.14 s to 0.57 s after a recorded jump key),
  so `boat:air` is not a measurement. `stall_situation.py` selects only the stalls that follow an `/api/events`
  request: 21 of the note's 22 stalls and one later one.
- Replay selection: `advisor_replay.py` takes a stem prefix and has no upper bound. The harness note's totals are for
  56 runs (`014846Z` to `044744Z`), and for 52 runs (to `043718Z`) in the case of the 4,074 lane changes. The prefix
  `20261202` replays all 61 runs, so its totals are larger. An exact reproduction needs an upper stem bound that the
  script does not have.
- Moving selections: `lead_times.py`, `rival_margin.py` and `rival_pred_noise.py` take every run from stem
  `20261130T044536Z` on that passed 1,300 km (60 on the day of the checks), `tally.py` every run since
  2026-12-02T03:11 and the prefix scripts every run of 2 Dec. Runs recorded later change their output. Pass stems or a
  prefix to pin a selection.
- `hit_effect.py` prints the charge shortfall 1 s after 35 isolated hits (median +0.12, quartiles -3.29 to +0.58). The
  note's figure (16 hits, median -2.9, quartiles -4.0 to -1.4) is not printed. It follows from the per-hit lines if
  those with a drain between -2.4 and -0.8 %/s and a run time outside 70.6-89.0 s are kept (the Calais stop and the
  ferry). That filter was inferred from the result and is not in the script.
- `hits_vs_finish.py` prints the table, the 8 of 22 and the 2 finishers. The means 135.43 s (9 runs) and 140.05 s
  (7 runs) behind "about 4.6 s" are not printed; they follow from its per-run lines.
- `finish_margin.py`: the finishers had 8.0, 9.6 and 9.6 % at 1,400 km. Of the other seven runs, six had 0.0-4.0 %; the
  seventh (`021049Z`) ended at 1,392 km and has no reading at 1,400 km.
- `stall_windows.py`, `stall_timing.py` and `catchup_stats.py` read all captures now stored, which are more than the
  earlier sample behind the note. Counts differ as listed above; the stall length range and median agree.
- `ferry_replay_new.py` names `ferry_replay.py` in its docstring, the older name of the same script.
  `ferry_chain_summary.py` needs the redirected output of `ferry_chains.py` as its argument.
- `layout_compare.py` finds the owner's CSV files at `..\..\owner-finish-runs-2026-11-30` relative to this folder, so
  the two evidence folders must stay side by side.

## Numbers without a script

- "All runs on record" (671 rows by outcome and day at the latest check; a live campaign appends rows):

  ```powershell
  $rows = Import-Csv C:\github\private-ai-engine\RacingAdvisor\logs\evaluation.csv
  $rows | Group-Object outcome
  $rows | Group-Object { $_.timestamp.Substring(0,10) }
  ```

- "Run verified and saved." 40 of the 41 ended runs: `Select-String -SimpleMatch 'Run verified and saved.'` over
  `logs\campaign-finish-20261202T020919.log` (7), `logs\campaign-finish-20261202T031059.log` (20),
  `logs\arm-trail-rival-20261202T040930.log` (2), `logs\arms-interleaved-20261202T095436.log` (6) and
  `logs\arms-interleaved-20261202T110004.log` (5). The earlier check of this file counted the first three logs only,
  29 of 29 ended runs at that time.
- The panel text of the 41 ended and the 29 finished runs: the `result_text` field of `hud[]` in each telemetry JSON.
  Every ended run shows "Verifying..." there; the finished runs have no text.
- Fisher exact p-values, the power estimate and the "Candidate changes" figures are worked out from counts in the
  tables; no script is included.
- Advisor drafting time per run (median 16.9 s, 14.6-18.3 s over the 21 finished runs among the first 61): no kept
  script produced it. The rule is to add up, per run, the HUD run-time steps of 0 to 0.6 s whose earlier sample has
  `drafting` set. A throwaway check of that rule on 2 Dec 2026 gave min 14.6, quartiles 15.7 and 17.8
  (`statistics.quantiles`), median 16.9, max 18.3 and mean 16.7 s; over the 57 runs past 1,300 km the median was
  16.7 s (14.3-21.6 s). `tally.py` prints another figure: the mean drafting time of the `heuristic` runs from
  `driving-metrics.csv`: 16.9 s when it covered the 35 runs of the loop, 16.6 s over the 47 it covers now.
- The tables of the interleaved arms (runs, finishes, hits per run, strips picked up, strip capture, charge gained) and
  of the setback-stop checks: counts and means from `evaluation.csv` and `driving-metrics.csv` by time window, and the
  distance and time of each stop from the telemetry. They were throwaway checks; `tally.py` prints the per-arm counts
  and finish times.
- The stall figures that `page_diagnostics_stalls.py` does not print: the split into 12 stalls under 1 s and 7 of
  1.29-2.45 s, the 23,773 looks and 23,747 steps, the HUD clock advance during and after a stalled step, and the shares
  of stalls followed by a hit within a second or with a key within 0.25 s. Also throwaway checks.
- The owner's side of the timing table, his drafting time per run, the VAULTED count and the vault figures ("Vaults in
  the owner's runs": 28 popups in 181 jumps, the classes by what was beside the car, the onset after the jump key and
  the passes) come from the video recording, which is not in the repository. So do `keys_run*.csv`,
  `episodes_run*.csv` and `timing_table.json` in the owner folder, and the scripts that made them are not included.

## Not included

One-off probes and scratch scripts of the same analysis, earlier versions of scripts that are here (such as the older
`ferry_replay.py`), the scripts that read the owner's video recording, and every script whose link to a quoted number
could not be established.
