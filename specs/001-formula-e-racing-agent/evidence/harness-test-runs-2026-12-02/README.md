# Harness test runs, 2 Dec 2026: finishes, hits and where the hits are

Live runs of the game played by the advisor in `C:\github\llm-evaluation-harness`, a separate git repository in which
only `README.md` is tracked (the code, tests and logs are untracked, and nothing from this work is committed), not by
the controller in this repository. The advisor has since moved, with its code, tests and logs, to
[RacingAdvisor](../../../../RacingAdvisor/README.md) in this repository. The owner asked for the runs to go on to the
end instead of closing the window before the game registers the result. The setup Endurance, Low drag, Agile was
checked before every batch of runs. The owner's three finishing runs, the key timings learnt from them, the vaults and
the comparison with the advisor are in [owner-finish-runs-2026-11-30](../owner-finish-runs-2026-11-30/README.md).

## In short

- 87 runs on 2 Dec: 29 finished, 41 ended short of the line with the charge at 0.0 % (30 of them at 1,475-1,479 km, 4
  at 1,374-1,429 km, 1 at 1,357 km and 6 at 1,162-1,197 km) and 17 were closed by the harness. The 40-run loop alone:
  18 finished, 22 ended. The best finish is 134.95 s, 0.32 s slower than the owner's best on the leaderboard (134.63 s,
  seen in his recording); none of the 29 finishes beat it.
- In the loop, finishing follows the number of hits (drops of the spare-hit counter): 9 of 9 runs with no hit
  finished, 7 of 12 with one hit, 1 of 13 with two and 1 of 6 with three or more. One hit costs about 4.6 s.
- The hits are not spread evenly. Of the 56 hits in the loop, 19 fall between boarding the Calais ferry and leaving
  Dover (77.9-96 s), 15 at 114-123 s, 8 in the last 3 km and 5 at 901-903 km.
- The last-resort jump in `_evade` (no lane free, no timely jump) was followed by a hit in 18 of 24 cases. At the
  Calais boat all 5 runs whose first jump was a last-resort jump were hit.
- A stall of the look loop at about 120 s, which coincides with a burst of page requests, came before a hit in 9 of
  13 runs, against 2 of 37 runs without one. That relation did not repeat in 26 later runs recorded with page
  diagnostics, where all 19 stalls coincide with a gap of 0.3 s or more between the page's animation frames. The cause
  is not established.
- Opt-in changes to the advisor were tried live (defaults unchanged; see "Interleaved arms and setback stops"):
  `+trail-rival0.05` (5 runs), `--ground-long-px 34` (5 finishes in 6 runs against 3 in 8 for the plain advisor of the
  same morning, two-sided p = 0.138, not shown to help) and a jump-lead margin (0 of 6 finished, strip capture 71 %
  against 98.5 %; rolled back). Nothing has been shown to beat the plain advisor, which finished 3 of 8 in that
  morning against 15 of 35 in the loop (p = 1.0).
- The harness closes the browser at 133 s of HUD run time by default, as the owner asked, and on request at the first
  hit, missed strip or amber strip warning ("clipped it"). The loop and the arms A and B ran before the 133 s stop
  existed; every finish so far took 134.95 s or longer, so with the stop on, each of those 29 runs would have been
  closed before the line. The stop has not fired in a live run.
- The owner's three runs show 28 "VAULTED +0.2%" labels in 181 jumps: 15 of the 34 jumps with a rival car in the next
  lane, 0 of the 27 with one two lanes away. The advisor has no vault event in any of the 669 saved runs, and a relaxed
  guard meant to allow more vaults found none, offline or in 2 live runs. Details are in the owner-runs note.

## Data and conventions

- Records are in the harness repository: `logs\evaluation.csv` (one row per run), `logs\telemetry\<start>.json` (HUD
  readings, key events, requests) and `.npz` (the 256x96 capture, lane and scroll at every look). A stem is the start
  time in UTC: `021049Z` is 02:10:49 on 2 Dec.
- The sections from "Finishing and hits" to "The last-resort jump" use the runs of 2 Dec recorded up to the end of
  the 40-run loop (05:04 UTC): the 40 loop runs and, in places, all 61 runs of the day to that point. The 26 runs after
  it (the arms A to C and the setback-stop checks) are in "2 Dec by batch", "Interleaved arms and setback stops", "The
  stall at about 120 s" and "Registration of runs" only.
- The scripts that produced the numbers for the first 61 runs (offline replay of the advisor, hit classification, zone
  counts, stalls, layout) are in the [scripts](scripts/README.md) folder next to this note, which lists what they do
  not cover. The folder also holds the stall diagnostics and the offline studies of jumps, strips and the boarding
  scene over all 87 runs of the later sections. The arm tables and the other counts for the later runs came from
  throwaway scripts that are not included; the scripts note gives the commands for the counts that a one-line command
  reproduces.
- Time is HUD run time in seconds. The HUD updates every 0.25 s. A hit is dated at the first look that shows the drop
  of `spare_hits`, so the real hit is up to about 0.12 s earlier. Lanes are 0 (top) to 2; the owner's are 1 to 3.
- Telemetry records a `canvas_height` of 470, the final layout; during a run the canvas is 400 px.
- "Replay" means the advisor's decisions re-run offline over the stored captures, to label which rule sent each key.
  Against the recorded keys of 56 runs (014846Z-044744Z, every run of 2 Dec but the last five): MOVE UP 2,482 keys,
  97.2 % at the same look and 98.5 % within one look; MOVE DOWN 2,462, 98.5 % and 99.4 %; JUMP 3,868, 99.9 % and
  100 %. The replay emitted 8,758 keys for the 8,812 recorded.
- A call site `name@N` is line N of the harness `strategy.py` that returned the key, as the file was when the first 61
  runs were replayed. Opt-in edits made later moved the lines; the [scripts note](scripts/README.md) maps the `_evade`,
  `_chain_jump`, `_jump_after_strip` and `_landing_jump` sites. `a<b` means `a` was called by `b`.

## Results

### All runs on record

`logs\evaluation.csv` has 671 rows. 584 are from 28-30 Nov and none of them finished. Rows by day: 28 Nov 197, 29 Nov
304, 30 Nov 83, 2 Dec 87.

| Outcome | Rows | On 2 Dec |
|---|---|---|
| stopped | 506 | 3 |
| hit | 74 | 8 |
| ended | 43 | 41 |
| finished | 29 | 29 |
| missed-strip | 16 | 4 |
| strip-warning | 2 | 2 |
| error | 1 | 0 |
| Total | 671 | 87 |

`stopped`: the harness closed the browser (`--stop-before-end`: no spare hit left, charge 3 % or less, or within 60 km
of the line), so the game showed no result. `hit`, `missed-strip` and `strip-warning`: closed at the first hit (a drop
of the spare-hit counter), the first missed strip (the strip chain fell: a jump, or a strip passed without a pickup) or
the first amber strip warning over the car (`--stop-on-hit`, `--stop-on-missed-strip`, `--stop-on-strip-warning`).
`ended`: the game showed a result with the car short of the line. `finished`: the car reached 1,480 km (the HUD
distance reached the route length). The outcome `hard-stop` (the 133 s stop) has not occurred. All 41 ended runs of 2
Dec had a charge of 0.0 % at the last HUD reading: 30 stopped at 1,475-1,479 km, 4 at 1,374-1,429 km, 1 at 1,357 km
and 6 (the jump-lead arm below) at 1,162-1,197 km.

### 2 Dec by batch

| Batch | Starts (UTC) | Runs | Finished | Ended | Best | Mean of finishes |
|---|---|---|---|---|---|---|
| Earlier, closed by the harness | 01:48-02:09 | 11 | 0 | 0 | | |
| First campaign, unchanged advisor | 02:10-02:34 | 10 | 3 | 7 | 135.65 s | 137.95 s |
| Loop, `heuristic` | 03:11-05:01 | 35 | 15 | 20 | 134.95 s | 137.75 s |
| Loop arm B, `heuristic+trail-rival0.05` | 04:09-04:20 | 5 | 3 | 2 | 135.60 s | 137.37 s |
| Interleaved arm A, `heuristic` | 09:55-10:32 | 8 | 3 | 5 | 137.87 s | 140.62 s |
| Interleaved arm B, `heuristic+ground-long34` | 10:09-10:23 | 6 | 5 | 1 | 135.02 s | 137.07 s |
| Interleaved arm C, `heuristic+jump-lead0.10` | 10:36-11:07 | 6 | 0 | 6 | | |
| Setback-stop checks | 12:02-13:03 | 6 | 0 | 0 | | |

The 11 earlier runs ended with a hit (4), a missed strip (4) or a stop (3). `heuristic` is `--tuned-heuristic`. Loop
arm B adds `--trail-rival-margin-s 0.05` and ran as runs 21-25 of the 40-run loop; the `heuristic` row leaves them
out. "Arm B" without "interleaved" means this one, here and in the scripts folder. The 6 setback-stop checks were
closed by the harness at the first hit (4 runs) or the first strip warning (2 runs).

- Finishes per batch of five runs of the loop, in order: 4, 1, 2, 3, 3 (arm B), 3, 1, 1. The last 10 runs finished
  2 times, the first 30 finished 16 times (Fisher exact, one-sided p = 0.069, two-sided 0.082): not distinguishable
  from chance.
- Pace of the look loop: the median step between looks is 0.119 s in every group of ten runs of the loop (95th
  percentile 0.128-0.130 s), and the average number of pauses over 0.4 s per run in the four groups was 0.50, 0.50,
  0.30 and 0.40. There is no sign that later runs were slowed by load on the machine.
- In the first campaign the three finishers' charge ran out at 1,477-1,478 km and they coasted to the line for
  4.3-8.2 s. At 1,400 km they had 8.0-9.6 % charge and the other seven runs 0-4 %.
- Finish times of those first 21 finishes without a hit (10 runs): 134.95, 134.97, 135.02, 135.56, 135.59, 135.60,
  135.65, 135.66, 135.71, 135.82 s. With hits (11 runs): 138.02, 138.22, 138.69, 138.78, 139.08, 140.07, 140.14,
  140.17, 140.42, 140.84, 143.24 s.

### Interleaved arms and setback stops

Later on 2 Dec the harness script `tmp\arms-interleaved.ps1` played batches of up to five runs in the order A B B A C
(the plan had 14 batches), each with the 10 s result dwell and the page diagnostics on. Arm A is the plain
`heuristic`. Arm B adds `--ground-long-px 34`: with no way round an obstacle 34 px or longer, stay on the ground
instead of making the last-resort jump (the Calais boat is 37-38 px, rival cars 26-29 px). Arm C added
`--jump-lead-margin-s 0.10`: send the jump over an obstacle that follows a strip 0.10 s earlier, aimed at the barrier
hits at 901 km (removed since).

- Two batches stopped early because the game's "Start your run" button stayed hidden for 60 s and the process exited:
  the second batch (arm B) after 1 run and the fourth (arm A) after 3. That is why the arms have 8, 6 and 6 runs.
- The loop was stopped after the first run of C and restarted from batch 5 with the 133 s hard stop; the second log
  played the other 5 runs of C. The hard stop was therefore not on for arms A and B or for the first run of C. The
  logs are `logs\arms-interleaved-20261202T095436.log` and `...T110004.log`.

| Arm | Runs | Finished | Best | Mean of finishes | Hits per run | Strips picked up | Strip capture |
|---|---|---|---|---|---|---|---|
| A, plain | 8 | 3 | 137.87 s | 140.62 s | 2.25 | 34.25 | 98.5 % |
| B, `+ground-long34` | 6 | 5 | 135.02 s | 137.07 s | 0.83 | 35.67 | 98.6 % |
| C, `+jump-lead0.10` | 6 | 0 | | | 0.00 | 13.67 | 71.2 % |

Hits, strips and capture are means per run from `logs\driving-metrics.csv`. Strips passed are the strips that reached
the car in any lane, counted from the capture, so the capture is approximate.

- A against B: 3 of 8 against 5 of 6 finished (Fisher exact, two-sided p = 0.138). It is not shown that
  `--ground-long-px 34` helps. B had fewer hits per run (0.83 against 2.25), which was not tested. It stays opt-in.
- C: all 6 runs ended with the battery empty at 1,162-1,197 km, 72.73-80.05 s into the run (the panel read "BATTERY
  EMPTY IN CALAIS" 4 times and "BATTERY EMPTY IN REIMS TO CALAIS" twice, then "Run verified and saved."). They had no
  hit but a strip capture of 60.0-81.0 % and 20-31 points of charge gained (mean 24.2), against 130.5 for A and 131.7
  for B. Finishes B against C 5 of 6 against 0 of 6 (p = 0.015); A against C 3 of 8 against 0 of 6 (p = 0.209). The
  change was rolled back: its parameter, flag and tests are gone from the harness, and the files as they were are in
  the harness `tmp\` folder as `*.bak-pre-rollback-jump-lead`. Why it lost strips was not established. An offline
  check over the 87 runs (`clip_study.py` and `margin_cost.py` in the scripts folder) shows only this: the default
  advisor's key reached the game a median 0.100 s after the strip's end passed the car's front (1,867 of 1,972 keys
  0.06-0.15 s after), and the margin would have moved the key 0.094 s earlier (median; 0.007-0.220 s over 2,016 jump
  episodes), to about that moment. What a key at that moment does to the strip was not tested.
- The plain runs of A finished 3 of 8, against 15 of 35 for the plain runs of the loop (p = 1.0): the plain advisor
  did not do differently in the morning than in the loop, within what 8 runs can show.
- Setback-stop checks (6 runs, closed by the harness at the first setback): hits at 1,201 km (78.8 s), 1,272 km
  (107.1 s) and 1,313 km (113.68 s) and a strip warning at 1,369 km (116.4 s) with the plain advisor; with
  `--vault-strip-margin-s 0.1` a hit at 1,277 km (111.85 s, strip capture 96.7 %) and a strip warning at 5.23 s. The
  game's RUNS counter read 189 before and after each of the two groups (4 runs, then 2).

## Finishing and hits

The 40-run loop had 56 hits in 31 runs.

| Hits in the run | Runs | Finished |
|---|---|---|
| 0 | 9 | 9 |
| 1 | 12 | 7 |
| 2 | 13 | 1 |
| 3 or more | 6 | 1 |

- Loop finishers with one hit took 138.22-143.24 s (mean 140.05 s, 7 runs); finishers with none took 134.95-135.82 s
  (mean 135.43 s, 9 runs). One hit costs about 4.6 s, and from none to two hits the finish rate falls by 40-50 points
  per hit. This is a reading of the table, not a controlled comparison.
- All 22 ended runs of the loop had at least one hit. 8 of them had none after the Dover recharge (about 1,240 km).
  Only 2 of the 18 finishers had a hit after it, so 14 of the 16 runs with a hit after the recharge ended short.
  Hits before the recharge cost finishes too; how was not examined.
- Effect of a hit, across the 56: the median speed just before is 434 km/h and the lowest speed within the next second
  has a median of 336 km/h (smallest 57, largest 370); the surge chain goes from a median of 15 to 0. One second after
  an isolated hit on the normal road the charge is about 3 points below the straight-line trend of the drain (16 hits,
  median -2.9, quartiles -4.0 to -1.4; the HUD charge is coarse, so this is rough).
- Six of the 8 hits in the final stretch (1,477-1,479 km) came at 101-147 km/h with the battery already empty, the
  others at 405 and 440 km/h.

## Where the hits are

### By stage of the route

The 56 hits of the loop by HUD run time. The limits of the stages are approximate.

| Stage | HUD run time | Hits | Runs hit |
|---|---|---|---|
| Before Calais | under 70.6 s | 8 | 8 |
| Calais crawl (city stop) | 70.6-77.9 s | 0 | 0 |
| Boarding the ferry | 77.9-79.6 s | 6 | 6 |
| Ferry, before the crossing | 79.6-83.7 s | 2 | 2 |
| Ferry crossing | 83.7-89.0 s | 7 | 6 |
| Dover exit | 89-96 s | 4 | 4 |
| Road | 96-114 s | 6 | 3 |
| Road | 114-123 s | 15 | 11 |
| Road | 123-130.8 s | 0 | 0 |
| Final stretch (1,477-1,479 km) | 130.8 s on | 8 | 6 |

- 19 hits (34 %) fall between boarding and the Dover exit, 15 (27 %) at 114-123 s and 8 (14 %) in the final stretch.
  5 of the 8 before Calais are the 901-903 km hotspot below. Three double hits 0.15-0.2 s apart sit in the road stage
  at 96-114 s (100.23 and 100.38 s, 107.15 and 107.35 s, 112.60 and 112.75 s).
- Calais: the km counter crawls from 1,195 to 1,199 km between 70.6 and 78.1 s, then runs from 1,199 to 1,240 km
  between 78.1 and 88.8 s (the ferry); at 88.8 s the charge jumps from 12 % to 69 % (the Dover recharge). What the
  7 hits of the crossing and the 4 of the Dover exit are was not examined.

### By the rule that was acting

Each of the 69 hits in the 56 replayed runs is put in one class, in this order (`advisor_replay.py`, scripts folder):

1. "stall": the hit is 0-0.8 s after a stall ended (a step between looks over 0.4 s).
2. "lane change": a lane key was pressed 0-0.3 s before the hit; this wins over a jump, and the call chain is that of
   the latest such key.
3. "jump landing" or "jump rise": a jump key was pressed 0-1.1 s before the hit; "landing" if the latest one was more
   than 0.3 s before, "rise" if not.
4. "no key near": none of the above.

A class is a timing association, not proof that the key caused the hit.

| Class | Hits | Share | Call sites |
|---|---|---|---|
| jump landing | 29 | 42 % | `_evade@1554` 14, `_landing_jump@1727` 10, `_evade@1538` 4, `_chain_jump@1564` 1 |
| lane change | 16 | 23 % | `_follow@1468` 6, `_decide@1208` 5, `_cross@1494` 2, `_evade@1550` 2, `_decide@1204` 1 |
| stall | 9 | 13 % | |
| no key near | 9 | 13 % | |
| jump rise | 6 | 9 % | `_jump_after_strip@1636` 5, `_landing_jump@1727` 1 |

12 of the 16 lane-change hits and 16 of the 29 jump-landing hits fall in 1,195-1,285 km (with 1 jump-rise hit, 29 of
the 69 hits).

| Call site | Key it sends |
|---|---|
| `_evade@1538` | Jump: no lane is free and one jump clears the obstacle in the car's lane |
| `_evade@1550` | Lane change into a lane in which to jump what comes next |
| `_evade@1554` | Last resort: jump so as to be in the air as the obstacle arrives |
| `_chain_jump@1564` | Jump the first cone of a chain so as to land as soon as it has passed |
| `_jump_after_strip@1636` | Jump the obstacle after a strip at the last safe moment |
| `_landing_jump@1727` | Next jump while in the air, timed for the cone coming next in the car's lane |
| `_decide@1199` | Second key of a crossing through the middle lane to the far edge lane |
| `_decide@1204` | Lane change into a free lane, or one that frees in time |
| `_decide@1208` | First key of a crossing through the middle lane (`_through_middle`) |
| `_follow@1468` | First key of a strip plan, via `_decide@1188` or `1202`, or `_air_steer@1780` in the air |
| `_cross@1494` | Second key of a crossing of the middle lane onto a strip (via `_decide@1088`) |

### Jumps

3,705 jumps at 300 km/h and over in the 56 replayed runs; a crash is a hit 0.3-1.1 s after the key with no stall in
between.

| Call site | Jumps | Crashes |
|---|---|---|
| `_evade@1538` | 1,809 | 5 |
| `_jump_after_strip@1636` | 1,278 | 0 |
| `_landing_jump@1727` | 525 | 11 (2.1 %) |
| `_evade@1554` | 18 | 13 |
| `_chain_jump@1564` | 75 | 1 |
| Total | 3,705 | 30 (0.8 %) |

3 more crashes came after a stall (1 of `_landing_jump@1727`, 2 of `_evade@1554`). The 5 "jump rise" hits of
`_jump_after_strip@1636` are within 0.3 s of its key, so they are not in its crash count. The partition above counts
hits of any speed and per hit; this table counts jumps at 300 km/h and over and per jump, so the counts for one call
site differ a little. In 1,195-1,285 km there were 1,570 jumps and 16 crashes (1.0 %); elsewhere 2,135 jumps and 14
crashes (0.7 %). Selected 20 km stretches, jumps and crashes: 900-920 km 278 and 2; 1,220-1,240 km 208 and 5 (2.4 %);
1,340-1,360 km 39 and 2 (5.1 %); 1,360-1,380 km 273 and 8 (2.9 %, 3 more after a stall).

### Lane changes

4,074 replayed lane changes at 300 km/h and over in 52 runs (014846Z-043718Z), by call chain. "Late" means an object
beside the car in the entered lane clears its rear 0.075 s or more after the key was sent. A crash is a hit within
0.3 s of the key.

| Call chain | Lane changes | Late | Crashes | Late and crashed |
|---|---|---|---|---|
| `_decide@1204` | 1,342 | 0 | 0 | 0 |
| `_follow@1468<_decide@1202` | 989 | 90 | 4 | 0 |
| `_decide@1208` | 661 | 62 | 5 | 4 |
| `_follow@1468<_decide@1188` | 359 | 0 | 2 | 0 |
| `_decide@1199` | 253 | 0 | 0 | 0 |
| `_cross@1494<_decide@1088` | 228 | 8 | 2 | 0 |
| `_follow@1468<_air_steer@1780<_decide@1095` | 97 | 50 | 0 | 0 |
| 7 other chains | 145 | 2 | 1 | 0 |
| Total | 4,074 | 212 | 14 | 4 |

By the time the object beside the entered lane clears the car's rear after the key (negative: it had already cleared,
by up to 0.2 s):

| Clearance after the key | Lane changes | Crashes |
|---|---|---|
| nothing beside the entered lane | 2,471 | 4 (0.2 %) |
| under 0 s | 149 | 1 (0.7 %) |
| 0-0.025 s | 367 | 0 |
| 0.025-0.05 s | 358 | 0 |
| 0.05-0.075 s | 517 | 5 (1.0 %) |
| 0.075-0.10 s | 159 | 4 (2.5 %) |
| 0.10-0.15 s | 14 | 0 |
| 0.15 s or more | 39 | 0 |

- The advisor accepts about 1-2.5 % risk for such a lane change on purpose; the calibration comment at `strategy.py`
  590-598 measures from when the key reached the game, about 0.04 s (`input_latency_s`) after the key was sent, so its
  bins sit that much later than the ones here.
- `_decide@1208` stands out: 4 of its 62 late entries crashed (6.5 %), against 1 of its 599 others (0.17 %); Fisher
  exact p = 0.0003. It was picked out after looking at every chain, so it is a lead, not proof.

## Calais boarding

Boarding the ferry (HUD about 77.9-79.6 s) had 8 hits in 60 runs of 2 Dec, 6 of them in the loop.

- The boat is 38 px long (a window of about 0.385 s at the car) and spawns in the player's own lane. It is first seen
  at about 77.3 s, about 0.95 s before its edge reaches the car at about 78.26 s. A 9 px crate follows about 0.3 s
  behind it. Cones and barriers of 6-10 px sit in the other lanes. The advisor plans no jump for the boat: its length
  is over `max_jump_length_px` (18), so `_short()` is false and only the last-resort jump is left.
- The first jump in the boarding, and whether the run was hit there:

| First jump | Runs | Hit |
|---|---|---|
| early (up to 77.9 s) by `_evade` | 7 | 1 |
| early by `_jump_after_strip` | 22 | 2 |
| early by `_landing_jump` | 9 | 0 |
| late (after 77.9 s) by `_evade` | 5 | 4 |
| none before 78.3 s | 17 | 1 |

- The 4 late `_evade` jumps that hit were last-resort jumps (`_evade@1554`) at 78.03-78.07 s, with hits at
  78.58-78.62 s (`021317Z`, `021828Z`, `042619Z`, `045053Z`); the fifth (`023420Z`, `_evade@1538` at 77.98 s) was not
  hit. The run with no jump before 78.3 s that was hit (`044502Z`, hit at 79.25 s) jumped last-resort at 78.82 s. So
  all 5 runs whose first boarding jump was `_evade@1554` were hit.
- Early jump 3 hits in 38 runs, any other 5 in 22: Fisher exact one-sided p = 0.110, two-sided 0.129, not significant.
- The advisor's good early jumps come at 77.42-77.67 s, 0.75-0.95 s ahead of the boat edge. They are mostly accidental,
  from `_jump_after_strip`: a strip lies before the boat at the same position in every run.
- In the replay of `042619Z` the last-resort jump left at 78.03 s, when the boat window was 0.23-0.61 s and the crate
  window 0.55-0.77 s from the car. The hit showed at 78.58 s, as the crate window began, which fits a landing on the
  crate. This is one run; the physics are not established.
- Lane keys right after an early jump: five DOWN keys at 78.72-78.73 s gave 3 hits, all three through-the-middle first
  keys (`_decide@1208`; `032136Z`, `041500Z`, `042012Z`, hits at 78.78-78.80 s). The other two (`021049Z` by
  `_decide@1204`, `034033Z` by `_follow@1468<_decide@1202`) were not hit; seven DOWN keys at 78.80-78.88 s had no hit.
  In `041500Z` the window of the object in lane 1 was -0.13 to 0.08 s when the key was sent.
- The owner's keys around the boarding (HUD s, lanes 1 to 3, with the confidence of the reading), from the
  `keys_run*.csv` files next to this one:
  - Run A: Down and Down at 76.53 (1->2->3, high); Up 77.33 (3->2, high); Space 77.60 (high); Up 78.20 (2->1, medium);
    Down 79.20 (1->2, medium); Down 79.40 (2->3, low).
  - Run B: Up 77.07 (2->1, high); Space 77.60 (high; jump not confirmed without a shadow cue); Down 78.03 (1->2, low);
    Down 78.40 (2->3, low).
  - Run C: Up 77.27 (3->2, high); Space 77.55 (high); Space 78.35 (medium; a second jump).

  His first jump comes 0.66-0.71 s before the boat edge (78.26 s) and is followed by lane changes (A, B) or a second
  jump (C). It lands at about 78.1 s, before the edge, and the second jump of C at 78.35 s spans the boat window. His
  reasoning and the physics of the boat are not established.

## 901-903 km

Five hits in five of the 40 loop runs at HUD 56.8-59.9 s: `034033Z` at 56.78 s, `034822Z` 56.87 s, `044744Z` 56.87 s,
`040138Z` 59.27 s and `050111Z` 59.85 s, at 428-431 km/h.

- The field is dense: barriers of 6-7 px about 40 px (0.2 s) apart in lanes 1 and 2, beside a 28 px rival car in lane 0
  (or lane 2).
- `_landing_jump@1727` and `_jump_after_strip@1636` fire only 0.08-0.19 s before the next barrier. The key reaches the
  game 0.04-0.16 s after it is sent and the rise takes 0.10 s, so the jump is too late. In `050111Z` `_evade@1554`
  jumped over a 28 px car, which cannot be cleared.
- The km counter advances about 0.8 km per second of run time here (the scroll is still about 190 px/s), so the stretch
  lasts about 3 s. The 7 stalls at the 60 s mark were followed by no hit, so these hits are not stall-related.
- The cause beyond "a late jump in a dense field" was not examined.

## The last-resort jump

`_evade@1554` in all 61 runs, all speeds; a hit is a drop of `spare_hits` within 1.2 s of the key. 24 jumps, 18
followed by a hit (75 %).

| Lead to the nearest object | Jumps | Hit |
|---|---|---|
| under 0.15 s | 2 | 1 |
| 0.15-0.25 s | 17 | 12 |
| 0.25-0.35 s | 4 | 4 |
| 0.35 s or more | 1 | 1 |

| Length of the object | Jumps | Hit |
|---|---|---|
| 30 px or more (37-38 px; the boat in 6 of the 8) | 8 | 4 |
| under 30 px | 16 | 14 |
| of which rival cars, 26-29 px | 7 | 6 |
| of which short barriers, 4-6 px | 7 | 6 |
| of which other | 2 | 2 |

There is no counterfactual: staying in the lane might have fared no better. A rival car cannot be jumped at all. The
other two jumps of 30 px or more (`034822Z` at 80.05 s, `050111Z` at 81.62 s) are 37-38 px objects that were not
identified.

## The stall at about 120 s

A stall is a step between looks over 0.4 s. The 61 recordings of 2 Dec have 22 stalls in 21 runs:

| Where | Stalls | Median | Followed by a hit within 0.8 s |
|---|---|---|---|
| about 60 s (901-903 km) | 7 | 0.65 s (largest 0.68 s) | 0 |
| about 120 s (1,331-1,372 km) | 14 | 0.67 s (largest 0.72 s) | 10 (71 %) |
| other (1,251 km) | 1 | 1.57 s | |

- With a stall at 114-124 s: 13 runs reached 127 s and 9 of them (69 %) had a hit between 118.5 and 122.5 s (13 hits
  in all). Without one: 37 runs, 2 (5.4 %). In the same 37 runs the other 4 s windows had hits in 4 (58.5-62.5 s), 4
  (88-92 s), 0 (98-102 s), 1 (108-112 s), 3 (114-118 s) and 0 (123-127 s).
- The page makes a burst of requests about 60 s and about 120 s into a run; some bursts also fetch `/api/events` and
  `/api/leaderboard`. An earlier sample, not re-run for this note: 51 of 51 bursts with five requests stalled the loop
  (0.55-0.83 s, median 0.65 s), against 0 of 207 with three, and the next look found the world about 0.37 s of game
  time further on (median scroll 56 px against about 24).
- Whether the page or the harness causes the stall is not established by these 61 runs, and no change has been tested
  against it.

### Later runs with page diagnostics

The 26 later runs were recorded with `--page-diagnostics`, which saves the page's animation-frame gaps over 100 ms, long
tasks and resource timings with the telemetry. They hold 23,773 looks (23,747 steps between them) and 19 stalls (0.73
per run, against 0.36 per run in the 22 stalls of the first 61 runs), of 0.41-2.45 s (12 under 1 s, 7 of 1.29-2.45 s).

- All 19 stalls coincide with a gap of 0.3 s or more between two animation frames of the page, so the page itself
  stopped producing frames. Only 5 coincide with a long task of 0.3 s or more on the main thread, and 1 with an
  `/api/teams` request close by.
- The HUD clock moved 0.03-0.15 s during the stalled step and 0.36-0.39 s on the next (0.27 s after the 2.45 s stall),
  against 0.12 s normally.
- 3 of the 19 stalls were followed by a hit within a second, against 0.8 % of the 23,747 steps (the share with a hit in
  the next second), and 8 of the 19 had a key within 0.25 s of the stalled step, against 40.9 % of all steps. The
  relation of a stall at 120 s to a hit, seen in the first 61 runs, did not repeat.
- What stops the page from drawing frames is not established. The diagnostics may cause stalls themselves (0.73 per
  run against 0.36), and there is no control group without them.

## Registration of runs

Counts are for all 87 runs of 2 Dec.

- Every run starts with `POST /api/runs/start` (87 of 87).
- All 29 finished runs end with `GET /data/full-charge-config.json` and then `POST /api/events` 0.000-0.124 s later
  (53 such pairs in all, median 0.019 s). So do 24 of the 41 ended runs. The other 17 ended runs and all 17 runs
  closed by the harness (8 hits, 4 missed strips, 3 stops and 2 strip warnings) have no `POST /api/events`. The game's
  RUNS counter stayed at 189 through the 6 setback-stop checks.
- All 41 ended runs show the panel text "Verifying... Your previous leaderboard result stays unchanged until
  acceptance." in the telemetry, with "N km short of your best" (for example 2.682 km in `050111Z` and 50.386 km in
  `032136Z`; the best is the full 1,480 km). After the 10 s dwell the log of 40 of them reads "Run verified and
  saved."; the other one (the fifth run of the first interleaved batch, 1,479 km, 136.14 s) still read "Verifying...".
  The panel text of all 29 finished runs is empty, because the harness does not match the finish screen.
- Response codes and the leaderboard were not checked, so whether a finish is listed there is unconfirmed.

## Changes made

The advisor's driving defaults are unchanged. Every new option is opt-in except the 133 s hard stop, which is on by
default as the owner asked (`--hard-stop-s 0` turns it off). Harness files are in `C:\github\llm-evaluation-harness`
(now in [RacingAdvisor](../../../../RacingAdvisor/README.md) in this repository).

- `strategy.py`: `AdvisorParams.trail_late_switch_s` (default `None`) replaces `strip_late_switch_s` for the
  `prefer` departure, and `trail_rival_margin_s` (default `None`) replaces `rival_exit_margin_s` for `latest` (trail)
  departures from a long rival lane (length over `long_px`). Both are used in `_strip_plan` and bounded in
  `bound_advisor_params` (`trail_late_switch_s` between `-strip_late_entry_s` and 0.15, `trail_rival_margin_s` between
  0.0 and `rival_exit_margin_s`). The comparison with the owner that led to them is in the owner-runs README.
- `strategy.py`: `ground_long_px` (default `None`, bound 30-60 px): with no way round an obstacle at least that long,
  stay on the ground instead of making the last-resort jump. `vault_strip_margin_s` (default `None`, bound 0.0-0.5 s):
  unset, a vault needs no strip in sight at all; set, only a strip in the way of the vault rules it out. The driving
  metrics have a new column `vaults`, the number of vaults the advisor started.
- `evaluate.py`: flags `--trail-late-switch-s`, `--trail-rival-margin-s`, `--ground-long-px` and
  `--vault-strip-margin-s` for those parameters, with the policy-name suffixes `+trail-late{value:+.2f}`,
  `+trail-rival{value:.2f}`, `+ground-long{value:g}` and `+vault-strips{value:g}`, and `--result-dwell-s` (default
  0.0, reload at once; with a value, the page stays open that many seconds after a run ends or finishes and the panel
  text is printed). The flags are documented in the harness `README.md`.
- `evaluate.py`, `browser_env.py`, `config.py` and `vision_utils.py`: `--hard-stop-s` (default 133: the browser closes
  when the HUD timer shows it with the run still going, read every 8 ms in the last 0.6 s; outcome `hard-stop`);
  `--stop-on-hit`, `--stop-on-missed-strip` and `--stop-on-strip-warning` (close the browser at the first hit, strip
  chain reset or amber "clipped it" text over the car, which `vision_utils.warning_text_lines` reads from the lane
  capture; it recalled 100 of 100 checked warnings over 663 saved runs); `--page-diagnostics` (with `--telemetry`:
  saves the page's long tasks, resource timings and animation-frame gaps over 100 ms, and reads no game state).
- Tried and removed: `jump_lead_margin_s` and `--jump-lead-margin-s` (interleaved arm C above). The parameter, the
  flag and their tests are gone from the harness.
- Tests: 175 harness tests pass (`.venv\Scripts\python.exe -m unittest discover -s tests -q` from the harness folder),
  up from 133. Mutation checks: 15 of 15 mutants killed in the trail-timing code and 19 of 21 in the vault guard and its
  counting. The 2 survivors are in `main()` of `evaluate.py`: the policy-name suffix, which a live run later showed to
  be right, and the call that counts vaults in the run loop, which no test catches and no live run has shown to count
  one (none occurred).
- Backups: the harness is a git repository in which only `README.md` is tracked and nothing from this work is
  committed, so the files were copied to its `tmp\` folder as `<file>.bak-pre-<step>` before each step (`trail-timing`,
  `calais-901-diag`, `hard-stop-133`, `strip-warning` and `rollback-jump-lead`; the last holds the files with the
  jump-lead code still in). `strategy.py.bak-20261202` is identical to `strategy.py.bak-pre-trail-timing` (SHA256
  `6257FB58C9FB84935408CDB22DB96B797A69F034899727AD01D350777258D24D`).
- Campaign script `tmp\campaign-finish.ps1` (`-Target` runs in all, default 10; `-Batch` runs per batch, default 5;
  `-WaitForPid` to hand over from a running `campaign.ps1`; `-DwellS`, default 10, passed as `--result-dwell-s`): runs
  `evaluate.py --policy heuristic --tuned-heuristic --allow-live-runs --runs N --result-dwell-s <DwellS> --telemetry`
  in batches, and before every batch checks that the fitted setup is Endurance, Low drag, Agile with `setup_probe.py`
  from another Copilot session folder (`bc5f67a3-554b-4842-ae60-bec7fd9926ab\files`). It stops after 5 batches in a row
  without a run. `tmp\campaign.pause` holds the loop between batches and `tmp\campaign.stop` ends it after the current
  batch. Never run two batches at once. The 40-run loop ended at 05:04 UTC on 2 Dec; its log is
  `logs\campaign-finish-20261202T031059.log`. `tmp\arm-trail-rival.ps1` (loop arm B) refuses to run unless
  `tmp\campaign.pause` exists.
- Campaign script `tmp\arms-interleaved.ps1` (`-Rounds`, default 6; `-Batch`, default 5; `-DwellS`, default 10;
  `-Plan "A,B,B"` plays exactly those batches; `-StartBatch N` resumes a plan at its Nth batch; `-HardStopS`, default
  133; `-RunToEnd` leaves out the setback stops): alternates batches of the plain advisor (arm A) and of
  `--ground-long-px 34` (arm B), swapping the order every round. Every batch passes `--telemetry`,
  `--page-diagnostics`, `--hard-stop-s` and `--result-dwell-s` and, unless `-RunToEnd` is given, `--stop-on-hit`,
  `--stop-on-missed-strip` and `--stop-on-strip-warning`. It checks the fitted setup before every batch as above,
  repeats a batch that produced no run, and stops after 3 such batches in a row. The pause and stop files work as
  above. Arm C of the 2 Dec runs is no longer in it. Its logs are `logs\arms-interleaved-*.log` (three, described in
  "Interleaved arms and setback stops").
- This repository: `strategy\tactics.py` and `tests\unit\test_tactics.py` (92 tests) hold the owner's timings as
  tactics. `plan_drive` in `strategy\planner.py` and `tests\unit\test_planner_tactics.py` (24 tests) are the first
  part of task T052: it runs the no-hit planner first, returns any avoidance or stop as it is, and only on a hold lets
  caller-supplied tactics choose the move. It is a pure function that the driver does not call, and it refuses layout
  predictions, which do not exist yet (T051), so T052 stays open.

## Candidate changes (not made)

Each needs an opt-in flag and a live comparison, and the owner's go-ahead first.

1. Calais boarding (6 of the 56 loop hits): make an early jump deliberate, about 0.7-0.95 s before the boat edge (HUD
   about 77.3-77.6 s), when a long platform-like object (30 px or more) is in the car's lane and no lane change clears
   it; and do not send the through-the-middle key into a lane with an object still beside the car right after a
   landing. If each of the 6 boarding hits cost a finish at the rate in the table above (0.40-0.50 per hit), removing
   them would add about 2.4-3 finishes in 40 runs (6-7.5 points); that is a hypothesis, not a measured effect.
2. The dense barrier field at 901-903 km (5 of the 56 hits). A jump sent 0.10 s earlier over the obstacle after a
   strip, aimed at it, was tried live and rolled back (interleaved arm C).
3. The `_evade@1554` fallback (14 of the 69 partitioned hits; 75 % of its jumps were followed by a hit).
4. A larger clearance for the entry of a through-the-middle lane change (`_decide@1208`: 4 of 62 late entries crashed).
5. The stall at about 120 s (27 % of the loop's hits fall at 114-123 s); the cause must be found first. The 26 later
   runs with page diagnostics showed the page's frames stopping in every stall but did not repeat the relation of a
   stall to a hit ("Later runs with page diagnostics").

A 40-run arm detects a difference in the finish rate of only about 30 points at a rate near 45 % (two-sided 5 %,
80 % power, normal approximation); 100 runs per arm detect about 20 points. A change meant to avoid one kind of hit
is better judged by how often that hit occurs (for example boarding hits per run, 8 in 60 now) than by the finish rate.

## Caveats and not established

- One advisor (with its opt-in variants), one setup and one day: 87 runs. The analysis of hits, rules and the stall at
  about 120 s covers the first 61 of them, of which 40 are the loop. The finish-by-hits table is observational.
- Classes of hits come from timing proximity in the replay, which reproduces 97-100 % of the recorded keys at the
  same look.
- The cause of the stalls is not established. In the 26 runs with page diagnostics all 19 stalls coincided with a gap
  of 0.3 s or more between the page's animation frames, so the page stops producing frames, but why is unknown, and
  there is no control group. The relation of a stall at about 120 s to a hit did not repeat in those runs.
- The causes of the hits in the ferry crossing and at the Dover exit and of the 901-903 km hits beyond "a late jump"
  are not established, nor is how hits before the Dover recharge cost finishes, nor whether the recharge adds to the
  charge or replaces it.
- Whether the last-resort jump is worse than staying in the lane, the physics of the boat and the crate, and the
  owner's reasoning at the boarding are not established. Staying on the ground through long obstacles
  (`--ground-long-px 34`) finished 5 of 6 runs against 3 of 8 for the plain advisor in the same session (p = 0.138):
  not shown to help.
- The vault trigger is not established. The owner's three runs show 28 "VAULTED" labels in 181 jumps (owner-runs
  note). The advisor started no vault in any of the 669 telemetry runs, its own label rate is not measured, and the
  relaxed guard (`--vault-strip-margin-s`) found none offline or in 2 live runs.
- Any benefit of the trail-rival margin (5 runs, 3 finished) or of the tactics in this repository (not used in any
  live run) is not established.
- Why interleaved arm C lost strips (capture 71.2 % against 98.5 % and 98.6 %) was not established; the offline check
  under "Interleaved arms and setback stops" shows only when its key would have arrived.
- The 133 s hard stop was tried only on a local test page and has not fired in a live run. Every finish so far took
  134.95 s or longer, so with the stop on, such a run is closed before the line.
- Whether a finish is listed on the leaderboard was not checked.
- The replay tool prints `feature_gap=1.0e+00` for every run; this was not investigated.
- The owner's setup and hit counts in his three runs are unknown.
