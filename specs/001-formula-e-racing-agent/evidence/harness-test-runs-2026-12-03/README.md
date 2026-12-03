# Harness test runs, 3 Dec 2026: hand vaults, opening vaults and the causes of the hits

Two live batches of 20 runs of the game played by the advisor in `C:\github\llm-evaluation-harness`, with the owner at
the keyboard pressing the vault keys by hand while the car was in the air from one of the advisor's jumps. The harness
is a separate git repository; its code is tracked and, since commit `021712a`, so are the four CSV logs under `logs\`.
The telemetry under `logs\telemetry` is not tracked, so the scripts of this note need a copy of it. The advisor changes
used here (`--manual-vault` with the landing lookback, `--opening-vault-s`, the lane options and the stops) are on the
harness branch `4879076-copilot-model-recommendation` in commit `58dfff1`, and each one is described in the
harness `README.md`. The runs of 2 Dec are in [harness-test-runs-2026-12-02](../harness-test-runs-2026-12-02/README.md),
and the owner's runs, key timings and vaults in [owner-finish-runs-2026-11-30](../owner-finish-runs-2026-11-30/README.md).
The advisor and its logs have since moved to [RacingAdvisor](../../../../RacingAdvisor/README.md) in this repository.

## In short

- Both batches closed a run at its first hit (`--stop-on-hit`) and at 134 s of HUD run time (the harness hard stop,
  set there at the owner's request), so no run could finish unless it beat 134 s.
- Lookback batch (05:01-05:19 UTC): 2 of 20 runs reached the stop with no hit, and 10 hit within the first 8 s. About
  9 of the 18 hits followed a key pressed by hand while the car was on the ground; such a key is not seen by the
  advisor's lane tracker for about 0.6 s, so the advisor's next key goes from the old lane.
- Opening batch (05:49-06:24 UTC, the same options plus `--opening-vault-s 14`): 6 of 20 runs reached the stop with no
  hit, all at 1,479 km with every strip taken, and no run hit in the first 14 s (the earliest hit came at 17.13 s).
- Not faster: the clean runs reached 1,479 km at 132.62-133.02 s (132.63 s for the clean lookback run that got that
  far). The finished runs of 2 Dec took 2.15-2.18 s from 1,479 km to the last reading before the result panel in the 4
  fastest and 2.59-2.74 s in the next 9, so the best of them would have finished at about 134.8-135.4 s, against the
  owner's best of 134.63 s on the leaderboard and the harness's best finish (2 Dec: 1,479 km at 132.77 s, last
  reading 134.95 s).
- The two "late jumps" after a strip in the lookback batch were hand DOWN presses about 0.18 s before the advisor's
  jump, not the advisor's timing. Over 598 replayed jumps after strips, 8 were followed by a hit (1.3 %): 5 of 395 with
  the lead shortened by the strip and 3 of 203 with the usual 0.10 s, so the lead made no clear difference.
- Rejected: reading the landing lane of a hand vault before the estimated landing once 3 looks agree. Replayed over
  27,709 looks, it changed the lane read in 10 jumps and was wrong in 4.
- The 14 hits of the opening batch have six causes, none of which needs a hand key to explain it: a last-resort jump
  onto the rival car being drafted (3), a cone met just after a landing or in a chain of jumps (4), a cone straight
  after a short strip (2), a lane misread under the strip popup (2), a crossing through the middle lane into the tail
  of a cone (2) and a stall of the page (1). 4 of the 14 came at 903 km (59.2-60.2 s), where 5 of the 2 Dec loop hits
  were.

## Data and conventions

- Records are in the harness repository: `logs\evaluation.csv` and `logs\driving-metrics.csv` (one row per run) and
  `logs\telemetry\<stem>.json` and `.npz` (HUD readings, key events and notes, and the 256x96 capture with lane and
  scroll at every look). A stem is the start time in UTC: `054913Z` is 05:49:13 on 3 Dec 2026; scripts take the full
  form `20261203T054913Z`. A run's number is its place in its batch.
- Time is HUD run time in seconds unless it is called wall time. Wall time is the clock of the looks (`t` in the
  `.npz` and in the events). In 13 runs of the opening batch it runs a constant 0.53-0.61 s ahead of HUD time; in the
  other 7 the race clock started late and the constant is larger (055248Z 1.05 s, 062245Z 1.16 s, 060225Z 2.02 s,
  062021Z 3.04 s, 062310Z 3.52 s, 061120Z 4.09 s, 060513Z 6.06 s). In that batch only 062441Z shows a rise during the
  run, the stall described below. The lookback batch is less regular: the run clock went back to 0 once in 050141Z
  (at 20.28 s) and 051328Z (at 26.27 s) and twice in 050358Z, so their early hit times count from the last reset, and
  in 051041Z and 051142Z the offset rose by 2.4 and 5.6 s within the first 5 s of HUD time.
- The HUD distance reads about 1 km for the first ~16 s of a run, so "1 km" means an early hit. A hit is dated at the
  first look that shows the spare-hit counter drop.
- Lanes are 0 (top) to 2.
- Keys pressed by hand are not recorded. They were inferred from the car's sprite moving in the rendered captures with
  no advisor key sent.
- "Replay" means the advisor re-run offline over the stored captures with the options of the batch. A call site
  `name@N` is line N of the harness `strategy.py` at commit `58dfff1`. The scripts are in the
  [scripts](scripts/README.md) folder next to this note.

## Setup

Both batches ran this command from the harness folder, the second with `--opening-vault-s 14` added:

```powershell
.\.venv\Scripts\python.exe evaluate.py --policy heuristic --tuned-heuristic --allow-live-runs --runs 20 `
  --ground-long-px 34 --telemetry --stop-before-standstill-s 0.5 --keep-open-on-finish --manual-vault `
  --side-vault-s 0.06 --stop-on-hit --ahead-cone-cost 0.5 --trail-reach-lanes 2 --trail-cone-jump `
  --trail-join-hold-s 0.6 --trail-rival-margin-s 0.05 --trail-late-switch-s 0
```

- `--manual-vault`: the advisor sends no vault keys; the owner presses the lane key into a rival's lane and back while
  the car is in the air. After each of the advisor's jumps, two camera looks in a row settle the landing lane, and
  looks in the last 0.3 s of the flight count toward them (the landing lookback, `MANUAL_VAULT_LOOKBACK_S = 0.3`).
- `--side-vault-s 0.06`: with nothing else to do, the advisor jumps as a rival passes beside the car, so that the
  owner has more chances to vault.
- `--ahead-cone-cost`, `--trail-reach-lanes`, `--trail-cone-jump`, `--trail-join-hold-s`, `--trail-rival-margin-s`,
  `--trail-late-switch-s`: favour lanes with fewer cones ahead and lanes with a rival's trail, and stay in a trail
  until a late switch before a strip, as the owner asked.

## The lookback batch (050141Z-051924Z)

- 2 of 20 runs reached the 134 s stop with no hit:
  - 050456Z (run 6): 1,479 km, 36 of 36 strips, 19.14 s drafting, 1,479 km at 132.63 s;
  - 050802Z (run 8): 1,400 km, 35 of 36 strips, 21.36 s drafting.
- 18 hit, 10 of them at "1 km" within about 8 s: 050141Z, 050220Z, 050358Z, 050439Z, 050743Z, 051312Z, 051328Z,
  051414Z, 051505Z and 051523Z. 050358Z had two resets of the run clock (from 7.35 s and 8.98 s back to 0), and
  050141Z and 051328Z one each, so their hit times (7.03, 7.43 and 7.57 s) count from the last reset.
- Causes, from the rendered captures and replays:
  - a lane key or jump pressed by hand on the ground, about 9 runs (2, 4, 5, 7, 9, 11, 12, 13, 14), mostly in the
    first 8 s around the first two rivals. The tracker needs about 0.6 s (5 looks) to notice such a move, so the
    advisor's next key went from the old lane. In runs 12 and 13 the car moved from lane 0 to 1 with no advisor key at
    about 7 s, and the advisor's DOWN, meant for 0 to 1, took it from 1 to 2 into a rival;
  - an advisor key before the estimated landing of a hand vault, runs 10 and 18 (in run 18 `_landing_jump` jumped
    again from lane 0 while the car was in lane 1);
  - a hand DOWN on the ground about 0.18 s before the advisor's jump after a strip, runs 15 and 20 (see "Late jumps
    after strips");
  - a hand vault that landed on a rival, run 1;
  - not settled, runs 3, 16, 17 and 19.
- Advice given to the owner: press the vault keys only once the car is visibly in the air; after a strip the
  advisor's jump comes at the last moment before the cone.

### Fix (a), rejected

After a hand vault the tracker reads the landing lane from looks taken after the estimated landing (and, with the
lookback, the last 0.3 s before it). Fix (a) would accept the landing lane before the estimated landing as soon as 3
looks in a row agree. `tracker_sim2.py` replayed the tracker with and without it over the batches of 2 Dec 18:00-19:59
and 3 Dec 04:00-05:19 (27,709 looks): it read a different lane in 10 jumps, and in 4 of them the lane it took was not
the one the car settled in (the camera majority 0.1-0.6 s after the landing). It was not implemented. (The first run of
the script, at 05:15 UTC while the batch was still running, counted 25,806 looks and found the same 10 jumps.)

### Late jumps after strips

In 051431Z (run 15) and 051924Z (run 20), `_follow` moved the car onto a short strip in front of a cone and
`_jump_after_strip` jumped with a strip-forced lead of 0.09-0.10 s. In the rendered frames the car drifts down into
the lane of the rival beside it before the jump key, with no advisor key sent: a hand DOWN about 0.18 s before the
jump. `strip_jump_stats.py` replayed every `_jump_after_strip` jump of the same batches as above and matched it to a
recorded key: 598 jumps, 8 followed by a hit within 0.3 s (1.3 %). By lead: strip-forced (0.06-0.09 s) 5 of 395,
not forced (0.10 s) 3 of 203. By the time since the last lane key: 0.4 s, 4 hits in 109 jumps; 0.5 s, 0 in 143. No
advisor change was made.

## The opening vault

In the owner's three runs the first "VAULTED +0.2%" popup (7.65-7.78 s) follows a jump at 6.69-6.81 s, and in runs B
and C a second one (12.85 and 12.48 s) follows a jump at 12.16 and 11.95 s; run A's jump at 11.81 s has none (Space
keys in `keys_run*.csv` and `vault_dt` in `episodes_run*.csv` of the owner note). Replaying the lookback openings
showed why the advisor did not vault there: its dodge of a cone came at the first look, before the rival beside the
car had been measured (that takes 3 looks), in 051414Z and 050743Z, and in a similar way in 051328Z and 050358Z. In
050456Z the rival lost its "measured" label at wall 6.72 s, and the jump would have landed 0.27 s before a cone in the
car's lane anyway.

`--opening-vault-s 14` changes the branch that would dodge, up to 14 s of run time, when the cone in the car's lane can
be jumped:

- hold: if a jump within the cone's clean window has the rival clear the car `--side-vault-s` after the landing, stay
  in the lane until the jump is due (note `opening vault N hold`), then send it (note `side vault ... opening`);
- wait: while a long object beside the car has not yet been measured, stay as long as a dodge is still in time
  (note `opening vault N wait`);
- once it has stayed for a cone and a dodge is too late, jump the cone through `_evade`, even if the rival is lost.

It does not apply where the jump would cross a strip in the car's lane. The harness tests (211) cover the hold, the
fallback jump and the option wiring. Replaying the lookback openings with it (`opening_replay.py`, `OPENING=14`):

- a dodge changed to a stay in 051414Z (wall 6.66-6.90 s), 051312Z (wall 7.07 s, "wait") and 050358Z (wall 7.74 s);
- a stay before the same jump in 050802Z (wall 8.07 s) and in 050358Z after its clock reset (wall 17.78-18.29 s);
- no change in 050456Z, 050743Z and 051328Z. In 050743Z the rival was still 1.2 s ahead at wall 8.66 s (5.2 s run
  time), so no vault was possible.

## The opening batch (054913Z-062441Z)

| Run | Stem | End | Where | Strips | Drafting | Opening notes | Cause |
|---|---|---|---|---|---|---|---|
| 1 | 054913Z | hit | 903 km, 59.22 s | 13 / 17 | 3.54 s | hold 4, wait 2 | D |
| 2 | 055025Z | stop | 1,479 km at 132.82 s | 36 / 36 | 16.90 s | wait 2 | |
| 3 | 055248Z | hit | 1,257 km, 100.17 s | 25 / 25 | 14.81 s | - | D |
| 4 | 055436Z | stop | 1,479 km at 132.62 s | 36 / 36 | 18.33 s | hold 3, wait 2 | |
| 5 | 055700Z | hit | 903 km, 59.82 s | 13 / 15 | 4.35 s | - | A |
| 6 | 055808Z | hit | 1,371 km, 119.22 s | 31 / 31 | 17.24 s | - | B |
| 7 | 060015Z | hit | 1,371 km, 119.12 s | 31 / 31 | 20.01 s | hold 3, wait 2 | B |
| 8 | 060225Z | hit | 1,240 km, 89.60 s | 23 / 25 | 15.34 s | wait 2 | C |
| 9 | 060403Z | hit | 903 km, 59.85 s | 13 / 14 | 3.99 s | hold 4, jump 1, wait 2 | A |
| 10 | 060513Z | hit | 1,236 km, 87.45 s | 22 / 24 | 15.25 s | - | F |
| 11 | 060654Z | stop | 1,479 km at 132.82 s | 35 / 35 | 19.17 s | - | |
| 12 | 060915Z | hit | 1,356 km, 115.70 s | 30 / 30 | 18.17 s | wait 2 | D |
| 13 | 061120Z | stop | 1,479 km at 133.02 s | 35 / 35 | 17.16 s | hold 1, wait 2 | |
| 14 | 061344Z | hit | 1,475 km, 127.35 s | 34 / 34 | 19.04 s | wait 2 | C |
| 15 | 061601Z | hit | 1,274 km, 110.25 s | 28 / 28 | 15.96 s | hold 5, wait 2 | D |
| 16 | 061757Z | stop | 1,479 km at 132.82 s | 36 / 36 | 18.65 s | wait 2 | |
| 17 | 062021Z | stop | 1,479 km at 132.95 s | 35 / 35 | 18.61 s | - | |
| 18 | 062245Z | hit | 23 km, 17.13 s | 2 / 4 | 1.20 s | wait 3 | A |
| 19 | 062310Z | hit | 1,206 km, 79.97 s | 20 / 20 | 7.70 s | - | F |
| 20 | 062441Z | hit | 903 km, 60.15 s | 13 / 17 | 4.29 s | wait 2 | E |

- "Strips" is strips taken over strips passed and "Drafting" the time in a rival's trail, from
  `logs\driving-metrics.csv`. Its `vaults` column is 0 in every run because hand vaults are not counted; whether the
  owner's vaults earned "VAULTED +0.2%" labels was not checked.
- "Opening notes" counts the notes the advisor logged in the first 14 s. 13 of the 20 runs logged a wait or a hold. Only
  060403Z logged the timed jump of a hold (`side vault ... opening`, counted as "jump"). In the other five runs with a
  hold the plan was dropped before its jump was due, and the advisor then dodged the cone or jumped it through
  `_evade`, which logs no opening note.
- The clean runs reached 1,470 km at 126.03-126.10 s and 1,478 km at 130.97-131.08 s; the clean lookback run 050456Z
  at 126.10 s and 130.98 s.

## Causes of the hits in the opening batch

From the replayed keys (`hit_keys.py`), the lane and obstacle tracker look by look (`hit_view.py`) and rendered
captures (`render_frames.py`), with the options of the batch (`LANE_OPTS=1`, `OPENING=14`). Times in this section are
wall times, as the scripts print them, unless marked as run time.

| Cause | Hits | Runs |
|---|---|---|
| A. Last-resort jump onto the rival being drafted | 3 | 055700Z, 060403Z, 062245Z |
| B. Cone straight after a short strip | 2 | 055808Z, 060015Z |
| C. Lane misread under the strip popup | 2 | 060225Z, 061344Z |
| D. Cone just after a landing or in a chain of jumps | 4 | 054913Z, 055248Z, 060915Z, 061601Z |
| E. Stall of the page | 1 | 062441Z |
| F. Crossing through the middle lane into the tail of a cone | 2 | 060513Z, 062310Z |

- A. The car drafts a rival in lane 2 while cones block lanes 0 and 1. The rival measures 28 px, below
  `--ground-long-px 34`, so it counts as something that can be jumped, and `_evade` ends at its last-resort jump
  ("Nothing clears it: at least be in the air as it arrives"). The rival moves forward, so the car lands on it
  (CONTACT). In 060403Z the rival was beside the car's path from 60.11 to 60.53 s; with 0.55 s in the air the jump had
  to start between 59.98 and 60.11 s, and it started at 59.93 s.
- B. Both at 1,371 km. A cone follows a short strip by about 0.3 s, and `_jump_after_strip` waits for the strip to
  end; the jump went 0.12-0.2 s before the hit reading, too late to be in the air at the cone.
- C. The lane read jumps two lanes (2 to 0) in one look with no key sent. In 061344Z the frames show the car never
  left lane 2: the "+1% x34" popup over the car fooled the camera, so the advisor did not jump the debris just after
  the strip. 060225Z shows the same jump of the lane read.
- D. In 054913Z the car landed between two pairs of cones in lanes 0 and 1, while lane 2, with a rival's trail and no
  cones, went unused. 055248Z ended in a chain of jumps; 060915Z and 061601Z met a cone just after landing.
- E. Between the looks at 60.33 and 61.00 s the HUD moved only 0.12 s (from 59.73 to 59.85 s run time), then 0.30 s in
  the next 0.18 s. The cone in lane 0 arrived sooner than the look after the gap predicted, and `_jump_after_strip`
  jumped at that first look, 0.18 s before the hit reading. `wall_offset.py` finds no other rise of more than 0.3 s
  between two looks in the batch.
- F. Both times the car was in an edge lane with a cone ahead, and the advisor chose to cross to the far edge lane
  through the middle one (`_through_middle`, first key at `_decide@1372`): UP from lane 2 at 93.44 s in 060513Z, with
  the cone in lane 2 0.39 s ahead, and DOWN from lane 0 at 83.42 s in 062310Z, with it 0.41 s ahead. At that look a
  cone was still beside the car in the middle lane, its tracked window ending 0.07 s (060513Z) and 0.08 s (062310Z)
  after the look. The hit showed at the next look, in the middle lane. `_through_middle` needs the middle lane clear
  only from `press + enter_lane_s - plan_margin_s`, where press is the look plus any wait plus `input_latency_s`:
  0.04 + 0.07 - 0.02 = 0.09 s after the look with no wait. Windows ending at 0.07-0.08 s passed that test with
  0.01-0.02 s to spare, and the cone's tail was in fact still there.

These two runs had first been put down to a stall because their wall time runs 6.06 s and 3.52 s ahead of run time;
`wall_offset.py` shows that offset is constant from the start of the run (a late race clock), as in the clean runs
061120Z and 062021Z, so it is not a stall.

## Possible next changes

Proposed to the owner. The owner chose A and B; a closer look at the telemetry changed both fixes, which are described
in the next section. C and F are not implemented.

- A: never treat a rival car in the car's own lane as something to jump from behind, and leave a trail before cones
  block both neighbouring lanes.
- B: when a cone follows a strip by less than the time a jump needs to rise plus the input latency, jump early (giving
  up the strip's end) or change lane before the strip.
- C: ignore a lane read that jumps two lanes in one look with no key sent.
- F: in `_through_middle`, need the middle lane clear from the moment the key reaches the game, or keep a margin
  after a cone's tracked tail larger than the present 0.05 s (`enter_lane_s - plan_margin_s`) before the car is
  counted in the lane.

## Fixes for A and B

Two opt-in options of the advisor in harness commit `d4f4e51`, each described in the harness `README.md`:
`--strip-jump-commit-s` (B) and `--cornered-exit` (A). They were checked by replaying the telemetry of the opening
batch offline (`decide_trace.py`, `batch_diff.py`) and are not yet tried live.

- B, refined cause: the timing of `_jump_after_strip` was right, but the look it waited for came late. In the
  batch, it left the jump to a later look 446 times. 3 of those waits were followed by a look more than 0.17 s later,
  where the game hitches (about 902 and 1,371 km), and 2 of the 3 were the B hits. Between two looks in a row, the
  cone's predicted arrival moved by 0.013 s (standard deviation).
- B, fix: a timed jump whose key is due within `strip_jump_commit_s` of the earliest key is sent from this look,
  delayed within the step. At 0.3 s, the replay has both B hits jump from the earlier look, with the key delayed
  0.26 s (055808Z) and 0.19 s (060015Z). Over the 20 runs 306 decisions change, with no measurable difference in near
  misses.
- A, refined cause: in all three, the rival read 0.14 s closer than a look earlier. In 055700Z and 060403Z, at 903 km,
  the strip plan left the rival 0.11 s, under `rival_exit_margin_s` (0.15 s), while a hop over the cone in the
  neighbouring lane at the look before had 0.07 s to spare and landed before the strip there. In 062245Z the car came
  back from a trail detour, and the key cooldown after the detour key held its squeeze in front of the cone back
  0.03 s too long.
- A, fix: with a rival car coming in the car's lane, no free neighbour and no strip plan with the margin to spare,
  the car hops into a neighbouring lane ahead of a cone there at the last look that still can (`hop exit`), and jumps
  the cone at least `sequence_gap_s` (0.18 s) after the lane key, aimed at the middle of the window of clean jumps and
  after any strip there has passed (`hop jump`). A squeeze into a lane to jump what comes next there likewise follows
  its lane key by `sequence_gap_s`. The replay hops at about 59.45 s in 055700Z and 060403Z, and squeezes at 17.56 s
  in 062245Z; with the car put in the hop lane from then on, the jump key in 060403Z reaches the game at 59.70 s and
  the car lands at about 60.25 s, before the strip there at 60.30 s, and in 062245Z it reaches the game at about
  18.02 s, after the strip and before the cone at 18.14 s.
- The ferry boat at Calais (about 1,199 km), 37-39 px long, reads as 33 px as it passes beside the car, so the first
  replay also hopped away from it, where the car on the ground passed it with no hit 25 times out of 25. A rival car is
  now an object longer than anything jumpable and shorter than `--ground-long-px`, with nothing beside the car; the
  replay then changes only the three looks above (and the last look of 062245Z, after its hit).
- Dropped: leaving a trail early before cones block both neighbouring lanes. 1 of the batch's 63 trail detours ended
  in a hit, and nothing told it apart from the others.
