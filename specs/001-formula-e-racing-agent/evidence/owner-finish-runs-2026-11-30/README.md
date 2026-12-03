# Owner finishing runs, 30 Nov 2026: key presses and tactic timings

Three runs that reached Cambridge (1,480 km), read frame by frame from one recording,
`Personal Development-20261130_082309-Meeting Recording.mp4` (16 frames per second). The keys were reconstructed from
the video, not logged by the game, so every time carries the video's frame resolution (1/16 s = 0.0625 s).

| Run | Result (HUD run time) | Run starts at (video s) | Keys | High / medium / low confidence |
|---|---|---|---|---|
| A | 135.24 s | 121.9 | 171 (Up 56, Down 57, Space 58) | 145 / 20 / 6 |
| B | 135.75 s | 616.6 | 165 (Up 55, Down 54, Space 56) | 134 / 27 / 4 |
| C | 134.77 s | 1,378.3 | 177 (Up 57, Down 58, Space 62) | 148 / 23 / 6 |

The HUD clock and the video clock differ by at most 0.17 % over a run (fitted slopes 0.9989, 0.9999, 0.9983), with
residuals of 0.03-0.06 s (standard deviation) and 0.14-0.21 s (largest).

## Files

| File | Content |
|---|---|
| `keys_run{A,B,C}.csv` | One row per key press, in order |
| `episodes_run{A,B,C}.csv` | One row per surge strip seen: lane changes, drafting, jump and VAULTED popup around it |
| `timing_table.json` | Percentiles of the episode timings for taken strips, per speed band and case |

## Conventions

- Time is HUD run time in seconds since the run start. Lanes are 1 (top on screen) to 3 (bottom). Up moves towards
  lane 1. The test-run harness numbers its lanes 0 to 2, top first.
- A key press is taken to be the start of the movement at the next distinct video frame, for a lane change and a
  jump alike. `game_s` and `video_s` are that frame; `prev_frame_*` is the last frame before it, so the key was sent
  in the interval between them. `est_game_s` is the fitting model's estimate inside that interval.
- A key shows as `lane_before` -> `lane_after`; for Space both are the current lane.
- `confidence`: `low` if at most 3 of 5 solver variants found the same key within 0.20 s (`agree_of_5`); during the
  ferry section (77.9-88.7 s, ground offset and no usable shadow cue) `medium` only if all 5 agree and the fit
  residual is 6 px or less, otherwise `low`; elsewhere `high` if all 5 agree and the residual is 9 px or less, else
  `medium`. `local_max_resid_px` is the largest gap between the fitted and the observed car or shadow position
  within 0.6 s of the key.
- `note` flags the ferry section, keys that share a frame with the previous key (their order comes from the model)
  and jumps that a solve without the shadow cue did not find. The shadow is smaller while the car is airborne, and
  the owner switched lanes in mid-jump, which the game allows.

## Episode columns

`t_cross` is when the strip's centre passes the car. `taken` is 1 when the car was in the strip's lane, within 8 px
of its centre, at that moment. This is geometric: it does not show that the game paid the pickup. The charge-meter
step across the crossing (`fill_gain`, in meter pixels) is a noisy cross-check: it is positive for 46 of the 77
taken strips and for 48 of the 112 others.

- `lc_dt`, `lc_first_dt`: the last and the first lane-change key that brought the car into the strip's lane, relative
  to `t_cross` (negative is before). `n_lc` counts the keys of that burst (each within 0.6 s of the next) and
  `lc_from` is the lane it started from.
- `draft_at_lc`: whether the DRAFTING chip was on at that last key. `draft_lead` and `draft_run_s` give when the
  chip's continuous run began, before that key, and how long it lasted up to it. `draft_frac` is the share of the
  1.7 s before `t_cross` with the chip on.
- `jump_dt` and `n_jumps`: the first Space within 0.3 s before to 2.2 s after `t_cross`, and how many there were.
- `vault_dt`: the first frame of a VAULTED popup within 0.2 s before to 3.0 s after `t_cross`.

## Measured timings

Taken strips at 420 km/h and over, from `timing_table.json` and the raw values. Of 189 strips seen, 77 were taken (53
of them at 420 km/h and over).

| Quantity | n | Median | Quartiles or range |
|---|---|---|---|
| Lane-change key before `t_cross`, drafting, lead under 1.2 s | 11 | 0.384 s | 0.320-0.461 s |
| The same, drafting, leaving the trail earlier | 7 | | 1.39-2.81 s |
| Lane-change key before `t_cross`, no draft, lead under 1.2 s | 28 | 0.834 s | 0.629-1.033 s |
| The same, no draft, earlier | 4 | | 1.76-2.30 s |
| Jump key from 0.21 s before to 0.5 s after `t_cross` | 22 of 33 jumps | 0.026 s | -0.21 to 0.35 s |
| VAULTED popup after `t_cross`, all speeds | 14 of 77 | 1.341 s | 0.981-2.242 s |

The VAULTED row counts taken strips that had a popup from 0.2 s before to 3.0 s after the crossing (`vault_dt`). It
is not a count of popups, of which there are 28 (see "Vaults in the owner's runs" below).

Of the 33 jump keys at 420 km/h and over, 5 came 0.14-0.21 s before `t_cross`, 17 between 0.01 s before and 0.35 s
after it, and 11 0.5-2.2 s after it. Below 420 km/h the open-lane lead has a median of 0.56 s under 350 km/h
(7 samples) and 1.09 s at 350-420 km/h (11 samples); there are only 2 drafting samples in each of those bands.

Taken together, the owner's pattern at speed is: stay behind a rival car, change lane about 0.4 s before the strip
centre (his stated aim is to take the whole strip), jump at about the moment the centre passes, and vault the next
car or obstacle in the following 1-2 s. With no car to follow, the lane change comes about 0.8 s ahead of the strip.

## Vaults in the owner's runs

The green popup "VAULTED +0.2%" appeared 28 times in the three runs (A 9, B 10, C 9), in 181 jumps (A 60, B 57,
C 64). The numbers below relate the popups to the jumps and to the rival cars beside the car. They were computed
from the video by scripts that are in a Copilot session folder, not in either repository, so they can be read here
but not re-run from the repository.

### How the numbers were made

- A popup is a run of video frames, at most 0.9 s apart, that match the label with a score of at least 0.7; its
  time is the first of them. A jump is a Space key with an estimated time of at least 1.0 s into the run.
- Flight time is `0.093 + 195.5 / v` seconds, v being the HUD speed at the key in km/h (at least 100): 0.54 s at
  440 km/h and 0.74 s at 300 km/h. It is the harness's model (`air_time_s` in `strategy.py`, fitted to 664 of its
  own jumps at 300-445 km/h), used without its 0.94 s cap and not checked against the owner's jumps for this note.
- Rival cars come from the teal trail bands: a car is taken to be 75 px long, starting at the right end of its
  band. It overlaps the owner's car when its centre is within 72.5 px of that car's centre in any video frame from
  0.1 s before the key to 0.1 s after the landing. Its lane distance is its lane minus the owner's lane in that
  frame, from the owner's lane keys, so a lane key in the air counts.
- A popup belongs to a jump when it first shows from 0.2 s after the key to 0.6 s after the landing. 25 of the 28
  fall in the window of a jump (one of them in two windows, so 26 jumps have a popup). The other 3 fall in none
  (run A 35.35 s, run B 82.13 s and 88.32 s).

### What they show

| Closest rival car overlapping the car during the flight | Jumps | With a popup |
|---|---|---|
| none | 91 | 5 (5 %) |
| in the car's own lane | 29 | 6 (21 %) |
| in the next lane | 34 | 15 (44 %) |
| two lanes away | 27 | 0 |

A popup followed 15 of the 34 jumps with a rival in the next lane and none of the 27 with one two lanes away. The
"own lane" row includes jumps over a car from behind and moves into the rival's lane in the air; they were not told
apart. The 5 popups after jumps with no overlapping rival were not examined.

A popup first shows a median 0.62 s after the jump key (quartiles 0.58 and 0.80 s, range 0.22-1.09 s; 25 popups),
which is 0.06 s after the landing that the flight model gives (range -0.38 to +0.47 s; 16 of 25 within 0.15 s). The
25 jumps were at 214-445 km/h, median 440.

A pass is a rival at most one lane away that stops overlapping the car during a flight, from 0.04 s after the key
to 0.1 s after the landing (the owner's car has gone past it; for this the rival is taken as 56 px long and the
owner's car as 88 px wide). There were 18 passes, and 6 of them had a popup from 0.2 s before to 0.5 s after:

| Pass after the jump key | Passes | With a popup |
|---|---|---|
| under 0.2 s | 2 | 0 |
| 0.2-0.3 s | 2 | 0 |
| 0.3-0.4 s | 3 | 0 |
| 0.4-0.5 s | 5 | 1 |
| 0.5-0.7 s | 4 | 4 |
| 0.7 s or more | 2 | 1 |

Passes within 0.5 s of the key had a popup 1 time in 12, later ones 5 times in 6. At 440 km/h the flight lasts
0.54 s, so a late pass is about at the landing.

- Lane keys: a lane key (Up or Down) from the jump key to 0.7 s later came with 5 of the 25 popups and in 58 of all
  181 jumps (32 %). 20 of the 25 popups had none, so the owner's description (a quick move into the car's lane and
  back in the air) fits 5 of them at most. The keys come from video at 16 frames per second.
- Speed: the HUD speed shows no step at any popup. 8 popups (7.7-35.4 s) are on the acceleration curve (242-408
  km/h 0.2 s before), 16 (82-122 s) are at 436-445 km/h, where the speed moves by at most 2 km/h from 0.6 s before
  to 2.5 s after, and 4 (131.6 s in all three runs, 134.95 s in B) fall in the slowing at the end of the run. The
  drain is about 2.2 %/s at 440 km/h, so +0.2 % is about 0.09 s of driving. The data neither show nor exclude a
  gain.
- Position: 18 of the 28 popups have another within 0.4 s in one of the other runs, at 8 places: 7.7 s (A, B, C),
  12.7 s (B, C), 88.3 s (A, B), 94.7 s (A, C), 98.9 s (B, C), 106.0 s (B, C), 118.6 s (B, C) and 131.6 s (A, B, C).
  They come at about the same game times in different runs, as the strips do (see "Layout" below).
- The advisor: no `vault` event in any of the 669 saved runs, and `vault_attempts` over-counts (it counts every
  first lane key in the air). The harness reads no popups, so its popup rate is not known.
- Not established: what triggers a popup. The owner's description is a hypothesis that the numbers support in part:
  popups follow jumps with a car in the next lane and a pass at about the landing, but mostly without a lane key in
  the air.

## Not established

- That a geometrically taken strip was paid by the game, and that any of these timings is better than another.
  Three runs by one driver show what he did, not what is best (FR-011).
- How the game grants VAULTED. The owner describes a jump followed by a quick lane switch over the lane of a car;
  the popup text is "VAULTED +0.2%". The data show when popups appeared and what was beside the car then (see
  "Vaults in the owner's runs"), not what triggered them.
- Whether lanes can be predicted from run to run: strip positions repeat, but strip lanes at the same position
  agreed in only 34.5 % of 119 pairs (33 % by chance; see "Layout" below).
- Whether the owner's browser pauses periodically as the test-run browser does (see "The stall at about 120 s" in
  [harness-test-runs-2026-12-02](../harness-test-runs-2026-12-02/README.md)): the HUD clock shows no step in these
  three runs, but it updates only every 0.25 s.
- The 16 low-confidence keys and the 70 medium ones are the least reliable, particularly in the ferry section.

## Comparison with the harness advisor (2 Dec 2026)

The advisor in `C:\github\llm-evaluation-harness`, since moved to [RacingAdvisor](../../../../RacingAdvisor/README.md),
plays the live test runs, not the controller in this repository.
Its results (29 finishes in 87 runs on 2 Dec; best 134.95 s against the owner's best of 134.63 s, shown on the
leaderboard about 1,540 s into this recording), the hits that decide them and the changes made are in
[harness-test-runs-2026-12-02](../harness-test-runs-2026-12-02/README.md). This section keeps what depends on the
owner's keys; its timings were taken on the first 61 of those runs (21 finishes).

### Timing against the owner's

The advisor's figures use the owner's definitions: the last lane key that brought the car into the strip's lane,
relative to `t_cross`, for strips ridden at 420 km/h and over. They come from the stored captures of the 60 runs that
passed 1,300 km (3 of 30 Nov, 57 of the 61 runs of 2 Dec made by then); the scripts (`lead_times.py`,
`rival_margin.py`, `rival_pred_noise.py`) are in
[../harness-test-runs-2026-12-02/scripts](../harness-test-runs-2026-12-02/scripts).

| Quantity | Owner: n, median (quartiles) | Advisor: n, median (quartiles) |
|---|---|---|
| Lane-change key before `t_cross`, drafting, under 1.2 s | 11, 0.384 s (0.320-0.461) | 321, 0.577 s (0.566-0.879) |
| The same, no draft | 28, 0.834 s (0.629-1.033) | 469, 0.956 s (0.443-1.110) |
| Jump key, -0.21 to +0.5 s from `t_cross` | 22 of 33, +0.026 s | 644 of 680, +0.008 s (0.000-0.014) |

The jump row counts the first jump key from 0.3 s before to 2.2 s after `t_cross` (owner 33 on 53 taken strips,
advisor 680 on 863 strips) and, of those, the keys from 0.21 s before to 0.5 s after it (22 and 644).

- Drafting: the advisor leaves the trail about 0.19 s earlier than the owner, as measured. The two time different
  events: the owner's keys are the video frame where the movement begins, the advisor's are the moment the harness
  recorded the key, before it reaches the game. The true gap is probably smaller than 0.19 s by the delay between
  the two, which was not measured. With 11 owner strips at a resolution of 0.0625 s, it is an estimate. Without a
  draft the raw difference is about 0.12 s, and the jump is within 0.02 s of the owner's.
- Time spent drafting per run: owner about 20.7 s (A 20.40 s, B 22.13 s, C 19.62 s; DRAFTING chip pixels in the
  video); advisor median 16.9 s over its 21 finished runs among the first 61 (14.6-18.3 s; the HUD flag). The two
  readings differ, and a link to the finish time is not shown.
- VAULTED popups: the owner had 28 in 181 jumps (see "Vaults in the owner's runs"). The advisor started no vault in
  669 runs and the harness reads no popups, so its rate was not compared.
- Why the advisor leaves a trail early: of 512 drafting exits onto a strip (all speeds), 227 (44 %) had a long rival
  (over 18 px) in the lane being left. There the key is sent a median 0.268 s before the rival reaches the car
  (quartiles 0.261-0.278 s; 0.114 s for short obstacles). In `_strip_plan` the latest send time is the rival's
  arrival less `leave_lane_s` 0.03, `plan_margin_s` 0.02, `rival_exit_margin_s` 0.15 and `input_latency_s` 0.04 s
  (0.24 s), and `_pick_delay` keeps `plan_edge_s` 0.03 s inside that bound. `trail_late_switch_s` only moves the
  preferred time, so it cannot make these exits later; `trail_rival_margin_s` can.
- Arm B (`trail_rival_margin_s` 0.05, 5 runs): the margin to a long rival fell to 0.168 s (18 exits; quartiles
  0.157-0.200 s) and the drafting key before `t_cross` to 0.472 s (23 strips), still about 0.09 s earlier than the
  owner. 3 of the 5 runs finished (best 135.60 s), too few to say anything about finishing. The rival's arrival, as
  predicted at one look, was nearer at the next look by at most 0.057 s in the 0.3-0.6 s before it (872 looks, 99th
  percentile 0.043 s), but by more than 0.05 s at 2.4 % of all 3,228 looks of a long obstacle ahead, so 0.05 s is
  about the noise and is not known to be safe. The expected gain is small and was not measured. Both parameters are
  `None` by default, which leaves the advisor unchanged.
- What carries over from the owner is the timing, not the lanes (see "Layout"): about 0.4 s before the strip centre
  after a trail, a jump at the centre, and a vault of the next obstacle.

### Layout

Six runs of 2 Dec (`031124Z`, `031354Z`, `031626Z`, `031905Z`, `032136Z`, `032438Z`) were compared in pairs (15 pairs;
the cars rode 29, 23, 27, 28, 22 and 26 strips) to see whether the strip layout repeats from run to run.

- Positions repeat. For each strip a run rode, the other five runs were searched for a strip they rode within 0.05 km:
  238 of 775 combinations (30.7 %) had one, against about 0.2 % expected at random positions (within 0.5 km: 44.9 %
  against 1.7 %; within 2 km: 67.4 % against 7.0 %).
- Lanes do not. Of the 119 matched pairs within 0.05 km, 41 (34.5 %) were in the same lane, where chance is 33 %.
  Wider matches give the same: within 1 km 77 of 223 (34.5 %), within 2 km 95 of 262 (36.3 %).
- So the owner's lanes cannot be copied by time or by position. The positions of strips and hazards, such as the
  Calais boarding and 901-903 km, are what carry over from run to run.
