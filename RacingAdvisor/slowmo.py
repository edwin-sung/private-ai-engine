"""Watch a recorded run (evaluate.py --record-video --telemetry) in slow motion, with its key presses marked.

    python slowmo.py                     # the latest telemetry run that has a video, at 0.75x
    python slowmo.py logs/telemetry/20261210T020000Z.json --rate 0.5

Writes an HTML player next to the .webm and opens it in the default browser. Only the recording is slowed down;
the game itself ran at normal speed. Marks come from the run's telemetry: keys the autoplay sent ("auto"), keys a
person pressed ("you", with --manual-vault) and the advisor's notes, each placed at its time in the video.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import webbrowser
from pathlib import Path

import numpy as np

import config

KEY_LABELS = {"Space": "JUMP", "ArrowUp": "UP", "ArrowDown": "DOWN"}
VIDEO_EVENT = "video "


def video_of(meta: dict) -> tuple[Path, float] | None:
    """The run's video file and its offset: telemetry time t is at video time t + offset."""
    for event in meta.get("events", []):
        name = event.get("event", "")
        if name.startswith(VIDEO_EVENT):
            offset, path = name[len(VIDEO_EVENT):].split(" ", 1)
            return Path(path), float(offset)
    return None


def run_marks(meta: dict, offset: float) -> list[dict]:
    """Time-ordered marks in video seconds: autoplay keys, a person's keys and the advisor's notes."""
    marks = []
    inputs = meta.get("inputs") or {}
    for command in inputs.get("commands", []):
        label = KEY_LABELS.get(command["key"], command["key"])
        marks.append({"t": command["start"] + offset, "kind": "auto", "label": f"auto {label}"})
    for event in inputs.get("events", []):
        if event["type"] == "keydown" and not event["repeat"] and event["source"] == "manual-candidate":
            label = KEY_LABELS.get(event["key"], event["key"])
            marks.append({"t": event["t"] + offset, "kind": "you", "label": f"you {label}"})
    for event in meta.get("events", []):
        name = event.get("event", "")
        if name and not name.startswith(VIDEO_EVENT):
            marks.append({"t": event["t"] + offset, "kind": "note", "label": name})
    marks.sort(key=lambda mark: mark["t"])
    for mark in marks:
        mark["t"] = round(mark["t"], 3)
    return marks


def hud_track(meta: dict, times: np.ndarray, offset: float) -> list[list]:
    """[video s, HUD run time s, distance km, charge %] for every look of the camera."""
    track = []
    for when, hud in zip(times, meta.get("hud", [])):
        track.append([round(float(when) + offset, 3), hud.get("run_time_s"), hud.get("distance_km"), hud.get("charge_pct")])
    return track


def player_html(video_name: str, title: str, marks: list[dict], hud: list[list], rate: float) -> str:
    data = json.dumps({"marks": marks, "hud": hud, "rate": rate})
    return PAGE.replace("{{TITLE}}", html.escape(title)).replace("{{VIDEO}}", html.escape(video_name)).replace(
        "{{DATA}}", data.replace("</", "<\\/")
    )


def latest_with_video(directory: Path) -> Path | None:
    for path in sorted(directory.glob("*.json"), reverse=True):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        found = video_of(meta)
        if found is not None and found[0].exists():
            return path
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("telemetry", nargs="?", type=Path, help="A run's telemetry .json (default: the latest with a video).")
    parser.add_argument("--rate", type=float, default=0.75, help="Starting playback speed (default 0.75).")
    parser.add_argument("--no-open", action="store_true", help="Write the player without opening it.")
    args = parser.parse_args(argv)
    if not 0.05 <= args.rate <= 4:
        print("--rate must be from 0.05 to 4.", file=sys.stderr)
        return 2
    path = args.telemetry or latest_with_video(config.TELEMETRY_DIR)
    if path is None:
        print(f"No telemetry with a video under {config.TELEMETRY_DIR}; record one with --record-video.", file=sys.stderr)
        return 1
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    found = video_of(meta)
    if found is None or not found[0].exists():
        print(f"{path} has no recorded video (or its .webm is missing).", file=sys.stderr)
        return 1
    video, offset = found
    npz = path.with_suffix(".npz")
    times = np.load(npz)["t"] if npz.exists() else np.zeros(0)
    page = video.with_name(f"{path.stem}-slowmo.html")
    title = f"{path.stem}: {meta.get('reason', '')}"
    page.write_text(
        player_html(video.name, title, run_marks(meta, offset), hud_track(meta, times, offset), args.rate),
        encoding="utf-8",
    )
    print(f"Player: {page.resolve()}")
    if not args.no_open:
        webbrowser.open(page.resolve().as_uri())
    return 0


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>{{TITLE}}</title>
<style>
 body { font: 14px system-ui, sans-serif; margin: 12px; background: #111; color: #eee; }
 #wrap { display: flex; gap: 12px; }
 video { width: 1080px; max-width: 75vw; background: #000; }
 #side { flex: 1; min-width: 260px; }
 #now { font: bold 28px system-ui; min-height: 80px; }
 #now span { display: inline-block; margin: 2px 6px 2px 0; padding: 2px 8px; border-radius: 4px; }
 .auto { background: #1f6feb; } .you { background: #d29922; color: #000; } .note { background: #444; font-size: 14px; }
 #hud { font: 16px monospace; margin: 6px 0; }
 #list { height: 60vh; overflow: auto; font: 13px monospace; }
 #list div { cursor: pointer; padding: 1px 4px; } #list div:hover { background: #333; } #list .past { color: #888; }
 button, select { font-size: 14px; margin-right: 4px; }
</style></head><body>
<div>{{TITLE}} &mdash; speed <select id="rate">
 <option>0.1</option><option>0.25</option><option>0.5</option><option>0.75</option><option>1</option></select>
 <button id="back">&#9664; frame</button><button id="fwd">frame &#9654;</button>
 <button id="prev">&#9198; previous key</button><button id="next">next key &#9197;</button>
 (keys: space play/pause, , and . frame, [ and ] key)</div>
<div id="wrap"><video id="v" src="{{VIDEO}}" controls></video>
<div id="side"><div id="hud"></div><div id="now"></div><div id="list"></div></div></div>
<script>
const D = {{DATA}}, v = document.getElementById('v'), rate = document.getElementById('rate');
const FRAME = 1 / 25, SHOW = 0.3;
function setRate(r) { v.playbackRate = r; v.defaultPlaybackRate = r; rate.value = String(r); }
if (![...rate.options].some(o => o.value === String(D.rate))) rate.add(new Option(String(D.rate)));
setRate(D.rate); v.addEventListener('loadedmetadata', () => setRate(Number(rate.value)));
rate.onchange = () => setRate(Number(rate.value));
const list = document.getElementById('list');
const rows = D.marks.map(m => { const d = document.createElement('div');
  d.textContent = m.t.toFixed(2).padStart(7) + '  ' + m.label; d.className = m.kind;
  d.style.background = 'none'; d.onclick = () => { v.currentTime = Math.max(0, m.t - 1); }; list.appendChild(d); return d; });
const keys = D.marks.filter(m => m.kind !== 'note');
function seekKey(dir) { const t = v.currentTime; const k = dir > 0 ? keys.find(m => m.t > t + 0.01)
  : [...keys].reverse().find(m => m.t < t - 0.5); if (k) { v.pause(); v.currentTime = Math.max(0, k.t - 0.4); } }
document.getElementById('back').onclick = () => { v.pause(); v.currentTime -= FRAME; };
document.getElementById('fwd').onclick = () => { v.pause(); v.currentTime += FRAME; };
document.getElementById('prev').onclick = () => seekKey(-1);
document.getElementById('next').onclick = () => seekKey(1);
document.addEventListener('keydown', e => {
  if (e.key === ' ') { e.preventDefault(); v.paused ? v.play() : v.pause(); }
  else if (e.key === ',') { v.pause(); v.currentTime -= FRAME; } else if (e.key === '.') { v.pause(); v.currentTime += FRAME; }
  else if (e.key === '[') seekKey(-1); else if (e.key === ']') seekKey(1); });
function tick() { const t = v.currentTime;
  const now = D.marks.filter(m => m.t <= t && t - m.t < SHOW);
  document.getElementById('now').innerHTML = now.map(m => `<span class="${m.kind}">${m.label.replace(/[<&]/g, '')}</span>`).join('');
  let h = null; for (const row of D.hud) { if (row[0] <= t) h = row; else break; }
  document.getElementById('hud').textContent = h ? `video ${t.toFixed(2)} s | HUD ${h[1] ?? '-'} s | ${h[2] ?? '-'} km | charge ${h[3] ?? '-'}%` : `video ${t.toFixed(2)} s`;
  rows.forEach((d, i) => d.classList.toggle('past', D.marks[i].t < t));
  requestAnimationFrame(tick); }
tick();
</script></body></html>
"""

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    sys.exit(main())
