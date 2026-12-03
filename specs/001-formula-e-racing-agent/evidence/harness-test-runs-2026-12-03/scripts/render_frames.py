"""Render lane debug images (3x) for a few steps into one PNG: raw capture on the left, classification on the right."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from analysis_paths import TELE  # noqa: E402  (also puts the harness and lead_times on sys.path)
import config  # noqa: E402
from strategy import build_lane_view, lane_debug_image  # noqa: E402
from lead_times import live_canvas_height  # noqa: E402

stem = sys.argv[1]
first, last = int(sys.argv[2]), int(sys.argv[3])
out = Path(sys.argv[4])
scale = int(sys.argv[5]) if len(sys.argv) > 5 else 3
data = json.loads((TELE / f"{stem}.json").read_text(encoding="utf-8"))
npz = np.load(TELE / f"{stem}.npz", allow_pickle=True)
cap = npz["capture"]
# The JSON canvas_height is the final layout (result panel shown); the advisor saw the live height.
canvas_height = live_canvas_height(npz, data)
rows = []
for i in range(first, last + 1):
    rgba = cap[i]
    div = tuple(float(v) for v in npz["dividers"][i])
    view = build_lane_view(rgba, None, 0, canvas_height, div)
    raw = np.zeros((rgba.shape[0], rgba.shape[1], 3), dtype=np.uint8)
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    raw = (rgba[..., :3].astype(np.float32) * alpha + 40 * (1 - alpha)).astype(np.uint8)
    dbg = lane_debug_image(rgba, view, canvas_height)
    pair = np.concatenate([raw, np.full((rgba.shape[0], 4, 3), 255, np.uint8), dbg], axis=1)
    img = Image.fromarray(pair).resize((pair.shape[1] * scale, pair.shape[0] * scale), Image.NEAREST)
    rows.append(np.asarray(img))
    print(i, "t=%.2f" % npz["t"][i], "player_lane", int(npz["player_lane"][i]), "vision lane", view.player_lane,
          "strip_gaps", [None if l.strip_gap is None else round(l.strip_gap) for l in view.lanes])
    rows.append(np.full((4, rows[-1].shape[1], 3), 255, np.uint8))
Image.fromarray(np.concatenate(rows, axis=0)).save(out)
print("saved", out, "height", sum(r.shape[0] for r in rows))
