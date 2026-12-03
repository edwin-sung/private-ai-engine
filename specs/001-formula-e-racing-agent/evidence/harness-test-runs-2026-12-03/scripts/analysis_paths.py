"""Folders used by the analysis scripts, read once from the environment.

HARNESS_DIR     the advisor folder (default: RacingAdvisor at the root of this repository; the advisor was moved there
                from the llm-evaluation-harness repository, which HARNESS_DIR may still point to)
ANALYSIS_CACHE  lane and obstacle caches built from the telemetry (default: cache next to this file)
ANALYSIS_OUT    files that the scripts generate (default: out next to this file)

Importing this module puts the advisor folder, this folder and the scripts of 2 Dec 2026 on sys.path, so
`import config`, `import strategy` and `from lead_times import live_canvas_height` work from any working directory.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EARLIER = HERE.parents[1] / "harness-test-runs-2026-12-02" / "scripts"
HARNESS = Path(os.environ.get("HARNESS_DIR") or HERE.parents[4] / "RacingAdvisor")
LOGS = HARNESS / "logs"
TELE = LOGS / "telemetry"
CACHE = Path(os.environ.get("ANALYSIS_CACHE") or HERE / "cache")
OUT = Path(os.environ.get("ANALYSIS_OUT") or HERE / "out")

for _folder in (str(EARLIER), str(HARNESS), str(HERE)):
    if _folder not in sys.path:
        sys.path.insert(0, _folder)
