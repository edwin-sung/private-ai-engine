import time
from pathlib import Path

import formula_e_agent
from formula_e_agent.clock import now_ns


def test_clock_steps_are_far_finer_than_the_15_ms_windows_tick():
    deadline = time.perf_counter() + 0.06
    previous = now_ns()
    smallest = None
    while time.perf_counter() < deadline:
        current = now_ns()
        if current != previous:
            step = current - previous
            smallest = step if smallest is None else min(smallest, step)
            previous = current

    assert smallest is not None
    assert 0 < smallest < 1_000_000


def test_no_module_ages_frames_or_deadlines_with_the_coarse_tick_clock():
    package = Path(formula_e_agent.__file__).parent
    offenders = [
        path.name
        for path in package.rglob("*.py")
        if path.name != "clock.py" and "monotonic_ns" in path.read_text(encoding="utf-8")
    ]

    assert offenders == []
