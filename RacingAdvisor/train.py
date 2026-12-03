"""Train a racing agent on explicitly enabled runs with Stable-Baselines3."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config
from browser_env import LIVE_RUN_NOTICE, BrowserRacingEnv, LiveRunLimitError

ALGORITHMS = ("ppo", "dqn")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-live-runs",
        action="store_true",
        help="Start runs against the game prototype. Run count is capped by --max-runs.",
    )
    parser.add_argument("--max-runs", type=int, default=1, help="Maximum live runs this command may start.")
    parser.add_argument("--algo", choices=ALGORITHMS, default=config.DEFAULT_ALGORITHM)
    parser.add_argument("--timesteps", type=int, default=config.TOTAL_TIMESTEPS)
    parser.add_argument("--headless", action="store_true", help="Hide the browser window.")
    parser.add_argument("--resume", type=Path, help="Continue training from a model saved with the same observations.")
    parser.add_argument(
        "--no-strategy-shaping",
        action="store_true",
        help="Train on the base reward only, without the reviewed-gameplay strategy shaping terms.",
    )
    parser.add_argument(
        "--stop-before-end",
        action="store_true",
        help="Close the browser just before each run would end, so the game never shows a result for it.",
    )
    parser.add_argument(
        "--hard-stop-s",
        type=float,
        default=config.HARD_STOP_RUN_TIME_S,
        help=(
            "Close the browser the moment a run's HUD timer reaches this many seconds without the run having "
            f"finished or ended. 0 turns it off. Default {config.HARD_STOP_RUN_TIME_S:g}."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.allow_live_runs:
        print(f"No runs started. {LIVE_RUN_NOTICE} Pass --allow-live-runs to enable them.", file=sys.stderr)
        return 2
    if args.max_runs < 1:
        print("--max-runs must be at least 1.", file=sys.stderr)
        return 2
    if args.hard_stop_s < 0:
        print("--hard-stop-s must be zero (off) or greater.", file=sys.stderr)
        return 2

    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    class RaceMetricsCallback(BaseCallback):
        """Log finished-run distance and best finish time to TensorBoard."""

        def __init__(self) -> None:
            super().__init__()
            self.best_finish_time_s: float | None = None

        def _on_step(self) -> bool:
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if not done:
                    continue
                if info.get("distance_km") is not None:
                    self.logger.record("race/distance_km", info["distance_km"])
                if info.get("finished") and info.get("run_time_s") is not None:
                    if self.best_finish_time_s is None or info["run_time_s"] < self.best_finish_time_s:
                        self.best_finish_time_s = info["run_time_s"]
                    self.logger.record("race/best_finish_time_s", self.best_finish_time_s)
            return True

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)

    def make_env() -> Monitor:
        env = BrowserRacingEnv(
            allow_live_runs=True,
            max_live_runs=args.max_runs,
            headless=args.headless,
            strategy_shaping=not args.no_strategy_shaping,
            stop_before_end=args.stop_before_end,
            hard_stop_s=args.hard_stop_s,
        )
        return Monitor(
            env,
            filename=str(config.LOG_DIR / f"train_{args.algo}"),
            info_keywords=("automated", "outcome", "distance_km", "run_time_s"),
        )

    vec_env = DummyVecEnv([make_env])
    algorithm = {"ppo": PPO, "dqn": DQN}[args.algo]
    tensorboard_log = str(config.LOG_DIR / "tensorboard")
    if args.resume:
        model = algorithm.load(args.resume, env=vec_env, tensorboard_log=tensorboard_log)
    else:
        model = algorithm(
            "MultiInputPolicy",
            vec_env,
            tensorboard_log=tensorboard_log,
            verbose=1,
            **config.ALGORITHM_KWARGS[args.algo],
        )

    callbacks = CallbackList(
        [
            CheckpointCallback(
                save_freq=config.CHECKPOINT_FREQ,
                save_path=str(config.MODEL_DIR),
                name_prefix=f"racing_{args.algo}",
            ),
            RaceMetricsCallback(),
        ]
    )
    final_path = config.MODEL_DIR / f"racing_{args.algo}_final"
    try:
        model.learn(total_timesteps=args.timesteps, callback=callbacks, reset_num_timesteps=args.resume is None)
    except LiveRunLimitError as exc:
        print(f"Stopped training: {exc}")
    except KeyboardInterrupt:
        print("Training interrupted.")
    finally:
        model.save(final_path)
        vec_env.close()
    print(f"Saved model to {final_path}.zip")
    return 0


if __name__ == "__main__":
    sys.exit(main())
