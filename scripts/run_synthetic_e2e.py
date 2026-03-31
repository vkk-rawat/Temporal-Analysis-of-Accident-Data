from __future__ import annotations

import argparse
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the synthetic Kolkata smoke test end to end.")
    parser.add_argument("--config", default="configs/kolkata_smoke_test.yaml", help="Path to experiment config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    commands = [
        [sys.executable, "-m", "preprocessing.generate_synthetic_data", "--config", args.config],
        [sys.executable, "-m", "preprocessing.build_dataset", "--config", args.config],
        [sys.executable, "-m", "training.train", "--config", args.config],
        [sys.executable, "-m", "evaluation.evaluate", "--config", args.config],
        [sys.executable, "-m", "evaluation.export_predictions", "--config", args.config],
    ]

    for command in commands:
        print(f"Running: {' '.join(command)}")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
