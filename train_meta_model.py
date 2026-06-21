"""CLI entry-point: train the meta-learning classifiers.

Usage:
    python train_meta_model.py [--per-shape N]

Defaults to 100 datasets per shape (500 total, matching the thesis).
Drop --per-shape to a smaller value (e.g. 20) for a quick smoke test.
"""

from __future__ import annotations

import argparse

from clusterpick.train import MODELS_DIR, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-shape", type=int, default=100, help="Datasets per shape (default: 100)")
    parser.add_argument("--out", default=str(MODELS_DIR), help="Output directory for trained artifacts")
    args = parser.parse_args()
    train(per_shape=args.per_shape, models_dir=__import__("pathlib").Path(args.out))


if __name__ == "__main__":
    main()
