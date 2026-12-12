"""Command line entry point: ``python -m roads {train,predict}``."""

from __future__ import annotations

import argparse
import sys

from roads import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="roads",
        description="Road centreline extraction from satellite tiles (HOTOSM, Zindi 2026).",
    )
    parser.add_argument("--version", action="version", version=f"roads {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    from roads.predict import add_arguments as add_predict_arguments
    from roads.train import add_arguments as add_train_arguments

    add_train_arguments(
        subparsers.add_parser("train", help="train a U-Net on the competition tiles")
    )
    add_predict_arguments(
        subparsers.add_parser("predict", help="vectorise tiles into a submission CSV")
    )
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
