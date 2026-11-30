"""Command-line interface for project workflows."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from geohack2026.config import load_design
from geohack2026.validation.plant import validate_design


def main(argv: Sequence[str] | None = None) -> int:
    """Run the project command-line interface."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate":
        return _validate_command(args.path)

    parser.error("A command is required.")
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="geohack")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate", help="validate a plant-design JSON file")
    validate_parser.add_argument("path", type=Path)
    return parser


def _validate_command(path: Path) -> int:
    design = load_design(path)
    report = validate_design(design)
    if report.ok:
        print(f"VALID {path}")
        return 0

    print(f"INVALID {path}")
    for issue in report.issues:
        print(f"{issue.code}\t{issue.path}\t{issue.message}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
