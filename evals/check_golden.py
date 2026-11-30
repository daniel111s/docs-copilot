"""Check the golden file: uv run python -m evals.check_golden [evals/golden/golden.jsonl]

Validates the format of every case and that every expected source (page and heading) exists in
the downloaded corpus. Prints all problems at once, or a summary when there are none. Reads only
local files: no database, no API calls.
"""

import argparse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from docs_copilot.config import get_settings
from docs_copilot.ingest.pipeline import ManifestError
from evals.golden_set import GoldenCase, GoldenSetError, check_sources, load_golden

DEFAULT_GOLDEN = Path("evals/golden/golden.jsonl")


def main(argv: Sequence[str] | None = None) -> int:
    """Returns the exit code: 0 when the file is fine, 1 when it has problems."""
    args = parse_args(argv)
    if not args.golden.exists():
        print(f"No golden file at {args.golden}")
        return 1
    try:
        cases = load_golden(args.golden)
    except GoldenSetError as error:
        print_problems(error.problems)
        return 1

    try:
        problems = check_sources(cases, args.corpus, args.version)
    except ManifestError as error:  # corpus not downloaded, other version or changed files
        print(error)
        return 1
    if problems:
        print_problems(problems)
        return 1
    print(summary(cases))
    return 0


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check the golden set file.")
    parser.add_argument("golden", nargs="?", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--corpus", type=Path, help="downloaded docs (default: from settings)")
    parser.add_argument("--version", help="Spring Boot version (default: from settings)")
    args = parser.parse_args(argv)
    # Settings are read only when needed, so tests can pass everything on the command line.
    if args.corpus is None or args.version is None:
        settings = get_settings()
        args.corpus = args.corpus or settings.corpus_dir
        args.version = args.version or settings.spring_boot_version
    return args


def print_problems(problems: list[str]) -> None:
    print(f"{len(problems)} problem(s):")
    for problem in problems:
        print(f"  {problem}")


def summary(cases: list[GoldenCase]) -> str:
    answerable = sum(case.answerable for case in cases)
    lines = [
        f"OK: {len(cases)} cases, {answerable} answerable, "
        f"{len(cases) - answerable} not in the docs",
        "By category:",
    ]
    for category, count in sorted(Counter(case.category for case in cases).items()):
        lines.append(f"  {category.value}: {count}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
