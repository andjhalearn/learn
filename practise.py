#!/usr/bin/env python3
"""Navigator for the whole course.

    ./run topics              every topic, in order, with its status
    ./run check               grade every topic that has a check.py
    ./run check simple        grade the topics whose path matches "simple"

Status is derived from the files on disk, so nothing to keep in sync:

    ready    scratch.py + with_library.py + check.py exist -- go
    partial  a README and folder exist, exercise not written yet
    solved   your check.py passes
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ML = ROOT / "ml"
VENV_PY = ROOT / ".venv" / "bin" / "python"

FAMILIES = [
    ("preprocessing", "Preprocessing"),
    ("supervised-learning", "Supervised learning"),
    ("unsupervised-learning", "Unsupervised learning"),
    ("model-selection", "Model selection"),
    ("neural-networks", "Neural networks"),
]

NUMBER_PREFIX = re.compile(r"^\d+-")


def pretty(name: str) -> str:
    return NUMBER_PREFIX.sub("", name).replace("-", " ")


def is_topic(path: Path) -> bool:
    """A leaf directory that is not a solution/ or __pycache__ folder."""
    if path.name in {"solution", "__pycache__"}:
        return False
    children = [p for p in path.iterdir() if p.is_dir() and p.name not in {"solution", "__pycache__"}]
    return not children


def find_topics() -> list[Path]:
    topics: list[Path] = []
    for family, _ in FAMILIES:
        base = ML / family
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_dir() and is_topic(path):
                topics.append(path)
    return topics


def status_of(topic: Path) -> tuple[str, str]:
    has_check = (topic / "check.py").exists()
    has_stub = (topic / "scratch.py").exists()
    has_solution = (topic / "solution").is_dir()
    has_readme = (topic / "README.md").exists()

    if has_check and has_stub:
        return "ready", "exercise ready -- run ./run check"
    if has_solution and not has_stub:
        return "reference", "worked example only, exercise not written yet"
    if has_readme:
        return "partial", "notes only"
    return "empty", "nothing here yet"


def run_check(topic: Path) -> bool | None:
    """Returns True/False for pass/fail, or None if there is no check.py."""
    check = topic / "check.py"
    if not check.exists():
        return None

    interpreter = str(VENV_PY) if VENV_PY.exists() else sys.executable
    result = subprocess.run(
        [interpreter, "check.py"], cwd=topic, capture_output=True, text=True
    )
    sys.stdout.write(result.stdout)
    if result.stderr.strip():
        sys.stdout.write(result.stderr)
    return result.returncode == 0


def list_topics(filter_text: str | None) -> None:
    topics = find_topics()
    if filter_text:
        topics = [t for t in topics if filter_text.lower() in str(t).lower()]

    if not topics:
        print("No topics matched.")
        return

    current_family = None
    current_group = None
    ready = 0

    for topic in topics:
        rel = topic.relative_to(ML)
        family = rel.parts[0]

        if family != current_family:
            label = dict(FAMILIES).get(family, pretty(family))
            print(f"\n  {label.upper()}")
            current_family, current_group = family, None

        # The directory between the family and the topic, when there is one --
        # e.g. "linear regression" inside supervised-learning.
        group = rel.parts[1] if len(rel.parts) > 2 else None
        if group != current_group:
            if group:
                print(f"    {pretty(group)}")
            current_group = group

        state, note = status_of(topic)
        if state == "ready":
            ready += 1

        mark = {"ready": "[ ready ]", "reference": "[  ref  ]", "partial": "[ todo  ]", "empty": "[ todo  ]"}[state]
        indent = "      " if group else "    "
        print(f"{indent}{mark} {pretty(topic.name):<34} {note}")

    print(f"\n  {len(topics)} topics, {ready} with an exercise ready to do.")
    print("  Start one:   cd ml/<path>   then open README.md\n")


def check_topics(filter_text: str | None) -> int:
    topics = [t for t in find_topics() if (t / "check.py").exists()]
    if filter_text:
        topics = [t for t in topics if filter_text.lower() in str(t).lower()]

    if not topics:
        print("No topic with a check.py matched.")
        return 0

    failures = 0
    for topic in topics:
        if run_check(topic) is False:
            failures += 1

    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("filter", nargs="?", default=None)
    args = parser.parse_args()

    if args.check:
        return check_topics(args.filter)

    list_topics(args.filter)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
