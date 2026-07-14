#!/usr/bin/env python3
"""Print a file tree of configs/, scripts/, src/ — only .py, .yaml, .yml, .sh files."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET_DIRS = ["configs", "scripts", "src"]
EXTS = {".py", ".yaml", ".yml", ".sh"}


def walk(directory: Path, prefix: str = "") -> None:
    entries = sorted(
        [p for p in directory.iterdir()
         if p.is_dir() or p.suffix in EXTS],
        key=lambda p: (p.is_file(), p.name.lower()),
    )
    # drop empty dirs (no matching files anywhere beneath them)
    entries = [p for p in entries if p.is_file() or _has_match(p)]

    for i, p in enumerate(entries):
        last = i == len(entries) - 1
        connector = "└── " if last else "├── "
        print(f"{prefix}{connector}{p.name}{'/' if p.is_dir() else ''}")
        if p.is_dir():
            walk(p, prefix + ("    " if last else "│   "))


def _has_match(directory: Path) -> bool:
    return any(f.suffix in EXTS for f in directory.rglob("*") if f.is_file())


def main() -> None:
    for name in TARGET_DIRS:
        d = ROOT / name
        if not d.exists():
            continue
        print(f"{name}/")
        walk(d)
        print()


if __name__ == "__main__":
    main()
