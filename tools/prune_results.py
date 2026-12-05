#!/usr/bin/env python3
"""Prune intermediate chained-part state, offline and dry-run by default."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import stat


PART = re.compile(r"(.+)-p([0-9]+)$")
BLOBS = {".pt", ".pkl", ".npz", ".safetensors"}
PROTECTED = {".json", ".log", ".md", ".txt", ".csv"}
DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results"


def size_arg(value):
    """Accept bytes or a binary K/KB/KiB, M/MB/MiB, G/GB/GiB suffix."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMG]?)(?:I?B)?", value.upper())
    if not match:
        raise argparse.ArgumentTypeError("use bytes or a size such as 1MB")
    return int(float(match[1]) * 1024 ** (" KMG".index(match[2]) if match[2] else 0))


def human_size(size):
    return f"{size:,} bytes ({size / 1024**2:.2f} MiB)"


@contextmanager
def dispatcher_guard(experiment):
    """Hold an existing dispatcher lock while checking state and pruning.

    Do not create a lock: even a dry run must leave the tree unchanged.
    Stale, unlocked lock files are safe; errors fail closed.
    """
    lock = None
    try:
        lock_path = experiment / "dispatch.lock"
        if lock_path.is_symlink():
            yield "dispatch.lock is a symlink"
            return
        try:
            lock = lock_path.open("rb")
        except FileNotFoundError:
            pass
        if lock is not None:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield "dispatch.lock is held by a live process"
                return
        state_path = experiment / "dispatch.json"
        if state_path.is_symlink():
            yield "dispatch.json is a symlink"
            return
        try:
            raw = state_path.read_text()
        except FileNotFoundError:
            raw = None
        if raw is not None:
            try:
                state = json.loads(raw)
            except (ValueError, UnicodeError):
                yield "cannot validate dispatch.json"
                return
            jobs = state.get("jobs") if isinstance(state, dict) else None
            if not isinstance(jobs, list) or any(not isinstance(j, dict) for j in jobs):
                yield "cannot validate dispatch.json jobs"
                return
            if any(j.get("status") != "complete" for j in jobs):
                yield "dispatch.json has jobs not yet complete"
                return
        yield None
    finally:
        if lock is not None:
            lock.close()


def candidates(experiment, min_size):
    """Return regular blobs within earlier parts; never traverse symlinks."""
    parts = {}
    files = []

    def walk_error(error):
        raise error

    for root, dirs, names in os.walk(experiment, followlinks=False, onerror=walk_error):
        root = Path(root)
        dirs[:] = sorted(d for d in dirs if not (root / d).is_symlink())
        if root != experiment:
            match = PART.fullmatch(root.name)
            if match:
                parts[root] = (match[1], int(match[2]))
        files.extend(root / name for name in sorted(names))
    latest = {}
    for life, number in parts.values():
        latest[life] = max(latest.get(life, number), number)
    found = []
    for path in files:
        suffix = path.suffix.lower()
        if suffix in PROTECTED or not (suffix in BLOBS or path.name.startswith("checkpoint")):
            continue
        ancestors = [parts[p] for p in path.parents if p in parts]
        if not ancestors or any(number == latest[life] for life, number in ancestors):
            continue
        info = path.lstat()
        if stat.S_ISREG(info.st_mode) and info.st_size >= min_size:
            found.append((path, info.st_size))
    return found


def prune(results, exclude=(), min_size=1024**2, apply=False):
    total = count = 0
    errors = False
    for experiment in sorted(results.iterdir()):
        if experiment.is_symlink() or not experiment.is_dir():
            continue
        if experiment.name in exclude:
            print(f"{experiment.name}: SKIP (excluded)")
            continue
        try:
            with dispatcher_guard(experiment) as reason:
                if reason:
                    print(f"{experiment.name}: SKIP ({reason})")
                    continue
                found = candidates(experiment, min_size)
                subtotal = 0
                for path, size in found:
                    if apply:
                        path.unlink()
                    print(f"  {'DELETE' if apply else 'WOULD DELETE'} {path}: {human_size(size)}")
                    subtotal += size
                    total += size
                    count += 1
                print(f"{experiment.name}: {len(found)} files, {human_size(subtotal)}")
        except (OSError, UnicodeError):
            # Do not echo arbitrary file contents or exception payloads.
            print(f"{experiment.name}: SKIP/ERROR (cannot safely inspect or prune files)")
            errors = True
    print(f"{'Deleted' if apply else 'Would delete'} total: {count} files, {human_size(total)}")
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS,
                        help="results tree (default: repository results/)")
    parser.add_argument("--apply", action="store_true", help="delete listed files")
    parser.add_argument("--exclude", nargs="+", default=[], action="extend", metavar="EXP")
    parser.add_argument("--min-size", type=size_arg, default=1024**2,
                        help="minimum file size, inclusive (default: 1 MiB; e.g. 10MB)")
    args = parser.parse_args()
    if args.results.is_symlink() or not args.results.is_dir():
        parser.error("results must be an existing directory, not a symlink")
    return prune(args.results, args.exclude, args.min_size, args.apply)


if __name__ == "__main__":
    raise SystemExit(main())
