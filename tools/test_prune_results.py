"""Offline regressions: all fixtures and deletion checks stay in temporary trees."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import prune_results as pruning


class PruneResultsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.results.mkdir()

    def file(self, relative, data=b"blob"):
        path = self.results / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def state(self, experiment, jobs):
        return self.file(f"{experiment}/dispatch.json", json.dumps({"jobs": jobs}).encode())

    def run_prune(self, **kwargs):
        output = io.StringIO()
        with redirect_stdout(output):
            status = pruning.prune(self.results, **kwargs)
        return status, output.getvalue()

    def test_parts_at_any_depth_and_protected_files(self):
        expected = set()
        for name in ("model.pt", "part.pkl", "state.npz", "model.safetensors",
                     "checkpoint", "checkpoint.bin"):
            expected.add(self.file(f"exp/kernels/life-a-p2/nested/{name}"))
        # Numeric ordering and grouping across depths, not lexical ordering.
        final = self.file("exp/elsewhere/life-a-p10/checkpoint.pt")
        for name in ("checkpoint.json", "checkpoint.log", "checkpoint.md",
                     "checkpoint.txt", "checkpoint.csv", "notes.json", "unknown.bin"):
            self.file(f"exp/kernels/life-a-p2/{name}")
        self.file("exp/other-p1/model.pt")  # Its only part is final.
        self.file("exp/no-part/checkpoint.pt")
        self.file("exp/life-a-p10/inside-p1/model.pt")  # Entire final subtree is safe.
        self.file("exp/inside-p2/model.pt")
        self.assertEqual(set(dict(pruning.candidates(self.results / "exp", 0))), expected)
        self.assertTrue(final.exists())

    def test_dry_run_cli_leaves_everything_unchanged(self):
        self.file("exp/life-p1/checkpoint.pt", b"x" * 1024**2)
        self.file("exp/life-p2/checkpoint.pt")
        self.state("exp", [{"status": "complete"}])
        self.file("exp/dispatch.lock", b"stale lock")
        before = {p.relative_to(self.results): p.read_bytes()
                  for p in self.results.rglob("*") if p.is_file()}
        result = subprocess.run(
            [sys.executable, str(Path(pruning.__file__)), "--results", str(self.results)],
            text=True, capture_output=True, check=True)
        after = {p.relative_to(self.results): p.read_bytes()
                 for p in self.results.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertIn("WOULD DELETE", result.stdout)
        self.assertIn("exp: 1 files", result.stdout)
        self.assertIn("1,048,576 bytes", result.stdout)

    def test_live_lock_skips_even_with_complete_jobs(self):
        blob = self.file("running/life-p1/checkpoint.pt")
        self.file("running/life-p2/checkpoint.pt")
        self.state("running", [{"status": "complete"}])
        # Separate process holds precisely the same flock used by dispatchers.
        code = ("import fcntl, sys; "
                "f = open(sys.argv[1], 'w'); "
                "fcntl.flock(f, fcntl.LOCK_EX); "
                "print('ready', flush=True); sys.stdin.read()")
        with subprocess.Popen([sys.executable, "-c", code,
                               str(self.results / "running/dispatch.lock")],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            try:
                self.assertEqual(proc.stdout.readline().strip(), "ready")
                status, output = self.run_prune(min_size=0)
                self.assertEqual(status, 0)
                self.assertIn("held by a live process", output)
                self.assertNotIn("WOULD DELETE", output)
                self.assertTrue(blob.exists())
            finally:
                proc.communicate(timeout=5)
        # Stale lock must not protect a completed experiment.
        self.assertIn("WOULD DELETE", self.run_prune(min_size=0)[1])

    def test_unfinished_invalid_and_excluded_experiments_skipped(self):
        for name, status in (("pending", "pending"), ("active", "active"),
                             ("failed", "failed"), ("missing", None)):
            self.file(f"{name}/life-p1/model.pt")
            self.file(f"{name}/life-p2/model.pt")
            self.state(name, [{"status": status}])
        for name, raw in (("invalid", b"{"), ("badjobs", b'{"jobs": {}}')):
            self.file(f"{name}/life-p1/model.pt")
            self.file(f"{name}/life-p2/model.pt")
            self.file(f"{name}/dispatch.json", raw)
        self.file("excluded/life-p1/model.pt")
        self.file("excluded/life-p2/model.pt")
        status, output = self.run_prune(min_size=0, exclude=["excluded"])
        self.assertEqual(status, 0)
        self.assertEqual(output.count(": SKIP"), 7)
        self.assertNotIn("WOULD DELETE", output)

    def test_min_size_symlinks_and_temporary_deletion(self):
        large = self.file("exp/life-p1/model.pt", b"abcd")
        small = self.file("exp/life-p1/small.pkl", b"a")
        final = self.file("exp/life-p2/model.pt", b"abcd")
        outside = Path(self.tmp.name) / "outside"
        outside.mkdir()
        target = outside / "checkpoint.pt"
        target.write_bytes(b"abcd")
        (large.parent / "link.pt").symlink_to(target)
        (large.parent / "linked").symlink_to(outside, target_is_directory=True)
        (self.results / "linked-exp").symlink_to(outside, target_is_directory=True)
        self.assertEqual(pruning.candidates(self.results / "exp", 4), [(large, 4)])
        # Exercise deletion only through the function on this temporary fixture;
        # never invoke the CLI with --apply.
        status, output = self.run_prune(min_size=4, apply=True)
        self.assertEqual(status, 0)
        self.assertFalse(large.exists())
        self.assertTrue(all(p.exists() for p in (small, final, target)))
        self.assertIn("Deleted total: 1 files, 4 bytes", output)

    def test_size_units(self):
        for value in ("1M", "1MB", "1MiB"):
            self.assertEqual(pruning.size_arg(value), 1024**2)
        self.assertEqual(pruning.size_arg("0"), 0)
        self.assertEqual(pruning.size_arg("1.5KB"), 1536)


if __name__ == "__main__":
    unittest.main()
