# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Offline tests for the GLM-5.3 SDK download and verification path."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "dockerfile" / "install.sh"


class InputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def run_script(self, *args):
        # A curl invocation must never be needed for these negative cases.
        return subprocess.run(
            ["bash", "-c", 'curl() { echo unexpected-download >&2; exit 42; }; '
             'source "$@"', "test", SCRIPT, self.directory, *args],
            capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"},
        )

    def test_missing_archive(self):
        result = self.run_script("--check-inputs")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Missing or empty input: sglang-v0.5.17-src.tar.gz", result.stderr)

    def test_bad_archive_stops_before_download(self):
        archive = self.directory / "sglang-v0.5.17-src.tar.gz"
        archive.write_bytes(b"not the pinned archive")
        result = self.run_script("--fetch-only")
        self.assertEqual(result.returncode, 1)
        self.assertIn("FAILED", result.stdout)
        self.assertNotIn("unexpected-download", result.stderr)
        self.assertEqual(list(self.directory.iterdir()), [archive])


if __name__ == "__main__":
    unittest.main()
