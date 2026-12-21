import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "slurm" / "train_visual_luigi.sbatch"


class SlurmVisualDolphinTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.repo = root / "repo"
        self.home = root / "home"
        self.repo.mkdir()
        self.home.mkdir()
        launcher = self.repo / "linux" / "train_visual_luigi.sh"
        launcher.parent.mkdir()
        launcher.write_text('printf "selected=%s\\n" "$DOLPHIN_EXE"\n')
        self.env = os.environ.copy()
        self.env.pop("DOLPHIN_EXE", None)
        self.env.update(SLURM_SUBMIT_DIR=str(self.repo), HOME=str(self.home),
                        TMPDIR=str(root), SLURM_JOB_ID="test")

    def executable(self, root):
        path = root / "dolphin-src" / "build" / "Binaries" / "dolphin-emu-nogui"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
        return path

    def run_wrapper(self):
        return subprocess.run(["bash", str(SCRIPT)], env=self.env, text=True,
                              capture_output=True, timeout=20)

    def test_home_build_is_used_when_repo_build_is_missing(self):
        path = self.executable(self.home)
        result = self.run_wrapper()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"selected={path}", result.stdout)

    def test_repo_build_takes_precedence(self):
        path = self.executable(self.repo)
        self.executable(self.home)
        result = self.run_wrapper()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"selected={path}", result.stdout)

    def test_explicit_override_is_respected(self):
        self.executable(self.repo)
        path = self.executable(self.home)
        self.env["DOLPHIN_EXE"] = str(path)
        result = self.run_wrapper()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"selected={path}", result.stdout)

    def test_missing_override_fails_without_fallback(self):
        self.executable(self.home)
        self.env["DOLPHIN_EXE"] = str(self.home / "missing")
        result = self.run_wrapper()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Headless Dolphin executable not found", result.stderr)
        self.assertIn(self.env["DOLPHIN_EXE"], result.stderr)


if __name__ == "__main__":
    unittest.main()