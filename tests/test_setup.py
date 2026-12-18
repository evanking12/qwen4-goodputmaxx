"""Exercise first-run paths without a network, service or accelerator."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
import check


class SetupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.ple = self.folder / check.PLE_NAME
        self.data = b"sample"
        self.digest = hashlib.sha256(self.data).hexdigest()

    def download(self, cmd, **kwargs):
        self.assertEqual(cmd[-1], check.PLE_URL)
        self.assertIn("=https", cmd)
        self.assertTrue(kwargs["check"])
        Path(cmd[cmd.index("--output") + 1]).write_bytes(self.data)

    def test_verified_install_and_no_overwrite(self):
        with patch.object(check, "PLE_SIZE", len(self.data)), patch.object(
                subprocess, "run", side_effect=self.download) as run:
            check.fetch_ple(self.ple, self.digest)
            self.assertEqual(self.ple.read_bytes(), self.data)
            with self.assertRaisesRegex(SystemExit, "overwrite"):
                check.fetch_ple(self.ple, self.digest)
            self.assertEqual(run.call_count, 1)
        self.assertEqual(list(self.folder.iterdir()), [self.ple])

    def test_bad_hash_discards_download(self):
        with patch.object(check, "PLE_SIZE", len(self.data)), patch.object(
                subprocess, "run", side_effect=self.download):
            with self.assertRaisesRegex(SystemExit, "verification failed"):
                check.fetch_ple(self.ple, "0" * 64)
        self.assertFalse(list(self.folder.iterdir()))

    def test_existing_link_is_untouched(self):
        self.ple.symlink_to(self.folder / "missing")
        with patch.object(subprocess, "run") as run:
            with self.assertRaisesRegex(SystemExit, "overwrite"):
                check.fetch_ple(self.ple, self.digest)
            run.assert_not_called()
        self.assertTrue(self.ple.is_symlink())

    def test_missing_pack_never_triggers_download(self):
        with patch.object(check.profile, "BASE", self.folder), patch.object(
                sys, "argv", ["check.py", "--stock", "--fetch-ple"]), patch.object(check, "fetch_ple") as fetch:
            with self.assertRaisesRegex(SystemExit, "docs/run.md"):
                check.main()
            fetch.assert_not_called()

    def test_auto_start_uses_packaged_engine_and_preserves_active_service(self):
        # Only the systemd environment is relevant here. Stub heavy startup and clients.
        for command, body in {
            "systemctl": 'exit "$IS_IDLE"',
            "systemd-run": 'echo "$@"',
            "python3": 'echo "$@"',
            "opencode": 'echo opencode',
        }.items():
            path = self.folder / command
            path.write_text("#!/bin/sh\n" + body + "\n")
            path.chmod(0o755)
        for client in ("chat", "opencode"):
            for idle in (0, 1):
                env = dict(PATH=f"{self.folder}:/usr/bin:/bin", HOME=str(self.folder), IS_IDLE=str(idle))
                result = subprocess.check_output([ROOT / "runtime/qwen", client], env=env, text=True)
                self.assertIn("--chat" if client == "chat" else "opencode", result)
                if idle:
                    self.assertIn("check.py --stock", result)
                    for key in ("QWEN_PACKAGED=1", "QWEN_DFLASH_POLICY=stock", "QWEN_EXPERT_KERNEL=stock",
                                "QWEN_TOOL_SCHEDULER=off", "QWEN_DRAFTING=dflash2"):
                        self.assertIn("--setenv=" + key, result)
                else:
                    self.assertNotIn("--setenv", result)
