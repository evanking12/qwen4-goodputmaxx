"""Current Strata profiles must work in a checkout without compiled executables."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import full_gpu


class CurrentTests(unittest.TestCase):
    def test_control_versions(self):
        with tempfile.TemporaryDirectory() as folder:
            terminal = Path(folder)
            with self.assertRaises(ValueError):
                full_gpu.terminal_version(terminal)
            for version in ("0.1.83", "0.1.84"):
                (terminal / "VERSION").write_text(version + "\n")
                self.assertEqual(full_gpu.terminal_version(terminal), version)
            (terminal / "VERSION").write_text("0.1.77")
            with self.assertRaises(ValueError):
                full_gpu.terminal_version(terminal)

    @patch.dict(full_gpu.os.environ, {}, clear=True)
    @patch.object(Path, "is_file", return_value=True)
    @patch.object(Path, "read_bytes", return_value=b"rank")
    @patch.object(full_gpu, "by_layer", return_value=b"ordered")
    def test_packaged_profile_matches_the_custom_inputs(self, *_):
        with tempfile.TemporaryDirectory() as folder:
            def config(packaged):
                path = full_gpu.make_profile(
                    Path(folder), mtp_window=6, mmap_experts=True, context=131072,
                    chat_defaults=True, elastic=True, ple_io="ram", packaged=packaged,
                    prompt_env=full_gpu.desktop_prompt_env(131072))
                return json.loads(path.read_text())
            with patch("os.access", return_value=False):
                available = config(True)
                with self.assertRaises(SystemExit):
                    config(False)
            with patch("os.access", return_value=True):
                compiled = config(False)
            self.assertEqual(available.pop("exe"), "component:strata-q4-lite")
            self.assertTrue(compiled.pop("exe").endswith("/bin/strata"))
            self.assertEqual(available, compiled)
            self.assertEqual(available["env"]["STRATA_NATIVE_DENSE_ARENA"], "1")
            self.assertNotIn("STRATA_DENSE_ARENA", available["env"])
            self.assertNotIn("QWEN_CONTEXT_D6", available["env"])
            self.assertIn("--kv-grow", available["args"])
