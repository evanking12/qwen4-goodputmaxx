"""Offline regression checks for the local Qwen desktop launcher."""
import json
import mmap
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from expert_order import by_layer
from full_gpu import desktop_ple_io, desktop_prompt_env, desktop_settings, make_profile, verify_ple
from ple import table_pages
from vram import ple_mapping


class DesktopTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_fewrows_is_opt_in(self):
        current = desktop_prompt_env(131072)
        self.assertEqual(current["STRATA_PF_FEWROWS"], "0")
        self.assertEqual(current["STRATA_DEQUANT_WIDE"], "1")
        self.assertNotIn("STRATA_QSA_SPLIT_ATTN", desktop_prompt_env(8192))
        os.environ["STRATA_PF_FEWROWS"] = "1"
        self.assertEqual(desktop_prompt_env(131072), dict(current, STRATA_PF_FEWROWS="1"))
        os.environ["STRATA_PF_FEWROWS"] = "auto"
        with self.assertRaises(SystemExit):
            desktop_prompt_env(131072)

    @patch.dict(os.environ, {}, clear=True)
    def test_table_defaults_and_overrides(self):
        self.assertEqual(desktop_ple_io("dflash2"), "ram")
        self.assertEqual(desktop_ple_io("mtp"), "auto")
        for mode in ("auto", "direct", "ram"):
            os.environ["QWEN_PLE_IO"] = mode
            self.assertEqual(desktop_ple_io("dflash2"), mode)
        os.environ["QWEN_PLE_IO"] = ""
        with self.assertRaises(SystemExit):
            desktop_ple_io("dflash2")

    def test_table_verification(self):
        for state in ("loaded (not locked)", "locked in RAM"):
            verify_ple(f"strata generate: PLE table {state} (--ple-io ram) in 1.3 s", "ram")
        with self.assertRaises(SystemExit):
            verify_ple("strata generate: PLE direct read probe", "ram")

    @patch.dict(os.environ, {"QWEN_PLE_IO": "ram"})
    def test_benchmark_does_not_inherit_table_setting(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Path, "is_file", return_value=True), \
                patch("os.access", return_value=True):
            args = json.loads(make_profile(Path(folder)).read_text())["args"]
            self.assertNotIn("--ple-io", args)
            for mode in ("ram", "direct"):
                profile = make_profile(Path(folder), ple_io=mode)
                config = json.loads(profile.read_text())
                for key in ("args", "args_written", "args_derived"):
                    self.assertEqual(config[key], args + ["--ple-io", mode])

    def test_table_pages(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table"
            with path.open("wb") as f:
                f.truncate(mmap.PAGESIZE * 2 + 1)
            self.assertEqual(table_pages(path, warm=True), (3, 3))
            self.assertEqual(table_pages(path), (3, 3))
            self.assertEqual(path.read_bytes(), bytes(mmap.PAGESIZE * 2 + 1))

    def test_table_smaps_ignores_other_files(self):
        lines = b"""100-200 r--p 0 00:00 1 /a table
Size: 12 kB
Rss: 8 kB
Locked: 4 kB
200-300 r--p 0 00:00 2 /other
Size: 200 kB
Rss: 190 kB
Locked: 8 kB
""".splitlines()
        self.assertEqual(ple_mapping(lines, b"/a table"), (12, 8, 4))
        self.assertEqual(ple_mapping(lines, b"/missing"), (0, 0, 0))

    @patch.dict(os.environ, {}, clear=True)
    def test_default_and_alternative_windows(self):
        self.assertEqual(desktop_settings(131072, 1), (True, 10240, 10240, 9612, 2048))
        self.assertEqual(desktop_settings(262144, 1), (False, 5606, 7680, 7209, 1024))
        self.assertEqual(desktop_settings(65536, 1), (False, 10240, 10240, 9612, 1024))
        for context in (8192, 32768):
            self.assertEqual(desktop_settings(context, 1), (False, 10240, 10240, 9612, 2048))
        fixed = (False, 5608, 7680, 7209, 1024)
        self.assertEqual(desktop_settings(131072, 2), fixed)
        os.environ["QWEN_ELASTIC"] = "0"
        self.assertEqual(desktop_settings(131072, 1), fixed)

    @patch.dict(os.environ, {"QWEN_ELASTIC": "1"})
    def test_explicit_elastic_requires_the_measured_geometry(self):
        for context, parallel in ((65536, 1), (262144, 1), (131072, 2)):
            with self.assertRaises(SystemExit):
                desktop_settings(context, parallel)
        os.environ["QWEN_ELASTIC"] = "maybe"
        with self.assertRaises(SystemExit):
            desktop_settings(131072, 1)

    def test_layer_order_preserves_per_layer_slots_and_rebuilds_inverse(self):
        header = struct.pack("<4s5I", b"STRP", 1, 40, 256, 10240, 10240)
        pairs = b"".join(struct.pack("<HH", l, e) for e in reversed(range(256)) for l in range(40))
        rank = header + pairs + bytes(4 * 10240)
        ordered = by_layer(rank)
        self.assertEqual(ordered, by_layer(ordered))
        inverse = struct.unpack_from("<10240i", ordered, 24 + 10240 * 4)
        for i, (l, e) in enumerate(struct.iter_unpack("<HH", ordered[24:24 + 10240 * 4])):
            self.assertEqual((l, e), (i // 256, 255 - i % 256))
            self.assertEqual(inverse[l * 256 + e], i)
        for invalid in (rank[:-4], rank[:24] + rank[28:32] + rank[28:]):
            with self.assertRaises(ValueError):
                by_layer(invalid)


class ReadinessTests(unittest.TestCase):
    @patch.object(Path, "read_bytes")
    def test_price_and_policy_are_verified_on_the_engine(self, read):
        import vram
        expected = b"QWEN_CONTEXT_D6=scaled\0CTX6_PRICE=0.75\0"
        read.return_value = expected + b"OTHER=ignored\0"
        self.assertIn("price 0.75", vram.tool_policy(1, require_default=True))
        for env in (b"", expected.replace(b"0.75", b"0.94"), expected.replace(b"scaled", b"refit"),
                    expected + b"CTX6_BRANCH_MS=0.08\0"):
            read.return_value = env
            self.assertIn("differs", vram.tool_policy(1))
            with self.assertRaises(SystemExit):
                vram.tool_policy(1, require_default=True)
        read.side_effect = PermissionError()
        self.assertIn("unverified", vram.tool_policy(1))

    @patch("vram.HTTP.open")
    @patch("vram.get")
    def test_prepare_loads_only_unloaded_desktop(self, get, post):
        import vram
        from full_gpu import MODEL

        ready = dict(model=MODEL, loaded=True, concurrency={"serving": 1}, activity={"in_flight": 0})
        get.side_effect = [dict(ready, loaded=False), ready]
        self.assertTrue(vram.prepare(1))
        self.assertEqual(post.call_args.args[0].full_url, vram.BASE + "/load")
        post.reset_mock()
        get.side_effect = [ready, dict(ready, activity={"in_flight": 1}), ready, dict(ready, model="other")]
        self.assertTrue(vram.prepare(1))
        self.assertFalse(vram.prepare(1))
        with self.assertRaises(ValueError):
            vram.prepare(2)
        with self.assertRaises(ValueError):
            vram.prepare(1)
        post.assert_not_called()

    @patch("vram.get", return_value={"live": {"state": "unloaded"}})
    @patch("vram.Monitor")
    def test_stale_metrics_never_prove_residency(self, monitor, get):
        import vram
        with self.assertRaisesRegex(RuntimeError, "unloaded"):
            vram.live_snapshot()
        monitor.assert_not_called()

    @patch("builtins.print")
    @patch("vram.table_pages", return_value=(2, 2))
    @patch("vram.ple_mapping", return_value=(8, 8, 0))
    @patch.object(Path, "open")
    def test_only_explicit_start_warms_ram(self, opened, mapping, pages, output):
        import vram
        for mode, warm in [(b"direct", True), (b"auto", True), (b"ram", False), (b"ram", True)]:
            vram.show_ple(1, [b"--ple-gguf", b"table", b"--ple-io", mode], warm=warm)
            pages.assert_called_with(b"table", warm=warm and mode == b"ram")
