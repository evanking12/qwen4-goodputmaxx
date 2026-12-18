"""Offline tests for the desktop profile and its client prompt policy."""
import io
import json
import os
import unittest
from unittest.mock import Mock, patch
import ask
from full_gpu import (desktop_drafter, verify_drafter, desktop_policy, select_engine,
                      desktop_kernel, GROUPED_KERNEL, verify_kernel)
from pathlib import Path
import tempfile

MODEL = "qwen4-35b-a3b-gsq-rco-iq2_s"


class DesktopDrafter(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_presets(self):
        self.assertEqual(desktop_drafter(True), ("dflash2", 6, 8))
        self.assertEqual(desktop_drafter(False), ("mtp", 4, 12))
        os.environ["QWEN_DRAFTING"] = "mtp"
        self.assertEqual(desktop_drafter(True), ("mtp", 4, 12))
        os.environ["QWEN_DRAFTING"] = "dflash2"
        with self.assertRaises(SystemExit):
            desktop_drafter(False)
        os.environ["QWEN_DRAFTING"] = "invalid"
        with self.assertRaises(SystemExit):
            desktop_drafter(True)

    @patch.dict(os.environ, {}, clear=True)
    def test_policy(self):
        self.assertEqual(desktop_policy("dflash2"), "adaptive")
        self.assertEqual(desktop_policy("mtp"), "stock")
        for value in ("", "other", "adaptive"):
            os.environ["QWEN_DFLASH_POLICY"] = value
            with self.assertRaises(SystemExit):
                desktop_policy("mtp")
        os.environ["QWEN_DFLASH_POLICY"] = "stock"
        self.assertEqual(desktop_policy("dflash2"), "stock")
        with tempfile.TemporaryDirectory() as d:
            original = str(Path(d) / "strata")
            self.assertEqual(select_engine(original, "stock"), original)
            with self.assertRaises(SystemExit):
                select_engine(original, "adaptive")
            path = Path(d) / "adaptive/strata"
            path.parent.mkdir()
            path.touch(mode=0o755)
            self.assertEqual(select_engine(original, "adaptive"), str(path))

    @patch.dict(os.environ, {}, clear=True)
    def test_experts(self):
        self.assertEqual(desktop_kernel("adaptive"), GROUPED_KERNEL)
        self.assertEqual(desktop_kernel("stock"), "stock")
        with tempfile.TemporaryDirectory() as d:
            original = str(Path(d) / "strata")
            path = Path(d) / f"adaptive-{GROUPED_KERNEL}" / "strata"
            with self.assertRaises(SystemExit):
                select_engine(original, "adaptive", GROUPED_KERNEL)
            path.parent.mkdir()
            path.touch(mode=0o755)
            self.assertEqual(select_engine(original, "adaptive", GROUPED_KERNEL), str(path))
            with self.assertRaises(SystemExit):
                select_engine(original, "stock", GROUPED_KERNEL)
        self.assertEqual(GROUPED_KERNEL, "1909")
        os.environ["QWEN_EXPERT_KERNEL"] = "609"
        self.assertEqual(desktop_kernel("adaptive"), "609")
        old = "\n".join(f"qmoe active T={t} GU=6 DN=9" for t in range(1, 9))
        verify_kernel(old, "609")
        with self.assertRaises(SystemExit):
            verify_kernel(old, GROUPED_KERNEL)
        with self.assertRaises(SystemExit):
            desktop_kernel("stock")
        os.environ["QWEN_EXPERT_KERNEL"] = "stock"
        self.assertEqual(desktop_kernel("adaptive"), "stock")
        for value in ("", "999", GROUPED_KERNEL):
            os.environ["QWEN_EXPERT_KERNEL"] = value
            with self.assertRaises(SystemExit):
                desktop_kernel("stock")
        gu, dn = divmod(int(GROUPED_KERNEL), 100)
        markers = [f"qmoe active T={t} GU={gu} DN={dn}" for t in range(1, 9)]
        verify_kernel("", "stock")
        verify_kernel("\n".join(markers), GROUPED_KERNEL)
        with self.assertRaises(SystemExit):
            verify_kernel("\n".join(markers), "stock")
        with self.assertRaises(SystemExit):
            verify_kernel("\n".join(markers[:7]), GROUPED_KERNEL)

    def test_fail_closed(self):
        d6 = "--draft dflash2 --spec 6 --draft-conf 0.35 --draft-fallback none --draft-tap block-input\nDFlash2 drafter on (test)"
        verify_drafter({}, d6, "dflash2")
        marker = "\nstrata serve: qwen-d6 feedback v1 enabled\n"
        verify_drafter({}, d6 + marker, "dflash2", "adaptive")
        with self.assertRaises(SystemExit):
            verify_drafter({}, d6, "dflash2", "adaptive")
        with self.assertRaises(SystemExit):
            verify_drafter({}, d6 + marker, "dflash2", "stock")
        for part in ("--spec 6", "0.35", "--draft-fallback none", "DFlash2 drafter on"):
            with self.assertRaises(SystemExit):
                verify_drafter({}, d6.replace(part, ""), "dflash2")
        verify_drafter({"spec_min_p": "0.50"}, "--lookup-max-t 12:", "mtp")
        with self.assertRaises(SystemExit):
            verify_drafter({"spec_min_p": "0.50"}, d6, "mtp")

    def test_client_auto_and_overrides(self):
        http = Mock()
        for mode, width, enabled in [("dflash2", 6, True), ("dflash2", 4, False), ("mtp", 4, False)]:
            data = {"engine": {"drafting": mode, "mtp_max": width}}
            http.open.return_value = io.StringIO(json.dumps(data))
            self.assertEqual(ask.use_brief(http, "url/v1", MODEL, "high", None), enabled)
        http.reset_mock()
        for effort, override, expected in [("off", True, False), ("low", True, True), ("high", False, False)]:
            self.assertEqual(ask.use_brief(http, "url/v1", MODEL, effort, override), expected)
        self.assertFalse(ask.use_brief(http, "url/v1", "other", "low", None))
        http.open.assert_not_called()
        http.open.side_effect = OSError()
        self.assertFalse(ask.use_brief(http, "url/v1", MODEL, "low", None))

    def test_suffix_added_once(self):
        prompt = "fix\n  return 1\n"
        self.assertEqual(ask.user_text(prompt, False), prompt)
        brief = ask.user_text(prompt, True)
        self.assertEqual(brief, prompt + ask.BRIEF)
        self.assertEqual(ask.user_text(brief, True), brief)

    def test_chat_transcript(self):
        with patch.object(ask, "stream_request", return_value={"answer": "ok"}) as send, \
             patch("builtins.input", side_effect=["first","second","/quit"]), patch("builtins.print"):
            ask.chat(None, "url", MODEL, 8192, "low", brief=True)
        self.assertEqual(send.call_args.kwargs["messages"], [
            {"role": "user", "content": "first"+ask.BRIEF},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "second"+ask.BRIEF},
        ])

    def test_profiles(self):
        http = Mock()
        for mode, suffix in ask.PROFILES.items():
            self.assertEqual(ask.instruction(http,"url",MODEL,"low",mode,None),suffix)
            self.assertEqual(ask.instruction(http,"url",MODEL,"off",mode,None),"")
            self.assertEqual(ask.user_text(ask.user_text("x",suffix),suffix),"x"+suffix)
        self.assertEqual(ask.PROFILES["speed"],ask.BRIEF)
        self.assertNotIn("short",ask.PRECISION)
        self.assertEqual(ask.instruction(http,"url",MODEL,"low","precision",False),"")
        http.open.assert_not_called()

    def test_profile_cli(self):
        for options,suffix in [([],ask.PRECISION),(["--profile","speed"],ask.BRIEF),
                               (["--profile","concise"],ask.BRIEF),(["--profile","precise"],ask.PRECISION),
                               (["--no-concise"],""),(["--profile","terms"],ask.TERMS),
                               (["--reasoning-effort","off"],"")]:
            with patch.dict(os.environ,{"QWEN_REASONING_PROFILE":"precision"}), \
                 patch("sys.argv",["ask","--json","hello",*options]), patch("builtins.print"), \
                 patch.object(ask.urllib.request,"build_opener") as opener, \
                 patch.object(ask,"stream_request",return_value={"content_chunk_ms":[]}) as send:
                opener.return_value.open.return_value=io.StringIO(json.dumps({"data":[{"id":MODEL}]}))
                ask.main()
                self.assertEqual(send.call_args.args[3],"hello"+suffix)
                self.assertEqual(send.call_args.kwargs["reasoning_budget"], 1024 if suffix == ask.BRIEF else None)

    def test_low_concise_default_and_overrides(self):
        cases = [
            ([], 1024), (["--chat"], 1024), (["--concise"], 1024),
            (["--no-reasoning-budget"], None), (["--tokens", "1024"], None),
            (["--reasoning-budget", "3072"], 3072), (["--chat", "--reasoning-budget", "3072"], 3072),
            (["--reasoning-effort", "medium"], None), (["--no-concise"], None),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags), patch.dict(os.environ, {"QWEN_REASONING_PROFILE": "auto"}), \
                    patch("sys.argv", ["ask", *flags, *([] if "--chat" in flags else ["--json"])]), \
                    patch("builtins.input", side_effect=["question", "/quit"]), patch("builtins.print"), \
                    patch.object(ask.urllib.request, "build_opener") as opener, \
                    patch.object(ask, "stream_request", return_value={"content_chunk_ms": [], "answer": "ok"}) as send:
                opener.return_value.open.side_effect = [
                    io.StringIO(json.dumps({"data": [{"id": MODEL}]})),
                    io.StringIO(json.dumps({"engine": {"drafting": "dflash2", "mtp_max": 6}}))]
                ask.main()
                self.assertEqual(send.call_args.kwargs["reasoning_budget"], expected)

    def test_chat_budget_forwarded(self):
        with patch.object(ask, "stream_request", return_value={"answer": "ok"}) as send, \
             patch("builtins.input", side_effect=["first", "/quit"]), patch("builtins.print"):
            ask.chat(None, "url", MODEL, 8192, "low", brief=True, reasoning_budget=512)
        self.assertEqual(send.call_args.kwargs["reasoning_budget"], 512)

    def test_invalid_budget(self):
        for opts in (["--tokens", "512"], ["--reasoning-effort", "off"]):
            with patch("sys.argv", ["ask", "--reasoning-budget", "512", *opts]), \
                 patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                ask.main()
