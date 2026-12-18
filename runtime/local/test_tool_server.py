"""Offline checks for the request-local Strata adapter and OpenCode model setting."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import full_gpu
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"opencode"))
import configure_opencode as set_opencode
import tool_server as adapter


class Tokenizer:
    def __init__(self):
        self.parts = []

    def encode(self, text, *, parse_special):
        assert parse_special
        self.parts.append(text)
        return [198, len(text)]


TOOL = dict(name="read_file", parameters=dict(
    properties={"path": {}, "offset": {}}, required=["path"]))


class AdapterTests(unittest.TestCase):
    def test_catalog(self):
        tok = Tokenizer()
        wire = adapter.schema_for([TOOL], tok)
        self.assertIsInstance(wire, adapter.Wire)
        self.assertRegex(wire, r"^ctx6_schema=1,2,[0-9,]+$")
        self.assertEqual(adapter.schema_for([{"function": TOOL}], tok), wire)
        self.assertEqual(len(tok.parts), 2)
        self.assertIn("<function=read_file>", tok.parts[0])
        self.assertIn("<parameter=path>", tok.parts[0])
        self.assertNotIn("offset", "".join(tok.parts))

    def test_invalid_catalog(self):
        tok = Tokenizer()
        for candidate in ([], [None], [{"name": "x\nGEN"}], [TOOL]*129,
                          [dict(name="x", parameters={"required": ["missing"]})]):
            self.assertEqual(adapter.schema_for(candidate, tok), "")
        self.assertFalse(tok.parts)

    def test_request_isolation_and_bypasses(self):
        class Engine:
            @staticmethod
            def sampling_keys(options, **kwargs):
                return (options or {}).get("flags", "")

        class Service:
            tok = Tokenizer()

            def _run(self, ids, thinking, tools, max_new, sampling, cancel, *rest):
                yield Engine.sampling_keys(sampling)

        adapter.attach(SimpleNamespace(StrataEngine=Engine, Service=Service))
        service = Service()
        options = {adapter.SCHEMA_KEY: "ctx6_schema=5,9"}
        def run(tools, force=None):
            return next(service._run([], False, tools, 512, options, None, force))
        self.assertTrue(run([TOOL]).startswith(" ctx6_schema=1,"))
        self.assertEqual(run([]), "")
        self.assertEqual(run([TOOL], "forced"), "")
        self.assertEqual(options, {adapter.SCHEMA_KEY: "ctx6_schema=5,9"})
        for flags in (" temperature=0.7", " logprobs=3"):
            options["flags"] = flags
            self.assertEqual(run([TOOL]), flags)

    @patch.dict(os.environ, {}, clear=True)
    def test_modes(self):
        self.assertEqual(full_gpu.tool_scheduler("1909"), "fast")
        for kernel in ("stock", "609"):
            self.assertEqual(full_gpu.tool_scheduler(kernel), "off")
        os.environ["QWEN_TOOL_SCHEDULER"] = "off"
        self.assertEqual(full_gpu.tool_scheduler("1909"), "off")
        os.environ["QWEN_TOOL_SCHEDULER"] = "fast"
        with self.assertRaises(SystemExit):
            full_gpu.tool_scheduler("609")

    def test_only_local_qwen_uses_greedy(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "opencode.json"
            model = {"body": {"other": 5}, "variants": [], "limit": {"output": 8192}}
            provider = {"models": {set_opencode.MODEL: model, "other": {}},
                        "settings": {"baseURL": "https://example.invalid/v1"}}
            config = {"providers": {"strata": provider}}
            path.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                set_opencode.install(path)
            self.assertEqual(json.loads(path.read_text()), config)
            provider["settings"]["baseURL"] = "http://127.0.0.1:8080/v1"
            path.write_text(json.dumps(config))
            set_opencode.install(path)
            updated = json.loads(path.read_text())
            models = updated["providers"]["strata"]["models"]
            self.assertEqual(models["other"], {})
            self.assertEqual(models[set_opencode.MODEL]["body"]["temperature"], 0)
            self.assertEqual(models[set_opencode.MODEL]["body"]["other"], 5)
            self.assertEqual(json.loads(path.with_suffix(".json.before-qwen").read_text()), config)
            st = path.stat()
            set_opencode.install(path)
            self.assertEqual(path.stat().st_ino, st.st_ino)
