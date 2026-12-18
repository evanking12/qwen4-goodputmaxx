"""Check the installed Strata frontend with synthetic streams. No model required."""

import os
import sys
import unittest
from pathlib import Path


class QuotedAnswers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(
            os.environ.get(
                "STRATA_TERMINAL_DIR", "~/.local/share/strata/terminal/current"
            )
        ).expanduser()
        if not (root / "serve/frontend.py").is_file():
            raise unittest.SkipTest(
                "Set STRATA_TERMINAL_DIR to a Strata terminal installation"
            )
        sys.path.insert(0, str(root))
        try:
            from serve import frontend
        finally:
            sys.path.pop(0)
        if not Path(frontend.__file__).samefile(root / "serve/frontend.py"):
            raise RuntimeError("The wrong Strata module was loaded")
        cls.parser = frontend.OutputParser

    def check_stream(self, thought, answer):
        text = thought + "</think>" + answer
        streams = [[text], list(text), [thought, "</think>", answer]]
        streams.extend([text[:i], text[i:]] for i in range(1, len(text)))
        for chunks in streams:
            parser = self.parser(thinking=True)
            events = [event for chunk in chunks for event in parser.feed(chunk)]
            events.extend(parser.finish("stop"))
            self.assertEqual(
                "".join(e.text for e in events if e.kind == "reasoning"), thought
            )
            self.assertEqual(
                "".join(e.text for e in events if e.kind == "content"), answer
            )

    def test_quoted_answer(self):
        for quote in ("'", '"'):
            for prefix in ("", "Result: ", "Answer: ", "value=", "Compute.\n"):
                with self.subTest(quote=quote, prefix=prefix):
                    self.check_stream(
                        prefix + quote + "some value!" + quote, quote + "value" + quote
                    )
            self.check_stream(quote * 2, quote * 2)
            self.check_stream(quote + "λ" + quote, quote + "λ" + quote)
        self.check_stream(r"Result: 'isn\'t'", "'ok'")
        self.check_stream('Return "x".', '"x"')
        self.check_stream("The user said 'hello.'", "2")

    def test_literal_marker_stays_in_reasoning(self):
        for thought in (
            'the tag is "</think>" here',
            "split('</think>') first",
            "the string 'x' and then '</think>' are mentioned",
            "I can't use '</think>' here",
            "the marker `</think>` is quoted",
            "the marker `\n</think>\n` is quoted",
            'the example "call("</think>")" is quoted',
            'This is an example: "</think>\\n\\n2"',
            "```python\nmsg = '</think>'\n```",
        ):
            with self.subTest(thought=thought):
                self.check_stream(thought, "done")

    def test_no_boundary(self):
        p = self.parser(thinking=True)
        events = p.feed("the tag is '</think>' and this is still reasoning") + p.finish(
            "length"
        )
        self.assertFalse(any(e.kind == "content" for e in events))


if __name__ == "__main__":
    unittest.main()
