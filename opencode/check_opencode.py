"""Capture the real OpenCode CLI's outgoing requests against an isolated loopback stub."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread

from configure_opencode import EVERYDAY, PROGRAMMING, ID, MODEL, PLUGIN, PLUGIN_FILES, install, update

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/local"))
from ask import BRIEF


def check(path):
    original = json.loads(path.read_text())
    plugin = path.resolve().parent / "qwen-profiles"
    if original != update(original, plugin) or any(
            (plugin/f).read_bytes() != (PLUGIN/f).read_bytes() for f in PLUGIN_FILES):
        raise ValueError("Install the Qwen profiles before checking them")
    requests = []

    class Local(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            self.send_response(200)
            if body.get("stream"):
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for delta, reason in [({"role":"assistant", "content":"OK"}, None), ({}, "stop")]:
                    data = dict(id="sample", model=MODEL, object="chat.completion.chunk", created=1,
                                choices=[dict(index=0, delta=delta, finish_reason=reason)])
                    self.wfile.write(("data: "+json.dumps(data)+"\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(dict(id="sample", model=MODEL, object="chat.completion", created=1,
                                      choices=[dict(index=0, message=dict(role="assistant",content="OK"),
                                                    finish_reason="stop")])).encode())

    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1",0), Local) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        home = Path(tmp)
        local = home/".config/opencode/opencode.json"
        local.parent.mkdir(parents=True)
        config = {"model": original["model"], "agents": {}}
        config["providers"] = {"strata": original["providers"]["strata"]}
        config["providers"]["strata"]["settings"] = dict(baseURL=f"http://127.0.0.1:{server.server_port}/v1",
                                                         apiKey="loopback-only")
        local.write_text(json.dumps(config))
        install(local, _loopback_test=True)
        env = dict(HOME=tmp, PATH=os.environ["PATH"], XDG_CONFIG_HOME=str(home/".config"),
                   XDG_DATA_HOME=str(home/".local/share"), XDG_STATE_HOME=str(home/".local/state"),
                   XDG_CACHE_HOME=str(home/".cache"), NO_PROXY="127.0.0.1,localhost", NO_COLOR="1")
        for args, expected in [([], 1024), (["--agent", "build"], 1024), (["--agent", "plan"], 1024),
                               (["--model", ID], 1024), (["--model", ID+"#"+EVERYDAY], 1024),
                               (["--model", ID+"#"+PROGRAMMING], 3072),
                               (["--agent", "plan", "--model", ID+"#"+PROGRAMMING], 3072)]:
            requests.clear()
            prompt = "Reply only with OK."
            run = subprocess.run(["opencode", "run", "--standalone", "--archived", "--title", "Budget test",
                                  *args, prompt], cwd=tmp, env=env, capture_output=True, text=True, timeout=40)
            if run.returncode or not requests:
                raise RuntimeError((run.returncode,run.stdout[-300:],run.stderr[-500:]))
            request = next(r for r in requests if r.get("tools"))
            messages = [m for m in request["messages"] if m["role"] == "user"]
            content = messages[-1]["content"]
            text = content if isinstance(content, str) else "".join(p.get("text", "") for p in content)
            fields = {k: request.get(k) for k in ("model","reasoning_effort","reasoning_budget_tokens",
                                                   "max_tokens","max_completion_tokens","temperature")}
            print(args or ["default"], fields, "suffix count", text.count(BRIEF))
            assert fields["model"] == MODEL and fields["reasoning_effort"] == "low"
            assert fields["reasoning_budget_tokens"] == expected and text.count(BRIEF) == 1
            assert fields["temperature"] == 0 and (fields["max_tokens"] or fields["max_completion_tokens"]) == 8192
        server.shutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    check(cli.parse_args().config)
