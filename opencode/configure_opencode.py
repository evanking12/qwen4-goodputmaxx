"""Apply the measured Qwen defaults to an existing local Strata provider."""
import argparse
import copy
import json
import os
from pathlib import Path
import tempfile

MODEL = "qwen4-35b-a3b-gsq-rco-iq2_s"
ID = "strata/" + MODEL
PLUGIN = Path(__file__).resolve().parent / "qwen-profiles"
PLUGIN_FILES = ("index.js", "tui.tsx", "package.json")
EVERYDAY = "speed"
PROGRAMMING = "deep"


def update(original, plugin):
    cfg = copy.deepcopy(original)
    model = cfg["providers"]["strata"]["models"][MODEL]
    if model["limit"]["output"] != 8192:
        raise ValueError("Expected the desktop Qwen model with an 8192-token total allowance")
    # OpenCode uses the model body when selected without a #variant.
    model.setdefault("body", {}).update(temperature=0, reasoning_effort="low", reasoning_budget_tokens=1024)
    variants = model.setdefault("variants", [])
    for item in variants:
        if item["id"] == "none":
            item.setdefault("body", {})["reasoning_budget_tokens"] = 0
    for name, tokens in ((EVERYDAY, 1024), (PROGRAMMING, 3072)):
        entry = next((item for item in variants if item["id"] == name), None)
        if entry is None:
            entry = {"id": name}
            variants.append(entry)
        entry.setdefault("settings", {})["reasoningEffort"] = "low"
        entry.setdefault("body", {}).update(reasoning_effort="low", reasoning_budget_tokens=tokens)
    # Keep the two chat choices adjacent while preserving other custom variants.
    variants.sort(key=lambda item: {EVERYDAY: 0, PROGRAMMING: 1}.get(item["id"], 2))
    cfg["model"] = ID + "#" + EVERYDAY
    for agent in ("build", "plan"):
        cfg.setdefault("agents", {}).setdefault(agent, {})["model"] = cfg["model"]
    plugins = cfg.setdefault("plugins", [])
    if plugin.as_uri() not in plugins:
        plugins.append(plugin.as_uri())
    return cfg


def replace(path, data):
    if path.is_file() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def install(path, *, _loopback_test=False):
    path = path.resolve()
    plugin = path.parent / "qwen-profiles"
    original = path.read_bytes()
    raw = json.loads(original)
    if raw["providers"]["strata"]["settings"]["baseURL"].rstrip("/") != "http://127.0.0.1:8080/v1" and not _loopback_test:
        raise ValueError("Expected the loopback Strata provider on port 8080")
    cfg = update(raw, plugin)
    backup = path.with_suffix(".json.before-qwen")
    if not backup.exists():
        with open(backup, "xb", opener=lambda f, flags: os.open(f, flags, 0o600)) as out:
            out.write(original)
    if plugin.is_symlink() or (plugin.exists() and any(
            f.name not in PLUGIN_FILES or f.is_symlink() or f.read_bytes() != (PLUGIN/f.name).read_bytes()
            for f in plugin.iterdir())):
        raise ValueError("Refusing to overwrite an existing custom plugin")
    plugin.mkdir(mode=0o700, exist_ok=True)
    for name in PLUGIN_FILES:
        replace(plugin/name, (PLUGIN/name).read_bytes())
    replace(path, (json.dumps(cfg, indent=2, ensure_ascii=False)+"\n").encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path, help="OpenCode v2 opencode.json with an existing Strata provider")
    install(cli.parse_args().config)
