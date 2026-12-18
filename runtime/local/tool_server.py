"""Local Strata entry point. Send schema fragments on the matching greedy request only."""
import functools
import os
from pathlib import Path
import re
import runpy
import sys

SCHEMA_KEY = "_local_qwen4_schema"
NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}")


class Wire(str):
    """Only an internal value can become a GEN option. JSON strings are ignored."""


def schema_for(tools, tokenizer):
    if not isinstance(tools, (tuple,list)) or not 1 <= len(tools) <= 128:
        return ""
    plan = []
    for entry in tools:
        if not isinstance(entry, dict):
            return ""
        fn = entry.get("function", entry)
        if not isinstance(fn, dict):
            return ""
        name, spec = fn.get("name"), fn.get("parameters", {})
        if not isinstance(name, str) or not NAME.fullmatch(name) or not isinstance(spec, dict):
            return ""
        fields, required = spec.get("properties", {}), spec.get("required", [])
        if not isinstance(fields, dict) or not isinstance(required, list) or len(required) > 127:
            return ""
        if not all(isinstance(k,str) and NAME.fullmatch(k) and k in fields for k in required):
            return ""
        needed = set(required)
        plan.append((name,tuple(k for k in fields if k in needed)))
    # The cache contains only tool and required field names, never prompt or argument values.
    if sum(len(n)+sum(map(len,ks)) for n,ks in plan)>32768:
        return ""
    return _encode(tuple(plan),tokenizer)


@functools.lru_cache(maxsize=64)
def _encode(plan,tokenizer):
    wire=[len(plan)]
    for name, keys in plan:
        start="\n<function="+name+">\n"
        parts=[(start if not i else "\n</parameter>\n")+"<parameter="+k+">\n" for i,k in enumerate(keys)]
        parts.append(("\n</parameter>\n" if keys else start)+"</function>\n</tool_call>")
        wire.append(len(parts))
        for part in parts:
            ids=tokenizer.encode(part,parse_special=True)
            if not 1<=len(ids)<=512 or ids[0]!=198:
                return ""
            wire.extend((len(ids),*ids))
            if len(wire)>32768:
                return ""
    raw=",".join(map(str,wire))
    return Wire("ctx6_schema="+raw) if len(raw)<=65536 else ""


def attach(server):
    run=server.Service._run
    keys=server.StrataEngine.sampling_keys

    @functools.wraps(run)
    def with_schema(self,ids,thinking,tools,max_new,sampling,cancel,force=None,declared_only=False,deferred=False):
        if tools and not force:
            option=schema_for(tools,self.tok)
            if option:
                sampling={**(sampling or {}),SCHEMA_KEY:option}
        yield from run(self,ids,thinking,tools,max_new,sampling,cancel,force,declared_only,deferred)

    @functools.wraps(keys)
    def with_keys(sampling,**kwargs):
        text=keys(sampling,**kwargs)
        option=(sampling or {}).get(SCHEMA_KEY)
        if isinstance(option,Wire) and " temperature=" not in text and " logprobs=" not in text:
            return text+" "+option
        return text

    server.Service._run=with_schema
    server.StrataEngine.sampling_keys=staticmethod(with_keys)


if __name__=="__main__":
    terminal=Path.home()/".local/share/strata/terminal/current"
    sys.path.insert(0,str(terminal.resolve()))
    from serve import server
    attach(server)
    # Ignore unrelated experimental settings inherited from a developer shell.
    for name in tuple(os.environ):
        if name.startswith(("CTX6_", "QWEN_CONTEXT_D6", "QWEN_CONTEXT_CTL")):
            del os.environ[name]
    runpy.run_path(str(terminal/"strata.py"),run_name="__main__")
