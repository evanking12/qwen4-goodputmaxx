"""Generate lexical categories from the user's local tokenizer at build time."""
import json
def literals(a):
    return json.dumps(a,allow_nan=False).replace('[','{').replace(']','}')

def classes(B,V):
    vocab=json.loads(V.read_bytes())
    assert len(vocab)==248320 and [vocab[k] for k in ('<tool_call>','</tool_call>','<think>','</think>')]==[248058,248059,248068,248069]
    flags=[0]*len(vocab)
    for tok,k in vocab.items():
        t=tok.replace('Ġ',' ').replace('Ċ','\n').replace('ĉ','\t')
        s=t.strip()
        f=[s.isascii() and s.isdecimal(),s.isascii() and s.isidentifier(),
           bool(s) and s.isascii() and not any(c.isalnum() for c in s),
           not s,'<' in t or '>' in t,'\n' in t,
           '{' in t or '[' in t, '}' in t or ']' in t,
           t.count('```')%2, k>=248044, not t.isascii(),
           s.startswith(('#','-','*','`'))]
        flags[k]=sum(int(hit)<<i for i,hit in enumerate(f))
    (B/'classes.hpp').write_text('#pragma once\nnamespace ctx6 { inline constexpr unsigned short token_flags[]='+literals(flags)+'; }\n')
