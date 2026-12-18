"""Build the schema-aware GU19/DN9 engine. Never install or modify its inputs."""
from pathlib import Path
import hashlib, shutil, json, shlex, subprocess, sys, os
from curve_guard import verify_binary, verify_sources

P = Path(__file__).resolve().parent
B = P/'build'
H = Path.home()
Q = P.parent
M = Path(os.environ.get('Q_MOE_BUILD',Q/'scratch/desktop-tools')).resolve()
S = Q/'.build/base/source/engine'
O = Q/'.build/base/legacy-build/obj'
V = H/'.local/share/strata/Strata-data/packs/qwen4-35b-a3b-gsq-rco-iq2_s/tokenizer/vocab.json'

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def source(f, *pins):
    if sha(f) not in pins:
        raise ValueError('Unexpected source '+str(f))
    return f.read_text()

def change(s,a,b):
    if s.count(a)!=1:
        raise ValueError(a)
    return s.replace(a,b)

def run(cmd):
    subprocess.run([str(x) for x in cmd],cwd=O,check=True)

def selector():
    # Add a private overload. The standard public df2_select signature and
    # output buffer contract remain unchanged for other users of the library.
    cu = S/'src/kernels/cuda/dflash2.cu'
    cc = S/'src/core/dflash2.cpp'
    s = source(cu,'58080e2da1e7a1b991eb5c0c75c72b34c01c9cb1ac316c77dd7dcfc8c47beb41',
             '3021852d4f38af83f25dd9eecfc3b3474e7d0eecd6a27f7ac60172010e8ca812')
    start=s.index('__global__ void select_walk_kernel(')
    end=s.index('__global__ void tap_rows_kernel',start)
    walk=change(s[start:end],'float* out_prob_) {','float* out_prob_, float* runner) {')
    walk=change(walk,'            b = 1 + i * kDf2TopK + bj;', '''            if (runner) {
                float v = -INFINITY; int second = -1;
                for (int j=0;j<kDf2TopK;++j) if (j!=bj && sc[j]>v) { v=sc[j]; second=j; }
                out_tok[8+i] = second>=0 ? tok[i*kDf2TopK+second] : -1;
                runner[i] = __expf(v - bv) / z;
            }
            b = 1 + i * kDf2TopK + bj;''')
    s=s[:start]+walk+s[end:]
    # Locate the pair-scratch overload explicitly. Upstream also has tree selectors.
    overload='void df2_select('
    if s.count(overload)!=2:
        raise ValueError("Unexpected number of linear selector overloads")
    begin=s.rindex(overload)
    signature=s[begin:s.index(' {',begin)]
    if not signature.endswith('float* pair_scratch)'):
        raise ValueError('Unexpected linear selector contract')
    new=signature.replace('void df2_select(', 'void ctx6_select(')[:-1]+', float* runner)'
    call='ctx6_select(hp,unary,tok,pred_cb,succ_cb,rank,rows,anchor_tok,out_tok,out_prob,stream,cb_q4,pair_scratch,nullptr);'
    s=change(s,signature+' {',new+';\n'+signature+' {\n    '+call+'\n}\n'+new+' {')
    s=change(s,'0, st, pair_scratch, tok, rows, out_tok, out_prob);','0, st, pair_scratch, tok, rows, out_tok, out_prob, runner);')
    (B/'selector.cu').write_text(s)
    d=source(cc,'9990618107ccb68c92d9cc75a6534c7f8c972db88baf2c14f83f5da87653ced7',
             '750b225172eaa1b2c82b116ca6e8cb9bc3fb55f560ca7dd2ce0d784f47c727be')
    assert 'mapped((r97_2br ? 1024 : 512) * 4, &hd, &dd)' in d and 'out_prob_ = (float*) dd + 16;' in d
    # Only the standard linear path has the matching scratch/output contract.
    d=change(d,'        df2_select(hsel_, topval_, toptok_,\n',
             '        strata::kernels::ctx6_select(hsel_, topval_, toptok_,\n')
    # Slots 24..30 are free between probabilities (16..22) and tree output (32+).
    d=change(d,'                   reinterpret_cast<float*>(topscratch_));',
             '                   reinterpret_cast<float*>(topscratch_),out_prob_+8);')
    # Both draft_block_only and draft_finish read the same linear selector
    # after cudaStreamSynchronize. The Eagle and tree paths are left alone.
    needle='        const bool made = i < ndraft_;'
    if d.count(needle)!=2:
        raise ValueError("Expected two linear draft consumers")
    d=d.replace(needle,'''        if (i < 5 && ndraft_ >= 5) {
            ctx6::runner.pos=s;
            ctx6::runner.alt[i]=((volatile int32_t*)h_out_)[8+i];
            ctx6::runner.id[i]=((volatile int32_t*)h_out_)[i];
            ctx6::runner.p2[i]=((volatile float*)h_out_)[24+i];
        }
        const bool made = i < ndraft_;''')
    (B/'draft.cpp').write_text('#include "runner.hpp"\nnamespace strata::kernels { '+new+'; }\n'+d)
    ninja=subprocess.check_output(['ninja','-C',str(O),'-t','commands','strata'],text=True).splitlines()
    nv=shlex.split(next(x for x in ninja if x.endswith('/dflash2.cu.o') and ' -c ' in x))
    run(nv[:nv.index('-MD')]+['-I'+str(cu.parent),'-c',B/'selector.cu','-o',B/'selector.o'])
    c=shlex.split(next(x for x in ninja if x.endswith('/core/dflash2.cpp') and ' -c ' in x))
    run(c[:c.index('-MD')]+['-I'+str(P),'-iquote',cc.parent,'-c',B/'draft.cpp','-o',B/'draft.o'])

def generate():
    g=source(M/'generate.cpp','dad10160bfb2056f38ef7e280d0fdf9edb1f637fb7bdc33f464a12b986c40259',
             'fcb3a4d3be58b99fde860e7b58883c75224d91f3a52d3c7fe432d63b2d78116f')
    subprocess.run(['patch','--batch','--fuzz=0','-o',B/'generate.cpp',M/'generate.cpp',P/'generation.patch'],check=True)
    source(B/'generate.cpp','22493cf528e179b45dbe8e5f912c56606be484bb5d357d39e6030f5fa305f089',
             '832461fb3285fe5b68543143d733965651157b4a44ea70bf7fa594d19d0c3da8')
    cmd=json.loads((M/'build.json').read_text())['compile']
    for key,name in [('-o','generate.o'),('-MF','generate.d'),('-c','generate.cpp')]:
        cmd[cmd.index(key)+1]=B/name
    run([cmd[0],'-I'+str(P),'-I'+str(B),'-I'+str(M),*cmd[1:]])

def link():
    cmd=json.loads((M/'build.json').read_text())['link']
    symbol=next(x.split('"')[1] for x in (Q/'kernels/build.py').read_text().splitlines() if x.startswith('SYMBOL ='))
    obj=sorted(M.glob('dual-g??.o'))+sorted(M.glob('d??.o'))
    assert len(obj)==11 and cmd[4]=='-o'
    run(cmd[:3]+['-std=c++20','-DSTRATA_VERIFY_MAX_T=8','-DQ_DESKTOP=1909',
         '-I'+str(S/'include'),'-I/usr/local/cuda/include','-I'+str(O/'strata_geometry'),'-I'+str(M),
         '-I'+str(B),Q/'kernels/wrap.cpp',B/'generate.o',B/'selector.o',B/'draft.o',P/'policy.cpp',
         '-Wl,--wrap='+symbol,*obj,'-o',B/'strata-context']+cmd[6:])
    verify_binary(B/'strata-context', B/'classes.hpp', *verify_sources(M))
    files=[P/'generation.patch',Q/'adaptive/engine/fit.json',P/'results/model.json',P/'results/scale.json',
           B/'strata-context',V,B/'weights.hpp',B/'tuned.hpp',B/'scale.hpp',B/'classes.hpp',M/'calibration.hpp',M/'feedback.hpp',
           *P.glob('*.cpp'),*P.glob('*.hpp'),*P.glob('*.py')]
    (B/'manifest.json').write_text(json.dumps({str(f):sha(f) for f in files},indent=2)+'\n')

if __name__=='__main__':
    os.umask(0o077)
    verify_sources(M)
    B.mkdir(exist_ok=True)
    (P/'results').mkdir(exist_ok=True)
    if sha(V)!='4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4':
        raise ValueError("The feature table requires the tested Qwen4 tokenizer")
    from token_flags import classes
    classes(B,V)
    for name in ['weights.hpp','tuned.hpp','scale.hpp']:
        shutil.copyfile(P/'model'/name,B/name)
    for task in sys.argv[1:] or ['selector','generate','link']:
        {'selector':selector,'generate':generate,'link':link}[task]()
