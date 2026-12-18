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

def source(f, pin):
    if sha(f) != pin:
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
    s = source(cu,'1170eced2e73f6f09c52b679cb4bf96c1ab2708ac1c66f50676b49f56b30890a')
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
    signature=s[s.rindex('void df2_select('):s.index(' {',s.rindex('void df2_select('))]
    new=signature.replace('void df2_select(', 'void ctx6_select(')[:-1]+', float* runner)'
    call='ctx6_select(hp,unary,tok,pred_cb,succ_cb,rank,rows,anchor_tok,out_tok,out_prob,stream,cb_q4,pair_scratch,nullptr);'
    s=change(s,signature+' {',new+';\n'+signature+' {\n    '+call+'\n}\n'+new+' {')
    s=change(s,'0, st, pair_scratch, tok, rows, out_tok, out_prob);','0, st, pair_scratch, tok, rows, out_tok, out_prob, runner);')
    (B/'selector.cu').write_text(s)
    d=source(cc,'8239008b723e58abf2adcaa00e273cefa7ce10f6243bf27f33b23640a161f162')
    assert 'mapped(128 * 4, &hd, &dd)' in d and 'out_prob_ = (float*) dd + 16;' in d
    d=change(d,'        df2_select(hsel_', '        strata::kernels::ctx6_select(hsel_')
    # Slots 24..30 are free between probabilities (16..22) and tree output (32+).
    d=change(d,'                   reinterpret_cast<float*>(topscratch_));',
             '                   reinterpret_cast<float*>(topscratch_),out_prob_+8);')
    d=change(d,'        const bool made = i < ndraft_;','''        if (i < 5 && ndraft_ >= 5) {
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
    g=source(M/'generate.cpp','d22a12cc8541e2748c25a6bdc85ac02923e91258387da5693a7181f02fb9a3fe')
    subprocess.run(['patch','--batch','--fuzz=0','-o',B/'generate.cpp',M/'generate.cpp',P/'generation.patch'],check=True)
    source(B/'generate.cpp','7dd4df496defce3dca9907d665307e46ab958558f05148bc74ae3c07c191f982')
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
