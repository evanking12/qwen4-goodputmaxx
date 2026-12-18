"""Render publication PNGs from release tables with python3-gi and librsvg."""
from pathlib import Path
import sys, csv, html
import gi
gi.require_version('Rsvg','2.0')
from gi.repository import Rsvg

root=Path(__file__).resolve().parents[1]
out=root/'docs/figures'
out.mkdir(parents=True,exist_ok=True)
def read(name):
    with (root/'results'/name).open() as f:
        return list(csv.DictReader(f))
metrics={(r['phase'],r['group'],r['arm']):r for r in read('metrics.csv')}
pairs={(r['phase'],r['group'],r['base'],r['other']):r for r in read('paired.csv')}
ink,grey,muted,bg,grid,teal,red = '#10273d','#425b73','#527088','#f8fafb','#d5e0e7','#00796b','#b64529'
def rect(x,y,w,h,col,r=0):
    body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{col}"/>')
def t(x,y,txt,size=23,c=ink,b=False,a='start'):
    body.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{a}">{html.escape(str(txt))}</text>')
def start(h,tag,title,sub):
    global body,height
    height=h
    body=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="{h}" font-family="DejaVu Sans">']
    rect(0,0,1280,h,bg)
    rect(0,0,1280,8,teal)
    t(56,62,'QWEN4-35B-A3B     /     RTX 4080 SUPER     /     '+tag,19,teal,True)
    t(56,127,title,38,ink,True)
    t(56,172,sub,23,grey)
def save(name):
    data=(''.join(body)+'</svg>').replace('width="1280" height="'+str(height)+'" font-family', f'viewBox="0 0 1280 {height}" width="1920" height="{int(height*1.5)}" font-family')
    svg=Rsvg.Handle.new_from_data(data.encode())
    svg.get_pixbuf().savev(str(out/(name+'.png')), 'png', [], [])

# Both headline configurations use the packaged 0.2.34 executable.
current = {r['visit']: r for r in read('repeat/summary.csv') if r['task'] == 'all'}
compact, speed = current['78A'], current['78B']
ratio = float(speed['rate']) / float(compact['rate'])
start(680, 'PACKAGED STRATA 0.2.34', f'{ratio:.2f}× as many correct, on-time answers per minute',
      '600 prompts in two passes   •   First visible text ≤ 2 s   •   Complete ≤ 10 s   •   One client')
for i, (label, row, color) in enumerate([('Compact v3', compact, muted), ('Speed · IQ2_S', speed, teal)]):
    y = 216 + 94*i
    value = float(row['rate'])
    t(56, y+39, label, 25, ink, True)
    rect(319, y, 776, 57, '#e7edf1', 6)
    rect(319, y, 776*value/100, 57, color, 6)
    t(1224, y+40, f'{value:.2f}', 31, color, True, 'end')
for i, (title, key, unit) in enumerate([('Accuracy', 'passed', 'of 1,200 attempts'),
                                        ('Median completion', 'median_ms', 'milliseconds'),
                                        ('Engine decode', 'decode_tps', 'tokens per second')]):
    x = 56+i*396
    values = [f"{int(r[key])/int(r['n']):.2%}" if key == 'passed' else f"{float(r[key]):.0f}"
              for r in (compact, speed)]
    rect(x, 414, 376, 147, '#e8eef3', 10)
    t(x+22, 451, title, 21, grey, True)
    t(x+22, 501, ' → '.join(values), 32 if i == 0 else 37, ink, True)
    t(x+22, 537, unit, 20, grey)
t(56, 611, 'Same packaged engine and prompt. Speed changed weights, placement, drafting and reasoning budget.', 21, ink)
t(56, 647, 'Rates use all active request time, including wrong and late answers. Both passes count.', 20, grey)
save('packaged')

a,d=[metrics['holdout','all',arm] for arm in 'AD']
ratio=float(d['hits_min'])/float(a['hits_min'])
start(680,'HELD-OUT ROUTINE TASKS',f'{ratio:.2f}× as many correct, on-time answers per minute',
      '600 paired prompts   •   First visible text ≤ 2 s   •   Complete ≤ 10 s   •   One local client')
for i,(label,r,col) in enumerate([('Strata Compact',a,muted),('Speed 1,024',d,teal)]):
    y=216+94*i
    val=float(r['hits_min'])
    t(56,y+39,label,25,ink,True)
    rect(319,y,776,57,'#e7edf1',6)
    rect(319,y,776*val/80,57,col,6)
    t(1224,y+40,f'{val:.2f}',31,col,True,'end')
for i,(title,r1,r2) in enumerate([('Correct answers',a['passed']+' → '+d['passed'],'out of 600'),
                                  ('Correct and on time',a['on_time']+' → '+d['on_time'],'out of 600'),
                                  ('Engine decode',f"{float(a['decode_tps']):.0f} → {float(d['decode_tps']):.0f}",'tokens per second')]):
    x=56+i*396
    rect(x,414,376,147,'#e8eef3',10)
    t(x+22,451,title,21,grey,True)
    t(x+22,501,r1,37,ink,True)
    t(x+22,537,r2,20,grey)
t(56,611,'Both used low effort and concise prompting. The weights and serving setup changed together.',21,ink)
t(56,647,'One pass per setup. Rates use total active request time, including errors and late answers.',20,grey)
save('holdout')

start(808,'ACCURACY BY TASK','Which baseline you choose matters',
      'Change in accuracy, percentage points   •   Bars show paired 95% score intervals')
origin=770
scale=19
for tick in [-15,-10,-5,0,5,10,15]:
    x=origin+tick*scale
    rect(x,243,2,446,muted if tick==0 else grid)
    t(x,229,('+' if tick>0 else '')+str(tick),19,grey,False,'middle')
t(56,229,'SPEED 1,024 VS COMPACT',19,grey,True)
t(1224,229,'CHANGE',18,grey,True,'end')
for i,(title,phase,base,other) in enumerate([('Held-out routine  ·  600','holdout','A','D'),
     ('MATH-500  ·  500','math','A','D'),('LiveCodeBench  ·  300','code','A','D'),
     ('BFCL v4  ·  300','bfcl','A','D'),('MMLU-Pro strict  ·  420','mmlu','A','D'),
     ('Speed vs packaged IQ2_S','code','B','D'),('Deep vs packaged IQ2_S','code','B','E'),
     ('Deep vs Speed','code','D','E')]):
    r=pairs[phase,'all',base,other]
    y=272+48*i+(56 if i>=5 else 0)
    lo,mid,hi=[float(r[k]) for k in ('lo','pp','hi')]
    col=teal if lo>0 else red if hi<0 else grey
    t(56,y+8,title,22,ink,i==0)
    rect(origin+lo*scale,y-2,(hi-lo)*scale,4,col)
    for edge in [lo,hi]:
        rect(origin+edge*scale-1,y-9,3,18,col)
    rect(origin+mid*scale-9,y-9,18,18,col,9)
    t(1224,y+8,f'{mid:+.2f}',23,col,True,'end')
t(56,529,'LIVECODEBENCH  ·  300',19,grey,True)
rect(56,709,1168,1,grid)
t(56,750,'Positive values favor the first setup named. Intervals describe question variation in one pass.',20,ink)
t(56,784,'Exploratory comparisons use local scoring. No adjustment for multiple tests.',20,grey)
save('accuracy')

# Compare the same engine with and without the wrap-up instruction.
sys.path.insert(0, str(root/"results"))
from latency import serial_groups, tails
serial = serial_groups()
c, d = (serial['dev',arm] for arm in 'CD')
def seconds(rows):
    return sum(float(r['ms']) for r in rows)/1000

start(680,'BUDGET ONLY     /     600 DEVELOPMENT PROMPTS',
      'The biggest change came at the slow end',
      'Same IQ2_S engine, low effort and concise instruction. Only the reasoning budget changed.')
def legend(x,y,col,label):
    rect(x,y-16,22,17,col,3)
    t(x+32,y,label,20,grey,True)
legend(60,231,muted,'No separate budget')
legend(391,231,teal,'Speed 1,024')
t(1220,231,'Completion time in seconds',20,grey,False,'end')
distributions = [tails([float(r['ms'])/1000 for r in g.values()]) for g in (c,d)]
for i,name in enumerate(('Median','p95','p99')):
    y=273+i*95
    t(56,y+38,name,26,ink,True)
    for j,col in enumerate((muted,teal)):
        value=distributions[j][i]
        w=value*93
        rect(251,y+32*j,w,24,col,3)
        t(267+w,y+20+j*32,f'{value:.3f} s',21,col,True)
rect(56,570,1168,1,grid)
wrong=[k for k,r in c.items() if r['passed']==d[k]['passed']=='0']
x,y=[seconds(group[k] for k in wrong) for group in (c,d)]
t(56,616,f'Time spent on the {len(wrong)} questions both got wrong fell from {x:.2f} s to {y:.2f} s.',26,ink,True)
t(56,655,'Every attempt is included, even if it ended without a final answer.',21,grey)
save('latency')

start(714,'ARRIVAL REPLAY     /     48 REQUESTS',
      'One slow reply kept later requests waiting',
      'One serving slot   •   0.8 arrivals per second   •   Elapsed time includes waiting in the queue')
legend(60,232,muted,'No separate budget')
legend(392,232,teal,'Speed 1,024')
t(1220,232,'Seconds to completion',20,grey,False,'end')
traces=read('load.csv')
groups=[sorted((r for r in traces if r['mode']=='arrival' and r['arm']==arm),
               key=lambda r:int(r['submit_ns'])) for arm in 'CD']
def px(i):return 119+23*i
def py(v):return 558-15.2*v
rect(px(7)-9,266,px(22)-px(7)+18,293,'#f7e8df',5)
for v in (0,5,10,15):
    rect(96,py(v),1120,1,grid)
    t(77,py(v)+7,str(v),19,grey,False,'end')
for n in (1,8,16,24,32,40,48):
    t(px(n-1),590,n,20,grey,n==8,'middle')
for j,g in enumerate(groups):
    col=(muted,teal)[j]
    pts=[(px(i),py((int(r['end_ns'])-int(r['submit_ns']))/1e9)) for i,r in enumerate(g)]
    line=' '.join(f'{x},{y}' for x,y in pts)
    body.append(f'<polyline points="{line}" fill="none" stroke="{col}" stroke-width="4" stroke-linejoin="round"/>')
    for i,(x,y) in enumerate(pts):
        r=7 if i==7 else 4
        rect(x-r,y-r,2*r,2*r,col,r)
t(712,311,'Request 8 failed in both runs',25,ink,True)
t(712,352,'14.47 s uncapped  /  2.16 s with Speed',23,grey)
t(712,411,'Correct and on time',21,grey)
t(712,453,'31 of 48  →  45 of 48',31,teal,True)
t(659,625,'Request in submission order',20,grey,False,'middle')
t(56,679,'In the highlighted span, 14 later correct replies met deadlines they previously missed.',22,ink,True)
save('queue')

start(720,'LIVECODEBENCH     /     SINGLE PYTHON SUBMISSIONS',
      'Deep solved more problems on the first try',
      'Same 300 tasks for every setup. The hard subset contains 125 of those tasks.')
t(56,244,'Configuration',21,grey,True)
t(412,244,'All 300 · solved',21,grey,True)
t(900,244,'Hard · solved per hour',21,grey,True)
for i,(name,arm) in enumerate([('Compact','A'),('Packaged IQ2_S','B'),('Tuned uncapped','C'),
                               ('Speed 1,024','D'),('Deep 3,072','E')]):
    y=281+64*i
    color=teal if arm=='E' else ink if arm=='D' else muted
    t(56,y+26,name,24,ink,arm in 'DE')
    full=metrics['code','all',arm]
    hard=metrics['code','hard',arm]
    v=int(full['passed'])
    h=3600*int(hard['passed'])/float(hard['active_s'])
    rect(412,y,v*2.18,33,color,4)
    t(426+v*2.18,y+26,v,24,color,True)
    rect(900,y,h*3.8,33,color,4)
    t(914+h*3.8,y+26,f'{h:.1f}',24,color,True)
rect(56,614,1168,1,grid)
t(56,655,'Over all 300, Speed solved 5.99 per active minute and Deep solved 4.99.',23,ink,True)
t(56,692,'The hard-only rate is less certain. Timing excludes test execution.',21,grey)
save('coding')
