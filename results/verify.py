"""Recalculate release tables and the paired holdout sensitivity checks, offline."""
import csv
import math
import json
from statistics import median, quantiles
import random
from collections import defaultdict
from pathlib import Path

if not __debug__:
    raise SystemExit("This verifier requires assertions. Run without -O.")

def ci(w,l,n):
    """Invert a paired score test with the nuisance discordance probability fitted under each null.
    With no discordances this still yields a nonzero interval rather than a zero-width bootstrap."""
    m=(w+l)/n
    d=(w-l)/n
    def inside(x):
        s=(m+d*x+math.sqrt(max(0,(m+d*x)**2-4*(d*x-(1-m)*x*x))))/2
        return n*(x-d)**2 <= 3.841458820694124*max(0,max(abs(x),s)-x*x)
    def edge(to):
        a,b=d,to
        for _ in range(56):
            z=(a+b)/2
            if inside(z):a=z
            else:b=z
        return round(100*a,4)
    return edge(-1),edge(1)


def rate(rows, field="timely"):
    return 60000 * sum(int(x[field]) for x in rows) / sum(float(x['ms']) for x in rows)


def sensitivity(a, d):
    # Keep the same task counts and the two observations for each sampled ID.
    groups = defaultdict(list)
    for k, x in sorted(a.items()):
        y = d[k]
        assert x['task'] == y['task'] and x['input'] == y['input']
        assert int(x['cached']) == int(y['cached']) == 0
        groups[x['task']].append((int(x['timely']), int(y['timely']), float(x['ms']), float(y['ms'])))
    rng = random.Random(20261210)
    ratios = []
    for _ in range(4000):
        sample = [row for task in groups.values() for row in rng.choices(task, k=len(task))]
        ac, dc, at, dt = map(sum, zip(*sample))
        ratios.append(dc * at / (ac * dt))
    ratios.sort()

    def percentile(p):
        f = p * (len(ratios) - 1)
        i = int(f)
        return ratios[i] + (f-i)*(ratios[i+1]-ratios[i])

    print(f'Holdout, 95% paired bootstrap by task: {percentile(.025):.3f}–{percentile(.975):.3f}x')
    for label, exclude, field in [('Primary', None, 'timely'), ('No deadlines', None, 'passed'),
                                  ('Without IFEval', 'ifeval', 'timely')]:
        x,y = [rate([v for v in arm.values() if v['task'] != exclude], field) for arm in (a,d)]
        print(f'{label}: {x:.3f} -> {y:.3f} per active minute ({y/x:.3f}x)')


def check(folder):
    def read(name):
        with (folder/name).open(encoding='utf8') as f:
            yield from csv.DictReader(f)

    cases = defaultdict(dict)
    for r in read('measurements.csv'):
        subset = cases[r['phase'], r['arm']]
        key = r['case_hash']
        assert key not in subset and float(r['ms']) > 0 and r['valid_window'] == '1'
        first, end = (10000,60000) if r['task'] in ('math','bfcl','code') else (2000,10000)
        ok = (r['passed'] == '1' and r['finish'] in ('stop','tool_calls') and r['empty'] == '0'
              and 0 < float(r['first_ms'] or 'inf') <= first and float(r['ms']) <= end)
        assert int(r['timely']) == int(ok), (key,r['phase'])
        subset[key] = r
    assert sum(map(len,cases.values())) == 12608
    for arm in 'ABCD':
        strict, second = [cases[p,arm] for p in ('mmlu','mmlu-choice')]
        assert strict.keys() == second.keys()
        assert all(strict[k]['ms'] == second[k]['ms'] for k in strict)
        dev = cases['dev',arm]
        assert not dev.keys() & cases['holdout','A'].keys()
        cases['outside-screen',arm] = {k:v for k,v in dev.items() if k not in cases['quick','C']}
        cases['dev-cold',arm] = {k:v for k,v in dev.items()
                                 if not any(int(cases['dev',a][k]['cached']) for a in 'ABCD')}

    def select(s, arm):
        return {k:r for k,r in cases[s['phase'],arm].items()
                if s['group'] in ('all',r['task'],r['level'],r['subject'])}

    seen = set()
    for s in read('metrics.csv'):
        name = s['phase'],s['arm'],s['group']
        assert name not in seen
        seen.add(name)
        rows = select(s,s['arm']).values()
        assert len(rows) == int(s['n']) > 0, name
        for source,metric in [('passed','passed'), ('timely','on_time'), ('input','input'),
              ('generated','output'), ('reasoning','reasoning'), ('cached','cached'),
              ('empty','empty'), ('error','errors'), ('length','truncated'), ('drafted','drafted'),
              ('accepted','accepted'), ('retrieved','retrieved')]:
            assert sum(int(x[source] or 0) for x in rows) == int(s[metric]), (name,metric)
        for src,col in [('ms','active_s'),('prefill_ms','prefill_s'),('decode_ms','decode_s')]:
            seconds = sum(float(x[src] or 0) for x in rows)/1000
            assert abs(seconds-float(s[col])) < .00051, (name,col)
            if col == 'decode_s' and seconds:
                assert abs(int(s['output'])/seconds - float(s['decode_tps'])) < .00501
            if col == 'prefill_s' and seconds:
                assert abs((int(s['input'])-int(s['cached']))/seconds - float(s['prefill_tps'])) < .00501
        if name[0] == 'holdout':
            for source,field in [('ms','finish_ms'),('visible_ms','first_ms')]:
                values = [float(x[source]) for x in rows if x[source]]
                if field == 'first_ms':
                    assert len(values) == int(s['visible_n'])
                times = median(values), quantiles(values, n=100, method='inclusive')[94]
                assert all(abs(x-y)<.00501 for x,y in zip(times,json.loads(s[field]),strict=True))
        if s['gpu_joules']:
            assert abs(sum(float(x['gpu_j']) for x in rows)-float(s['gpu_joules'])) < .051
        assert abs(rate(rows)-float(s['hits_min'])) < .00051
        assert abs(rate(rows,'passed')-float(s['correct_min'])) < .00051
    assert len(seen) == 299 and {x[:2] for x in seen if x[2]=='all'} == cases.keys()
    matched = 0
    for s in read('paired.csv'):
        left,right = [select(s,s[k]) for k in ('base','other')]
        assert len(left)==int(s['n']) and left.keys()==right.keys()
        diffs=[int(right[k]['passed'])-int(left[k]['passed']) for k in left]
        gains,losses = diffs.count(1),diffs.count(-1)
        assert gains == int(s['gains']) and losses == int(s['losses'])
        assert abs(float(s['pp'])-100*sum(diffs)/len(diffs)) < .00051
        assert ci(gains,losses,len(diffs)) == (float(s['lo']),float(s['hi']))
        for side,rows in [('base',left.values()), ('other',right.values())]:
            assert int(s[side+'_pass']) == sum(int(x['passed']) for x in rows)
            assert int(s[side+'_hits']) == sum(int(x['timely']) for x in rows)
            assert abs(float(s[side+'_rate']) - rate(rows)) < .00051
        matched += 1
    assert matched == 461
    observed = len(seen)
    sensitivity(cases['holdout','A'],cases['holdout','D'])
    control,daily=[cases['dev',a] for a in 'CD']
    triggered=[k for k,r in daily.items() if int(r['engine_passes'])>1]
    def saved(ids):
        return sum(float(control[k]['ms'])-float(daily[k]['ms']) for k in ids)/1000
    assert len(triggered)==12 and round(saved(triggered),2)==71.21 and round(saved(daily),2)==76.89
    h=[r for r in cases['holdout','D'].values() if int(r['engine_passes'])>1]
    assert len(h)==9 and all(r['task']=='ifeval' for r in h)
    assert sum(int(r['passed']) for r in h)==5
    profiles=defaultdict(dict)
    assert (folder/'load.csv').is_file()
    for r in read('load.csv'):
        group=profiles[r['arm'],r['mode']]
        assert r['case_hash'] not in group
        first=float(r['first_visible_ms'] or 'inf')
        elapsed=(int(r['end_ns'])-int(r['submit_ns']))/1e6
        assert elapsed>0 and (first<=elapsed+1 or first==float('inf'))
        assert int(r['timely'])==int(r['passed']=='1' and first<=2000 and elapsed<=10000)
        group[r['case_hash']]=r
    keys=next(iter(profiles.values())).keys()
    assert len(keys)==48 and all(g.keys()==keys for g in profiles.values())
    checked=set()
    for s in read('load_metrics.csv'):
        key=s['arm'],s['mode']
        assert key not in checked
        checked.add(key)
        rows=profiles[key].values()
        assert len(rows)==int(s['n']) and min(int(r['submit_ns']) for r in rows)==0
        wall=max(int(r['end_ns']) for r in rows)/1e9
        assert abs(wall-float(s['wall_s']))<1e-6
        for field,metric in [('passed','passed'),('timely','timely'),('error','errors'),('cached','cached'),('input','input')]:
            assert sum(int(r[field]) for r in rows)==int(s[metric])
        assert abs(60*int(s['timely'])/wall-float(s['timely_min']))<1e-6
        assert abs(sum(int(r['generated']) for r in rows)/wall-float(s['output_tps']))<1e-6
    assert checked==profiles.keys() and len(checked)==12
    if ('D','arrival') in profiles and ('C','arrival') in profiles:
        c,d=[sorted(profiles[a,'arrival'].values(),key=lambda r:int(r['submit_ns'])) for a in 'CD']
        assert all(u['case_hash']==v['case_hash'] and u['passed']==v['passed'] for u,v in zip(c,d))
        assert [i for i,(u,v) in enumerate(zip(c,d),1) if u['timely']<v['timely']]==[i for i in range(9,24) if i!=19]
        assert c[7]['generated']=='8192' and d[7]['generated']=='1055' and d[7]['passed']=='0'
        assert all(r['cached']=='0' for r in c+d)
    return f'Verified {observed} arm summaries, {matched} paired comparisons, {len(triggered)} budget triggers and {len(profiles)} AIPerf profiles.'
if __name__ == "__main__":
    import latency
    root = Path(__file__).resolve().parent
    print(check(root))
    latency.check(root)
