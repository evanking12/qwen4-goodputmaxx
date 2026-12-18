"""Offline consistency checks for case indexes, presets and release artifacts."""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
for name in ("runtime/local","opencode","evaluation"):
    sys.path.insert(0,str(ROOT/name))
import ask
import configure_opencode as oc
import replay

def index(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))

class ReleaseTests(unittest.TestCase):
    def test_profiles(self):
        config = json.loads((ROOT/'opencode/example.json').read_text())
        model = oc.update(config,oc.PLUGIN)['providers']['strata']['models'][oc.MODEL]
        self.assertEqual(ask.BRIEF, replay.SUFFIX)
        self.assertEqual(model['limit']['output'], 8192)
        for variant,limit in zip(model['variants'],[1024,3072],strict=True):
            self.assertEqual(variant['body']['reasoning_effort'], 'low')
            self.assertEqual(variant['body']['reasoning_budget_tokens'],limit)
        for arm in ('compact','daily'):
            req = replay.make_request({'prompt':'test'},arm)
            self.assertEqual(req['reasoning_effort'],'low')
            self.assertEqual(req['max_tokens'],8192)
            self.assertEqual(req['messages'][0]['content'].count(ask.BRIEF),1)
            self.assertEqual(req.get('reasoning_budget_tokens'),1024 if arm=='daily' else None)

    def test_indices(self):
        data = index('results/measurements.csv')
        for file,phase,n in [('selection','holdout',600),('external',None,1520)]:
            rows = index(f'evaluation/{file}.csv')
            ids = {(r.get('phase',phase),hashlib.sha256(r['id'].encode()).hexdigest()[:24]) for r in rows}
            self.assertEqual(len(ids),n)
            self.assertTrue(all(re.fullmatch('[0-9a-f]{64}',r['prompt_sha256']) for r in rows))
            phases = {x[0] for x in ids}
            for arm in ('AD' if phase else 'ABCD'):
                actual = {(r['phase'],r['case_hash']) for r in data if r['arm']==arm and r['phase'] in phases}
                self.assertEqual(actual,ids)
            if not phase:
                self.assertEqual(ids,{(r['phase'],r['case_hash']) for r in rows})

    def test_patch(self):
        sources = json.loads((ROOT/'results/sources.json').read_text())
        self.assertEqual((ROOT/'runtime/engine.revision').read_text().strip(),sources['strata_base'])
        self.assertEqual(hashlib.sha256((ROOT/'runtime/engine.patch').read_bytes()).hexdigest(),
                         sources['engine_patch_sha256'])

    def test_links(self):
        for folder in (ROOT,ROOT/'docs',ROOT/'evaluation',ROOT/'results'):
            for file in folder.glob('*.md'):
                for uri in re.findall(r'\]\(([^)]+)\)',file.read_text()):
                    if not uri.startswith('https://'):
                        self.assertTrue((file.parent/uri.split('#')[0]).exists(),(file,uri))

if __name__ == '__main__':
    unittest.main()
