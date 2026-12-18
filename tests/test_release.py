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

    def test_equal_budget(self):
        for prompt in ("test", "second test"):
            case = {"prompt": prompt}
            capped = replay.make_request(case, "compact-budget")
            self.assertEqual(capped, dict(replay.make_request(case, "compact"), reasoning_budget_tokens=1024))
            self.assertEqual(capped, dict(replay.make_request(case, "daily"), model=replay.MODELS["compact"]))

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
        sources = json.loads((ROOT/'results/sources.json').read_text())['current_build']
        self.assertEqual((ROOT/'runtime/engine.revision').read_text().strip(),sources['strata_base'])
        self.assertEqual(hashlib.sha256((ROOT/'runtime/engine.patch').read_bytes()).hexdigest(),
                         sources['engine_patch_sha256'])

        self.assertEqual(hashlib.sha256((ROOT/'runtime/scheduler/generation.patch').read_bytes()).hexdigest(),
                         sources['scheduler_patch_sha256'])

    def test_034_base(self):
        pins = json.loads((ROOT/"results/sources.json").read_text())["additional_build"]
        self.assertEqual((ROOT/"runtime/engine-0.2.34.revision").read_text().strip(), pins["strata_base"])
        for filename, key in (("engine-0.2.34.patch", "engine_patch_sha256"),
                              ("scheduler/generation.patch", "scheduler_patch_sha256")):
            self.assertEqual(hashlib.sha256((ROOT/"runtime"/filename).read_bytes()).hexdigest(), pins[key])

    def test_links(self):
        for folder in (ROOT,ROOT/'docs',ROOT/'evaluation',ROOT/'results'):
            for file in folder.glob('*.md'):
                for uri in re.findall(r'\]\(([^)]+)\)',file.read_text()):
                    if not uri.startswith('https://'):
                        self.assertTrue((file.parent/uri.split('#')[0]).exists(),(file,uri))



class ReplayLaunchTests(unittest.TestCase):
    def test_expect_version_prevents_mixed_series(self):
        live = dict(version="0.1.84", max_context=131072, drafting="mtp",
                    expert_slots_primary=7518)
        for arm in ("compact", "compact-budget"):
            with self.assertRaisesRegex(ValueError, "Expected engine 0.1.83"):
                replay.check_launch(arm, live, "0.1.83")
            self.assertEqual(replay.check_launch(arm, live, "0.1.84"), 7518)

    def test_auto_placement_only_for_current_compact(self):
        launch = dict(version="0.1.83", max_context=131072, drafting="mtp",
                      expert_slots_primary=6310)
        self.assertEqual(replay.check_launch("compact", launch), 6310)
        self.assertEqual(replay.check_launch("compact-budget", launch), 6310)
        self.assertEqual(replay.check_launch("compact", dict(launch, version="0.1.84")), 6310)
        for change in (dict(expert_slots_primary=0), dict(version="strata-q4-lite-serve-0"),
                       dict(max_context=4096), dict(drafting="dflash2")):
            with self.assertRaises(ValueError):
                replay.check_launch("compact", dict(launch, **change))
        daily = dict(launch, drafting="dflash2", mtp_max=6, kv="int8",
                     prefill_cap=2048, pool_workers=2)
        with self.assertRaises(ValueError):
            replay.check_launch("daily", daily)
        self.assertEqual(replay.check_launch("daily", dict(daily, expert_slots_primary=10240)), 10240)


if __name__ == '__main__':
    unittest.main()
