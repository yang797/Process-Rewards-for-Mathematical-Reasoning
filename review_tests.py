"""CPU checks for the control experiment and deployment/recovery failure cases.
Run: python review_tests.py (torch required, no transformers/vLLM/model weights).
"""
import importlib.util
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiments/shuffle_control_20261201'))
sys.path.insert(0,str(ROOT/'experiments/c_bounded_integration_20261029_v2'))
from assignment import assign
from advantages import compute_advantages
from recovery import mark_checkpoint,last_checkpoint
import prepare_assets
import replay


class ReviewTests(unittest.TestCase):
    def test_all_correctness_patterns(self):
        state=random.getstate(); ts=torch.get_rng_state()
        for mask in range(256):
            y=torch.tensor([bool(mask & (1<<i)) for i in range(8)])
            parts=compute_advantages(y,[.01,.11,.29,.4,.51,.63,.87,.99])
            for rep in (0,1):
                args=(parts['outcome_component'],parts['process_component'],y,'example',12,rep)
                original,adv,_=assign(*args,False)
                torch.testing.assert_close(adv,parts['advantages'],rtol=0,atol=0)
                new,adv,order=assign(*args,True)
                self.assertEqual(sorted(order),list(range(8)))
                self.assertTrue(torch.equal(new.sort().values,original.sort().values))
                self.assertTrue(torch.equal(adv[~y],parts['outcome_component'][~y]))
                if int(y.sum())<=1:self.assertTrue(torch.equal(new,original))
                again=assign(*args,True)
                self.assertEqual(order,again[2])
        self.assertEqual(state,random.getstate())
        self.assertTrue(torch.equal(ts,torch.get_rng_state()))

    def test_historical_replay_matches_recorded_evidence(self):
        expected=json.loads((ROOT/'experiments/shuffle_control_20261201/cpu_results.json').read_text())
        for seed,run in [(17,'abc_seed17_resumed_v1_20261104'),(42,'ac_seed42_v1_20261106')]:
            actual=replay.audit(seed,run); saved=expected[str(seed)]
            self.assertEqual(actual['eligible'],saved['eligible'])
            self.assertEqual(actual['groups'],saved['groups'])
            for a,b in zip(actual['replicates'],saved['replicates']):
                self.assertEqual(a['changed'],b['changed'])
                self.assertEqual(a['rows_changed'],b['rows_changed'])
                self.assertAlmostEqual(a['mean_correlation'],b['mean_correlation'],places=6)

    def test_existing_download_reused_and_explicit_conflict_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'ece285_autodl';root.mkdir()
            source=Path(td)/'models/Qwen2.5-Math-1.5B';source.mkdir(parents=True)
            with patch.object(prepare_assets,'ROOT',root),patch.dict('os.environ',{},clear=True):
                target=prepare_assets.connect_model_path('base','Qwen2.5-Math-1.5B','BASE_MODEL_DIR')
                self.assertTrue(target.is_symlink());self.assertEqual(target.resolve(),source.resolve())
                other=Path(td)/'other';other.mkdir()
                with patch.dict('os.environ',{'BASE_MODEL_DIR':str(other)}):
                    with self.assertRaises(ValueError):prepare_assets.connect_model_path('base','Qwen2.5-Math-1.5B','BASE_MODEL_DIR')

    def test_checkpoint_tail_preserved_and_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            run=Path(td);cp=run/'checkpoint-48';cp.mkdir()
            for name in ['adapter_model.safetensors','adapter_config.json','optimizer.pt','scheduler.pt','rng_state.pth']:
                (cp/name).write_bytes(b'test placeholder')
            (cp/'trainer_state.json').write_text(json.dumps({'global_step':48}))
            log=run/'signals.jsonl';prefix=b'{}\n'*(32*48);log.write_bytes(prefix)
            mark_checkpoint(run,48,'Cb',0,'digest',1.,1.)
            log.write_bytes(prefix+b'uncommitted\n')
            (run/'checkpoint-96').mkdir()
            chosen,info=last_checkpoint(run,'Cb',0)
            self.assertEqual(chosen,cp);self.assertEqual(info['steps'],48)
            self.assertEqual(log.read_bytes(),prefix)
            self.assertEqual(next(run.glob('uncommitted-*.jsonl')).read_bytes(),b'uncommitted\n')
            self.assertFalse((run/'checkpoint-96').exists())
            (cp/'optimizer.pt').write_bytes(b'corrupted')
            with self.assertRaises(ValueError):last_checkpoint(run,'Cb',0)


if __name__=='__main__':unittest.main(verbosity=2)
