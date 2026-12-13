"""Replay both historical seeds and audit the actual first-epoch schedule."""
import json
import random
import sys
from pathlib import Path

import torch
from assignment import assign

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/c_bounded_integration_20261029_v2'))
from advantages import compute_advantages


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit(seed, run):
    directory = ROOT / 'execution' / run / 'completed_evidence'
    rows = load(directory / 'C_bounded/compact_signals.jsonl')
    assert len(rows) == 9216
    ids = [r['problem_id'] for r in rows]
    for arm in (['A','C_mix'] if seed == 17 else ['A']):
        assert ids == [r['problem_id'] for r in load(directory / arm / 'compact_signals.jsonl')]
    schedule = json.loads((ROOT/'execution'/run/'admission.json').read_text())['first_epoch_question_groups'][:288]
    assert len(set(ids)) == 1152 and ids[::8] == sum(schedule, [])
    eligible = 0
    stats = [dict(changed=0, rows_changed=0, mean_correlation=0.) for _ in range(2)]
    for i in range(0, len(rows), 8):
        g = rows[i:i+8]
        step, pid = i//32, ids[i]
        assert all(r['problem_id']==pid and r['optimizer_step_before_update']==step for r in g)
        y = torch.tensor([r['outcome_reward'] for r in g]).bool()
        v = compute_advantages(y, [r['min_score'] for r in g], valid=[r['valid_for_process_reward'] for r in g])
        outcome, process = v['outcome_component'], v['process_component']
        torch.testing.assert_close(v['advantages'], torch.tensor([r['advantage'] for r in g]), atol=4e-7, rtol=0)
        eligible_group = len(process[y].unique()) > 1
        eligible += eligible_group
        for rep,stat in enumerate(stats):
            new, advantage, order = assign(outcome,process,y,pid,step,rep,True)
            stat['changed'] += int(not torch.equal(new,process))
            stat['rows_changed'] += int((new != process).sum())
            if eligible_group:
                old_center = process[y].double() - process[y].double().mean()
                new_center = new[y].double() - new[y].double().mean()
                stat['mean_correlation'] += float(old_center @ new_center / (old_center @ old_center))
    for stat in stats:
        stat['mean_correlation'] /= eligible
    return dict(eligible=eligible, groups=1152, replicates=stats)


if __name__=='__main__':
    state=random.getstate()
    ts=torch.get_rng_state()
    result={s:audit(s,r) for s,r in [(17,'abc_seed17_resumed_v1_20261104'),(42,'ac_seed42_v1_20261106')]}
    assert state==random.getstate() and torch.equal(ts,torch.get_rng_state())
    print(json.dumps(result,indent=2))
