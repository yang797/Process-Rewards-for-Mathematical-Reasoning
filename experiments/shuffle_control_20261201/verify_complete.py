from pathlib import Path
import json
import sys
from recovery import digest

def verify(dest, phase, arm, rep):
    root=Path(__file__).resolve().parents[2]
    contract=json.loads((dest/'contract.json').read_text())
    assert contract==dict(arm=arm,replicate=rep,phase=phase,
                          package_sha256=digest(root/'SHA256SUMS'),
                          scorer_config_sha256=digest(root/'runs/CD_PRM7B_pair_seed17_20261028/C/adapter/adapter_config.json'))
    rc=json.loads((dest/'receipt.json').read_text())
    final=2 if phase=='smoke' else 288
    assert (rc['steps'],rc['loss_rows'],rc['arm'],rc['engine_seed'],rc['replicate'])==(final,32*final,arm,rep,rep)
    for step in ([final] if phase=='smoke' else [144,288]):
        cp=dest/f'checkpoint-{step}'
        info=json.loads((cp/'complete.json').read_text())
        assert (info['steps'],info['arm'],info['replicate'])==(step,arm,rep)
        assert all(digest(cp/n)==h for n,h in info['files'].items())
    assert digest(dest/'signals.jsonl')==info['log_sha256']

if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]))
