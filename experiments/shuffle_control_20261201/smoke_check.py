import json
from pathlib import Path


def check(directory, require_both=True):
    hashes={}
    for r in range(2 if require_both else 1):
        for arm in ('Cb','Sh'):
            run=Path(directory)/f'{arm}_s{r}'
            receipt=json.loads((run/'receipt.json').read_text())
            assert (receipt['arm'],receipt['engine_seed'],receipt['steps'],receipt['loss_rows'])==(arm,r,2,64)
            rows=[json.loads(line) for line in (run/'signals.jsonl').read_text().splitlines()]
            assert len(rows)==64
            hashes[arm,r]=[(x['problem'],x['token_hash']) for x in rows if x['step']==0]
            assert len(hashes[arm,r])==32
        assert hashes['Cb',r]==hashes['Sh',r]
    if require_both: assert hashes['Cb',0]!=hashes['Cb',1]
