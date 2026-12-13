"""Only resume from a completed save; keep all uncommitted audit evidence."""
import hashlib
import json
import os
import time
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(data)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def mark_checkpoint(run, step, arm, replicate, actor_digest, elapsed, peak):
    cp = run / f'checkpoint-{step}'
    files = ['adapter_model.safetensors','adapter_config.json','optimizer.pt',
             'scheduler.pt','rng_state.pth','trainer_state.json']
    log = run / 'signals.jsonl'
    assert len(log.read_bytes().splitlines()) == 32 * step
    assert json.loads((cp/'trainer_state.json').read_text())['global_step'] == step
    receipt = dict(arm=arm, replicate=replicate, steps=step, actor_digest=actor_digest,
                   files={name:digest(cp/name) for name in files},
                   log_bytes=log.stat().st_size, log_sha256=digest(log),
                   seconds=elapsed, peak_GiB=peak)
    atomic_json(cp/'complete.json', receipt)


def last_checkpoint(run, arm, replicate):
    candidates = list(run.glob('checkpoint-*/complete.json'))
    if not candidates:
        raise RuntimeError(f'Interrupted without a verified checkpoint: {run}. Preserve the folder before an explicit fresh retry.')
    marker = max(candidates, key=lambda p:int(p.parent.name.split('-')[-1]))
    cp = marker.parent
    info = json.loads(marker.read_text())
    assert (info['arm'],info['replicate'])==(arm,replicate)
    for name,h in info['files'].items():
        if digest(cp/name) != h: raise ValueError(f'Checkpoint hash mismatch: {cp/name}')
    log = run/'signals.jsonl'
    data = log.read_bytes()
    offset = info['log_bytes']
    assert len(data)>=offset and hashlib.sha256(data[:offset]).hexdigest()==info['log_sha256']
    if len(data)>offset:
        tail = run/f'uncommitted-{time.time_ns()}.jsonl'
        with tail.open('xb') as f: f.write(data[offset:])
        with log.open('r+b') as f: f.truncate(offset)
    for newer in run.glob('checkpoint-*'):
        if newer.is_dir() and int(newer.name.split('-')[-1])>info['steps']:
            newer.rename(run/f'interrupted-{newer.name}-{time.time_ns()}')
    return cp, info
