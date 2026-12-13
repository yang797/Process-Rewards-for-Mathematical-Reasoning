"""Read the allowlisted files from the transfer tar, then fetch only missing model snapshots."""
import argparse
import hashlib
import json
import os
import tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
C=Path('runs/CD_PRM7B_pair_seed17_20261028/C/adapter')

def connect_model_path(name, downloaded_name, env_name):
    """Reuse an existing download without copying or changing its contents."""
    target=ROOT/'models'/name
    explicit=os.environ.get(env_name)
    if explicit:
        source=Path(explicit).expanduser().resolve()
        if not source.is_dir():raise ValueError(f'{env_name} is not a directory: {source}')
    else:
        source=next((p for p in (ROOT/'models'/downloaded_name,
                                ROOT.parent/'models'/downloaded_name) if p.is_dir()),None)
    if target.is_symlink() and not target.exists():
        raise ValueError(f'Broken model link: {target}; reconnect it before running')
    if target.exists():
        if source is not None and explicit and target.resolve()!=source:
            raise ValueError(f'{target} already points elsewhere; refusing to overwrite')
        return target
    if source is not None and source.resolve()!=target.resolve():
        target.parent.mkdir(parents=True,exist_ok=True)
        target.symlink_to(source.resolve(),target_is_directory=True)
        print(f'Reusing {target} -> {source.resolve()}',flush=True)
    return target

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()

def scorer(archive):
    expected=json.loads((ROOT/C.parent/'completion.json').read_text())['adapter_sha256']
    names=['adapter_model.safetensors','adapter_config.json']
    target=ROOT/C
    target.mkdir(parents=True,exist_ok=True)
    if archive is not None:
        with tarfile.open(archive,'r:*') as t:
            for name in names:
                member=t.getmember(str(C/name))
                if not member.isfile() or not 0<member.size<200_000_000:
                    raise ValueError(f'Unexpected archive member: {member.name}')
                b=t.extractfile(member).read()
                if name==names[0] and hashlib.sha256(b).hexdigest()!=expected:
                    raise ValueError('Wrong C scorer weights')
                path=target/name
                if path.exists():
                    if path.read_bytes()!=b:raise ValueError(f'Existing file differs: {path}')
                else:
                    tmp=path.with_suffix('.partial');tmp.write_bytes(b);os.replace(tmp,path)
    for name in names:
        if not (target/name).is_file():raise SystemExit(f'Missing {target/name}; supply ECE285_scorer.tar first')
    assert sha(target/names[0])==expected
    cfg=json.loads((target/names[1]).read_text())
    assert cfg['r']==8 and cfg['peft_type']=='LORA'

def snapshot(repo,rev,path,files):
    absent=[n for n in files if not (path/n).is_file()]
    if absent:
        from huggingface_hub import snapshot_download
        # One transfer at a time also works on the 2 GB no-GPU instance.
        # The caller may keep HF_ENDPOINT/proxy settings from their working download.
        snapshot_download(repo_id=repo,revision=rev,local_dir=str(path),allow_patterns=absent,max_workers=1)
    for n,h in files.items():
        if sha(path/n)!=h: raise ValueError(f'File differs from original model: {path/n}')
    print('Verified',repo,rev,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path)
    p.add_argument('--models',action='store_true')
    a=p.parse_args()
    scorer(a.archive)
    base_path=connect_model_path('base','Qwen2.5-Math-1.5B','BASE_MODEL_DIR')
    prm_path=connect_model_path('qwen25_math_prm_7b','Qwen2.5-Math-PRM-7B','PRM_MODEL_DIR')
    if a.models:
        base=json.loads((ROOT/'receipts/assets.json').read_text())
        snapshot(base['model_id'],base['model_revision'],base_path,{k:v['sha256'] for k,v in base['files'].items()})
        prm=json.loads((ROOT/'reference/seed42.json').read_text())['PRM_file_hashes']
        rev=json.loads((ROOT/C.parent/'completion.json').read_text())['prm_revision']
        snapshot('Qwen/Qwen2.5-Math-PRM-7B',rev,prm_path,prm)
