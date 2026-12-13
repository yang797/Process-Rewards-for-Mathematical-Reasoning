"""Paired greedy decoding with the V1 verifier, resumable in batches of 64."""
import argparse
import json
import os
import sys
from pathlib import Path
from recovery import digest, atomic_json

ROOT=Path(__file__).resolve().parents[2]

def load(path):
    return json.loads(path.read_text())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--replicate',type=int,choices=[0,1],required=True)
    p.add_argument('--step',type=int,choices=[2,144,288],required=True)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--outputs',type=Path,required=True)
    a=p.parse_args()
    os.environ.update(VLLM_USE_V1='1',VLLM_ENABLE_V1_MULTIPROCESSING='1')
    from vllm import LLM,SamplingParams
    from vllm.lora.request import LoRARequest
    sys.path.insert(0,str(ROOT/'experiments/reward_repair_v3_20261021'))
    from repairs import repaired_outcome
    units=load(ROOT/'audits/reward_repair_v3_20261021/unit_metadata.json')
    arms=['Cb','Sh']
    phase='smoke' if a.step==2 else 'formal'
    out=a.outputs/'evaluation'/f's{a.replicate}'/str(a.step)
    out.mkdir(parents=True,exist_ok=True)
    splits=['math500','gsm8k'] if a.step==288 else ['validation']
    data={d:[json.loads(l) for l in (ROOT/'data/prepared'/f'{d}.jsonl').read_text().splitlines()] for d in splits}
    if a.step==2: data['validation']=data['validation'][:8]
    adapters={arm:a.outputs/phase/f'{arm}_s{a.replicate}'/f'checkpoint-{a.step}' for arm in arms}
    contract={'seed':285,'temperature':0.,'step':a.step,'replicate':a.replicate,'base_revision':load(ROOT/'receipts/assets.json')['model_revision'],
              'script':digest(Path(__file__)),'verifier':digest(ROOT/'experiments/reward_repair_v3_20261021/repairs.py'),
              'unit_metadata':digest(ROOT/'audits/reward_repair_v3_20261021/unit_metadata.json'),
              'datasets':{d:digest(ROOT/'data/prepared'/f'{d}.jsonl') for d in splits},
              'weights':{}}
    for arm,cp in adapters.items():
        marker=load(cp/'complete.json')
        assert marker['steps']==a.step and marker['replicate']==a.replicate and marker['arm']==arm
        for n in ['adapter_model.safetensors','adapter_config.json']:assert digest(cp/n)==marker['files'][n]
        contract['weights'][arm]=marker['files']['adapter_model.safetensors']
    meta=out/'contract.json'
    if meta.exists(): assert load(meta)==contract
    else: atomic_json(meta,contract)
    sig=digest(meta)
    if (out/'summary.json').exists():
        summary=load(out/'summary.json')
        for arm in arms:
            for d in splits:
                assert digest(out/arm/f'{d}.jsonl')==summary[arm][d]['sha256']
        return
    engine=LLM(model=str(a.base),dtype='bfloat16',gpu_memory_utilization=.15,max_model_len=4096,max_num_seqs=64,max_num_batched_tokens=4096,
               seed=285,enable_lora=True,max_lora_rank=16,max_loras=1,max_cpu_loras=3,enforce_eager=True)
    assert type(engine.llm_engine).__module__.startswith('vllm.v1.')
    requests={arm:LoRARequest(arm,i+1,str(adapters[arm])) for i,arm in enumerate(arms)}
    params=SamplingParams(temperature=0.,max_tokens=2048,top_p=1.,top_k=-1,skip_special_tokens=True,include_stop_str_in_output=False)
    summary={a:{} for a in arms}
    for split,qs in data.items():
        for start in range(0,len(qs),64):
            block=qs[start:start+64]
            for arm in (arms if start//64%2==0 else arms[::-1]):
                path=out/arm/split/f'{start:06}.json'
                path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists():
                    generated=engine.generate([q['prompt'] for q in block],params,lora_request=requests[arm],use_tqdm=False)
                    assert len(generated)==len(block)
                    records=[]
                    for q,g in zip(block,generated):
                        x=g.outputs[0]
                        score=repaired_outcome(x.text,q['answer'],x.finish_reason=='stop',question=q['problem'],problem_id=q['problem_id'],unit_metadata=units)
                        records.append(dict(problem_id=q['problem_id'],question_sha256=q['question_sha256'],completion=x.text,
                                            completion_token_ids=list(x.token_ids),finish_reason=x.finish_reason,gold=q['answer'],**score))
                    atomic_json(path,dict(contract=sig,rows=records))
                saved=load(path)
                assert saved['contract']==sig and [r['problem_id'] for r in saved['rows']]==[q['problem_id'] for q in block]
            print(f's{a.replicate} step {a.step} {split}: {min(start+64,len(qs))}/{len(qs)} questions per arm',flush=True)
        for arm in arms:
            path=out/arm/f'{split}.jsonl'
            records=[r for i in range(0,len(qs),64) for r in load(out/arm/split/f'{i:06}.json')['rows']]
            assert len(set(r['problem_id'] for r in records))==len(qs)
            tmp=path.with_suffix('.partial')
            tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
            os.replace(tmp,path)
            summary[arm][split]=dict(correct=sum(r['reward'] for r in records),n=len(qs),sha256=digest(path))
    atomic_json(out/'summary.json',summary)

if __name__=='__main__':main()
