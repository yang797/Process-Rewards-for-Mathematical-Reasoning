"""Single-GPU paired experiment. A call runs only one explicitly selected arm."""
import argparse
import importlib.metadata
import inspect
import json
import os
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['Cb','Sh'], required=True)
    parser.add_argument('--replicate', choices=[0,1], type=int, required=True)
    parser.add_argument('--phase', choices=['smoke','formal'], required=True)
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--outputs', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    cli = parser.parse_args()
    if not __debug__: raise RuntimeError('Assertions must be enabled')
    os.environ['VLLM_USE_V1']='1'
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='1'
    import torch
    import numpy as np
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    import trl.trainer.grpo_trainer as trl_impl
    from trl.trainer.utils import shuffle_sequence_dict
    sys.path.insert(0,str(ROOT/'experiments/c_bounded_integration_20261029_v2'))
    from audit_common import read, rows, sha, atomic
    from c_trainer import CBoundedMixin, PINNED_TRL_SHA256, PINNED_UTILS_SHA256
    from c_prm import FrozenCScorer
    from c_rewards import RewardLedger
    from assignment import assign
    from advantages import compute_advantages
    sys.path.append(str(ROOT/'experiments/ac_seed42_v1_20261106'))
    from pilot_common import adapter_digest, tree_digest

    assert torch.cuda.device_count()==1
    ref = read(ROOT/'reference/seed17.json')
    for pkg,version in ref['versions'].items():
        assert importlib.metadata.version(pkg).split('+')[0]==version,(pkg,version)
    assert sha(inspect.getsourcefile(GRPOTrainer))==PINNED_TRL_SHA256
    assert sha(inspect.getsourcefile(shuffle_sequence_dict))==PINNED_UTILS_SHA256
    for name,digest in ref['dataset_hashes'].items():
        assert sha(ROOT/'data/prepared'/name)==digest,name
    for name,meta in read(ROOT/'receipts/assets.json')['files'].items():
        assert sha(cli.base/name)==meta['sha256'],name
    for name,digest in read(ROOT/'reference/seed42.json')['PRM_file_hashes'].items():
        assert sha(ROOT/'models/qwen25_math_prm_7b'/name)==digest,name

    run = cli.outputs / cli.phase / f'{cli.arm}_s{cli.replicate}'
    # Refuse to mix checkpoints or cached receipts with changed code/config/scorer.
    contract=dict(arm=cli.arm,replicate=cli.replicate,phase=cli.phase,
                  package_sha256=sha(ROOT/'SHA256SUMS'),
                  scorer_config_sha256=sha(ROOT/'runs/CD_PRM7B_pair_seed17_20261028/C/adapter/adapter_config.json'))
    if cli.phase=='formal':
        from smoke_check import check
        check(cli.outputs/'smoke',require_both=(cli.replicate==1))
    from recovery import last_checkpoint, mark_checkpoint
    resuming = cli.resume and run.exists()
    source = None
    previous = dict(steps=0,seconds=0.,peak_GiB=0.)
    if resuming:
        assert read(run/'contract.json')==contract, 'Run contract changed; preserve this run and use a fresh output directory'
        if (run/'receipt.json').exists(): raise RuntimeError('Run already completed')
        source,previous = last_checkpoint(run,cli.arm,cli.replicate)
    else:
        run.mkdir(parents=True,exist_ok=False)
        atomic(run/'contract.json',contract)
    restarts = run/'restarts.jsonl'
    if source:
        with restarts.open('a') as f:
            f.write(json.dumps(dict(step=previous['steps'],unix=time.time(),vllm_rng_restarted=True))+'\n')
    settings=read(HERE/'grpo_config.json')
    stop=2 if cli.phase=='smoke' else 288
    settings.update(output_dir=str(run),report_to=[],save_steps=48,save_total_limit=None)
    def receipt(elapsed,peak):
        return dict(arm=cli.arm,replicate=cli.replicate,engine_seed=cli.replicate,
                    initial=read(HERE/'initial_policy.json')['actor_adapter_initial_sha256'],
                    steps=stop,loss_rows=stop*32,seconds=elapsed,peak_GiB=peak,
                    restart_events=rows(restarts) if restarts.exists() else [])
    if source and previous['steps']==stop:
        atomic(run/'receipt.json', receipt(previous['seconds'],previous['peak_GiB']))
        return
    cfg=GRPOConfig(**settings)
    assert cfg.generation_batch_size==32 and cfg.steps_per_generation==32
    base_cfg=read(ROOT/'training/baseline_config.json')
    set_seed(17)
    tok=AutoTokenizer.from_pretrained(cli.base,padding_side='left',local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(cli.base,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation=base_cfg['attention_implementation'])
    model.config.use_cache=False
    lora=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules=base_cfg['lora_target_modules'],bias='none',task_type='CAUSAL_LM')
    ledger=RewardLedger(None,read(ROOT/'audits/reward_repair_v3_20261021/unit_metadata.json'))
    owner={}
    class PairedTrainer(CBoundedMixin,GRPOTrainer):
        def attach_c_signal(self,output,records,*,phase):
            step=self.state.global_step
            assert len(records)==32 and [r['problem_id'] for r in records[::8]]==ref['first_epoch_question_groups'][step]
            self.c_expected.clear()
            result=super().attach_c_signal(output,records,phase=phase)
            tags=result['c_bounded_trace_id'].tolist()
            original=result['advantages'].clone()
            audit=[]
            outcomes=torch.tensor([r['outcome_reward'] for r in records],device=original.device)
            parts=compute_advantages(outcomes,[r['min_score'] for r in records],valid=[r['valid_for_process_reward'] for r in records])
            assert torch.equal(original,parts['advantages'])
            for i in range(0,32,8):
                group=records[i:i+8]
                y=outcomes[i:i+8]
                raw=parts['process_component'][i:i+8]
                proc,adv,perm=assign(parts['outcome_component'][i:i+8],raw,y.bool(),group[0]['problem_id'],step,cli.replicate,cli.arm=='Sh')
                result['advantages'][i:i+8]=adv
                for j,row in enumerate(group):
                    entry=self.c_expected[tags[i+j]]
                    entry['advantage']=float(adv[j])
                    entry['original_process_component']=entry['process_component']
                    entry['process_component']=float(proc[j])
                    audit.append(dict(step=step,problem=row['problem_id'],y=int(y[j]),m=row['min_score'],original=float(raw[j]),assigned=float(proc[j]),source_index=perm[j],advantage=entry['advantage'],token_hash=entry['fingerprint'],tokens=row['completion_tokens'],status=row['status']))
            with (run/'signals.jsonl').open('a') as f:
                for row in audit: f.write(json.dumps(row)+'\n')
            log=self._logs['advantages']; before=list(log);log.clear();log.extend(before[:-32]+result['advantages'].tolist())
            return result

    real_llm=trl_impl.LLM
    engine_calls=[]
    def with_seed(*args,**kwargs):
        assert kwargs['seed']==0 and not engine_calls
        kwargs['seed']=cli.replicate
        obj=real_llm(*args,**kwargs)
        actual=obj.llm_engine.vllm_config.model_config.seed
        assert actual==cli.replicate and type(obj.llm_engine).__module__.startswith('vllm.v1.')
        engine_calls.append(actual)
        return obj
    with patch.object(trl_impl,'LLM',with_seed):
        trainer=PairedTrainer(model=model,processing_class=tok,args=cfg,train_dataset=Dataset.from_list(rows(ROOT/'data/prepared/train.jsonl')),peft_config=lora,reward_funcs=ledger.callback(tok.eos_token_id,owner))
    assert engine_calls==[cli.replicate]
    trainer.initialize_c_bounded(ledger)
    initial=adapter_digest(trainer.model)
    assert initial==read(HERE/'initial_policy.json')['actor_adapter_initial_sha256']
    owner['trainer']=trainer
    py,npr=random.getstate(),np.random.get_state()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        scorer=FrozenCScorer(receipt_dir=run)
        ledger.scorer.frozen_scorer=scorer
    random.setstate(py);np.random.set_state(npr)

    assert trainer.num_iterations==1 and trainer.scale_rewards=='group' and cfg.loss_type=='grpo'
    assert not trainer.use_liger_loss and trainer.accelerator.num_processes==1
    class Checks(TrainerCallback):
        def on_train_begin(self,args,state,control,**kw):
            assert state.global_step==previous['steps']
            if source:
                assert adapter_digest(trainer.model)==previous['actor_digest']
                assert trainer.optimizer.state
                for obj,file in [(trainer.optimizer,'optimizer.pt'),(trainer.lr_scheduler,'scheduler.pt')]:
                    saved=torch.load(source/file,map_location='cpu',weights_only=False)
                    assert tree_digest(obj.state_dict())==tree_digest(saved),file
            opt={id(p) for g in trainer.optimizer.param_groups for p in g['params']}
            assert opt=={id(p) for p in trainer.model.parameters() if p.requires_grad}
        def on_save(self,args,state,control,**kw):
            assert trainer.c_loss_calls==(state.global_step-previous['steps'])*32
            assert adapter_digest(trainer.model)!=initial
            mark_checkpoint(run,state.global_step,cli.arm,cli.replicate,adapter_digest(trainer.model),
                            previous['seconds']+time.monotonic()-started,
                            max(previous['peak_GiB'],torch.cuda.max_memory_allocated()/2**30))
        def on_pre_optimizer_step(self,args,state,control,**kw):
            grads=[p.grad for p in trainer.model.parameters() if p.requires_grad]
            assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
            observed=[r['tag'] for r in trainer.c_loss_trace]
            assert len(observed)==32 and set(observed)==set(trainer.c_expected)
            trainer.c_loss_trace.clear()
            scorer.assert_frozen()
        def on_step_end(self,args,state,control,**kw):
            if state.global_step==stop:
                control.should_training_stop=True
                control.should_save=True

    print(f"Starting {cli.phase} {cli.arm}_s{cli.replicate}, step {previous['steps']} to {stop}",flush=True)
    trainer.add_callback(Checks())
    started=time.monotonic()
    trainer.train(resume_from_checkpoint=str(source) if source else None)
    assert trainer.state.global_step==stop and trainer.c_loss_calls==(stop-previous['steps'])*32
    assert adapter_digest(trainer.model)!=initial
    assert (run/f'checkpoint-{stop}/complete.json').is_file()
    atomic(run/'receipt.json',receipt(previous['seconds']+time.monotonic()-started,
           max(previous['peak_GiB'],torch.cuda.max_memory_allocated()/2**30)))

if __name__=='__main__':
    main()
