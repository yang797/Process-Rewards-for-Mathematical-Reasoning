"""Conditional paired question bootstrap. All four outputs use the same question draws."""
import argparse
import json
from pathlib import Path
import numpy as np
from recovery import atomic_json,digest

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--outputs',required=True,type=Path)
    p.add_argument('--pairs',choices=[1,2],required=True,type=int)
    a=p.parse_args()
    out=a.outputs
    report={'pairs':a.pairs,'metrics':{},'signals':{}}
    lines=['# PRM 排序对照结果','',f'固定训练题序 seed17，采样重复 {a.pairs} 对。差值方向为原排序减去打乱排序。','']
    for step,split,n in [(288,'math500',500),(288,'gsm8k',1319),(144,'validation',500)]:
        ds=[]
        candidate_ids=None
        individual=[]
        for rep in range(a.pairs):
            dest=out/'evaluation'/f's{rep}'/str(step)
            meta=json.loads((dest/'summary.json').read_text())
            values=[]
            for arm in ('Cb','Sh'):
                path=dest/arm/f'{split}.jsonl'
                assert digest(path)==meta[arm][split]['sha256']
                data=rows(path); ids=[(r['problem_id'],r['question_sha256']) for r in data]
                if candidate_ids is None:candidate_ids=ids
                assert ids==candidate_ids and len(set(ids))==n==len(data)
                y=np.array([r['reward'] for r in data]);assert np.isin(y,[0,1]).all()
                values.append(y)
            delta=values[0]-values[1];ds.append(delta)
            individual.append(dict(replicate=rep,cb_pct=100*values[0].mean(),sh_pct=100*values[1].mean(),diff_pp=100*delta.mean(),
                           wins=int((delta>0).sum()),losses=int((delta<0).sum())))
        avg=np.mean(ds,axis=0)
        rng=np.random.default_rng(285)
        boot=np.concatenate([avg[rng.integers(0,n,(100,n))].mean(axis=1) for _ in range(100)])*100
        ci=np.quantile(boot,[.025,.975]).tolist()
        report['metrics'][split]=dict(per_pair=individual,mean_diff_pp=100*avg.mean(),conditional_ci95_pp=ci)
        lines += [f'## {split} · 第 {step} 步','', '|采样种子|原排序正确率|打乱正确率|差值（百分点）|仅原排序正确|仅打乱正确|','|---|---:|---:|---:|---:|---:|']
        for x in individual:
            lines.append('|{replicate}|{cb_pct:.2f}%|{sh_pct:.2f}%|{diff_pp:+.2f}|{wins}|{losses}|'.format(**x))
        lines+=['',f'平均差值 {100*avg.mean():+.2f} 个百分点，按题配对的 95% 区间 [{ci[0]:+.2f}, {ci[1]:+.2f}]。','']
    lines+=['## 训练信号和资源','']
    sampled={}
    for rep in range(a.pairs):
        for arm in ['Cb','Sh']:
            path=out/'formal'/f'{arm}_s{rep}'; rr=rows(path/'signals.jsonl')
            assert len(rr)==288*32
            affected=eligible=0; correlations=[]
            prompt_ids=[]; success=[]; third_scores=[[] for _ in range(3)]
            for i in range(0,len(rr),8):
                g=rr[i:i+8]
                assert len({(r['step'],r['problem']) for r in g})==1
                assert all(r['advantage']<=0 for r in g if not r['y'])
                prompt_ids.append(g[0]['problem']);success.append(sum(r['y'] for r in g)/8)
                third_scores[g[0]['step']//96].extend(r['m'] for r in g if r['y'])
                x=[r['original'] for r in g if r['y']];y=[r['assigned'] for r in g if r['y']]
                assert sorted(x)==sorted(y)
                if len(set(x))>1:
                    eligible+=1;affected+=int(x!=y)
                    correlations.append(float(np.corrcoef(x,y)[0,1]))
            assert len(set(prompt_ids))==len(prompt_ids)==1152
            sampled[rep,arm]=(prompt_ids,np.asarray(success))
            rc=json.loads((path/'receipt.json').read_text())
            data=dict(eligible_groups=eligible,changed_groups=affected,wrong_positive=0,mean_within_group_r=float(np.mean(correlations)) if eligible else None,
                      generated_tokens=sum(r['tokens'] for r in rr),**rc)
            data['mean_correct_min_score_by_third']=[float(np.mean(v)) if v else None for v in third_scores]
            report['signals'][f'{arm}_s{rep}']=data
            lines.append(f"- {arm}_s{rep}：{affected}/{eligible} 个可交换组的数值发生变化；{data['generated_tokens']:,} 个生成 token；记录的训练时长 {rc['seconds']/3600:.2f} 小时，主进程 PyTorch 分配峰值 {rc['peak_GiB']:.2f} GiB（不含 vLLM 子进程，非整卡峰值），恢复事件 {len(rc['restart_events'])} 次。")
    prompt_order=sampled[0,'Cb'][0]
    assert all(x[0]==prompt_order for x in sampled.values())
    ds=np.stack([sampled[r,'Cb'][1]-sampled[r,'Sh'][1] for r in range(a.pairs)])
    avg=ds.mean(axis=0);rng=np.random.default_rng(285);n=len(avg)
    ci=np.quantile(np.concatenate([avg[rng.integers(n,size=(100,n))].mean(1) for _ in range(100)])*100,[.025,.975])
    report['preupdate']=dict(diff_pp=100*avg.mean(),per_pair_pp=(100*ds.mean(1)).tolist(),question_ci95_pp=ci.tolist())
    lines+=['',f'更新前每道题八次采样的平均正确率差为 {100*avg.mean():+.2f} 个百分点（按题条件区间 [{ci[0]:+.2f}, {ci[1]:+.2f}]）。每道题随后用于训练。']
    lines+=['','区间以已完成的训练轨迹为条件，仅反映题目抽样不确定性。主要指标为 MATH500；跨零的区间不能证明两种方法等价。恢复事件意味着 vLLM 采样流发生重启。']
    atomic_json(out/'comparison.json',report)
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(out/'RESULTS.md')

if __name__=='__main__':main()
