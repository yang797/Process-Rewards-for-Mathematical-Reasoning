"""Audit the saved training advantages and the reported shuffle differences."""
import json
from pathlib import Path
from math import isclose

root = Path(__file__).resolve().parents[1]
records = root / "execution/abc_seed17_resumed_v1_20261104/completed_evidence"
for arm, expected in (("C_mix", 526), ("C_bounded", 0)):
    with (records / arm / "compact_signals.jsonl").open() as source:
        rows = [json.loads(line) for line in source]
    count = sum(r["outcome_reward"] == 0 and r["advantage"] > 0 for r in rows)
    if len(rows) != 9216 or count != expected:
        raise ValueError((arm, len(rows), count))
    print(arm, "incorrect responses with positive advantage:", count)
metrics = json.loads((root / "results/shuffle/comparison.json").read_text())["metrics"]
for dataset, size in (("math500", 500), ("gsm8k", 1319)):
    for pair in metrics[dataset]["per_pair"]:
        diff = pair["cb_pct"] - pair["sh_pct"]
        if not all(isclose(diff, v, abs_tol=1e-8) for v in
                   (pair["diff_pp"], 100*(pair["wins"]-pair["losses"])/size)):
            raise ValueError(dataset)
        print(f"{dataset} ordered minus shuffled: {diff:+.2f} pp")
