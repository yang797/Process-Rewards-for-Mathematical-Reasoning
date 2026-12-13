# Process Rewards for Mathematical Reasoning

Hongyi Ding, Yang Zeng, Jasmine Jiang · ECE 285, UC San Diego

We investigate how group normalization changes the effect of process rewards in GRPO with Qwen2.5-Math-1.5B. We compare outcome-only training, direct mixing and a bounded correction for correct solutions.

## Check the results on CPU

From the repository root, run the following with Python 3.11 or 3.12, using the standard library only.

```bash
python3 tools/check_compact_results.py
python3 tools/check_feedback.py
```

The first script verifies file digests, counts and paired differences from compact per-question records. It does not regrade generated text. The second checks the recorded advantages for B-adapt and C-bounded and the arithmetic in the separate shuffle summary.

## Code and records

- `training/` and `training_b/` contain data preparation, outcome verification and PRM scoring. Dependency pins are in `training/requirements.txt` and `training/stack-constraints.txt`.
- `experiments/ab_corrected_6m_seed17_20261022/` contains the original outcome and mixed-reward training code.
- `experiments/cd_prm_7b_pair_20261028/` contains PRM adaptation. See the anchor manifest and summary under `execution/cd_prm_7b_pair_20261028/artifacts/`.
- `experiments/c_bounded_integration_20261029_v2/advantages.py` computes the bounded correction. The recorded fixed-update runs are under `execution/`. The name C_mix in the files corresponds to B-adapt.
- `experiments/shuffle_control_20261201/` implements the shuffle intervention. The saved paired results are in `results/shuffle/comparison.json`. Use the ordered control within this file when estimating the effect of shuffling.
- `results/` contains the short and main experiments. Keep individual runs separate when comparing results. The compact predictions contain question identifiers and evaluation outcomes.

## Scope

This is a source and evidence snapshot. The CPU checks work without model weights. Training scripts retain environment-specific paths, preflight checks and dependencies on external files. To rerun training, restore the prepared datasets, original model revisions, PRM adapter and run-specific manifests and configure the Linux GPU environment. The package does not include the private execution environment, checkpoints, raw datasets, or full generated solutions.

Obtain [Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B), [Qwen2.5-Math-PRM-7B](https://huggingface.co/Qwen/Qwen2.5-Math-PRM-7B), [PRM800K](https://github.com/openai/prm800k), [step labels](https://huggingface.co/datasets/HuggingFaceH4/prm800k-trl-dedup), [GSM8K](https://github.com/openai/grade-school-math) and [ProcessBench](https://github.com/QwenLM/ProcessBench) under their respective terms.

## CPU tests for the shuffle implementation

With PyTorch installed, run `python3 review_tests.py` from this directory. These tests enumerate all 256 correctness patterns for a group of eight solutions, replay the saved training signals, and test model path and checkpoint recovery behavior using temporary files. No GPU or pretrained weights are required.

The historical training and AutoDL deployment bundles have different scopes. This repository includes selected source files and audit records, omitting the server launcher, vendored TRL files, host-specific deployment instructions and release manifests. The asset helper is included for its path tests. Full deployment requires the separately prepared AutoDL bundle.
