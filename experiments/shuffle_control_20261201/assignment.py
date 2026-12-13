"""Assign existing correct-only corrections, without touching any training RNG."""
from hashlib import sha256
from random import Random

import torch


def assign(outcome, process, correct, problem, step, replicate, shuffled):
    if not (outcome.shape == process.shape == correct.shape == (8,)):
        raise ValueError("Expected one eight-response group")
    slots = torch.where(correct)[0].tolist()
    order = list(range(8))
    if shuffled:
        key = f"{step}:{problem}:{replicate}".encode()
        rng = Random(int.from_bytes(sha256(key).digest(), "big"))
        for target, source in zip(slots, rng.sample(slots, len(slots))):
            order[target] = source
    new = process[order]
    advantage = outcome + new
    assert torch.equal(new.sort().values, process.sort().values)
    assert torch.equal(advantage[~correct], outcome[~correct])
    assert not (advantage[~correct] > 0).any()
    assert new.abs().max() <= .200001 and new.sum().abs() < 2e-6
    if not slots:
        assert not advantage.any()
    return new, advantage, order
