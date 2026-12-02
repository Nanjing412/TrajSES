# Search-R1-SES

Trajectory-aware reward shaping for search-augmented LLM post-training, built on
[Search-R1](https://github.com/PeterGriffinJin/Search-R1).

## What this project does

Search-R1-SES reproduces the Search-R1 pipeline — reinforcement learning that
teaches a base LLM to interleave reasoning and search-engine calls — and replaces
its sparse, outcome-only reward with a dense, trajectory-aware signal called
**Search-Efficiency Shaping (SES)**.

### Search-Efficiency Shaping (SES)

Search-R1's baseline reward is a single 0/1 at the end of a multi-turn
trajectory. That makes cold-start hard (a base model does not naturally emit
`<search>`) and leaves the intermediate search decisions unshaped. SES addresses
both problems:

```
reward = outcome(0/1)
       + min(#searches, 3) * 0.05            # dense bonus: encourage exploring search
       - min(#duplicate_searches, 3) * 0.05  # penalty: discourage reward farming
```

- **Per-search bonus** turns the sparse signal into a dense one, easing cold-start.
- **Duplicate-search penalty** prevents the model from farming the bonus by
  re-issuing the same query instead of actually answering.

All shaping weights live at the top of
[`verl/utils/reward_score/qa_em_shaped.py`](verl/utils/reward_score/qa_em_shaped.py).
The shaped reward is on by default; `SEARCH_R1_SHAPED=0` restores the original
sparse reward for a shaped-vs-unshaped ablation.

## Changes relative to upstream Search-R1

| File | Change |
| --- | --- |
| `verl/utils/reward_score/qa_em_shaped.py` | (new) SES trajectory-aware shaped reward |
| `verl/trainer/main_ppo.py` | route reward to SES, decode the response-only segment for trajectory statistics, add `SEARCH_R1_SHAPED` toggle |
| `verl/utils/reward_score/qa_em.py` | uniform call signature (accepts `response_str`) |

## Quick start

See [`UPSTREAM_README.md`](UPSTREAM_README.md) for the full environment setup
(Python 3.9 + torch + vLLM + verl), corpus download, and retriever server launch.
In short:

```bash
# 1. install the environment (see UPSTREAM_README.md)
# 2. download the corpus + index, then process the NQ dataset
# 3. launch the local retriever server
bash retrieval_launch.sh

# 4. train (SES reward on by default)
bash train_grpo.sh

# 5. ablation: baseline sparse reward
SEARCH_R1_SHAPED=0 bash train_grpo.sh
```

## Attribution

This project builds on
[Search-R1](https://github.com/PeterGriffinJin/Search-R1)
(Jin et al., 2025, [arXiv:2503.09516](https://arxiv.org/abs/2503.09516)),
released under the Apache License 2.0 (see `LICENSE`). Search-R1 itself is built
on [veRL](https://github.com/volcengine/verl) and
[RAGEN](https://github.com/ZihanWang314/RAGEN).
