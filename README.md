# Search-R1-SES

Trajectory-aware reward shaping for search-augmented LLM post-training, built on
[Search-R1](https://github.com/PeterGriffinJin/Search-R1).

## Background & motivation

Search-augmented agents are moving from demos to production, and their cost is
dominated by the trajectory itself: every extra `<search>` round costs inference
tokens **and** a retriever call (latency + serving quota). A purely outcome-based
reward leaves these intermediate decisions unoptimized, which shows up in two
concrete engineering problems:

- **Wasteful over-search** — the model hedges the final answer by issuing many
  near-duplicate queries, burning GPU tokens and retrieval QPS for no accuracy gain.
- **Slow cold-start** — a base model does not naturally emit `<search>`, so a
  sparse 0/1 outcome reward provides almost no learning signal early in RL.

SES turns *search efficiency* into a first-class optimization target: it rewards
informative searches and penalizes redundant ones, so the model reaches the same
downstream accuracy in fewer rounds. Fewer rounds means lower inference cost,
lower end-to-end latency, and a more auditable trajectory — the properties that
matter when an agent is actually served rather than just evaluated.

## What this project does

Search-R1-SES reproduces the Search-R1 pipeline — reinforcement learning that
teaches a base LLM to interleave reasoning and search-engine calls — and replaces
its sparse, outcome-only reward with dense, trajectory-aware process rewards:

- **Search-Efficiency Shaping (SES)** — query-level: reward informative search
  rounds and penalize re-issued queries (no data augmentation needed).
- **Information-gain shaping (IG)** — content-level: reward each round by how
  much *new* evidence it retrieves relative to the golden support documents,
  ported from [StepSearch](https://arxiv.org/abs/2505.15107).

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

### Information-gain shaping (IG)

SES only looks at *queries* (count + dedupe), so it cannot tell whether a search
actually returned useful evidence. IG fills that gap with a content-level signal
per round:

```
step_reward_i = ses_bonus_i - ses_dup_penalty_i
              + 0.6 * information_gain_i      # TF-IDF cosine increment vs support docs
              - 0.6 * redundancy_i            # re-seen document ratio
```

`information_gain_i` is the increase in TF-IDF cosine similarity between the
round's retrieved passages and the golden support documents over what earlier
rounds already collected; `redundancy_i` penalizes re-seeing the same document.
Both are implemented in
[`verl/utils/reward_score/qa_ig.py`](verl/utils/reward_score/qa_ig.py).

Information gain needs *support documents*, which Search-R1's corpora (NQ,
HotpotQA) do not ship — StepSearch only wires them for MuSiQue. This repo closes
that gap with
[`scripts/data_process/generate_support_docs.py`](scripts/data_process/generate_support_docs.py),
which auto-generates support docs by retrieving top-k passages and keeping the
ones that overlap the golden answer, so IG works on any corpus.

The unified reward is assembled in `verl/trainer/main_ppo.py` and placed on the
token ending each `</search>`, giving token-level process supervision on top of
the outcome reward. Every term is a config switch, so the ablation matrix is
SES-only / IG-only / SES+IG / sparse baseline.

## Changes relative to upstream Search-R1

| File | Change |
| --- | --- |
| `verl/utils/reward_score/qa_em_shaped.py` | (new) SES query-level shaped reward |
| `verl/utils/reward_score/qa_ig.py` | (new) information-gain + redundancy process reward (ported from StepSearch), F1 scoring |
| `verl/trainer/main_ppo.py` | unified reward assembly: outcome + token-level step shaping, config switches (`ses_shaping` / `information_gain` / `redundancy_penalty` / `answer_check_method`) |
| `scripts/data_process/generate_support_docs.py` | (new) auto-generate `support_docs` so IG works on NQ/HotpotQA |
| `verl/trainer/config/ppo_trainer.yaml` | add shaping switches to the `trainer` section |
| `verl/utils/reward_score/qa_em.py` | uniform call signature (accepts `response_str`) |

## Quick start

See [`UPSTREAM_README.md`](UPSTREAM_README.md) for the full environment setup
(Python 3.9 + torch + vLLM + verl), corpus download, and retriever server launch.
In short:

```bash
# 1. install the environment (see UPSTREAM_README.md)
# 2. download the corpus + index, then launch the local retriever server
bash retrieval_launch.sh

# 3. process NQ with auto-generated support docs (needed for information gain)
python scripts/data_process/generate_support_docs.py --local_dir ./data/nq_search_support

# 4. train (SES on by default)
bash train_grpo.sh

# 5. ablations — add trainer overrides to train_grpo.sh
#    +trainer.information_gain=true +trainer.redundancy_penalty=true   # SES + IG
#    SEARCH_R1_SHAPED=0 bash train_grpo.sh                            # sparse baseline
```

## Attribution

This project builds on
[Search-R1](https://github.com/PeterGriffinJin/Search-R1)
(Jin et al., 2025, [arXiv:2503.09516](https://arxiv.org/abs/2503.09516)),
released under the Apache License 2.0 (see `LICENSE`). The information-gain
reward in `qa_ig.py` is ported from
[StepSearch](https://github.com/Zillwang/StepSearch)
(Liang et al., 2025, [arXiv:2505.15107](https://arxiv.org/abs/2505.15107)).
Search-R1 itself is built on [veRL](https://github.com/volcengine/verl) and
[RAGEN](https://github.com/ZihanWang314/RAGEN).
