# TrajSES — Paper Reproduction Evidence Agent

**TrajSES 论文复现证据助手** answers questions about a selected research paper,
such as which model an experiment used or under what conditions a result held.
It searches the paper one round at a time. The QASPER experiment measures
whether process rewards improve answer quality and evidence coverage at a
comparable search cost.

Trajectory-aware reward shaping for search-augmented LLM post-training, built on
[Search-R1](https://github.com/PeterGriffinJin/Search-R1).

## Train on QASPER

The first experiment uses the extractive questions in
[QASPER v0.3](https://aclanthology.org/2021.naacl-main.365/) with annotated
evidence that maps to body paragraphs. The preprocessing script preserves
the official paper-level splits. Each rollout searches all indexed body
paragraphs of the selected paper. Gold answers and evidence are available
to the scorer through sample metadata.

From the repository root, in the Linux/CUDA training environment described
in [UPSTREAM_README.md](UPSTREAM_README.md):

```bash
python scripts/data_process/qasper.py
python -m search_r1.search.paper_retrieval --corpus data/qasper/train_papers.jsonl data/qasper/dev_papers.jsonl
```

Keep the retriever running. In another terminal run the two GRPO experiments
with the same model, retrieval settings, and GPU configuration:

```bash
bash train_qasper_grpo.sh sparse
bash train_qasper_grpo.sh shaped
```

The wrapper uses the existing eight-GPU launch configuration. Both runs use
answer F1 for the outcome. The shaped run also enables SES, information
gain, and document redundancy penalties. Use identical Hydra overrides
after the mode argument if adjusting the runs. Validation defaults to
`dev`. To use the test split, also load `data/qasper/test_papers.jsonl`
in the retriever and set `QASPER_VAL_SPLIT=test`.

Compare these validation metrics under `val/qasper/`:

| Metric | What it measures |
| --- | --- |
| `answer_f1` | Best token F1 against eligible reference answers, with the final-answer format gate |
| `evidence_recall` | Best coverage of an annotated evidence set by paragraph IDs delivered in observations |
| `mean_searches` | Mean executed retrieval calls per question |
| `repeat_query_rate` | Mean per-question fraction of searches that repeat a query |

`val/test_score/qasper` also includes enabled shaping terms and therefore
has a different scoring definition in the two runs. The QASPER metrics
above use the same definitions for both runs. Evidence recall measures what
the model retrieved. The first version evaluates extractive answers and
retrieved evidence on this subset, so these results are specific to that setup.

## Evaluate search without training

Run a local llama.cpp server with an instruction-tuned GGUF model. The evaluator
uses its chat and tokenizer endpoints and runs paper retrieval in the evaluation
process. For example, with Qwen3-4B-Instruct-2507 Q4_K_M:

```bash
llama-server -m path/to/model.gguf --host 127.0.0.1 --port 8091 --parallel 4 -c 16384 \
  --alias qwen3-4b-instruct-2507-q4_k_m -ngl 99
python -m scripts.eval_qasper_search --out data/qasper/paired_dev.jsonl
```

Both arms have the same six-paragraph maximum and total evidence-token budget.
One uses a single ranking. The other shows three results and lets the model
choose whether to issue a follow-up query. Use `--limit` for a seeded subset.
The output contains paired per-question predictions and aggregate scores.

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

SES and IG target *search efficiency* through search bonuses, evidence coverage
rewards, and repeat penalties. Whether the model can maintain answer accuracy
with fewer searches is an empirical question for the ablation above.

## What this project does

TrajSES reproduces the Search-R1 pipeline — reinforcement learning that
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

The unified reward is assembled in `verl/trainer/main_ppo.py`. Search rewards
are stored at the tokens ending each `</search>`, with the outcome at the
end of the response. The default GRPO estimator sums these terms into a
trajectory score before computing group-relative advantages. The config
switches also support SES-only and content-only ablations.

## Changes relative to upstream Search-R1

| File | Change |
| --- | --- |
| `verl/utils/reward_score/qa_em_shaped.py` | (new) SES query-level shaped reward |
| `verl/utils/reward_score/qa_ig.py` | (new) information-gain + redundancy process reward (ported from StepSearch), F1 scoring |
| `verl/trainer/main_ppo.py` | unified reward assembly: outcome + token-level step shaping, config switches (`ses_shaping` / `information_gain` / `redundancy_penalty` / `answer_check_method`) |
| `scripts/data_process/generate_support_docs.py` | (new) auto-generate `support_docs` so IG works on NQ/HotpotQA |
| `verl/trainer/config/ppo_trainer.yaml` | add shaping switches to the `trainer` section |
| `verl/utils/reward_score/qa_em.py` | uniform call signature (accepts `response_str`) |

## Original open-domain training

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
#    bash train_grpo.sh trainer.information_gain=true trainer.redundancy_penalty=true
#    bash train_grpo.sh trainer.ses_shaping=false trainer.information_gain=false trainer.redundancy_penalty=false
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
