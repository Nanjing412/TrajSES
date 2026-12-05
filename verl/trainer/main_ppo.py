# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

from verl import DataProto
import torch
from verl.utils.reward_score import qa_em
from verl.utils.reward_score import qa_em_shaped
from verl.utils.reward_score import qa_ig
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
import re
import os
import numpy as np


SUPPORTED_SOURCES = ['nq', 'triviaqa', 'popqa', 'hotpotqa', '2wikimultihopqa', 'musique', 'bamboogle', 'qasper']

# Content-level shaping weight, inherited from StepSearch's step_reward_scale.
# The query-level SES terms already carry their own 0.05 magnitude in
# qa_em_shaped.py, so they are not rescaled here.
STEP_REWARD_SCALE = 0.6


def _resolve_ses_shaping(config):
    # SEARCH_R1_SHAPED=0 restores the original sparse outcome reward, for the
    # shaped-vs-unshaped ablation. When unset, fall back to the config flag.
    env = os.environ.get('SEARCH_R1_SHAPED', None)
    if env is not None:
        return env == '1'
    if config is not None:
        return config.trainer.get('ses_shaping', True)
    return True


def _compute_reward(config, solution_str, ground_truth, support_docs, response_str):
    """Unified reward: outcome + per-round process shaping.

    Returns a dict with ``score`` (final-token outcome), ``answer_correct`` and
    ``step_scores`` (one per executed search round, aligned with the ``</search>``
    positions).
    """
    answer = qa_ig.extract_solution(solution_str)

    method = config.trainer.get('answer_check_method', 'em') if config is not None else 'em'
    if method == 'f1':
        answer_correct = qa_ig.query_f1_score(answer, ground_truth['target'])
    else:
        answer_correct = 0.0 if answer is None else float(qa_em.em_check(answer, ground_truth['target']))

    # The answer block must be the last thing in the trajectory.
    outcome = answer_correct if qa_ig.answer_last_check(solution_str) else 0.0

    # Parse the response-only segment so the template's literal <search>/
    # <information> examples are never counted.
    resp = response_str if response_str is not None else solution_str
    pairs = re.findall(r'<search>(.*?)</search>\s*<information>(.*?)</information>', resp, re.DOTALL)
    queries = [q.strip() for q, _ in pairs]
    info_blocks = [info.strip() for _, info in pairs]

    step_scores = [0.0] * len(queries)

    # Query-level shaping (SES): encourage exploring search, penalize re-issuing.
    if _resolve_ses_shaping(config):
        seen = set()
        dup = 0
        for i, q in enumerate(queries):
            if i < qa_em_shaped.MAX_SEARCHES_FOR_BONUS:
                step_scores[i] += qa_em_shaped.SEARCH_BONUS
            ql = q.lower()
            if ql in seen and dup < qa_em_shaped.MAX_DUPS_FOR_PENALTY:
                step_scores[i] -= qa_em_shaped.DUP_PENALTY
                dup += 1
            seen.add(ql)

    # Content-level shaping (information gain): reward new evidence, penalize
    # re-seeing documents. Only meaningful when support_docs are available.
    use_ig = config is not None and config.trainer.get('information_gain', False)
    use_red = config is not None and config.trainer.get('redundancy_penalty', False)
    if support_docs and (use_ig or use_red):
        rounds = [qa_ig.split_docs(b) for b in info_blocks]
        gains, reds = qa_ig.step_information_gain(rounds, support_docs)
        for i in range(min(len(step_scores), len(gains))):
            if use_ig:
                step_scores[i] += STEP_REWARD_SCALE * gains[i]
            if use_red:
                step_scores[i] -= STEP_REWARD_SCALE * reds[i]

    return {'score': outcome, 'answer_correct': answer_correct, 'step_scores': step_scores}


def _qasper_metrics(solution, response, targets, evidence_sets, search_count):
    answer = qa_ig.extract_solution(solution) if qa_ig.answer_last_check(solution) else None
    blocks = qa_ig.extract_information_blocks(response)
    retrieved = {paragraph_id for block in blocks
                 for paragraph_id in re.findall(r'(?:^|\n)Doc \d+\(Title: (P\d+)\)', block)}
    recall = max(
        (sum(bool(retrieved.intersection(alternatives.split('|'))) for alternatives in gold) / len(gold)
         for gold in evidence_sets if len(gold)),
        default=0.0,
    )
    queries = [query.lower() for query in qa_ig.extract_search_queries(response)[:search_count]]
    return {
        'answer_f1': qa_ig.query_f1_score(answer, targets),
        'evidence_recall': recall,
        'mean_searches': search_count,
        'repeat_query_rate': (len(queries) - len(set(queries))) / search_count if search_count else 0.0,
    }


class RewardManager():
    """The reward manager.
    """

    def __init__(self, tokenizer, num_examine, config=None, format_score=0.) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.config = config
        self.format_score = format_score

    def __call__(self, data: DataProto, qasper_metrics=None):
        """Compute token-level rewards: outcome on the last token, step shaping
        on each ``</search>`` position. Returns a single tensor, matching the
        ``token_level_scores`` contract expected by ray_trainer."""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)
            response_str = self.tokenizer.decode(valid_response_ids)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']
            data_source = data_item.non_tensor_batch['data_source']

            if data_source not in SUPPORTED_SOURCES:
                raise NotImplementedError(f"Unsupported data_source: {data_source}")

            extra_info = data_item.non_tensor_batch.get('extra_info', {})
            extra_info = extra_info if isinstance(extra_info, dict) else {}
            support_docs = extra_info.get('support_docs')
            support_docs = list(support_docs) if support_docs is not None else []

            result = _compute_reward(
                self.config, sequences_str, ground_truth, support_docs, response_str
            )
            if qasper_metrics is not None and data_source == 'qasper':
                qasper_metrics.append(_qasper_metrics(
                    sequences_str, response_str, ground_truth['target'], extra_info['evidence_sets'],
                    data.meta_info['valid_search_stats'][i],
                ))

            reward_tensor[i, valid_response_length - 1] = result['score']

            if result['step_scores']:
                step_tensor = self._compute_step_reward_tensor(valid_response_ids, result['step_scores'])
                reward_tensor[i, :step_tensor.shape[0]] += step_tensor

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        return reward_tensor

    def _compute_step_reward_tensor(self, valid_response_ids, step_scores):
        """Place each round's process reward on the token ending ``</search>``."""
        response = self.tokenizer.decode(valid_response_ids)
        search_end_indices = [
            m.start() + m.group().find('</search>') + len('</search>')
            for m in re.finditer(r'<search>.*?</search>\s*<information>.*?</information>', response, re.DOTALL)
        ]

        tensor = torch.zeros(valid_response_ids.shape[0], dtype=torch.float32)
        for i in range(min(len(step_scores), len(search_end_indices))):
            pos = len(self.tokenizer.encode(response[:search_end_indices[i]], add_special_tokens=False)) - 1
            if 0 <= pos < tensor.shape[0]:
                tensor[pos] = step_scores[i]
        return tensor


import ray
import hydra


@hydra.main(config_path='config', config_name='ppo_trainer', version_base=None)
def main(config):
    if not ray.is_initialized():
        # this is for local ray cluster
        ray.init(runtime_env={'env_vars': {'TOKENIZERS_PARALLELISM': 'true', 'NCCL_DEBUG': 'WARN'}})

    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    from verl.utils.fs import copy_local_path_from_hdfs
    from transformers import AutoTokenizer

    # print initial config
    from pprint import pprint
    from omegaconf import OmegaConf
    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    # env_class = ENV_CLASS_MAPPING[config.env.name]

    # download the checkpoint from hdfs
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    # instantiate tokenizer
    from verl.utils import hf_tokenizer
    tokenizer = hf_tokenizer(local_path)

    # define worker classes
    if config.actor_rollout_ref.actor.strategy == 'fsdp':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray import RayWorkerGroup
        ray_worker_group_cls = RayWorkerGroup

    elif config.actor_rollout_ref.actor.strategy == 'megatron':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        ray_worker_group_cls = NVMegatronRayWorkerGroup

    else:
        raise NotImplementedError

    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.Critic: ray.remote(CriticWorker),
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker),
    }

    global_pool_id = 'global_pool'
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    # we should adopt a multi-source reward function here
    # - for rule-based rm, we directly call a reward score
    # - for model-based rm, we call a model
    # - for code related prompt, we send to a sandbox if there are test cases
    # - finally, we combine all the rewards together
    # - The reward type depends on the tag of the data
    if config.reward_model.enable:
        if config.reward_model.strategy == 'fsdp':
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == 'megatron':
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    reward_fn = RewardManager(tokenizer=tokenizer, num_examine=0, config=config)

    # Note that we always use function-based RM for validation
    val_reward_fn = RewardManager(tokenizer=tokenizer, num_examine=1, config=config)

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
    trainer = RayPPOTrainer(config=config,
                            tokenizer=tokenizer,
                            role_worker_mapping=role_worker_mapping,
                            resource_pool_manager=resource_pool_manager,
                            ray_worker_group_cls=ray_worker_group_cls,
                            reward_fn=reward_fn,
                            val_reward_fn=val_reward_fn,
                            )
    trainer.init_workers()
    trainer.fit()


if __name__ == '__main__':
    main()
