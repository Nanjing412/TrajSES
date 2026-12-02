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

import re
import string
import random


# ---------------------------------------------------------------------------
# Search-Efficiency Shaping (SES)
#
# Search-R1's baseline reward is sparse: a single 0/1 outcome at the end of a
# multi-turn trajectory. That makes cold-start hard (a base model does not
# naturally emit <search>) and leaves the intermediate search decisions
# unshaped. SES turns the sparse signal into a dense, trajectory-aware one:
#
#   * per-search bonus   -> encourages the model to actually try searching
#   * duplicate penalty  -> discourages reward farming by re-issuing the same
#                           query instead of answering
#
# reward = outcome + min(num_searches, cap) * SEARCH_BONUS
#                  - min(num_duplicates, cap) * DUP_PENALTY
# ---------------------------------------------------------------------------
OUTCOME_SCORE = 1.0
SEARCH_BONUS = 0.05
MAX_SEARCHES_FOR_BONUS = 3
DUP_PENALTY = 0.05
MAX_DUPS_FOR_PENALTY = 3


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def em_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer == normalized_prediction:
            score = 1
            break
    return score


def extract_solution(solution_str):
    """Extract the answer from the solution string.

    The instruction template embeds an ``<answer> Beijing </answer>`` example,
    so the real answer is the *last* ``<answer>`` tag (index >= 2). Returning
    None when there is only one match keeps that coupling intact.
    """
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, solution_str, re.DOTALL))

    if len(matches) <= 1:
        return None

    return matches[-1].group(1).strip()


def extract_search_queries(text):
    """Extract the list of ``<search>`` queries from a response string."""
    queries = re.findall(r'<search>(.*?)</search>', text, re.DOTALL)
    return [q.strip() for q in queries if q.strip()]


def compute_search_shaping(num_searches, num_dups):
    bonus = min(num_searches, MAX_SEARCHES_FOR_BONUS) * SEARCH_BONUS
    penalty = min(num_dups, MAX_DUPS_FOR_PENALTY) * DUP_PENALTY
    return bonus - penalty


def compute_score_shaped(solution_str, ground_truth, method='strict', format_score=0.,
                         score=OUTCOME_SCORE, response_str=None):
    """Trajectory-aware shaped reward.

    Args:
        solution_str: full prompt + response, used for answer extraction.
        ground_truth: dict with ``target`` (list of gold answers).
        response_str: decoded response only, used for trajectory statistics so
            the instruction template's literal ``<search>`` example is not
            counted. Falls back to ``solution_str`` when not provided.
    """
    answer = extract_solution(solution_str)

    resp = response_str if response_str is not None else solution_str
    queries = extract_search_queries(resp)
    num_searches = len(queries)
    num_dups = num_searches - len(set(q.lower() for q in queries))
    shaping = compute_search_shaping(num_searches, num_dups)

    outcome = score if (answer is not None and em_check(answer, ground_truth['target'])) else 0.0

    if random.randint(1, 64) == 1:
        print(f"--------------------------------")
        print(f"Golden answers: {ground_truth['target']}")
        print(f"Extracted answer: {answer}")
        print(f"num_searches={num_searches} num_dups={num_dups} shaping={shaping:.3f}")
        print(f"Solution string: {solution_str}")

    return outcome + shaping
