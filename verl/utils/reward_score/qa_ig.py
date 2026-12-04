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

"""Information-gain shaping for search-augmented RL.

This module ports the process reward from StepSearch (arXiv:2505.15107): each
search round is scored by how much *new* evidence it retrieves relative to the
golden support documents (TF-IDF cosine increment), minus a penalty for
re-issuing documents already seen. It is content-level, complementing the
query-level SES shaping in ``qa_em_shaped.py``.
"""

import re
import string
from collections import Counter

import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    _HAS_SKLEARN = True
except Exception:  # pragma: no cover - fallback keeps the module importable
    _HAS_SKLEARN = False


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


def extract_solution(solution_str):
    """Return the last ``<answer>`` block, or None if absent.

    The instruction template embeds an ``<answer> Beijing </answer>`` example,
    so the real answer is the last ``<answer>`` tag (index >= 2).
    """
    matches = list(re.finditer(r'<answer>(.*?)</answer>', solution_str, re.DOTALL))
    if len(matches) <= 1:
        return None
    return matches[-1].group(1).strip()


def extract_search_queries(text):
    queries = re.findall(r'<search>(.*?)</search>', text, re.DOTALL)
    return [q.strip() for q in queries if q.strip()]


def extract_information_blocks(text):
    """Return per-search-round evidence: the text inside each ``<information>``.

    Matches ``<search>...</search>`` immediately followed by
    ``<information>...</information>``, so the template's literal examples are
    ignored (their ``<search>`` is not followed by ``<information>``).
    """
    pattern = r'<search>.*?</search>\s*<information>(.*?)</information>'
    return [m.group(1).strip() for m in re.finditer(pattern, text, re.DOTALL)]


def split_docs(info_text):
    """Split a ``<information>`` block into per-document texts.

    ``_passages2string`` formats each hit as ``Doc N(Title: T) text``. Falls
    back to treating the whole block as a single document when the format is
    absent.
    """
    pattern = re.compile(r'Doc \d+\(Title: [^)]*\)\s*(.*?)(?=\nDoc \d+\(Title: |$)', re.DOTALL)
    docs = [m.group(1).strip() for m in pattern.finditer(info_text)]
    if not docs:
        docs = [info_text]
    return [d for d in docs if d]


def _cosine_bow(a_tokens, b_tokens):
    ca, cb = Counter(a_tokens), Counter(b_tokens)
    common = set(ca) & set(cb)
    dot = sum(ca[t] * cb[t] for t in common)
    na = sum(v * v for v in ca.values()) ** 0.5
    nb = sum(v * v for v in cb.values()) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def subm_tfidf_cosine(input_str, concept_units):
    """TF-IDF cosine similarity between ``input_str`` and each concept unit."""
    if not concept_units:
        return []
    if input_str == '':
        return [0.0] * len(concept_units)

    if _HAS_SKLEARN:
        try:
            vectorizer = TfidfVectorizer()
            tfidf = vectorizer.fit_transform([input_str] + list(concept_units))
            sims = cosine_similarity(tfidf[0], tfidf[1:]).flatten()
            return np.maximum(sims, 0).tolist()
        except ValueError:
            pass  # degenerate vocabulary, fall through to bag-of-words

    return [_cosine_bow(input_str.split(), unit.split()) for unit in concept_units]


def step_information_gain(informations, golden_info):
    """Information gain + redundancy penalty per search round.

    Args:
        informations: list of lists of document texts, one inner list per round.
        golden_info: list of dicts with a ``paragraph_text`` key.

    Returns:
        (information_gains, redundancy_penalties), each a list of floats
        aligned with ``informations``.
    """
    if not golden_info:
        return [], []

    golden_texts = [normalize_answer(info['paragraph_text']) for info in golden_info]
    previous_match = [0.0] * len(golden_texts)
    gains = []

    for round_docs in informations:
        current_match = [0.0] * len(golden_texts)
        for doc in round_docs:
            doc = normalize_answer(doc)
            for i, score in enumerate(subm_tfidf_cosine(doc, golden_texts)):
                current_match[i] = max(current_match[i], score)
        # Increment over the best evidence already collected in earlier rounds.
        gains.append(
            sum(max(current_match[i] - previous_match[i], 0) for i in range(len(current_match)))
            / len(current_match)
        )
        previous_match = [max(current_match[i], previous_match[i]) for i in range(len(current_match))]

    redundancy = [0.0] * len(gains)
    seen = set()
    for i, round_docs in enumerate(informations):
        if not round_docs:
            continue
        for doc in round_docs:
            if doc in seen:
                redundancy[i] += 1 / len(round_docs)
            else:
                seen.add(doc)

    return gains, redundancy


def query_f1_score(prediction, golden_answers):
    if prediction is None:
        return 0.0
    prediction = normalize_answer(prediction)
    pred_tokens = prediction.split()
    pred_counter = Counter(pred_tokens)

    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]

    max_f1 = 0.0
    for answer in golden_answers:
        ans_counter = Counter(normalize_answer(answer).split())
        overlap = sum((pred_counter & ans_counter).values())
        if overlap == 0:
            continue
        precision = overlap / len(pred_tokens) if pred_tokens else 0.0
        recall = overlap / sum(ans_counter.values()) if ans_counter else 0.0
        if precision + recall == 0:
            continue
        max_f1 = max(max_f1, 2 * precision * recall / (precision + recall))

    return round(max_f1, 4)


def answer_last_check(text):
    """True only if nothing but whitespace follows the last ``</answer>``."""
    matches = list(re.finditer(r'<answer>.*?</answer>', text, re.DOTALL))
    if not matches:
        return False
    return len(text[matches[-1].end():].strip()) == 0
