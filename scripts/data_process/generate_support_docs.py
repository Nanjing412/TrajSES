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
Preprocess the nq dataset to parquet format, auto-generating ``support_docs``.

StepSearch only ships ground-truth support documents for MuSiQue; its NQ and
HotpotQA splits leave ``support_docs`` empty, so the information-gain reward
never fires there. This script fills the gap: it retrieves top-k passages with
the local retriever and keeps the ones that overlap the golden answer, giving
``qa_ig`` evidence to measure information gain on any corpus.
"""

import argparse
import os
import re
import string

import datasets
import requests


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


def make_prefix(question):
    return f"""Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""


def select_support_docs(golden_answers, retrieval_result, min_overlap=1, keep_at_least=2):
    """Keep retrieved passages that share tokens with the golden answer."""
    gold_tokens = set()
    for ans in golden_answers:
        gold_tokens |= set(normalize_answer(ans).split())

    scored = []
    for item in retrieval_result:
        contents = item['document'].get('contents', '')
        title = contents.split("\n")[0].strip('"')
        text = "\n".join(contents.split("\n")[1:])
        overlap = len(set(normalize_answer(text).split()) & gold_tokens)
        scored.append((overlap, {'title': title, 'paragraph_text': text}))

    support = [doc for overlap, doc in scored if overlap >= min_overlap]
    if not support:
        scored.sort(key=lambda x: -x[0])
        support = [doc for _, doc in scored[:keep_at_least]]
    return support


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='./data/nq_search_support')
    parser.add_argument('--retriever_url', default='http://127.0.0.1:8000/retrieve')
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--min_overlap', type=int, default=1)

    args = parser.parse_args()
    os.makedirs(args.local_dir, exist_ok=True)

    data_source = 'nq'
    dataset = datasets.load_dataset('RUC-NLPIR/FlashRAG_datasets', 'nq')

    def make_map_fn(split):
        def process_fn(example, idx):
            example['question'] = example['question'].strip()
            if example['question'][-1] != '?':
                example['question'] += '?'
            question = make_prefix(example['question'])

            resp = requests.post(
                args.retriever_url,
                json={"queries": [example['question']], "topk": args.topk, "return_scores": True},
            ).json()
            retrieval_result = resp['result'][0]
            support_docs = select_support_docs(
                example['golden_answers'], retrieval_result,
                min_overlap=args.min_overlap,
            )

            solution = {"target": example['golden_answers']}
            data = {
                "data_source": data_source,
                "prompt": [{"role": "user", "content": question}],
                "ability": "fact-reasoning",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {
                    'split': split,
                    'index': idx,
                    "support_docs": support_docs,
                },
            }
            return data

        return process_fn

    train_dataset = dataset['train'].map(function=make_map_fn('train'), with_indices=True)
    test_dataset = dataset['test'].map(function=make_map_fn('test'), with_indices=True)

    train_dataset.to_parquet(os.path.join(args.local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(args.local_dir, 'test.parquet'))
    print(f"wrote {len(train_dataset)} train / {len(test_dataset)} test to {args.local_dir}")


if __name__ == '__main__':
    main()
