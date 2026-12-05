"""Compare one-shot and adaptive paper retrieval with a frozen local model."""

import argparse
import json
import random
import runpy
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import requests

from search_r1.search.paper_retrieval import PaperRetriever


def request(port, route, payload):
    response = requests.post(f"http://127.0.0.1:{port}/{route}", json=payload, timeout=180)
    response.raise_for_status()
    return response.json()


class Evaluation:
    def __init__(self, args):
        self.args = args
        self.retriever = PaperRetriever([args.data_dir / f"{args.split}_papers.jsonl"])
        reward_path = Path(__file__).resolve().parents[1] / "verl/utils/reward_score/qa_ig.py"
        self.answer_f1 = runpy.run_path(str(reward_path))["query_f1_score"]

    @lru_cache(maxsize=4096)
    def token_count(self, text):
        return len(request(self.args.port, "tokenize", {"content": text, "add_special": False})["tokens"])

    def search(self, paper_id, query, topk, remaining):
        documents, tokens = [], 0
        for hit in self.retriever.retrieve([query], [paper_id], topk)[0]:
            paragraph_id, text = hit["document"]["contents"].split("\n", 1)
            passage = f"[{paragraph_id}] {text}\n"
            count = self.token_count(passage)
            if tokens + count <= remaining:
                tokens += count
                documents.append((paragraph_id, passage))
        return documents, tokens

    def generate(self, title, question, documents, allow_search):
        evidence = "".join(passage for _, passage in documents) or "(No matching passages.)"
        system = (
            "Answer the question about the specified research paper using the supplied passages. "
            "Use the shortest supported answer. Separate multiple spans with commas. "
            "If the evidence is insufficient and you can search, request a targeted follow-up query. "
            "Otherwise give the best supported answer, or an empty answer if unsupported."
        )
        action = "Choose search or answer." if allow_search else "Choose answer. Search is unavailable."
        payload = {
            "model": self.args.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Paper: {title}\nQuestion: {question}\n"
                                            f"Passages:\n{evidence}\n{action}"},
            ],
            "temperature": 0,
            "seed": self.args.seed,
            "max_tokens": 192,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "paper_action", "strict": True, "schema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["search", "answer"] if allow_search else ["answer"]},
                        "text": {"type": "string", "maxLength": 240},
                    },
                    "required": ["action", "text"],
                    "additionalProperties": False,
                }},
            },
        }
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        for max_tokens in (192, 384):
            payload["max_tokens"] = max_tokens
            result = request(self.args.port, "v1/chat/completions", payload)
            for key in usage:
                usage[key] += result["usage"][key]
            choice = result["choices"][0]
            try:
                return json.loads(choice["message"]["content"]), usage
            except json.JSONDecodeError:
                if choice.get("finish_reason") != "length":
                    raise
        # JSON Schema permits unlimited whitespace. Use a compact grammar on retry.
        del payload["response_format"]
        actions = r'"\"answer\"" | "\"search\""' if allow_search else r'"\"answer\""'
        payload["grammar"] = (
            r'root ::= "{\"action\":" (' + actions + r') ",\"text\":\"" char{0,240} "\"}"'
            "\n" + r'''char ::= [^"\\\x00-\x1f] | "\\" ["\\/bfnrt]'''
        )
        result = request(self.args.port, "v1/chat/completions", payload)
        for key in usage:
            usage[key] += result["usage"][key]
        choice = result["choices"][0]
        try:
            return json.loads(choice["message"]["content"]), usage
        except json.JSONDecodeError:
            if choice.get("finish_reason") != "length":
                raise
            return {"action": "answer", "text": "", "parse_failure": True}, usage

    def run_arm(self, paper_id, title, question, row, adaptive):
        started = perf_counter()
        queries = [question]
        documents, tokens = self.search(paper_id, question, 3 if adaptive else 6, self.args.budget)
        decision, usage = self.generate(title, question, documents, allow_search=adaptive)
        generated = usage["completion_tokens"]
        prompted = usage["prompt_tokens"]
        if decision["action"] == "search":
            query = decision["text"].strip()
            if query:
                queries.append(query)
                second, second_tokens = self.search(paper_id, query, 3, self.args.budget - tokens)
                documents.extend(second)
                tokens += second_tokens
            decision, usage = self.generate(title, question, documents, allow_search=False)
            generated += usage["completion_tokens"]
            prompted += usage["prompt_tokens"]
        targets = row["reward_model"]["ground_truth"]["target"]
        seen = {paragraph_id for paragraph_id, _ in documents}
        recall = max(sum(bool(seen.intersection(group.split("|"))) for group in gold) / len(gold)
                     for gold in row["extra_info"]["evidence_sets"])
        return {
            "answer": decision["text"],
            "queries": queries,
            "paragraph_ids": [paragraph_id for paragraph_id, _ in documents],
            "answer_f1": self.answer_f1(decision["text"], targets),
            "evidence_recall": recall,
            "searches": len(queries),
            "retrieval_tokens": tokens,
            "prompt_tokens": prompted,
            "generated_tokens": generated,
            "parse_failure": decision.get("parse_failure", False),
            "seconds": round(perf_counter() - started, 3),
        }

    def compare(self, pair):
        index, row = pair
        paper_id = row["paper_id"]
        prompt = row["prompt"][0]["content"]
        title, question = prompt.split("\nPaper: ", 1)[1].split("\nQuestion: ", 1)
        # Alternate execution order to balance the benefit of cached prompts.
        order = ("single", "adaptive") if index % 2 == 0 else ("adaptive", "single")
        arms = {mode: self.run_arm(paper_id, title, question, row, adaptive=mode == "adaptive") for mode in order}
        return {"question_id": row["extra_info"]["question_id"], "paper_id": paper_id,
                "question": question, "references": row["reward_model"]["ground_truth"]["target"], **arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/qasper"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--model", default="qwen3-4b-instruct-2507-q4_k_m")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--budget", type=int, default=1536, help="Total evidence token cap per question")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue an incomplete JSONL run")
    args = parser.parse_args()
    rows = pq.read_table(args.data_dir / f"{args.split}.parquet").to_pylist()
    if args.limit is not None:
        rows = random.Random(args.seed).sample(rows, min(args.limit, len(rows)))
    if not rows or args.budget < 1 or args.workers < 1:
        parser.error("evaluation needs at least one question, token and worker")

    evaluator = Evaluation(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key != "resume"}
    results = []
    if args.resume:
        with args.out.open(encoding="utf-8") as previous:
            header, *results = map(json.loads, previous)
        if header != {"config": config, "questions": len(rows)}:
            parser.error("the original evaluation configuration differs")
        if results and "summary" in results[-1]:
            print(json.dumps(results[-1]["summary"], indent=2))
            return
        expected = [row["extra_info"]["question_id"] for row in rows[:len(results)]]
        if [result["question_id"] for result in results] != expected:
            parser.error("the saved questions differ from the selected rows")
        print(f"Resuming after {len(results)}/{len(rows)} questions", flush=True)

    mode = "a" if args.resume else "x"
    with args.out.open(mode, encoding="utf-8") as output, ThreadPoolExecutor(args.workers) as executor:
        if not args.resume:
            output.write(json.dumps({"config": config, "questions": len(rows)}) + "\n")
            output.flush()
        remaining = enumerate(rows[len(results):], start=len(results))
        for result in executor.map(evaluator.compare, remaining):
            results.append(result)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            if len(results) % 25 == 0:
                print(f"Completed {len(results)}/{len(rows)} questions", flush=True)
        metrics = ("answer_f1", "evidence_recall", "searches", "retrieval_tokens",
                   "prompt_tokens", "generated_tokens", "seconds")
        summary = {mode: {key: sum(row[mode][key] for row in results) / len(results) for key in metrics}
                   for mode in ("single", "adaptive")}
        output.write(json.dumps({"summary": summary}) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
