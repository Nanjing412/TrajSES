"""Prepare the extractive, paragraph-grounded subset of QASPER v0.3."""

import argparse
import json
import re
import tarfile
from pathlib import Path
from urllib.request import urlopen


BASE_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com"
ARCHIVES = {"train": "qasper-train-dev-v0.3.tgz", "dev": "qasper-train-dev-v0.3.tgz",
            "test": "qasper-test-and-evaluator-v0.3.tgz"}


def read_split(split, raw_dir, cache):
    filename = f"qasper-{split}-v0.3.json"
    if raw_dir is not None:
        return json.loads((raw_dir / filename).read_text(encoding="utf-8"))
    archive = ARCHIVES[split]
    if archive not in cache:
        with urlopen(f"{BASE_URL}/{archive}", timeout=90) as response:
            with tarfile.open(fileobj=response, mode="r|gz") as members:
                cache[archive] = {
                    Path(member.name).name: json.load(members.extractfile(member))
                    for member in members
                    if member.isfile() and re.fullmatch(r"qasper-(train|dev|test)-v0\.3\.json",
                                                        Path(member.name).name)
                }
    return cache[archive][filename]


def clean(text):
    text = " ".join(text.split())
    return re.sub(r"<(/?(?:think|answer|search|information|evidence))>", r"［\1］", text)


def build_split(papers, split):
    rows, corpus = [], []
    for paper_id, paper in papers.items():
        paragraphs = []
        by_text = {}
        for section in paper["full_text"]:
            for text in section["paragraphs"]:
                text = clean(text)
                if not text:
                    continue
                paragraph = {"id": f"P{len(paragraphs) + 1:04d}",
                             "section": clean(section.get("section_name") or ""),
                             "text": text}
                paragraphs.append(paragraph)
                by_text.setdefault(text, []).append(paragraph)

        for qa in paper["qas"]:
            targets, evidence_sets, support = [], [], {}
            for annotation in qa["answers"]:
                answer = annotation["answer"]
                spans = [clean(span) for span in answer["extractive_spans"] if clean(span)]
                evidence = [clean(text) for text in answer["evidence"]]
                if answer["unanswerable"] or not spans or not evidence:
                    continue
                if any(text not in by_text for text in evidence):
                    continue
                ids = []
                for text in dict.fromkeys(evidence):
                    # Identical paragraphs have equivalent text evidence.
                    matches = by_text[text]
                    ids.append("|".join(paragraph["id"] for paragraph in matches))
                    support[text] = {"paragraph_text": text}
                targets.append(", ".join(spans))
                evidence_sets.append(ids)
            if not targets:
                continue

            prompt = (
                "Answer a question about the specified paper. Search its paragraphs using "
                "<search>query</search>. Retrieved paragraphs arrive inside "
                "<information>...</information> with paragraph IDs. Give the shortest "
                "supported answer and put it at the end. Separate multiple answer spans "
                "with commas. Example format: <answer>example</answer>.\n"
                f"Paper: {clean(paper['title'])}\nQuestion: {clean(qa['question'])}"
            )
            rows.append({
                "data_source": "qasper",
                "paper_id": paper_id,
                "prompt": [{"role": "user", "content": prompt}],
                "reward_model": {"style": "rule", "ground_truth": {"target": list(dict.fromkeys(targets))}},
                "extra_info": {
                    "split": split,
                    "index": len(rows),
                    "question_id": qa["question_id"],
                    "support_docs": list(support.values()),
                    "evidence_sets": evidence_sets,
                },
            })
        corpus.append({"paper_id": paper_id, "title": paper["title"], "paragraphs": paragraphs})
    return rows, corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/qasper"))
    parser.add_argument("--raw-dir", type=Path, help="Directory containing the official v0.3 JSON files")
    args = parser.parse_args()

    from pyarrow import Table
    from pyarrow.parquet import write_table

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    seen_papers = set()
    for split in ("train", "dev", "test"):
        papers = read_split(split, args.raw_dir, cache)
        if seen_papers.intersection(papers):
            raise ValueError(f"Paper IDs overlap with an earlier split: {split}")
        seen_papers.update(papers)
        rows, corpus = build_split(papers, split)
        if not rows:
            raise ValueError(f"No eligible extractive questions in {split}")
        write_table(Table.from_pylist(rows), args.output_dir / f"{split}.parquet")
        with (args.output_dir / f"{split}_papers.jsonl").open("w", encoding="utf-8") as output:
            for paper in corpus:
                output.write(json.dumps(paper, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} questions, {len(corpus)} papers")


if __name__ == "__main__":
    main()
