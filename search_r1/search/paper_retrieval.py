"""Local TF-IDF retrieval limited to the selected paper for each query."""

import argparse
import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer


class PaperRetriever:
    def __init__(self, corpus_paths):
        self.papers = {}
        for path in corpus_paths:
            with path.open(encoding="utf-8") as corpus:
                for line in corpus:
                    paper = json.loads(line)
                    paper_id = paper["paper_id"]
                    if paper_id in self.papers:
                        raise ValueError(f"Duplicate paper ID: {paper_id}")
                    self.papers[paper_id] = paper["paragraphs"]

    @lru_cache(maxsize=512)
    def _index(self, paper_id):
        paragraphs = self.papers[paper_id]
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
        try:
            matrix = vectorizer.fit_transform(
                f"{paragraph['section']} {paragraph['text']}" for paragraph in paragraphs
            )
        except ValueError:
            return None
        return vectorizer, matrix

    def retrieve(self, queries, paper_ids, topk):
        if not isinstance(queries, list) or not isinstance(paper_ids, list) or len(queries) != len(paper_ids):
            raise ValueError("queries and paper_ids must be lists of the same length")
        if type(topk) is not int or topk < 1:
            raise ValueError("topk must be a positive integer")
        results = []
        for query, paper_id in zip(queries, paper_ids):
            if not isinstance(query, str) or not isinstance(paper_id, str):
                raise ValueError("queries and paper_ids must contain strings")
            if paper_id not in self.papers:
                raise ValueError(f"Unknown paper ID: {paper_id}")
            index = self._index(paper_id)
            hits = []
            if index is not None:
                vectorizer, matrix = index
                scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
                for idx in scores.argsort(kind="stable")[::-1][:topk]:
                    if scores[idx] <= 0:
                        break
                    paragraph = self.papers[paper_id][idx]
                    hits.append({
                        "document": {"contents": f"{paragraph['id']}\n{paragraph['text']}"},
                        "score": float(scores[idx]),
                    })
            results.append(hits)
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, nargs="+", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    retriever = PaperRetriever(args.corpus)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/retrieve":
                self.send_error(404)
                return
            try:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                result = retriever.retrieve(payload["queries"], payload["paper_ids"], payload.get("topk", 3))
            except (KeyError, TypeError, ValueError) as error:
                self.send_error(400, str(error))
                return
            body = json.dumps({"result": result}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    print(f"Serving {len(retriever.papers)} papers at http://{args.host}:{args.port}/retrieve", flush=True)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
