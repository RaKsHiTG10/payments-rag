"""Command line: build the index, ask a question, run the evaluation, or serve the API."""
from __future__ import annotations

import argparse
import json

DEFAULT_THRESHOLD = 0.50  # chosen on the dev split, see eval/results.json


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="paymentsrag")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="chunk the articles and build the index")
    a = sub.add_parser("ask", help="ask a question")
    a.add_argument("question")
    a.add_argument("-k", type=int, default=4)
    a.add_argument("--method", choices=["dense", "bm25", "hybrid"], default="hybrid")
    a.add_argument("--provider", choices=["extractive", "bedrock"], default="extractive")
    a.add_argument("--min-similarity", type=float, default=DEFAULT_THRESHOLD)
    sub.add_parser("eval", help="run the retrieval and abstention evaluation")
    s = sub.add_parser("serve", help="start the FastAPI server")
    s.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)

    if args.cmd == "build":
        from .index import build_index
        print(f"indexed {build_index()} chunks")
    elif args.cmd == "ask":
        from .generate import answer_question
        from .retrieve import Retriever
        r = Retriever()
        hits = r.search(args.question, args.k, args.method)
        extra = {"encoder": r.encoder} if args.provider == "extractive" else {}
        ans = answer_question(args.question, hits, args.provider, args.min_similarity, **extra)
        print(ans.text)
        for s_ in ans.sources:
            if s_["n"] in ans.citations:
                print(f"  [{s_['n']}] {s_['title']} - {s_['section']}  {s_['url']}")
    elif args.cmd == "eval":
        from .evaluate import run
        print(json.dumps(run(), indent=2))
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("paymentsrag.api:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
