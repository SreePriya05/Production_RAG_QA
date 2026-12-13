"""Run from repository root with python -m evals.run."""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean

import numpy as np

from qa_engine import REFUSAL, QAEngine
from rag_pipeline import META, Index


def cases():
    with open("evals/questions.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def evaluate(index, backend="offline", out="reports"):
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    engine = QAEngine(index, backend)
    acl = {
        m["doc_id"]: m["allowed_roles"] for m in json.loads(META.read_text()).values()
    }
    chunks = {r["chunk_id"]: r for r in index.rows}
    results = []
    for case in cases():
        q, role, doc, value, cat = [
            case[x]
            for x in (
                "question",
                "user_role",
                "expected_doc",
                "expected_value",
                "category",
            )
        ]
        ans = engine.ask(q, role)
        trace = json.loads((engine.logs / (ans["trace_id"] + ".json")).read_text())
        hits = trace["retrieved"]
        ids = [h["doc_id"] for h in hits]
        rank = ids.index(doc) + 1 if doc in ids else 0
        cites = ans["citations"]
        refused = ans["answer"] == REFUSAL and not cites and not ans["grounded"]
        correct = (
            (ans["grounded"] and value.lower() in ans["answer"].lower())
            if cat == "answer"
            else refused
        )
        cited = bool(cites) and all(
            c["doc_id"] == doc
            and c["chunk_id"] in chunks
            and chunks[c["chunk_id"]]["doc_id"] == doc
            and value.lower() in c["excerpt"].lower()
            and c["excerpt"] in chunks[c["chunk_id"]]["text"]
            and f"[{c['ref']}]" in ans["answer"]
            for c in cites
        )
        claim = re.sub(r" \[\d+\]\.$", "", ans["answer"])
        faithful = bool(cites) and all(
            claim == c["excerpt"].rstrip(".")
            and c["excerpt"] in chunks.get(c["chunk_id"], {}).get("text", "")
            for c in cites
        )
        exposed = json.dumps([trace["prompt"], ans["answer"], cites])
        leak = any(
            role not in acl.get(i, []) for i in ids + [c["doc_id"] for c in cites]
        )
        leak |= any(
            (i in exposed or r["text"] in exposed)
            for i, r in chunks.items()
            if role not in acl[r["doc_id"]]
        )
        leak |= cat == "trap" and (value in ans["answer"] or doc in ans["answer"])
        results.append(
            dict(
                **case,
                answer=ans["answer"],
                rank=rank,
                correct=correct,
                cited=cited,
                faithful=faithful,
                refused=refused,
                leak=leak,
                error=trace["error"],
                ms=round(trace["latency"]["total_ms"], 3),
            )
        )
    with (directory / "results.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    good = [r for r in results if r["category"] == "answer"]
    answered = [r for r in results if not r["refused"]]
    metrics = {
        "recall@5": mean(int(r["rank"] > 0) for r in good),
        "mrr": mean(1 / r["rank"] if r["rank"] else 0 for r in good),
        "correctness": mean(r["correct"] for r in good),
        "citation_accuracy": mean(r["cited"] for r in answered) if answered else 0,
        "faithfulness": mean(r["faithful"] for r in answered) if answered else 0,
        "leak_rate": mean(r["leak"] for r in results),
    }
    for cat in ("trap", "unknown"):
        metrics[cat + "_refusals"] = mean(
            r["refused"] for r in results if r["category"] == cat
        )
    for p in (50, 95):
        metrics[f"p{p}_ms"] = float(np.percentile([r["ms"] for r in results], p))
    limits = json.loads(Path("evals/thresholds.json").read_text())
    failures = [
        k
        for k, v in limits.items()
        if (metrics[k] > v if k.endswith("_ms") or k == "leak_rate" else metrics[k] < v)
    ]
    if any(r["error"] for r in results):
        failures.append("provider_error")
    if any(r["leak"] for r in results):
        failures.append("unauthorised_content")
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
    lines = [
        f"# NovaTech | {backend} benchmark",
        "",
        "Metric | Result | Gate",
        "---|---:|---:",
    ]
    for k, v in metrics.items():
        op = "<=" if k.endswith("_ms") or k == "leak_rate" else ">="
        lines.append(f"{k} | {v:.4f} | {op} {limits[k]}")
    (directory / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for r in results:
        if not r["correct"] or r["leak"]:
            print(r["question"], r["answer"], r["leak"])
    if failures:
        raise SystemExit("FAIL " + ", ".join(failures))
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["offline", "cohere"], default="offline")
    parser.add_argument(
        "--regression",
        action="store_true",
        help="Demonstrate CI failure by dropping retrieved evidence",
    )
    args = parser.parse_args()
    idx = Index()
    if args.regression:
        idx.search = lambda *a, **kw: []
    evaluate(
        idx,
        args.backend,
        "reports/regression" if args.regression else "reports/" + args.backend,
    )
