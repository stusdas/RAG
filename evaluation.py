#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import argparse
from knowledge_retrieval import AdvancedRAGPipeline


def evaluate(eval_file: str):
    with open(eval_file, "r", encoding="utf-8") as f:
        samples = json.load(f)

    pipeline = AdvancedRAGPipeline()

    total = len(samples)
    hit_count = 0
    high_conf_count = 0
    refuse_count = 0
    results = []

    for idx, sample in enumerate(samples, start=1):
        question = sample["question"]
        expected_sources = sample.get("expected_sources", [])

        result = pipeline.ask(question)
        docs = result["docs"]
        confidence = result["confidence"]
        refused = result["refused"]

        source_names = [str(doc.get("metadata", {}).get("source_file", "")) for doc in docs]

        hit = False
        if expected_sources:
            for expected in expected_sources:
                if any(expected.lower() in src.lower() for src in source_names):
                    hit = True
                    break
        else:
            hit = len(docs) > 0

        if hit:
            hit_count += 1
        if confidence["level"] == "高可信":
            high_conf_count += 1
        if refused:
            refuse_count += 1

        results.append({
            "question": question,
            "hit": hit,
            "confidence": confidence,
            "refused": refused,
            "top_sources": source_names[:3],
            "answer_preview": result["answer"][:200],
        })

        print(f"[{idx}/{total}] hit={hit} conf={confidence['level']} refused={refused} q={question}")

    metrics = {
        "total": total,
        "retrieval_hit_rate": round(hit_count / total, 4) if total else 0.0,
        "high_confidence_rate": round(high_conf_count / total, 4) if total else 0.0,
        "refusal_rate": round(refuse_count / total, 4) if total else 0.0,
        "details": results,
    }

    print("\n===== Evaluation Summary =====")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    with open("evaluation_result.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_file", type=str, required=True, help="评测集 JSON 文件")
    args = parser.parse_args()
    evaluate(args.eval_file)


if __name__ == "__main__":
    main()
