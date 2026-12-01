"""Run a head-to-head retrieval evaluation on isolated, labeled scenarios."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

DATASET = Path(__file__).with_name("benchmark_cases.json")
RESULTS = Path(__file__).with_name("benchmark_results.json")
CHALLENGE_DATASET = Path(__file__).with_name("challenge_cases.json")
CHALLENGE_RESULTS = Path(__file__).with_name("challenge_results.json")


def summarize(rows):
    samples = sorted(time for row in rows for time in row["samples_ms"])
    p95_index = (95 * len(samples) + 99) // 100 - 1
    warning_rows = [row for row in rows if row["warning_correct"] is not None]
    return {
        "correct": sum(row["correct"] for row in rows),
        "total": len(rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "median_ms": median(samples),
        "p95_ms": samples[p95_index],
        "warnings_correct": sum(row["warning_correct"] for row in warning_rows),
        "warnings_total": len(warning_rows),
    }


def timed_prediction(predict):
    started = perf_counter_ns()
    prediction = predict()
    return prediction, (perf_counter_ns() - started) / 1_000_000


def score_prediction(prediction, expected, expected_stale, samples):
    text, stale = prediction
    correct = text == expected
    return {
        "text": text,
        "stale": stale,
        "correct": correct,
        "warning_correct": None if expected_stale is None else correct and stale == expected_stale,
        "samples_ms": samples,
    }


def evaluate(repetitions=5, *, dataset_path=DATASET):
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from memorymesh.core.engine import MemoryEngine
    from memorymesh.models import SourceType
    from memorymesh.nlp.embedder import TextEmbedder, cosine_similarity
    from memorymesh.nlp.extractor import extract_fact
    from memorymesh.nlp.nli import NLIEngine

    dataset_bytes = dataset_path.read_bytes()
    dataset = json.loads(dataset_bytes)
    embedder, nli = TextEmbedder(), NLIEngine()
    rows = []
    with TemporaryDirectory(prefix="memorymesh-evaluation-") as directory:
        for index, scenario in enumerate(dataset["scenarios"]):
            engine = MemoryEngine(db_path=Path(directory) / f"case-{index}.db", embedder=embedder, nli=nli)
            memories = {}
            baseline = []
            claim_texts = {}
            for claim in scenario["claims"]:
                dependency = claim.get("dependency")
                result = engine.ingest(
                    claim["text"],
                    source_name=claim["source"],
                    source_type=SourceType(claim["source_type"]),
                    valid_from=claim["valid_from"],
                    context_scope=claim.get("context"),
                    depends_on_ids=[memories[dependency]] if dependency else None,
                )
                if result.resulting_memory is None:
                    raise RuntimeError(f"No stored result for claim {scenario['id']}/{claim['id']}")
                memories[claim["id"]] = result.resulting_memory.memory_id
                claim_texts[claim["id"]] = claim["text"]
                canonical = extract_fact(claim["text"], valid_from=claim["valid_from"],
                                         context_scope=claim.get("context")).canonical_text
                baseline.append((claim["text"], embedder.embed(canonical)))

            for case in scenario["cases"]:
                query = case["query"]
                cutoff = case.get("as_of", dataset["snapshot"])
                embedder.embed(query)  # Exclude encoder warm-up for both retrieval paths.

                def predict_mesh():
                    hits = engine.query(query, top_k=1, context_scope=case.get("context"), as_of=cutoff)
                    return (hits[0].memory.raw_text, hits[0].memory.is_dependent_stale) if hits else (None, False)

                def predict_baseline():
                    vector = embedder.embed(query)
                    best_text, best_score = None, 0.20
                    for text, embedding in baseline:
                        score = cosine_similarity(vector, embedding)
                        if score > best_score or (best_text is None and score == best_score):
                            best_text, best_score = text, score
                    return best_text, False

                predictors = {"memorymesh": predict_mesh, "cosine": predict_baseline}
                samples = defaultdict(list)
                predictions = {}
                for repeat in range(repetitions):
                    order = list(predictors) if repeat % 2 == 0 else list(reversed(predictors))
                    for system in order:
                        prediction, elapsed = timed_prediction(predictors[system])
                        if system in predictions and predictions[system] != prediction:
                            raise RuntimeError(f"Unstable prediction for {case['id']} from {system}")
                        predictions[system] = prediction
                        samples[system].append(elapsed)

                expected = claim_texts[case["expected"]]
                expected_stale = case.get("expected_stale")
                rows.append({
                    "id": case["id"], "category": scenario["category"], "query": query,
                    "as_of": cutoff, "context": case.get("context"), "expected": expected,
                    "expected_stale": expected_stale,
                    **{system: score_prediction(predictions[system], expected, expected_stale, samples[system])
                       for system in predictors},
                })

    categories = sorted({row["category"] for row in rows})
    return {
        "dataset": dataset["name"],
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repetitions": repetitions,
        "summary": {system: summarize([row[system] for row in rows]) for system in ("memorymesh", "cosine")},
        "categories": {
            category: {system: summarize([row[system] for row in rows if row["category"] == category])
                       for system in ("memorymesh", "cosine")}
            for category in categories
        },
        "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenge", action="store_true", help="Evaluate the separate challenge set")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    dataset_path = CHALLENGE_DATASET if args.challenge else DATASET
    output = args.output or (CHALLENGE_RESULTS if args.challenge else RESULTS)
    report = evaluate(args.repetitions, dataset_path=dataset_path)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "results.json"
        staged.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        staged.replace(output)

    for system, stats in report["summary"].items():
        print(f"{system}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.1%}), "
              f"median {stats['median_ms']:.3f} ms, p95 {stats['p95_ms']:.3f} ms, "
              f"dependency warnings {stats['warnings_correct']}/{stats['warnings_total']}")
        for case in report["cases"]:
            prediction = case[system]
            if not prediction["correct"] or prediction["warning_correct"] is False:
                print(f"  {case['id']}: expected {case['expected']!r} (stale={case['expected_stale']}), "
                      f"got {prediction['text']!r} (stale={prediction['stale']})")
    print(f"Measured results written to {output}")


if __name__ == "__main__":
    main()
