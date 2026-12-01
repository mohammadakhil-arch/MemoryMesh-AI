"""Tests for evaluation fixture integrity and claim and warning scoring."""

from collections import Counter
import hashlib
import json

from eval.run_benchmark import DATASET, RESULTS, score_prediction, summarize


def test_evaluation_cases_are_separate_and_labeled() -> None:
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    categories = Counter()
    ids = set()
    for scenario in data["scenarios"]:
        claims = {claim["id"]: claim for claim in scenario["claims"]}
        for case in scenario["cases"]:
            assert case["id"] not in ids
            assert case["expected"] in claims
            ids.add(case["id"])
            categories[scenario["category"]] += 1

    assert len(ids) >= 40
    assert set(categories) >= {"temporal", "context", "source_conflict", "duplicate", "dependency", "unseen"}


def test_benchmark_separates_prediction_accuracy_from_warning_accuracy() -> None:
    rows = [
        score_prediction(("Right claim", False), "Right claim", True, [3, 4]),
        score_prediction(("Wrong claim", False), "Right claim", None, [1, 2]),
    ]
    summary = summarize(rows)
    assert summary["accuracy"] == 0.5
    assert summary["warnings_total"] == 1
    assert summary["warnings_correct"] == 0
    assert summary["median_ms"] == 2.5
    assert summary["p95_ms"] == 4


def test_published_benchmark_matches_fixture_and_reported_metrics() -> None:
    report = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert report["dataset_sha256"] == hashlib.sha256(DATASET.read_bytes()).hexdigest()
    assert len(report["cases"]) >= 40
    for system, summary in report["summary"].items():
        rows = [case[system] for case in report["cases"]]
        assert all(len(row["samples_ms"]) == report["repetitions"] for row in rows)
        assert summary == summarize(rows)
