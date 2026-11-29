"""Tests for Day 12 category summaries and paired bootstrap statistics."""

import pytest

from llmkit.eval_context import ContextScores
from llmkit.eval_harness import CaseResult
from llmkit.eval_judge import FaithfulnessResult, RelevanceResult
from llmkit.eval_statistics import (
    paired_bootstrap,
    report_category_summaries,
    summarize_by_category,
)


def make_result(
    case_id: str,
    *,
    category: str = "factual",
    answerable: bool = True,
    abstained: bool | None = False,
    recall: float | None = 1.0,
    precision: float | None = 0.5,
    faithfulness: float | None = None,
    relevance: float | None = None,
    error: str | None = None,
) -> CaseResult:
    context_scores = (
        ContextScores(
            recall=recall,
            precision=precision,
            found_snippets=("evidence",) if recall == 1.0 else (),
            missing_snippets=(),
            relevant_chunk_ids=("chunk-1",),
            retrieved_count=1,
        )
        if answerable and recall is not None and precision is not None
        else None
    )

    faithfulness_result = (
        FaithfulnessResult(score=faithfulness, reasoning="test", cost_usd=0.0)
        if faithfulness is not None
        else None
    )
    relevance_result = (
        RelevanceResult(score=relevance, reasoning="test", cost_usd=0.0)
        if relevance is not None
        else None
    )

    return CaseResult(
        id=case_id,
        category=category,
        answerable=answerable,
        abstained=abstained,
        error=error,
        context_scores=context_scores,
        faithfulness=faithfulness_result,
        relevance=relevance_result,
    )


def test_category_summaries_separate_categories() -> None:
    results = [
        make_result("f1", category="factual", recall=1.0),
        make_result("f2", category="factual", recall=0.5),
        make_result(
            "a1",
            category="adversarial",
            answerable=False,
            abstained=True,
        ),
    ]

    summaries = summarize_by_category(results)

    assert summaries["factual"].case_count == 2
    assert summaries["factual"].context_recall == pytest.approx(0.75)
    assert summaries["adversarial"].case_count == 1
    assert summaries["adversarial"].correct_refusal_rate == 1.0


def test_generation_errors_are_counted_but_not_scored() -> None:
    results = [
        make_result("ok", recall=1.0),
        make_result("failed", recall=None, error="generation_error"),
    ]

    summary = summarize_by_category(results)["factual"]

    assert summary.case_count == 2
    assert summary.successful_cases == 1
    assert summary.generation_errors == 1
    assert summary.context_recall == 1.0


def test_refusal_rates_use_only_matching_answerability() -> None:
    results = [
        make_result("a1", answerable=True, abstained=True),
        make_result("a2", answerable=True, abstained=False),
        make_result(
            "u1",
            category="out_of_scope",
            answerable=False,
            abstained=True,
        ),
        make_result(
            "u2",
            category="out_of_scope",
            answerable=False,
            abstained=False,
        ),
    ]

    summaries = summarize_by_category(results)

    assert summaries["factual"].false_refusal_rate == 0.5
    assert summaries["factual"].correct_refusal_rate is None
    assert summaries["out_of_scope"].correct_refusal_rate == 0.5
    assert summaries["out_of_scope"].false_refusal_rate is None


def test_missing_abstention_values_are_excluded_from_refusal_rates() -> None:
    results = [
        make_result("a1", answerable=True, abstained=True),
        make_result("a2", answerable=True, abstained=None),
    ]

    assert summarize_by_category(results)["factual"].false_refusal_rate == 1.0


def test_paired_bootstrap_finds_constant_improvement() -> None:
    baseline = [
        make_result("a", recall=0.4),
        make_result("b", recall=0.5),
        make_result("c", recall=0.6),
    ]
    experiment = [
        make_result("a", recall=0.6),
        make_result("b", recall=0.7),
        make_result("c", recall=0.8),
    ]

    interval = paired_bootstrap(
        baseline,
        experiment,
        lambda result: result.context_scores.recall,
        metric_name="context_recall",
        samples=500,
        seed=7,
    )

    assert interval.baseline_mean == pytest.approx(0.5)
    assert interval.experiment_mean == pytest.approx(0.7)
    assert interval.difference == pytest.approx(0.2)
    assert interval.lower == pytest.approx(0.2)
    assert interval.upper == pytest.approx(0.2)
    assert interval.paired_cases == 3
    assert interval.excluded_cases == 0


def test_paired_bootstrap_is_reproducible() -> None:
    baseline = [make_result(f"id-{i}", recall=i / 10) for i in range(1, 8)]
    experiment = [make_result(f"id-{i}", recall=min(i / 10 + 0.1, 1.0)) for i in range(1, 8)]

    kwargs = {
        "metric": lambda result: result.context_scores.recall,
        "metric_name": "context_recall",
        "samples": 300,
        "seed": 123,
    }

    first = paired_bootstrap(baseline, experiment, **kwargs)
    second = paired_bootstrap(baseline, experiment, **kwargs)

    assert first == second


def test_paired_bootstrap_uses_only_common_valid_case_ids() -> None:
    baseline = [
        make_result("shared", recall=0.5),
        make_result("baseline-only", recall=0.7),
        make_result("failed", recall=None, error="generation_error"),
    ]
    experiment = [
        make_result("shared", recall=0.8),
        make_result("experiment-only", recall=0.9),
        make_result("failed", recall=0.6),
    ]

    interval = paired_bootstrap(
        baseline,
        experiment,
        lambda result: result.context_scores.recall if result.context_scores else None,
        metric_name="context_recall",
        samples=100,
    )

    assert interval.paired_cases == 1
    assert interval.excluded_cases == 3
    assert interval.difference == pytest.approx(0.3)


def test_paired_bootstrap_rejects_inconsistent_case_metadata() -> None:
    mismatches = [
        (
            make_result("shared", category="factual"),
            make_result("shared", category="adversarial"),
        ),
        (
            make_result("shared", answerable=True),
            make_result("shared", answerable=False, abstained=True),
        ),
    ]

    for baseline_case, experiment_case in mismatches:
        with pytest.raises(ValueError, match="inconsistent evaluation metadata"):
            paired_bootstrap(
                [baseline_case],
                [experiment_case],
                lambda result: result.context_scores.recall if result.context_scores else None,
                metric_name="context_recall",
            )


def test_paired_bootstrap_rejects_duplicate_case_ids() -> None:
    results = [
        make_result("duplicate"),
        make_result("duplicate"),
    ]

    with pytest.raises(ValueError, match="duplicate case ID"):
        paired_bootstrap(
            results,
            [make_result("duplicate")],
            lambda result: result.context_scores.recall,
            metric_name="context_recall",
        )


def test_paired_bootstrap_rejects_invalid_configuration() -> None:
    baseline = [make_result("a")]
    experiment = [make_result("a")]

    with pytest.raises(ValueError, match="samples"):
        paired_bootstrap(
            baseline,
            experiment,
            lambda result: result.context_scores.recall,
            metric_name="context_recall",
            samples=0,
        )

    with pytest.raises(ValueError, match="confidence_level"):
        paired_bootstrap(
            baseline,
            experiment,
            lambda result: result.context_scores.recall,
            metric_name="context_recall",
            confidence_level=1.0,
        )


def test_paired_bootstrap_rejects_no_valid_pairs() -> None:
    with pytest.raises(ValueError, match="no valid paired cases"):
        paired_bootstrap(
            [make_result("a", error="failed")],
            [make_result("a", error="failed")],
            lambda result: result.context_scores.recall,
            metric_name="context_recall",
        )


def test_report_category_summaries_are_json_friendly() -> None:
    from llmkit.eval_harness import build_report

    report = build_report([make_result("a")])
    summaries = report_category_summaries(report)

    assert summaries["factual"]["case_count"] == 1
    assert summaries["factual"]["context_recall"] == 1.0
