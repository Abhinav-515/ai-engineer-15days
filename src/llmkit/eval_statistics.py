"""Statistical summaries and paired bootstrap comparisons for RAG evaluations."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

from llmkit.eval_harness import CaseResult, EvalReport


@dataclass(frozen=True)
class CategorySummary:
    """Metric summaries for one evaluation category."""

    category: str
    case_count: int
    successful_cases: int
    generation_errors: int
    context_recall: float | None
    context_precision: float | None
    faithfulness: float | None
    answer_relevance: float | None
    false_refusal_rate: float | None
    correct_refusal_rate: float | None


@dataclass(frozen=True)
class BootstrapInterval:
    """Paired bootstrap confidence interval for a metric difference."""

    metric: str
    baseline_mean: float
    experiment_mean: float
    difference: float
    confidence_level: float
    lower: float
    upper: float
    samples: int
    seed: int
    paired_cases: int
    excluded_cases: int


def _mean(values: Sequence[float | None]) -> float | None:
    scored = [value for value in values if value is not None]
    return sum(scored) / len(scored) if scored else None


def _rate(results: Sequence[CaseResult], *, answerable: bool) -> float | None:
    eligible = [
        result
        for result in results
        if result.error is None and result.answerable is answerable and result.abstained is not None
    ]
    if not eligible:
        return None

    return sum(bool(result.abstained) for result in eligible) / len(eligible)


def summarize_by_category(
    results: Sequence[CaseResult],
) -> dict[str, CategorySummary]:
    """Summarize existing per-case scores independently for each category."""
    grouped: dict[str, list[CaseResult]] = defaultdict(list)

    for result in results:
        grouped[result.category].append(result)

    summaries: dict[str, CategorySummary] = {}

    for category in sorted(grouped):
        cases = grouped[category]
        successful = [case for case in cases if case.error is None]

        summaries[category] = CategorySummary(
            category=category,
            case_count=len(cases),
            successful_cases=len(successful),
            generation_errors=len(cases) - len(successful),
            context_recall=_mean(
                [
                    case.context_scores.recall if case.context_scores is not None else None
                    for case in successful
                ]
            ),
            context_precision=_mean(
                [
                    case.context_scores.precision if case.context_scores is not None else None
                    for case in successful
                ]
            ),
            faithfulness=_mean(
                [
                    case.faithfulness.score if case.faithfulness is not None else None
                    for case in successful
                ]
            ),
            answer_relevance=_mean(
                [
                    case.relevance.score if case.relevance is not None else None
                    for case in successful
                ]
            ),
            false_refusal_rate=_rate(successful, answerable=True),
            correct_refusal_rate=_rate(successful, answerable=False),
        )

    return summaries


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    """Return a linearly interpolated percentile."""
    if not sorted_values:
        raise ValueError("cannot calculate a percentile from no values")

    position = (len(sorted_values) - 1) * probability
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = position - lower_index

    return sorted_values[lower_index] * (1.0 - fraction) + sorted_values[upper_index] * fraction


def paired_bootstrap(
    baseline: Sequence[CaseResult],
    experiment: Sequence[CaseResult],
    metric: Callable[[CaseResult], float | None],
    *,
    metric_name: str,
    samples: int = 2_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> BootstrapInterval:
    """Compare two runs using a paired bootstrap over their common case IDs.

    Cases with generation errors or undefined metric values in either run are
    excluded. Duplicate case IDs are rejected to avoid ambiguous pairing.
    """
    if samples < 1:
        raise ValueError("samples must be at least 1")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")
    if not metric_name.strip():
        raise ValueError("metric_name must not be blank")

    def index_cases(
        results: Sequence[CaseResult],
    ) -> dict[str, CaseResult]:
        indexed: dict[str, CaseResult] = {}

        for result in results:
            if result.id in indexed:
                raise ValueError(f"duplicate case ID: {result.id}")
            indexed[result.id] = result

        return indexed

    baseline_by_id = index_cases(baseline)
    experiment_by_id = index_cases(experiment)

    common_ids = sorted(set(baseline_by_id) & set(experiment_by_id))

    pairs: list[tuple[float, float]] = []

    for case_id in common_ids:
        baseline_case = baseline_by_id[case_id]
        experiment_case = experiment_by_id[case_id]

        if (
            baseline_case.category != experiment_case.category
            or baseline_case.answerable != experiment_case.answerable
        ):
            raise ValueError(f"inconsistent evaluation metadata for case ID: {case_id}")

        if baseline_case.error is not None or experiment_case.error is not None:
            continue

        baseline_value = metric(baseline_case)
        experiment_value = metric(experiment_case)

        if baseline_value is None or experiment_value is None:
            continue

        pairs.append((baseline_value, experiment_value))

    excluded = len(set(baseline_by_id) | set(experiment_by_id)) - len(pairs)

    if not pairs:
        raise ValueError("no valid paired cases are available")

    baseline_mean = sum(pair[0] for pair in pairs) / len(pairs)
    experiment_mean = sum(pair[1] for pair in pairs) / len(pairs)
    difference = experiment_mean - baseline_mean

    rng = random.Random(seed)
    bootstrap_differences: list[float] = []

    for _ in range(samples):
        sampled_pairs = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        baseline_sample = sum(pair[0] for pair in sampled_pairs) / len(sampled_pairs)
        experiment_sample = sum(pair[1] for pair in sampled_pairs) / len(sampled_pairs)
        bootstrap_differences.append(experiment_sample - baseline_sample)

    bootstrap_differences.sort()

    tail_probability = (1.0 - confidence_level) / 2.0

    return BootstrapInterval(
        metric=metric_name,
        baseline_mean=baseline_mean,
        experiment_mean=experiment_mean,
        difference=difference,
        confidence_level=confidence_level,
        lower=_percentile(bootstrap_differences, tail_probability),
        upper=_percentile(bootstrap_differences, 1.0 - tail_probability),
        samples=samples,
        seed=seed,
        paired_cases=len(pairs),
        excluded_cases=excluded,
    )


def report_category_summaries(
    report: EvalReport,
) -> dict[str, dict[str, object]]:
    """Return JSON-friendly per-category summaries from an evaluation report."""
    return {
        category: asdict(summary)
        for category, summary in summarize_by_category(report.cases).items()
    }
