"""Tests for the Day 12 experiment runner helpers."""

from pathlib import Path

import pytest

from llmkit.eval_cases import EvalCase
from llmkit.eval_experiments import (
    build_generation_signature,
    discover_corpus,
    evidence_preflight,
    experiment_fingerprint,
    parse_args,
)


def make_case(
    *,
    case_id: str = "case-1",
    answerable: bool = True,
    evidence: tuple[str, ...] = ("Net 30 payment terms",),
) -> EvalCase:
    return EvalCase(
        id=case_id,
        question="What are the payment terms?",
        answerable=answerable,
        category="factual",
        evidence=evidence,
    )


def make_fingerprint_options(
    tmp_path: Path,
    corpus_file: Path,
) -> dict:
    dataset_path = tmp_path / "eval_cases.jsonl"
    dataset_path.write_text(
        '{"id":"case-1","question":"What are the terms?",'
        '"answerable":true,"category":"factual",'
        '"evidence":["Net 30 payment terms"]}\\n',
        encoding="utf-8",
    )
    return {
        "dataset_path": dataset_path,
        "strategy": "recursive",
        "chunk_size": 500,
        "overlap": 50,
        "retrieval_mode": "hybrid",
        "top_k": 5,
        "fusion": "rrf",
        "candidate_pool": 20,
        "alpha": 0.5,
        "embedding_model": "nomic-embed-text",
        "generator_model": "llama3.2:3b",
        "reranker_model": None,
        "judge_enabled": False,
        "generation_signature": "prompt-v1",
    }


def test_evidence_preflight_finds_existing_evidence() -> None:
    cases = [make_case()]

    unmatched = evidence_preflight(
        cases,
        ["The vendor uses Net 30 payment terms for this account."],
    )

    assert unmatched == []


def test_evidence_preflight_normalizes_case_and_whitespace() -> None:
    cases = [make_case(evidence=("NET 30 payment   terms",))]

    unmatched = evidence_preflight(
        cases,
        ["Vendor payment terms are net 30 PAYMENT terms."],
    )

    assert unmatched == []


def test_evidence_preflight_reports_missing_snippets() -> None:
    cases = [make_case()]

    unmatched = evidence_preflight(cases, ["No matching policy text."])

    assert unmatched == [
        {
            "case_id": "case-1",
            "evidence": "Net 30 payment terms",
        }
    ]


def test_unanswerable_case_does_not_require_evidence() -> None:
    cases = [
        make_case(
            answerable=False,
            evidence=(),
        )
    ]

    assert evidence_preflight(cases, ["Some unrelated text."]) == []


def test_discover_corpus_returns_sorted_files(tmp_path: Path) -> None:
    (tmp_path / "zeta.txt").write_text("Z", encoding="utf-8")
    (tmp_path / "alpha.txt").write_text("A", encoding="utf-8")

    files = discover_corpus(tmp_path)

    assert [path.name for path in files] == ["alpha.txt", "zeta.txt"]


def test_discover_corpus_rejects_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        discover_corpus(tmp_path / "missing")


def test_discover_corpus_rejects_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No corpus files"):
        discover_corpus(tmp_path)


def test_experiment_fingerprint_is_deterministic(tmp_path: Path) -> None:
    corpus_file = tmp_path / "policy.txt"
    corpus_file.write_text("Net 30 payment terms.", encoding="utf-8")

    options = make_fingerprint_options(tmp_path, corpus_file)

    first = experiment_fingerprint([corpus_file], **options)
    second = experiment_fingerprint([corpus_file], **options)

    assert first == second
    assert len(first) == 12


def test_experiment_fingerprint_changes_when_corpus_changes(
    tmp_path: Path,
) -> None:
    corpus_file = tmp_path / "policy.txt"
    corpus_file.write_text("Net 30 payment terms.", encoding="utf-8")

    options = make_fingerprint_options(tmp_path, corpus_file)

    first = experiment_fingerprint([corpus_file], **options)
    corpus_file.write_text("Net 45 payment terms.", encoding="utf-8")
    second = experiment_fingerprint([corpus_file], **options)

    assert first != second


def test_experiment_fingerprint_changes_when_configuration_changes(
    tmp_path: Path,
) -> None:
    corpus_file = tmp_path / "policy.txt"
    corpus_file.write_text("Net 30 payment terms.", encoding="utf-8")

    options = make_fingerprint_options(tmp_path, corpus_file)

    first = experiment_fingerprint([corpus_file], **options)
    changed = {**options, "chunk_size": 700}
    second = experiment_fingerprint([corpus_file], **changed)

    assert first != second


def test_parse_args_accepts_baseline_command() -> None:
    args = parse_args(
        [
            "--dataset",
            "samples/day12/eval_cases.jsonl",
            "--corpus",
            "samples/day12/corpus",
            "--chunk-strategy",
            "recursive",
            "--chunk-size",
            "500",
            "--overlap",
            "50",
            "--retrieval-mode",
            "hybrid",
            "--top-k",
            "5",
            "--no-judge",
        ]
    )

    assert args.chunk_strategy == "recursive"
    assert args.retrieval_mode == "hybrid"
    assert args.top_k == 5
    assert args.no_judge is True


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (["--chunk-size", "0"], "--chunk-size must be positive"),
        (["--chunk-size", "50", "--overlap", "50"], "--overlap"),
        (["--top-k", "0"], "--top-k must be positive"),
        (["--candidate-pool", "0"], "--candidate-pool must be positive"),
    ],
)
def test_parse_args_rejects_invalid_numeric_options(
    extra_args: list[str],
    message: str,
) -> None:
    base_args = [
        "--dataset",
        "dataset.jsonl",
        "--corpus",
        "corpus",
    ]

    with pytest.raises(SystemExit):
        parse_args(base_args + extra_args)


def test_experiment_fingerprint_changes_when_dataset_changes(
    tmp_path: Path,
) -> None:
    corpus_file = tmp_path / "policy.txt"
    corpus_file.write_text("Net 30 payment terms.", encoding="utf-8")
    options = make_fingerprint_options(tmp_path, corpus_file)

    first = experiment_fingerprint([corpus_file], **options)
    options["dataset_path"].write_text(
        '{"id":"case-2","question":"What is the payment deadline?",'
        '"answerable":true,"category":"factual",'
        '"evidence":["Net 30 payment terms"]}\\n',
        encoding="utf-8",
    )
    second = experiment_fingerprint([corpus_file], **options)

    assert first != second


def test_experiment_fingerprint_changes_when_candidate_pool_changes(
    tmp_path: Path,
) -> None:
    corpus_file = tmp_path / "policy.txt"
    corpus_file.write_text("Net 30 payment terms.", encoding="utf-8")
    options = make_fingerprint_options(tmp_path, corpus_file)

    first = experiment_fingerprint([corpus_file], **options)
    changed = {**options, "candidate_pool": 30}
    second = experiment_fingerprint([corpus_file], **changed)

    assert first != second


def test_parse_args_rejects_alpha_outside_range() -> None:
    base_args = [
        "--dataset",
        "dataset.jsonl",
        "--corpus",
        "corpus",
    ]

    for value in ("-0.1", "1.1"):
        with pytest.raises(SystemExit):
            parse_args(base_args + ["--alpha", value])


def test_experiment_fingerprint_changes_when_generation_signature_changes(
    tmp_path: Path,
) -> None:
    corpus_file = tmp_path / "policy.txt"
    corpus_file.write_text("Net 30 payment terms.", encoding="utf-8")
    options = make_fingerprint_options(tmp_path, corpus_file)

    first = experiment_fingerprint([corpus_file], **options)
    changed = {**options, "generation_signature": "prompt-v2"}
    second = experiment_fingerprint([corpus_file], **changed)

    assert first != second


def test_build_generation_signature_is_deterministic() -> None:
    assert build_generation_signature() == build_generation_signature()
