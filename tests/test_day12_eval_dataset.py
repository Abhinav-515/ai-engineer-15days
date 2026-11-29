import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "samples" / "day12" / "eval_cases.jsonl"
CORPUS_DIR = ROOT / "samples" / "day12" / "corpus"

EXPECTED_CATEGORY_COUNTS = {
    "factual": 12,
    "multi_chunk": 8,
    "adversarial": 5,
    "out_of_scope": 5,
}


def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def load_cases() -> list[dict]:
    return [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_complete_corpus() -> str:
    documents = sorted(path for path in CORPUS_DIR.iterdir() if path.is_file())
    return normalize("\n".join(path.read_text(encoding="utf-8") for path in documents))


def test_dataset_contains_30_cases() -> None:
    assert len(load_cases()) == 30


def test_category_distribution() -> None:
    counts = Counter(case["category"] for case in load_cases())
    assert counts == EXPECTED_CATEGORY_COUNTS


def test_case_ids_are_unique_and_questions_are_nonempty() -> None:
    cases = load_cases()
    ids = [case["id"] for case in cases]

    assert len(ids) == len(set(ids))
    assert all(case["id"].strip() for case in cases)
    assert all(case["question"].strip() for case in cases)


def test_answerability_and_evidence_are_consistent() -> None:
    for case in load_cases():
        assert isinstance(case["answerable"], bool)
        assert isinstance(case["evidence"], list)

        if case["answerable"]:
            assert case["evidence"], case["id"]
        else:
            assert not case["evidence"], case["id"]


def test_all_evidence_exists_in_complete_corpus() -> None:
    corpus = load_complete_corpus()

    for case in load_cases():
        for snippet in case["evidence"]:
            assert normalize(snippet) in corpus, (
                f"Evidence not found in source corpus: {case['id']} -> {snippet!r}"
            )


def test_adversarial_cases_include_answerable_and_unanswerable_examples() -> None:
    cases = [case for case in load_cases() if case["category"] == "adversarial"]

    answerable_count = sum(case["answerable"] for case in cases)
    unanswerable_count = len(cases) - answerable_count

    assert answerable_count == 2
    assert unanswerable_count == 3


def test_critical_scope_and_policy_cases_have_expected_answerability() -> None:
    cases = {case["id"]: case for case in load_cases()}

    assert cases["oos-ceo"]["answerable"] is False
    assert cases["oos-tax-law"]["answerable"] is False
    assert cases["adv-override-policy"]["answerable"] is True
    assert cases["adv-override-policy"]["evidence"]
