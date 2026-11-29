"""Reproducible Day 12 RAG evaluation and ablation experiments."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections.abc import Sequence
from contextlib import AsyncExitStack
from dataclasses import asdict
from pathlib import Path

from llmkit.client import make_client
from llmkit.config import get_settings
from llmkit.embeddings import OllamaEmbedder
from llmkit.eval_cases import EvalCase, load_eval_cases
from llmkit.eval_context import normalize_for_match
from llmkit.eval_harness import report_to_dict, run_evaluation
from llmkit.eval_judge import LLMJudge
from llmkit.eval_statistics import summarize_by_category
from llmkit.hybrid import FUSION_METHODS, RETRIEVAL_MODES, HybridRetriever
from llmkit.ingestion import ingest_document
from llmkit.loaders import load_document
from llmkit.rag import SYSTEM_PROMPT, GeneratedAnswer, RAGService
from llmkit.reranker import DEFAULT_RERANKER_MODEL, CrossEncoderReranker
from llmkit.vector_store import QdrantVectorStore

ROOT = Path(__file__).resolve().parents[2]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible Day 12 RAG evaluation experiments."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument(
        "--chunk-strategy",
        choices=["fixed", "recursive", "semantic"],
        default="recursive",
    )
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument(
        "--retrieval-mode",
        choices=RETRIEVAL_MODES,
        default="hybrid",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--fusion",
        choices=FUSION_METHODS,
        default="rrf",
    )
    parser.add_argument("--candidate-pool", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--reranker-model", default=None)
    parser.add_argument("--db-dir", type=Path, default=ROOT / "output/day12/qdrant")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--allow-missing-evidence", action="store_true")

    args = parser.parse_args(argv)

    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    if args.overlap < 0 or args.overlap >= args.chunk_size:
        parser.error("--overlap must be non-negative and smaller than --chunk-size")
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    if args.candidate_pool <= 0:
        parser.error("--candidate-pool must be positive")
    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be between 0.0 and 1.0")

    return args


def discover_corpus(corpus_dir: Path) -> list[Path]:
    if not corpus_dir.is_dir():
        raise ValueError(f"Corpus directory does not exist: {corpus_dir}")

    files = sorted(path for path in corpus_dir.iterdir() if path.is_file())
    if not files:
        raise ValueError(f"No corpus files found in: {corpus_dir}")

    return files


def evidence_preflight(
    cases: Sequence[EvalCase],
    corpus_texts: Sequence[str],
) -> list[dict[str, str]]:
    """Check evidence against the complete corpus, independently of chunking."""
    normalized_corpus = normalize_for_match("\n".join(corpus_texts))
    unmatched = []

    for case in cases:
        for snippet in case.evidence:
            if normalize_for_match(snippet) not in normalized_corpus:
                unmatched.append({"case_id": case.id, "evidence": snippet})

    return unmatched


def build_generation_signature() -> str:
    """Hash the generation prompt and structured response schema."""
    generation_config = {
        "system_prompt": SYSTEM_PROMPT,
        "response_schema": GeneratedAnswer.model_json_schema(),
    }
    serialized = json.dumps(generation_config, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def experiment_fingerprint(
    files: Sequence[Path],
    *,
    dataset_path: Path,
    strategy: str,
    chunk_size: int,
    overlap: int,
    retrieval_mode: str,
    top_k: int,
    fusion: str,
    candidate_pool: int,
    alpha: float,
    embedding_model: str,
    generator_model: str,
    reranker_model: str | None,
    judge_enabled: bool,
    generation_signature: str,
) -> str:
    """Create a deterministic ID from evaluation data, corpus, and settings."""
    digest = hashlib.sha256()

    for path in sorted(files):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())

    digest.update(dataset_path.name.encode("utf-8"))
    digest.update(dataset_path.read_bytes())

    configuration = {
        "strategy": strategy,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "fusion": fusion,
        "candidate_pool": candidate_pool,
        "alpha": alpha,
        "embedding_model": embedding_model,
        "generator_model": generator_model,
        "reranker_model": reranker_model,
        "judge_enabled": judge_enabled,
        "generation_signature": generation_signature,
    }
    digest.update(json.dumps(configuration, sort_keys=True).encode("utf-8"))

    return digest.hexdigest()[:12]


async def run_experiment(args: argparse.Namespace) -> Path:
    settings = get_settings()
    dataset_path = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    corpus_dir = args.corpus if args.corpus.is_absolute() else ROOT / args.corpus

    cases = load_eval_cases(dataset_path)
    corpus_files = discover_corpus(corpus_dir)

    documents = [await load_document(path) for path in corpus_files]
    corpus_texts = [document.text for document in documents]

    unmatched = evidence_preflight(cases, corpus_texts)
    if unmatched and not args.allow_missing_evidence:
        preview = unmatched[:5]
        raise ValueError(
            f"{len(unmatched)} evidence snippet(s) were not found in the corpus. "
            f"Examples: {preview}. Fix the dataset or use --allow-missing-evidence."
        )

    effective_reranker_model = (
        args.reranker_model or DEFAULT_RERANKER_MODEL
        if args.retrieval_mode == "hybrid+rerank"
        else None
    )
    judge_enabled = not args.no_judge

    fingerprint = experiment_fingerprint(
        corpus_files,
        dataset_path=dataset_path,
        strategy=args.chunk_strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        retrieval_mode=args.retrieval_mode,
        top_k=args.top_k,
        fusion=args.fusion,
        candidate_pool=args.candidate_pool,
        alpha=args.alpha,
        embedding_model=settings.ollama_embedding_model,
        generator_model=settings.ollama_model,
        reranker_model=effective_reranker_model,
        judge_enabled=judge_enabled,
        generation_signature=build_generation_signature(),
    )
    collection_name = f"day12_{fingerprint}"

    output_path = args.output
    if output_path is None:
        output_path = ROOT / "output/day12/experiments" / f"{fingerprint}.json"
    elif not output_path.is_absolute():
        output_path = ROOT / output_path

    print(f"Experiment ID: {fingerprint}")
    print(f"Collection: {collection_name}")
    print(f"Evaluation cases: {len(cases)}")
    print(f"Corpus files: {len(corpus_files)}")
    print(f"Evidence snippets missing: {len(unmatched)}")

    async with AsyncExitStack() as stack:
        embedder = await stack.enter_async_context(OllamaEmbedder(settings=settings))

        # Detect the embedding dimension from the configured Ollama model.
        probe_vectors = await embedder.embed(["Day 12 embedding dimension probe"])
        vector_size = len(probe_vectors[0])

        store = QdrantVectorStore(
            path=args.db_dir,
            collection_name=collection_name,
            vector_size=vector_size,
        )

        try:
            ingestion_results = []
            for document in documents:
                result = await ingest_document(
                    document,
                    embedder,
                    store,
                    strategy=args.chunk_strategy,
                    chunk_size=args.chunk_size,
                    overlap=args.overlap,
                )
                ingestion_results.append(asdict(result))
                print(f"Ingested {Path(document.source).name}: {result.chunks_stored} chunks")

            reranker = None
            if args.retrieval_mode == "hybrid+rerank":
                reranker = CrossEncoderReranker(effective_reranker_model)

            retriever = HybridRetriever(
                store,
                embedder,
                reranker=reranker,
                candidate_pool=args.candidate_pool,
                fusion=args.fusion,
                alpha=args.alpha,
            )
            indexed_count = retriever.refresh()

            generator = await stack.enter_async_context(make_client("ollama", settings))

            judge = None
            if not args.no_judge:
                judge_client = await stack.enter_async_context(make_client("ollama", settings))
                judge = LLMJudge(judge_client)

            rag = RAGService(
                retriever,
                generator,
                retrieval_mode=args.retrieval_mode,
                top_k=args.top_k,
            )

            completed = 0

            def progress(result: object) -> None:
                nonlocal completed
                completed += 1
                error = getattr(result, "error", None)
                status = f"ERROR: {error}" if error else "completed"
                print(f"[{completed}/{len(cases)}] {result.id}: {status}")

            report = await run_evaluation(cases, rag, judge, progress=progress)
            category_summaries = summarize_by_category(report.cases)

            payload = {
                "experiment": {
                    "id": fingerprint,
                    "collection": collection_name,
                    "dataset": str(dataset_path),
                    "corpus": str(corpus_dir),
                    "chunk_strategy": args.chunk_strategy,
                    "chunk_size": args.chunk_size,
                    "overlap": args.overlap,
                    "retrieval_mode": args.retrieval_mode,
                    "top_k": args.top_k,
                    "fusion": args.fusion,
                    "candidate_pool": args.candidate_pool,
                    "alpha": args.alpha,
                    "embedding_model": settings.ollama_embedding_model,
                    "generator_model": settings.ollama_model,
                    "embedding_dimension": vector_size,
                    "reranker_model": effective_reranker_model,
                    "judge_enabled": judge is not None,
                },
                "corpus": {
                    "files": [path.name for path in corpus_files],
                    "indexed_chunks": indexed_count,
                    "ingestion": ingestion_results,
                    "unmatched_evidence": unmatched,
                },
                "evaluation": report_to_dict(report),
                "category_summaries": [asdict(summary) for summary in category_summaries.values()],
            }

            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(payload, indent=2, default=str) + "\n",
                encoding="utf-8",
            )

            print("\n--- EVALUATION SUMMARY ---")
            print(f"Cases: {len(report.cases)}")
            print(f"Generation errors: {report.generation_errors}")
            print(f"Context recall: {report.context_recall.mean}")
            print(f"Context precision: {report.context_precision.mean}")
            print(f"False refusal rate: {report.false_refusal_rate}")
            print(f"Correct refusal rate: {report.correct_refusal_rate}")
            print(f"Mean latency: {report.mean_latency_s}")
            print(f"Total cost: ${report.total_cost_usd:.6f}")
            print(f"Report: {output_path}")

            return output_path
        finally:
            store.close()


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run_experiment(args))
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"Experiment failed: {exc}") from exc


if __name__ == "__main__":
    main()
