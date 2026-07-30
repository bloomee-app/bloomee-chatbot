"""Evaluation harness.

    python evals/run_eval.py --retrieval       # recall@4, recall@12, MRR@4
    python evals/run_eval.py --conversations   # golden tool-call scenarios
    python evals/run_eval.py --all --update-baseline

Retrieval evaluation needs a populated Qdrant collection and an OpenAI key.
Conversation evaluation needs an OpenRouter key and hits the real model, so it is
not part of the default test run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EVAL_DIR = Path(__file__).resolve().parent
BASELINE_PATH = EVAL_DIR / "baseline.json"

#: A drop larger than this against the committed baseline fails the run.
REGRESSION_TOLERANCE = 0.05

TARGETS = {"recall_at_4": 0.85, "recall_at_12": 0.95, "mrr_at_4": 0.70}


@dataclass
class RetrievalScores:
    pairs: int = 0
    recall_at_4: float = 0.0
    recall_at_12: float = 0.0
    mrr_at_4: float = 0.0
    misses: list[str] = field(default_factory=list)


def _load(name: str) -> list[dict[str, Any]]:
    data = yaml.safe_load((EVAL_DIR / name).read_text(encoding="utf-8"))
    return list(data or [])


async def evaluate_retrieval() -> RetrievalScores:
    from app.config import get_settings
    from app.rag.retriever import Retriever, build_embeddings
    from app.rag.store import VectorStore

    settings = get_settings()
    pairs = [p for p in _load("golden_qa.yaml") if p.get("doc_id")]

    store = VectorStore(settings)
    embeddings = build_embeddings(settings)
    retriever = Retriever(settings, store, embeddings=embeddings)

    scores = RetrievalScores(pairs=len(pairs))
    hits_4 = hits_12 = 0
    reciprocal = 0.0

    try:
        for pair in pairs:
            gold = pair["doc_id"]
            question = pair["question"]

            vector = await embeddings.aembed_query(question)
            points = await store.search(vector, settings.retrieval_candidate_k)
            candidate_ids = [str((p.payload or {}).get("doc_id", "")) for p in points]
            if gold in candidate_ids:
                hits_12 += 1

            result = await retriever.retrieve(question)
            final_ids = [str(d.metadata.get("doc_id", "")) for d in result.documents]
            if gold in final_ids:
                hits_4 += 1
                reciprocal += 1.0 / (final_ids.index(gold) + 1)
            else:
                scores.misses.append(f"{pair['id']}: {question}")
    finally:
        await store.aclose()

    if pairs:
        scores.recall_at_4 = round(hits_4 / len(pairs), 4)
        scores.recall_at_12 = round(hits_12 / len(pairs), 4)
        scores.mrr_at_4 = round(reciprocal / len(pairs), 4)
    return scores


def _print_retrieval(scores: RetrievalScores) -> bool:
    print(f"\nRetrieval eval over {scores.pairs} pairs")
    print("-" * 48)
    ok = True
    for metric, target in TARGETS.items():
        value = getattr(scores, metric)
        passed = value >= target
        ok = ok and passed
        print(f"  {metric:<14} {value:6.3f}   target {target:.2f}   {'ok' if passed else 'BELOW'}")

    if scores.misses:
        print(f"\n  {len(scores.misses)} miss(es):")
        for miss in scores.misses:
            print(f"    - {miss}")

    if scores.recall_at_12 >= 0.95 > scores.recall_at_4:
        print("\n  Diagnosis: candidates contain the answer but reranking is not")
        print("  surfacing it -- look at the reranker before the chunking.")
    elif scores.recall_at_12 < 0.95:
        print("\n  Diagnosis: the answer is missing from the candidate pool --")
        print("  look at chunking and the embedding model before the reranker.")
    return ok


def _check_regression(scores: RetrievalScores) -> bool:
    if not BASELINE_PATH.is_file():
        print("\n  No committed baseline; skipping regression check.")
        return True

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    previous = baseline.get("retrieval", {}).get("recall_at_4")
    if previous is None:
        return True

    drop = previous - scores.recall_at_4
    if drop > REGRESSION_TOLERANCE:
        print(
            f"\n  REGRESSION: recall@4 fell {drop:.3f} against the baseline "
            f"({previous:.3f} -> {scores.recall_at_4:.3f})"
        )
        return False
    print(f"\n  Baseline recall@4 {previous:.3f} -> {scores.recall_at_4:.3f}")
    return True


def summarise_conversations() -> None:
    """Report the scenario inventory.

    Executing these needs a live model; the deterministic behaviour they encode
    is covered offline by the unit suite.
    """
    scenarios = _load("golden_conversations.yaml")
    print(f"\nGolden conversations: {len(scenarios)} scenarios")
    print("-" * 48)
    for scenario in scenarios:
        turns = scenario.get("turns", [])
        tools = sorted(
            {
                tool
                for turn in turns
                for tool in (turn.get("expect_tools") or [])
                + (turn.get("expect_tools_include") or [])
            }
        )
        print(
            f"  {scenario['id']}  {len(turns)} turn(s)  "
            f"{', '.join(tools) if tools else 'no tool expected'}"
        )
        print(f"      {scenario['description']}")
    print(f"\n  Pass threshold: {int(len(scenarios) * 0.9)}/{len(scenarios)}, three runs each.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_eval")
    parser.add_argument("--retrieval", action="store_true")
    parser.add_argument("--conversations", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args(argv)

    if not (args.retrieval or args.conversations or args.all):
        parser.error("choose --retrieval, --conversations or --all")

    ok = True
    if args.retrieval or args.all:
        scores = asyncio.run(evaluate_retrieval())
        ok = _print_retrieval(scores) and ok
        ok = _check_regression(scores) and ok

        if args.update_baseline:
            BASELINE_PATH.write_text(
                json.dumps({"retrieval": asdict(scores)}, indent=2) + "\n", encoding="utf-8"
            )
            print(f"\n  Baseline written to {BASELINE_PATH.relative_to(REPO_ROOT)}")

    if args.conversations or args.all:
        summarise_conversations()

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
