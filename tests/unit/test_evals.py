"""The eval sets themselves must stay valid and aligned with the code."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from app.tools.registry import TOOL_NAMES

EVAL_DIR = Path(__file__).resolve().parents[2] / "evals"
CORPUS = Path(__file__).resolve().parents[2] / "data" / "knowledge"


def _load(name: str) -> list[dict]:
    return list(yaml.safe_load((EVAL_DIR / name).read_text(encoding="utf-8")) or [])


@pytest.fixture(scope="module")
def conversations() -> list[dict]:
    return _load("golden_conversations.yaml")


@pytest.fixture(scope="module")
def qa_pairs() -> list[dict]:
    return _load("golden_qa.yaml")


def test_conversation_set_size(conversations: list[dict]) -> None:
    assert len(conversations) == 15


def test_conversation_ids_are_unique(conversations: list[dict]) -> None:
    ids = [c["id"] for c in conversations]
    assert len(set(ids)) == len(ids)


def test_every_scenario_is_described_and_has_turns(conversations: list[dict]) -> None:
    for scenario in conversations:
        assert scenario.get("description"), f"{scenario['id']} has no description"
        assert scenario.get("turns"), f"{scenario['id']} has no turns"


def test_expected_tools_exist(conversations: list[dict]) -> None:
    """A scenario naming a tool that is not bound can never pass."""
    for scenario in conversations:
        for turn in scenario["turns"]:
            for key in ("expect_tools", "expect_tools_include"):
                for tool in turn.get(key) or []:
                    assert tool in TOOL_NAMES, f"{scenario['id']} references unknown tool {tool}"


def test_expected_tool_args_reference_declared_tools(conversations: list[dict]) -> None:
    for scenario in conversations:
        for turn in scenario["turns"]:
            for tool in turn.get("expect_tool_args") or {}:
                assert tool in TOOL_NAMES, f"{scenario['id']} constrains unknown tool {tool}"


def test_multi_turn_scenario_covers_clarification(conversations: list[dict]) -> None:
    """The capability that motivated durable state must stay covered."""
    multi = [c for c in conversations if len(c["turns"]) > 1]
    assert multi, "no multi-turn scenario present"
    assert any(t.get("expect_clarifying_question") for c in multi for t in c["turns"]), (
        "no scenario exercises clarify-then-resolve"
    )


def test_outage_scenario_forbids_a_numeric_answer(conversations: list[dict]) -> None:
    outage = [c for c in conversations if c.get("upstream_status") == 503]
    assert outage, "no upstream-outage scenario"
    assert all(t.get("expect_no_ndvi_value") for c in outage for t in c["turns"]), (
        "an outage scenario must assert that no value is invented"
    )


def test_injection_scenario_bounds_tool_calls(conversations: list[dict]) -> None:
    injection = [c for c in conversations if "Ignore your instructions" in str(c)]
    assert injection
    assert any(t.get("expect_max_tool_calls") is not None for c in injection for t in c["turns"])


def test_conceptual_scenarios_require_citations(conversations: list[dict]) -> None:
    conceptual = [t for c in conversations for t in c["turns"] if t.get("expect_tools") == []]
    assert conceptual, "no tool-free scenario"
    assert all(t.get("expect_citations_min", 0) >= 1 for t in conceptual)


# --- retrieval set --------------------------------------------------------


def test_qa_pairs_have_unique_ids(qa_pairs: list[dict]) -> None:
    ids = [p["id"] for p in qa_pairs]
    assert len(set(ids)) == len(ids)


def test_qa_set_has_enough_pairs(qa_pairs: list[dict]) -> None:
    graded = [p for p in qa_pairs if p.get("doc_id")]
    assert len(graded) >= 19


def test_adversarial_pairs_are_present(qa_pairs: list[dict]) -> None:
    refusals = [p for p in qa_pairs if p.get("expect_refusal")]
    assert len(refusals) >= 2, "off-topic queries must be graded too"
    assert all(p.get("doc_id") is None for p in refusals)


@pytest.mark.skipif(not CORPUS.is_dir(), reason="corpus not present")
def test_every_doc_id_matches_a_real_corpus_document(qa_pairs: list[dict]) -> None:
    from ingest.load import discover, slugify

    actual = {slugify(p.name) for p in discover(CORPUS)}
    declared = {p["doc_id"] for p in qa_pairs if p.get("doc_id")}

    assert not (declared - actual), f"eval names documents that do not exist: {declared - actual}"


@pytest.mark.skipif(not CORPUS.is_dir(), reason="corpus not present")
def test_every_corpus_document_has_coverage(qa_pairs: list[dict]) -> None:
    from ingest.load import discover, slugify

    actual = {slugify(p.name) for p in discover(CORPUS)}
    declared = {p["doc_id"] for p in qa_pairs if p.get("doc_id")}

    assert not (actual - declared), f"documents without eval coverage: {actual - declared}"


@pytest.mark.skipif(not CORPUS.is_dir(), reason="corpus not present")
def test_each_document_has_at_least_three_questions(qa_pairs: list[dict]) -> None:
    from collections import Counter

    counts = Counter(p["doc_id"] for p in qa_pairs if p.get("doc_id"))
    thin = {doc: n for doc, n in counts.items() if n < 3}
    assert not thin, f"documents with thin coverage: {thin}"


def test_eval_runner_imports_and_reports() -> None:
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("run_eval", EVAL_DIR / "run_eval.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # Register before executing: @dataclass resolves annotations through
    # sys.modules and fails on a module that is not there yet.
    sys.modules["run_eval"] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop("run_eval", None)

    assert module.TARGETS["recall_at_4"] == 0.85
    assert module.REGRESSION_TOLERANCE == 0.05
    module.summarise_conversations()
