import importlib
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def nodes(monkeypatch):
    """Import nodes.py with the LLM and RAGAS modules stubbed: no API key, no network."""
    llm = types.ModuleType("src.agent.llm")
    llm.get_llm = lambda **kwargs: None
    faith = types.ModuleType("src.agent.faithfulness")
    faith.FAITHFULNESS_THRESHOLD = 0.85
    faith.score_faithfulness = lambda *args: 1.0
    monkeypatch.setitem(sys.modules, "src.agent.llm", llm)
    monkeypatch.setitem(sys.modules, "src.agent.faithfulness", faith)
    monkeypatch.delitem(sys.modules, "src.agent.nodes", raising=False)
    yield importlib.import_module("src.agent.nodes")
    sys.modules.pop("src.agent.nodes", None)


def check(nodes, narrative):
    txns = [{"transaction_id": "101"}, {"transaction_id": "102"}]
    return nodes.citation_check_node({"transactions": txns, "narrative": narrative})


def test_valid_citations_pass(nodes):
    out = check(nodes, "Two deposits [101][102].")
    assert out["citation_valid"]
    assert out["citation_accuracy"] == 1.0


def test_unknown_id_fails(nodes):
    out = check(nodes, "Deposits [101] and [999].")
    assert not out["citation_valid"]
    assert out["invalid_citations"] == ["999"]
    assert out["citation_accuracy"] == 0.5


def test_invented_prefix_fails(nodes):
    assert not check(nodes, "Deposit [TXN_101].")["citation_valid"]


def test_no_citation_fails(nodes):
    out = check(nodes, "Several deposits were observed.")
    assert not out["citation_valid"]
    assert out["invalid_citations"] == []


def test_comma_separated_ids_are_split(nodes):
    assert check(nodes, "Deposits [101, 102].")["citation_valid"]


def test_attempts_are_capped(nodes):
    state = {"citation_valid": False, "narrative_attempts": 1}
    assert nodes.route_after_citation_check(state) == "retry"
    state["narrative_attempts"] = nodes.MAX_NARRATIVE_ATTEMPTS
    assert nodes.route_after_citation_check(state) == "faithfulness_check"