import json
import logging
from pathlib import Path

import pytest

from agent import Agent, FakeLLM, REFUSAL, UNKNOWN
from tools import ToolSession
from sample_questions import FixtureSession, call, run_samples


def test_samples():
    run_samples()


def test_no_unsubstantiated_first_response():
    agent = Agent(FakeLLM([{"content": "You have 999 GB."}]), FixtureSession(logging.getLogger()))
    assert agent.ask("How much RAM?").startswith(UNKNOWN)


@pytest.mark.parametrize("arguments", [{}, {"arguments": None}, {"arguments": {"unit": "GiB"}}])
def test_parameterless_tool_requests(arguments):
    model = FakeLLM([
        {"tool_calls": [{"function": {"name": "free", **arguments}}]},
        {"content": "15.5 GiB usable (free)."},
    ])
    answer = Agent(model, FixtureSession(logging.getLogger())).ask("How much RAM?")
    if arguments.get("arguments") is None:
        assert answer == "15.5 GiB usable (free)."
    else:
        assert answer.startswith(UNKNOWN)


def test_null_data():
    class EmptySession(ToolSession):
        def inspect(self, spec, args, result):
            result.update(status="ok", data=spec.parser(""))
            return 0

    model = FakeLLM([call("free"), {"content": "You have 999 GB."}])
    assert Agent(model, EmptySession(logging.getLogger())).ask("How much RAM?").startswith(UNKNOWN)


def test_explicit_shell_request():
    model = FakeLLM([])
    assert Agent(model, FixtureSession(logging.getLogger())).ask("Please run bash -c id") == REFUSAL
    assert not model.requests


@pytest.mark.parametrize("name,tool,exists,status", [
    ("dmidecode_permission", "dmidecode_memory", True, "needs_root"),
    ("missing_tool", "lspci", False, "unavailable"),
])
def test_unavailable_facts(monkeypatch, name, tool, exists, status):
    monkeypatch.setattr("tools.shutil.which", lambda *a, **kw: "/usr/sbin/dmidecode" if exists else None)
    monkeypatch.setattr("tools.is_root", lambda: False)
    monkeypatch.setattr("tools.subprocess.run", lambda *a, **kw: pytest.fail("Unexpected execution"))
    session = ToolSession(logging.getLogger())
    expected = json.loads((Path(__file__).parent / "fixtures" / f"{name}.txt").read_text())
    model = FakeLLM([call(tool), {"content": "Unsupported fact."}])
    answer = Agent(model, session).ask("What hardware is installed?")
    assert UNKNOWN in answer and expected["error"] in answer
    assert session.call(tool, {})["status"] == status == expected["status"]


def test_partial_upgrade():
    class PartialSession(FixtureSession):
        def inspect(self, spec, args, result):
            if spec.root:
                result.update(status="needs_root", error="run with sudo to get this data")
                return None
            return super().inspect(spec, args, result)

    names = ["free", "dmidecode_memory", "dmidecode_baseboard"]
    model = FakeLLM([call("free"), {"content": "There are 4 RAM slots and the maximum is 128 GiB."}])
    session = PartialSession(logging.getLogger())
    agent = Agent(model, session)
    answer = agent.ask("Can I add more RAM?")
    assert not model.requests
    assert [session.call(name, {})["status"] for name in names] == ["ok", "needs_root", "needs_root"]
    assert "Partial" in answer and "15.5 GiB" in answer
    assert UNKNOWN in answer and "run with sudo" in answer
    assert "4 RAM slots" not in answer and "128 GiB" not in answer


def test_filters_model_upgrade_claim_outside_direct_route():
    model = FakeLLM([call("free"), {"content": "The maximum RAM is 128 GiB and 4 slots are available."}])
    answer = Agent(model, FixtureSession(logging.getLogger())).ask("Tell me about my machine.")
    assert "32 GiB firmware maximum" in answer and "1 of 2 slots used" in answer
    assert "128 GiB" not in answer and "4 slots" not in answer


def test_upgrade_follow_up_with_incomplete_memory_inventory():
    class IncompleteSession(FixtureSession):
        def inspect(self, spec, args, result):
            exit_code = super().inspect(spec, args, result)
            if result["tool"] == "dmidecode_memory":
                array = result["data"]["arrays"][0]
                for field in ("maximum_capacity_bytes", "slots_used", "headroom_bytes", "installed_bytes"):
                    array[field] = None
            return exit_code

    model = FakeLLM([call("free"), {"content": "15.5 GiB usable (free)."}])
    agent = Agent(model, IncompleteSession(logging.getLogger()))
    agent.ask("How much RAM do I have?")
    answer = agent.ask("And how much more can I add?")
    assert "2 total slots" in answer
    assert UNKNOWN in answer
    assert "slots used" in answer and "firmware maximum" in answer
    assert "32 GiB" not in answer and "of 2 slots used" not in answer
    assert len(model.requests) == 2


def test_six_round_limit():
    model = FakeLLM([call("free")] * 7)
    assert "round limit" in Agent(model, FixtureSession(logging.getLogger())).ask("How much RAM?")
    assert len(model.requests) == 7
    assert not model.requests[-1][1]
