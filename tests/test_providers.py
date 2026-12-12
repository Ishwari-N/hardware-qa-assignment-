import json
import logging
from types import SimpleNamespace

import pytest
import cli

from agent import Agent, Ollama, OpenAI
from sample_questions import FixtureSession


@pytest.mark.parametrize("provider,argument", [
    ("ollama", {}),
    ("openai", "{}"),
])
def test_provider_tool_round_trip(monkeypatch, provider, argument):
    requests = []
    monkeypatch.setattr("agent.os.environ", {"OPENAI_API_KEY": "test-key"})

    def post(url, payload, key=None, local=False):
        requests.append(payload)
        assert local == (provider == "ollama")
        assert payload.get("think") is (False if local else None)
        assert key == ("test-key" if provider == "openai" else None)
        if len(requests) == 1:
            assert payload["tools"]
            message = {"tool_calls": [{"function": {"name": "free", "arguments": argument}}]}
        else:
            assistant, result = payload["messages"][-2:]
            assert assistant["tool_calls"][0]["function"]["arguments"] == argument
            assert json.loads(result["content"])["data"]["ram"]["total_bytes"] == 16642998272
            if provider == "ollama":
                assert result["tool_name"] == "free" and "tool_call_id" not in result
            else:
                assert result["tool_call_id"] == assistant["tool_calls"][0]["id"] and "tool_name" not in result
            message = {"content": "15.5 GiB usable (free)."}
        return {"message": message} if local else {"choices": [{"message": message}]}

    monkeypatch.setattr("agent.post_json", post)
    model = Ollama("test-model") if provider == "ollama" else OpenAI("test-model")
    assert Agent(model, FixtureSession(logging.getLogger())).ask("How much RAM?") == "15.5 GiB usable (free)."


@pytest.mark.parametrize("provider", ["openai", "ollama"])
def test_cli_privacy_notice_matches_provider(monkeypatch, capsys, provider):
    import sys

    monkeypatch.setattr(sys, "argv", ["cli.py", "--provider", provider, "--model", "test-model"])
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="linux", stderr=sys.stderr))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def audit_handler():
        raise OSError("Simulated log failure")

    monkeypatch.setattr(cli, "audit_handler", audit_handler)
    assert cli.main() == 1
    stderr = capsys.readouterr().err
    assert ("OpenAI receives chat messages and structured hardware inspection results" in stderr) == (provider == "openai")
