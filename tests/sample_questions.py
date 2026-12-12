"""Run seven scripted hardware questions against labeled synthetic fixtures."""
import json
import logging
from pathlib import Path

from agent import Agent, FakeLLM
from tools import ALLOWLIST, ToolSession


def call(*names: str) -> dict:
    return {"tool_calls": [{"function": {"name": name, "arguments": {}}} for name in names]}


QUESTIONS = [
    ("How much RAM do I have?", ("free",), "15.5 GiB usable (free).", ("15.5 GiB", "free")),
    ("Is my SSD NVMe?", ("lsblk",), "nvme0n1 uses NVMe (lsblk).", ("nvme0n1", "NVMe", "lsblk")),
    ("And what about the GPU?", ("lspci",), "Example GPU (lspci).", ("Example GPU", "lspci")),
    ("How many CPU threads?", ("lscpu",), "8 logical CPUs (lscpu).", ("8", "lscpu")),
    ("Can I add more RAM, and how much?", ("free", "dmidecode_memory", "dmidecode_baseboard"),
     None, ("1 of 2", "32 GiB", "16 GiB", "Example Board")),
    ("What kernel is installed?", ("uname",), "6.8.0-test (uname).", ("6.8.0-test", "uname")),
    ("What is the system model?", ("product_name",), "Example PC (product_name).", ("Example PC", "product_name")),
]


class FixtureSession(ToolSession):
    def inspect(self, spec, args, result):
        raw = (Path(__file__).parent / "fixtures" / f'{result["tool"]}.txt').read_text(encoding="utf-8")
        result.update(status="ok", data=spec.parser(raw), raw_excerpt=raw)
        return 0


def run_samples() -> None:
    responses = [response for _, names, answer, _ in QUESTIONS if answer is not None
                 for response in [call(*names), {"content": answer}]]
    model = FakeLLM(responses)
    agent = Agent(model, FixtureSession(logging.getLogger(__name__)))
    for question, names, scripted, expected in QUESTIONS:
        checked = []
        request_count = len(model.requests)
        answer = agent.ask(question, checked.extend)
        assert all(fact in answer for fact in expected)
        assert checked == list(names)
        print(question, answer, sep="\n")
        if scripted is None:
            assert len(model.requests) == request_count
            continue
        messages, _ = model.requests[-1]
        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"][-len(names):]
        assert [result["tool"] for result in results] == list(names)
        for result in results:
            raw = (Path(__file__).parent / "fixtures" / f'{result["tool"]}.txt').read_text(encoding="utf-8")
            assert result["data"] == ALLOWLIST[result["tool"]].parser(raw)
            assert "raw_excerpt" not in result
        if question == "And what about the GPU?":
            assert any(m["content"] == QUESTIONS[1][0] for m in messages if m["role"] == "user")


if __name__ == "__main__":
    run_samples()
