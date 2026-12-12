import sys
from types import SimpleNamespace

import pytest

import capture_fixtures


def test_capture_saves_only_successful_complete_output(monkeypatch, tmp_path):
    destination = tmp_path / "capture"
    monkeypatch.setattr(sys, "argv", ["capture_fixtures.py", str(destination)])
    monkeypatch.setattr(capture_fixtures, "sys", SimpleNamespace(platform="linux"))

    class Session:
        def __init__(self, logger):
            pass

        def call(self, name, args):
            if name == "free":
                return dict(status="ok", raw_excerpt="Mem: 4096\n", error=None)
            if name == "lscpu":
                return dict(status="ok", raw_excerpt="CPU(s): 1\n[output truncated]", error="Output truncated.")
            assert name != "rotational"
            return dict(status="unavailable", raw_excerpt=None, error="Unavailable.")

    monkeypatch.setattr(capture_fixtures, "ToolSession", Session)

    assert capture_fixtures.main() == 0
    assert sorted(path.name for path in destination.iterdir()) == ["capture.log", "free.txt"]
    assert (destination / "free.txt").read_text() == "Mem: 4096\n"
    with pytest.raises(SystemExit) as exc:
        capture_fixtures.main()
    assert exc.value.code == 1
