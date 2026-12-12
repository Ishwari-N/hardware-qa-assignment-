import logging
import subprocess
from io import BytesIO

import pytest

import tools


@pytest.mark.parametrize("name,args", [
    ("bash", {}), ("free", {"flag": "-h"}), ("rotational", {}),
    *[("rotational", {"device": value}) for value in
      ["../sda", "/etc/passwd", "a;b", "a|b", "a&b", "a$b", "a" + chr(96), "a>b", "a<b", "sda\n"]],
])
def test_rejects_without_running(monkeypatch, name, args):
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected execution"))
    assert tools.ToolSession(logging.getLogger()).call(name, args)["status"] == "error"


def test_cap_and_fixed_execution(monkeypatch):
    monkeypatch.setattr(tools, "CAP", 20)

    def run(argv, **kwargs):
        assert argv == ["/usr/bin/free", "-b"]
        assert kwargs["shell"] is False
        assert kwargs["env"]["LC_ALL"] == "C"
        assert kwargs["timeout"] == 5
        tools.os.write(kwargs["stdout"], b"x" * 100)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(tools.shutil, "which", lambda *a, **kw: "/usr/bin/free")
    session = tools.ToolSession(logging.getLogger())
    result = session.call("free", {})
    assert result["raw_excerpt"] == "x" * 20 + tools.TRUNCATED
    assert result["data"] is None
    assert session.call("free", {}) is result


def test_timeout(monkeypatch):
    def run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(tools.shutil, "which", lambda *a, **kw: "/usr/bin/free")
    assert tools.ToolSession(logging.getLogger()).call("free", {})["status"] == "timeout"


def test_disk_argv_and_fixed_executable_search(monkeypatch):
    monkeypatch.setenv("PATH", "/tmp/untrusted")

    def which(name, *, path):
        assert name == "lsblk"
        assert path == "/usr/sbin:/usr/bin:/sbin:/bin"
        return "/usr/bin/lsblk"

    def run(argv, **kwargs):
        assert argv == ["/usr/bin/lsblk", "-b", "-J", "-o", "NAME,SIZE,TYPE,TRAN,MODEL,MOUNTPOINT,ROTA"]
        assert kwargs["env"]["PATH"] == tools.TRUSTED_PATH
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(tools.shutil, "which", which)
    monkeypatch.setattr(tools.subprocess, "run", run)
    assert tools.availability(tools.ALLOWLIST["lsblk"])
    assert tools.ToolSession(logging.getLogger()).lsblk()["status"] == "ok"


@pytest.mark.parametrize("name,path", [
    ("meminfo", "/proc/meminfo"), ("product_name", "/sys/class/dmi/id/product_name"),
])
def test_kernel_file_reads_are_capped(monkeypatch, name, path):
    class Source(BytesIO):
        def read(self, size):
            assert size == 200_001
            return super().read(size)

    def open_file(filename, mode):
        assert filename == path and mode == "rb"
        return Source(b"x" * 200_005)

    monkeypatch.setattr(tools, "open", open_file, raising=False)
    result = tools.ToolSession(logging.getLogger()).call(name, {})
    assert result["raw_excerpt"] == "x" * 200_000 + tools.TRUNCATED
    assert result["data"] is None
