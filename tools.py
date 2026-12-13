"""Read-only Linux tool registry and session cache."""
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import parsers

CAP = 200_000
TIMEOUT = 5
TRUSTED_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
TRUNCATED = "\n[output truncated]"
ROOT_HINT = "run with sudo to get this data"


class Result(TypedDict):
    tool: str
    status: Literal["ok", "error", "needs_root", "unavailable", "timeout"]
    data: dict | None
    raw_excerpt: str | None
    error: str | None


@dataclass(frozen=True)
class Spec:
    description: str
    parser: Callable[[str], dict]
    argv: tuple[str, ...] = ()
    path: str = ""
    root: bool = False
    device: bool = False


ALLOWLIST = {
    "lscpu": Spec("Read CPU model, cores, threads, caches and virtualization.", parsers.cpu, ("lscpu",)),
    "free": Spec("Read installed usable RAM, available RAM and swap in bytes.", parsers.memory, ("free", "-b")),
    "lsblk": Spec("Read storage devices, transport, partitions and rotational flags.", parsers.disks,
                  ("lsblk", "-b", "-J", "-o", "NAME,SIZE,TYPE,TRAN,MODEL,MOUNTPOINT,ROTA")),
    "lspci": Spec("Read PCI devices including graphics controllers.", parsers.pci, ("lspci", "-mm")),
    "dmidecode_memory": Spec("Read firmware memory capacity and slot inventory.", parsers.dmi_memory,
                            ("dmidecode", "-t", "memory"), root=True),
    "dmidecode_baseboard": Spec("Read firmware baseboard identity.", parsers.baseboard,
                               ("dmidecode", "-t", "baseboard"), root=True),
    "uname": Spec("Read kernel and architecture.", parsers.kernel, ("uname", "-a")),
    "meminfo": Spec("Read Linux memory counters.", parsers.meminfo, path="/proc/meminfo"),
    "cpuinfo": Spec("Read Linux logical CPU records.", parsers.cpuinfo, path="/proc/cpuinfo"),
    "rotational": Spec("Read the rotational flag for a block device named by lsblk.",
                       parsers.rotational, path="/sys/class/block/{device}/queue/rotational", device=True),
    "product_name": Spec("Read the firmware system product name.", parsers.product_name,
                         path="/sys/class/dmi/id/product_name"),
}


def validate(name: str, args: dict) -> Spec:
    if not isinstance(name, str) or name not in ALLOWLIST:
        raise ValueError("Unknown tool.")
    spec = ALLOWLIST[name]
    if not isinstance(args, dict) or args.keys() != ({"device"} if spec.device else set()):
        raise ValueError("Unexpected or missing tool parameters.")
    if spec.device and (not isinstance(args["device"], str)
                        or not re.fullmatch(r"[a-z0-9]{1,64}", args["device"])):
        raise ValueError("Invalid block device name.")
    return spec


def schemas() -> list[dict]:
    return [
        {"type": "function", "function": {
            "name": name, "description": spec.description,
            "parameters": {
                "type": "object", "additionalProperties": False,
                "properties": {"device": {"type": "string", "pattern": "^[a-z0-9]{1,64}$"}} if spec.device else {},
                "required": ["device"] if spec.device else [],
            },
        }}
        for name, spec in ALLOWLIST.items()
    ]


def availability(spec: Spec) -> bool:
    if spec.argv:
        return shutil.which(spec.argv[0], path=TRUSTED_PATH) is not None
    return Path(spec.path.split("/{device}")[0]).exists()


def is_root() -> bool:
    return hasattr(os, "geteuid") and os.geteuid() == 0


def run_capped(argv: list[str]) -> tuple[int, bytes, bool]:
    """Drain both streams through one pipe, retaining only the first CAP bytes."""
    read_fd, write_fd = os.pipe()
    output = bytearray()
    truncated = False

    def drain():
        nonlocal truncated
        with os.fdopen(read_fd, "rb") as pipe:
            while chunk := pipe.read1(8192):
                room = CAP - len(output)
                output.extend(chunk[:room])
                truncated |= len(chunk) > room

    reader = threading.Thread(target=drain)
    reader.start()
    try:
        process = subprocess.run(
            argv, stdin=subprocess.DEVNULL, stdout=write_fd, stderr=subprocess.STDOUT,
            shell=False, check=False, timeout=TIMEOUT, env={"LC_ALL": "C", "PATH": TRUSTED_PATH},
        )
    finally:
        os.close(write_fd)
        reader.join()
    return process.returncode, bytes(output), truncated


class ToolSession:
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.cache: dict[tuple, Result] = {}

    def lscpu(self) -> Result:
        """Read the CPU topology using fixed, read-only lscpu arguments."""
        return self.call("lscpu", {})

    def free(self) -> Result:
        """Read RAM and swap counters with free's byte-output flag."""
        return self.call("free", {})

    def lsblk(self) -> Result:
        """Read disk metadata using a fixed JSON column list."""
        return self.call("lsblk", {})

    def lspci(self) -> Result:
        """Read the PCI inventory in machine-readable mode."""
        return self.call("lspci", {})

    def dmidecode_memory(self) -> Result:
        """Read firmware memory records when already running as root."""
        return self.call("dmidecode_memory", {})

    def dmidecode_baseboard(self) -> Result:
        """Read firmware board identity when already running as root."""
        return self.call("dmidecode_baseboard", {})

    def uname(self) -> Result:
        """Read the kernel and machine description with fixed uname arguments."""
        return self.call("uname", {})

    def meminfo(self) -> Result:
        """Read a bounded excerpt from the fixed /proc/meminfo path."""
        return self.call("meminfo", {})

    def cpuinfo(self) -> Result:
        """Read a bounded excerpt from the fixed /proc/cpuinfo path."""
        return self.call("cpuinfo", {})

    def rotational(self, device: str) -> Result:
        """Read a sysfs rotational flag after validating the block device name."""
        return self.call("rotational", {"device": device})

    def product_name(self) -> Result:
        """Read the product name from the fixed sysfs DMI path."""
        return self.call("product_name", {})

    def call(self, name: str, args: dict) -> Result:
        """Validate before dispatch and audit every request, including cache hits."""
        start = time.monotonic()
        exit_code = None
        safe_name = name if isinstance(name, str) and name in ALLOWLIST else "<unknown>"
        safe_args = None
        cached = False
        result: Result = {
            "tool": safe_name,
            "status": "error",
            "data": None,
            "raw_excerpt": None,
            "error": None,
        }
        try:
            spec = validate(name, args)
            safe_args = args
            key = name, tuple(args.items())
            if key in self.cache:
                cached = True
                result = self.cache[key]
                return result
            exit_code = self.inspect(spec, args, result)
            self.cache[key] = result
        except ValueError as exc:
            result["error"] = str(exc)
        finally:
            self.logger.info("tool=%s args=%s exit_code=%s duration_ms=%.1f status=%s cached=%s",
                             safe_name, safe_args, exit_code, (time.monotonic() - start) * 1000,
                             result["status"], cached)
        return result

    @staticmethod
    def inspect(spec: Spec, args: dict, result: Result) -> int | None:
        exit_code = None
        try:
            if spec.argv:
                executable = shutil.which(spec.argv[0], path=TRUSTED_PATH)
                if not executable:
                    result.update(status="unavailable", error=f"Install the package providing {spec.argv[0]}.")
                    return None
                if spec.root and not is_root():
                    result.update(status="needs_root", error=ROOT_HINT)
                    return None
                exit_code, output, truncated = run_capped([executable, *spec.argv[1:]])
            else:
                with open(spec.path.format(**args), "rb") as source:
                    output = source.read(CAP + 1)
                truncated = len(output) > CAP
                output = output[:CAP]
            raw = output.decode("utf-8", errors="replace")
            result["raw_excerpt"] = raw + (TRUNCATED if truncated else "")
            if exit_code:
                result.update(status="error", error=f"Command exited with status {exit_code}.")
            else:
                # A cutoff may split a number or field. Keep the excerpt for inspection.
                result.update(status="ok", data=spec.parser(raw) if not truncated else None,
                              error="Output truncated." if truncated else None)
        except subprocess.TimeoutExpired:
            result.update(status="timeout", error=f"Command exceeded {TIMEOUT:g} seconds.")
        except PermissionError:
            result.update(status="needs_root", error=ROOT_HINT)
        except FileNotFoundError:
            result.update(status="unavailable", error="Required executable or kernel interface is absent.")
        except OSError as exc:
            result.update(status="error", error=exc.strerror or "Inspection failed.")
        return exit_code
