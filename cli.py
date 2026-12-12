"""Interactive entry point for Linux hardware Q&A."""
import argparse
import logging
import os
import stat
import sys
from pathlib import Path

from agent import Agent, Ollama, OpenAI
from tools import ALLOWLIST, ToolSession, availability, is_root


HELP = "/help   /tools   /raw <tool> [device]   /quit"


def plain(text: str) -> str:
    """Prevent terminal control sequences in provider output and raw excerpts."""
    return "".join(char for char in text if char.isprintable() or char in "\n\t")


def audit_handler() -> logging.StreamHandler:
    path = Path.cwd() / "hardware-qa.log"
    if any(path.is_relative_to(root) for root in ("/proc", "/sys", "/dev")):
        raise OSError("Use an ordinary working directory.")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1:
            raise OSError("The audit log must be an owned regular file with one link.")
        return logging.StreamHandler(os.fdopen(fd, "a", encoding="utf-8"))
    except BaseException:
        os.close(fd)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask read-only questions about this Linux machine.")
    parser.add_argument("--provider", choices=("ollama", "openai"), default="ollama")
    parser.add_argument("--model", required=True, help="Tool-capable model name.")
    options = parser.parse_args()
    if not sys.platform.startswith("linux"):
        print("This CLI requires Linux.", file=sys.stderr)
        return 1
    if options.provider == "openai":
        print("Privacy warning: OpenAI receives chat messages and structured hardware inspection results.", file=sys.stderr)
    try:
        model = Ollama(options.model) if options.provider == "ollama" else OpenAI(options.model)
    except KeyError:
        print("Set OPENAI_API_KEY to use the OpenAI provider.", file=sys.stderr)
        return 1
    logger = logging.getLogger("hardware_qa.audit")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        handler = audit_handler()
    except OSError:
        print("Could not open the audit log.", file=sys.stderr)
        return 1
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(handler)
    session = ToolSession(logger)
    agent = Agent(model, session)
    print(f"Root: {'yes' if is_root() else 'no'}")
    for name, spec in ALLOWLIST.items():
        state = "available" if availability(spec) else "unavailable"
        if state == "available" and spec.root and not is_root():
            state = "needs root"
        print(f"  {name} {state}")
    print(HELP)
    try:
        while True:
            question = input("> ").strip()
            if not question:
                continue
            if question == "/quit":
                break
            if question == "/help":
                print(HELP)
            elif question == "/tools":
                for name, spec in ALLOWLIST.items():
                    print(name, spec.description)
            elif question.split()[0] == "/raw":
                parts = question.split()
                if len(parts) not in (2, 3):
                    print("Usage: /raw <tool> [device]")
                    continue
                args = {"device": parts[2]} if len(parts) == 3 else {}
                result = session.call(parts[1], args)
                print(plain(result["raw_excerpt"] or result["error"] or "No output."))
            elif question.startswith("/"):
                print(HELP)
            else:
                try:
                    print(plain(agent.ask(question, lambda names: print("checking: " + ", ".join(names), flush=True))))
                except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
                    print("The model request failed. Check the provider endpoint, credentials, or model.")
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        logger.removeHandler(handler)
        handler.close()
        handler.stream.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
