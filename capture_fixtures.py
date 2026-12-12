"""Capture successful allowlisted inspections to a new local directory."""
import argparse
import logging
import sys
from pathlib import Path

from tools import ALLOWLIST, ToolSession


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New directory for raw Linux output.")
    parser.add_argument("--device", help="Optionally capture the rotational flag for this block device.")
    options = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.exit(1, "Fixture capture requires Linux.\n")

    try:
        directory = options.directory.resolve()
        if any(directory.is_relative_to(root) for root in ("/proc", "/sys", "/dev")):
            parser.exit(1, "Use an ordinary capture directory.\n")
        directory.mkdir(mode=0o700)
    except OSError as exc:
        parser.exit(1, f"Could not create the capture directory: {exc.strerror}.\n")

    logger = logging.getLogger("hardware_qa.capture")
    logger.setLevel(logging.INFO)
    with (directory / "capture.log").open("x", encoding="utf-8") as audit:
        handler = logging.StreamHandler(audit)
        logger.addHandler(handler)
        try:
            session = ToolSession(logger)
            captured = 0
            for name, spec in ALLOWLIST.items():
                if spec.device and not options.device:
                    continue
                args = {"device": options.device} if spec.device else {}
                result = session.call(name, args)
                raw = result["raw_excerpt"]
                if result["status"] == "ok" and raw and not result["error"]:
                    with (directory / f"{name}.txt").open("x", encoding="utf-8") as fixture:
                        fixture.write(raw)
                    captured += 1
                    print(f"{name}: captured")
                else:
                    print(f'{name}: {result["error"] or result["status"]}')
        finally:
            logger.removeHandler(handler)
            handler.close()
    return 0 if captured else 1


if __name__ == "__main__":
    raise SystemExit(main())
