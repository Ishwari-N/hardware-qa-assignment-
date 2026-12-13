"""Pure parsers for Linux hardware inspection output."""
import json
import re
import shlex
from decimal import Decimal


def fields(raw: str) -> dict[str, str]:
    return {key.strip(): value.strip() for line in raw.splitlines()
            if ":" in line for key, value in [line.split(":", 1)]}


def integer(value: str | None) -> int | None:
    return int(value) if value and re.fullmatch(r"[0-9]{1,20}", value) else None


def size_bytes(value: str | int | None) -> int | None:
    if type(value) is int:
        return value if value >= 0 else None
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"([0-9]{1,20}(?:\.[0-9]{1,10})?)\s*(B|[KMGTPE](?:i?B)?)", value or "", re.IGNORECASE)
    if not match:
        return integer(value)
    number, unit = match.groups()
    exponent = "BKMGTPE".index(unit[0].upper())
    return int(Decimal(number) * 1024 ** exponent)


def cpu(raw: str) -> dict:
    values = fields(raw)
    return {
        "model": values.get("Model name"), "architecture": values.get("Architecture"),
        "logical_cpus": integer(values.get("CPU(s)")),
        "cores_per_socket": integer(values.get("Core(s) per socket")),
        "threads_per_core": integer(values.get("Thread(s) per core")),
        "sockets": integer(values.get("Socket(s)")),
        "virtualization": values.get("Virtualization"),
        **{f"{level.lower()}_cache_bytes": size_bytes((values.get(f"{level} cache") or "").split(" (")[0])
           for level in ("L1d", "L1i", "L2", "L3")},
    }


def memory(raw: str) -> dict:
    lines = raw.splitlines()
    headers = lines[0].split() if lines else []
    rows = {key.strip(): dict(zip(headers, values.split())) for line in lines[1:]
            if ":" in line for key, values in [line.split(":", 1)]}
    return {
        name: {f"{key}_bytes": integer(rows.get(label, {}).get(key)) for key in keys}
        for name, label, keys in [
            ("ram", "Mem", ("total", "used", "free", "available")),
            ("swap", "Swap", ("total", "used", "free")),
        ]
    }


def disks(raw: str) -> dict:
    def device(item: dict) -> dict:
        rotation = item.get("rota")
        return {
            "name": item.get("name"), "size_bytes": integer(str(item.get("size"))),
            "type": item.get("type"), "transport": item.get("tran") or None, "model": item.get("model"),
            "mountpoint": item.get("mountpoint"),
            "rotational": (rotation in (True, 1, "1")) if rotation in (True, False, 1, 0, "1", "0") else None,
            "children": [device(child) for child in item.get("children") or []],
        }
    try:
        entries = json.loads(raw)["blockdevices"]
        return {"block_devices": [device(item) for item in entries]}
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return {"block_devices": None}


def pci(raw: str) -> dict:
    devices = []
    for line in raw.splitlines():
        try:
            columns = shlex.split(line)
        except ValueError:
            continue
        if len(columns) >= 4:
            devices.append(dict(zip(("slot", "class", "vendor", "device"), columns[:4])))
    return {"devices": devices or None}


def dmi_memory(raw: str) -> dict:
    arrays = []
    devices = []
    for block in re.split(r"(?m)^Handle ", raw):
        value = fields(block)
        if "\nPhysical Memory Array\n" in block:
            arrays.append({
                "handle": block.split(",", 1)[0].strip(),
                "use": value.get("Use"), "maximum_capacity_bytes": size_bytes(value.get("Maximum Capacity")),
                "slot_count": integer(value.get("Number Of Devices")), "slots": [],
            })
        elif "\nMemory Device\n" in block:
            size = size_bytes(value.get("Size"))
            speed = re.fullmatch(r"([0-9]{1,20}) (MT/s|MHz)", value.get("Speed", ""))
            slot = {
                "locator": value.get("Locator"), "type": value.get("Type"),
                "size_bytes": size, "installed": False if value.get("Size") == "No Module Installed"
                else (size > 0 if size is not None else None),
                "speed_mt_per_s": int(speed[1]) if speed and speed[2] == "MT/s" else None,
                "speed_mhz": int(speed[1]) if speed and speed[2] == "MHz" else None,
            }
            devices.append((value.get("Array Handle"), slot))
    for handle, slot in devices:
        owner = next((array for array in arrays if array["handle"] == handle), None)
        if owner is None:
            owner = {"handle": handle, "use": None, "maximum_capacity_bytes": None,
                     "slot_count": None, "slots": []}
            arrays.append(owner)
        owner["slots"].append(slot)
    for array in arrays:
        slots = array["slots"]
        complete = len(slots) == array["slot_count"] and all(slot["installed"] is not None for slot in slots)
        array["slots_used"] = sum(slot["installed"] for slot in slots) if complete else None
        installed = sum(slot["size_bytes"] or 0 for slot in slots) if complete else None
        maximum = array["maximum_capacity_bytes"]
        array["installed_bytes"] = installed
        array["headroom_bytes"] = maximum - installed if maximum is not None and installed is not None and maximum >= installed else None
    return {"arrays": arrays or None}


def baseboard(raw: str) -> dict:
    data = fields(raw.split("Base Board Information", 1)[-1].split("\nHandle ", 1)[0])
    return {"manufacturer": data.get("Manufacturer"), "product": data.get("Product Name"),
            "version": data.get("Version")}


def kernel(raw: str) -> dict:
    columns = raw.strip().split()
    machine = re.search(r"\s(\S+) (?:GNU/Linux|Linux)$", raw.strip())
    return {"system": columns[0] if columns else None, "release": columns[2] if len(columns) > 2 else None,
            "architecture": machine[1] if machine else None}


def meminfo(raw: str) -> dict:
    data = fields(raw)
    return {f"{label}_bytes": size_bytes(data.get(key))
            for label, key in [("total", "MemTotal"), ("available", "MemAvailable"),
                               ("free", "MemFree"), ("swap_total", "SwapTotal"), ("swap_free", "SwapFree")]}


def cpuinfo(raw: str) -> dict:
    records = [fields(block) for block in re.split(r"\n\s*\n", raw)]
    return {"processors": [
        {"index": integer(row.get("processor")), "model": row.get("model name"),
         "implementer": row.get("CPU implementer"), "part": row.get("CPU part")}
        for row in records if "processor" in row
    ] or None}


def rotational(raw: str) -> dict:
    flag = raw.strip()
    return {"rotational": flag == "1" if flag in {"0", "1"} else None}


def product_name(raw: str) -> dict:
    return {"product_name": raw.strip() or None}
