from pathlib import Path

import pytest

import parsers


def fixture(name: str) -> str:
    return (Path(__file__).parent / "fixtures" / f"{name}.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("name,parse,key,expected", [
    ("lscpu", parsers.cpu, "logical_cpus", 8),
    ("free", parsers.memory, "swap", {"total_bytes": 2147483648, "used_bytes": 0, "free_bytes": 2147483648}),
    ("lspci", parsers.pci, "devices", [{"slot": "01:00.0", "class": "VGA compatible controller",
                                      "vendor": "Example Graphics", "device": "Example GPU"}]),
    ("dmidecode_baseboard", parsers.baseboard, "product", "Example Board"),
    ("uname", parsers.kernel, "architecture", "x86_64"),
    ("meminfo", parsers.meminfo, "total_bytes", 16642998272),
    ("cpuinfo", parsers.cpuinfo, "processors", [{"index": 0, "model": "Example CPU", "implementer": None, "part": None}]),
    ("rotational", parsers.rotational, "rotational", False),
    ("product_name", parsers.product_name, "product_name", "Example PC"),
])
def test_structured_fields(name, parse, key, expected):
    assert parse(fixture(name))[key] == expected


def test_disks():
    nvme = parsers.disks(fixture("lsblk"))["block_devices"][0]
    sata = parsers.disks(fixture("lsblk_no_nvme"))["block_devices"][0]
    assert nvme["transport"] == "nvme"
    assert nvme["size_bytes"] == 512110190592
    assert nvme["children"][0]["size_bytes"] == 512107020288
    assert sata["transport"] == "sata"
    assert sata["size_bytes"] == 500107862016
    assert parsers.disks(fixture("lsblk").replace("512110190592", '"477G"'))["block_devices"][0]["size_bytes"] is None
    assert parsers.disks('{"blockdevices": [')["block_devices"] is None


def test_memory_slots():
    data = fixture("dmidecode_memory")
    array = parsers.dmi_memory(data)["arrays"][0]
    assert array["maximum_capacity_bytes"] == 32 * 1024**3
    assert array["headroom_bytes"] == 16 * 1024**3
    assert array["slots_used"] == 1
    assert array["slots"][1]["installed"] is False
    assert array["slots"][1]["speed_mt_per_s"] is None
    assert parsers.dmi_memory(data.replace("16 GB", "16 XB"))["arrays"][0]["headroom_bytes"] is None
    assert parsers.dmi_memory(data.split("Handle 0x0012")[0])["arrays"][0]["slots_used"] is None
