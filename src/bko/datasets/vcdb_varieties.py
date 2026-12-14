"""The VERIS action and asset varieties VCDB's pinned labels enumerate, and the frame's flag fields.

`ACTION_VARIETIES` and `ASSET_VARIETIES` copy the `action.<category>.variety` and
`asset.assets.variety` enumerations of `vcdb-labels.json` at
`bko.datasets.sources_security.VCDB_COMMIT`, in the file's order; the action category `unknown`
enumerates no variety. `tests/test_ontology_veris_pinned.py` reads the pinned file and checks
that they are its enumerations. Each variety is one 0/1 flag field of the VCDB frame, named by
`action_column` or `asset_column`. ADR `research/vcdb-frame` records the fields.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Final


ACTION_VARIETIES: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "hacking": (
            "Abuse of functionality",
            "Backdoor",
            "Brute force",
            "Buffer overflow",
            "Cache poisoning",
            "Cryptanalysis",
            "CSRF",
            "Disable controls",
            "DoS",
            "Evade Defenses",
            "Exploit misconfig",
            "Exploit vuln",
            "Forced browsing",
            "Format string attack",
            "Fuzz testing",
            "Hijack",
            "HTTP request smuggling",
            "HTTP request splitting",
            "HTTP response smuggling",
            "HTTP response splitting",
            "Insecure deserialization",
            "Integer overflows",
            "LDAP injection",
            "Mail command injection",
            "AitM",
            "Null byte injection",
            "Offline cracking",
            "OS commanding",
            "Pass-the-hash",
            "Path traversal",
            "Profile host",
            "Prompt injection",
            "Reverse engineering",
            "RFI",
            "Routing detour",
            "Scan network",
            "Session fixation",
            "Session prediction",
            "Session replay",
            "Soap array abuse",
            "Special element injection",
            "SQLi",
            "SSI injection",
            "URL redirector abuse",
            "Use of stolen creds",
            "User breakout",
            "Virtual machine escape",
            "XML attribute blowup",
            "XML entity expansion",
            "XML external entities",
            "XML injection",
            "XPath injection",
            "XQuery injection",
            "XSS",
            "Other",
            "Unknown",
        ),
        "malware": (
            "Adminware",
            "Adware",
            "Backdoor",
            "Backdoor or C2",
            "Brute force",
            "C2",
            "Capture app data",
            "Capture stored data",
            "Click fraud",
            "Click fraud and cryptocurrency mining",
            "Client-side attack",
            "Cryptocurrency mining",
            "Destroy data",
            "In-memory",
            "AitM",
            "Modify data",
            "Disable controls",
            "DoS",
            "Downloader",
            "Exploit misconfig",
            "Evade Defenses",
            "Exploit vuln",
            "Export data",
            "Packet sniffer",
            "Pass-the-hash",
            "Password dumper",
            "Profile host",
            "RAM scraper",
            "Ransomware",
            "RAT",
            "Rootkit",
            "Scan network",
            "Spam",
            "Spyware/Keylogger",
            "Trojan",
            "Worm",
            "Other",
            "Unknown",
        ),
        "social": (
            "Baiting",
            "Bribery",
            "Elicitation",
            "Evade Defenses",
            "Extortion",
            "Forgery",
            "Influence",
            "Phishing",
            "Pretexting",
            "Prompt bombing",
            "Propaganda",
            "Scam",
            "Spam",
            "Other",
            "Unknown",
        ),
        "error": (
            "Capacity shortage",
            "Classification error",
            "Data entry error",
            "Disposal error",
            "Gaffe",
            "Loss",
            "Maintenance error",
            "Malfunction",
            "Misconfiguration",
            "Misdelivery",
            "Misinformation",
            "Physical accidents",
            "Programming error",
            "Publishing error",
            "Other",
            "Unknown",
        ),
        "misuse": (
            "Data mishandling",
            "Email misuse",
            "Evade Defenses",
            "Illicit content",
            "Knowledge abuse",
            "Net misuse",
            "Password or Session Sharing",
            "Possession abuse",
            "Privilege abuse",
            "Snap picture",
            "Unapproved hardware",
            "Unapproved software",
            "Unapproved workaround",
            "Other",
            "Unknown",
        ),
        "physical": (
            "Assault",
            "Bypassed controls",
            "Connection",
            "Destruction",
            "Disabled controls",
            "Evade Defenses",
            "Skimmer",
            "Snooping",
            "Surveillance",
            "Tampering",
            "Theft",
            "Wiretapping",
            "Other",
            "Unknown",
        ),
        "environmental": (
            "Deterioration",
            "Earthquake",
            "EMI",
            "ESD",
            "Fire",
            "Flood",
            "Hazmat",
            "Humidity",
            "Hurricane",
            "Ice",
            "Landslide",
            "Leak",
            "Lightning",
            "Meteorite",
            "Particulates",
            "Pathogen",
            "Power failure",
            "Temperature",
            "Tornado",
            "Tsunami",
            "Vermin",
            "Volcano",
            "Wind",
            "Other",
            "Unknown",
        ),
        "unknown": (),
    }
)
ASSET_VARIETIES: Final[tuple[str, ...]] = (
    "M - Disk drive",
    "M - Disk media",
    "M - Documents",
    "M - Flash drive",
    "M - Payment card",
    "M - Smart card",
    "M - SIM card",
    "M - Tapes",
    "M - Other",
    "M - Unknown",
    "M - Fax",
    "N - Access reader",
    "N - Broadband",
    "N - Camera",
    "N - Firewall",
    "N - IDS",
    "N - LAN",
    "N - NAS",
    "N - PBX",
    "N - PLC",
    "N - Private WAN",
    "N - Public WAN",
    "N - Remote access",
    "N - Router or switch",
    "N - RTU",
    "N - SAN",
    "N - Telephone",
    "N - VoIP adapter",
    "N - WLAN",
    "N - Other",
    "N - Unknown",
    "P - Auditor",
    "P - Call center",
    "P - Cashier",
    "P - Customer",
    "P - Developer",
    "P - End-user",
    "P - End-user or employee",
    "P - Executive",
    "P - Finance",
    "P - Former employee",
    "P - Guard",
    "P - Helpdesk",
    "P - Human resources",
    "P - Maintenance",
    "P - Manager",
    "P - Other employee",
    "P - Partner",
    "P - System admin",
    "P - Other",
    "P - Unknown",
    "S - Authentication",
    "S - Backup",
    "S - Configuration or patch management",
    "S - Code repository",
    "S - Database",
    "S - DCS",
    "S - DHCP",
    "S - Directory",
    "S - DNS",
    "S - File",
    "S - ICS",
    "S - LLM application",
    "S - Log",
    "S - Mail",
    "S - Mainframe",
    "S - Payment switch",
    "S - POS controller",
    "S - Print",
    "S - Proxy",
    "S - Secrets vault",
    "S - VM host",
    "S - Web application",
    "S - Other",
    "S - Unknown",
    "T - ATM",
    "T - Gas terminal",
    "T - Kiosk",
    "T - PED pad",
    "T - Other",
    "T - Unknown",
    "U - Auth token",
    "U - Desktop",
    "U - Desktop or laptop",
    "U - Laptop",
    "U - Media",
    "U - Mobile phone",
    "U - Peripheral",
    "U - POS terminal",
    "U - Tablet",
    "U - Telephone",
    "U - VoIP phone",
    "U - Other",
    "U - Unknown",
    "E - Telemetry",
    "E - Telematics",
    "E - Other",
    "E - Unknown",
    "Unknown",
    "Other",
)

_NOT_NAME: Final = re.compile(r"[^a-z0-9]+")


def _slug(value: str) -> str:
    """`value` lowercased, each run of other characters than letters and digits one `_`."""
    return _NOT_NAME.sub("_", value.lower()).strip("_")


def action_column(category: str, variety: str) -> str:
    """The flag field of the action variety `variety` of `category`."""
    return f"action_{category}_{_slug(variety)}"


def asset_column(variety: str) -> str:
    """The flag field of the asset variety `variety`."""
    return f"asset_{_slug(variety)}"


def flag_fields[V](pairs: Iterable[tuple[str, V]]) -> Mapping[str, V]:
    """Each `(flag field, variety)` of `pairs` as a read-only table, in their order.

    Raises:
        RuntimeError: If two varieties share a flag field's name.
    """
    held: dict[str, V] = {}
    for field, variety in pairs:
        if field in held:
            msg = f"two VERIS varieties share the flag field {field!r}"
            raise RuntimeError(msg)
        held[field] = variety
    return MappingProxyType(held)


ACTION_FLAGS: Final[Mapping[str, tuple[str, str]]] = flag_fields(
    (action_column(category, variety), (category, variety))
    for category, varieties in ACTION_VARIETIES.items()
    for variety in varieties
)
"""Each action variety's flag field and its category and variety, in enumeration order."""

ASSET_FLAGS: Final[Mapping[str, str]] = flag_fields(
    (asset_column(variety), variety) for variety in ASSET_VARIETIES
)
"""Each asset variety's flag field and its variety, in enumeration order."""
