"""Licence-plate format heuristics for country narrowing.

Formats are approximate folklore-style OSINT heuristics, not legal advice:
a plate that fits a pattern is a hint, never proof.
"""
import re

FORMATS = [
    {"country": "Colombia", "code": "CO", "pattern": r"^[A-Z]{3}\d{3}$",
     "notes": "private cars carry yellow plates"},
    {"country": "Peru", "code": "PE", "pattern": r"^([A-Z0-9]{3}\d{3}|[A-Z]{2}\d{4})$",
     "notes": "white plates; since 1995 3 letters + 3 numbers or 2 letters + 4 numbers"},
    {"country": "Ecuador", "code": "EC", "pattern": r"^[A-Z]{3}\d{3,4}$",
     "notes": "older ABC-123 white plates; newer ABC-1234 with province letter"},
    {"country": "Bolivia", "code": "BO", "pattern": r"^([A-Z]{3}\d{3,4}|\d{3,4}[A-Z]{3})$",
     "notes": "3 letters + 3-4 digits, usually digits first (261 BSK)"},
    {"country": "Chile", "code": "CL", "pattern": r"^([A-Z]{2}\d{4}|[A-Z]{4}\d{2})$",
     "notes": "old AB-1234, new BBBB-12"},
    {"country": "Argentina", "code": "AR", "pattern": r"^[A-Z]{2}\d{3}[A-Z]{2}$",
     "notes": "Mercosur format AB 123 CD"},
    {"country": "Brazil", "code": "BR", "pattern": r"^[A-Z]{3}\d[A-Z]\d{2}$",
     "notes": "Mercosur format ABC1D23"},
    {"country": "Paraguay", "code": "PY", "pattern": r"^[A-Z]{3}\d{3,4}$",
     "notes": "3 letters + 3-4 digits"},
    {"country": "Uruguay", "code": "UY", "pattern": r"^[A-Z]{3}\d{4}$",
     "notes": "ABC 1234"},
]


def match(plate):
    normalized = re.sub(r"[^A-Z0-9]", "", plate.upper())
    candidates = []
    for fmt in FORMATS:
        if re.match(fmt["pattern"], normalized):
            candidates.append({"country": fmt["country"], "code": fmt["code"],
                               "notes": fmt["notes"]})
    out = {"plate": plate, "normalized": normalized,
           "candidates": candidates,
           "covers": "`candidates`: only " + ", ".join(fmt["country"] for fmt in FORMATS)
                     + ": a plate of any other country can fit these formats too",
           "disclaimer": "format heuristics only: confirm with other clues"}
    if not candidates:
        out["note"] = "none of the formats behind `candidates` fits"
    return out
