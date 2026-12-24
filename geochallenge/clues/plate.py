"""Licence-plate format heuristics for country narrowing.

Formats are approximate folklore-style OSINT heuristics, not legal advice:
a plate that fits a pattern is a hint, never proof.

A German plate begins with the code of the district that registered the car: `districts`
names it from data/clues/plate_region.json (a snapshot of the official table KFZ250, built by
tools/build_clue_tables.py). That is where the car is from, not where the photo was taken, and
it never enters `candidates`.
"""
import json
import os
import re
import unicodedata

from ..util import DATA_ROOT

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

# district code, gap or dash, 1-2 letters, number without a leading 0, E (electric) or H (historic)
_GERMAN = re.compile(r"([A-ZÄÖÜ]{1,3})(?:\s*-\s*|\s+)([A-Z]{1,2})\s*([1-9][0-9]{0,3})\s*([EH]?)")
GERMAN_LENGTH = 8   # the most characters of a German plate, E or H counted
_REGIONS = []


def region_table():
    """{"DE": {code: [[district, district key ARS, kind], ...]}}; {} when the file is missing."""
    if not _REGIONS:
        try:
            with open(os.path.join(DATA_ROOT, "clues", "plate_region.json"),
                      encoding="utf-8") as handle:
                table = json.load(handle)
        except (OSError, ValueError):
            table = {}
        _REGIONS.append(table if isinstance(table, dict) else {})
    return _REGIONS[0]


def german_districts(plate, codes):
    """The districts behind the code of a German plate AS WRITTEN, or None.

    ``codes`` is the German part of :func:`region_table`. The gap or dash after the first
    letters ends the code ("F AB 1234" is F). Written without one ("FAB1234") nothing says
    where the code ends, and plates of many countries are letters and digits in a row: None.
    """
    # NFC: an umlaut may come as the letter and two dots apart
    written = _GERMAN.fullmatch(unicodedata.normalize("NFC", plate or "").strip().upper())
    if not written or len("".join(written.groups())) > GERMAN_LENGTH:
        return None
    code = written.group(1)
    if not codes.get(code):
        return None
    # the note first: a long answer is cut at its end when a brain is shown it
    return {"note": "if the plate is German, the code names the district where the car was "
                    "registered, not where the photo was taken; `geocode-name \"NAME, "
                    "Germany\"` gives a district's point",
            "code": code,
            "districts": [dict(zip(("name", "ars", "kind"), row)) for row in codes[code]]}


def match(plate, regions=None):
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
    regions = region_table() if regions is None else regions
    districts = german_districts(plate, regions.get("DE") or {})
    if districts:   # never a candidate: the consensus would count a car's home as a place
        out["districts"] = districts
    return out
