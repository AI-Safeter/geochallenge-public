"""The seeing brain's first look: a visual inventory, the tool calls it implies, and the
``named_place`` lead a name read in the photo can give.

At t=0, before any tool output exists, a seeing brain fills a fixed list of slots (text,
driving side, plate, street furniture, scene, sun, written town names, top 3 countries).
The inventory proposes tool inputs and hypotheses; it is never evidence: no slot gives
coordinates or confirms anything. After the prelude, its facts go through the tools at no
step cost (:func:`fact_commands`, :func:`town_commands`): one ``clues-to-countries`` with the
facts the clue tables cover, ``plate`` for a plate read in full, and at most three
``geocode-name "TOWN, COUNTRY"`` for town names written in the photo.

A non-fuzzy ``geocode-name`` hit of a name read in the photo is a ``named_place_ocr`` lead
(OCR read it, 25 km) or a ``named_place_vlm`` lead (only the inventory read it, 100 km),
inside a country of the region table (:func:`named_place`). Both are LEAD-only kinds.
"""
import json
import os
import re
import shlex
import time

INVENTORY_FILE = "inventory.json"
GRADES = ("read", "partial", "guess")
SIDES = ("left", "right")
PLATE_COLOURS = ("white", "yellow", "black", "blue", "red", "green", "orange")
SCRIPTS = ("latin", "cyrillic", "greek", "arabic", "hebrew", "devanagari", "bengali",
           "tamil", "telugu", "thai", "lao", "khmer", "myanmar", "sinhala", "georgian",
           "armenian", "ethiopic", "hangul", "han", "hiragana", "katakana")
SCRIPT_ALIASES = {"chinese": "han", "hanzi": "han", "kanji": "han", "cjk": "han",
                  "korean": "hangul", "hindi": "devanagari", "nepali": "devanagari",
                  "persian": "arabic", "farsi": "arabic", "urdu": "arabic",
                  "burmese": "myanmar", "amharic": "ethiopic", "geez": "ethiopic"}
LANGUAGE_NAMES = {
    "english": "en", "spanish": "es", "portuguese": "pt", "french": "fr", "german": "de",
    "italian": "it", "dutch": "nl", "russian": "ru", "ukrainian": "uk", "belarusian": "be",
    "polish": "pl", "czech": "cs", "slovak": "sk", "hungarian": "hu", "romanian": "ro",
    "bulgarian": "bg", "serbian": "sr", "croatian": "hr", "bosnian": "bs", "slovenian": "sl",
    "macedonian": "mk", "albanian": "sq", "greek": "el", "turkish": "tr", "arabic": "ar",
    "hebrew": "he", "persian": "fa", "farsi": "fa", "hindi": "hi", "bengali": "bn",
    "thai": "th", "vietnamese": "vi", "indonesian": "id", "malay": "ms", "japanese": "ja",
    "korean": "ko", "chinese": "zh", "swedish": "sv", "norwegian": "nb", "danish": "da",
    "finnish": "fi", "estonian": "et", "latvian": "lv", "lithuanian": "lt", "georgian": "ka",
    "armenian": "hy", "mongolian": "mn", "kazakh": "kk", "filipino": "fil", "tagalog": "fil",
    "catalan": "ca", "basque": "eu", "icelandic": "is", "irish": "ga", "welsh": "cy"}
TEXT_MAX, TOWNS_MAX, COUNTRIES_MAX = 20, 8, 3
DERIVED_TOWNS_MAX = 3
PLATE_COLOUR_SET_MAX = 5   # white/black plates are the norm: they only reward table coverage
POSTCODE_SET_MAX = 10
DOMAIN_SET_MAX = 3
NAMED_PLACE_KM = {"named_place_ocr": 25.0, "named_place_vlm": 100.0}
RIVAL_IMPORTANCE = 0.5     # a same-named place this prominent elsewhere: ambiguous
HITS_MIN = 5               # geocode-name's default --limit: fewer hits hide namesakes

INVENTORY_SYSTEM = (
    "You are the eyes of a geolocation agent. Look at the attached photo and fill a visual "
    "inventory of what is actually visible, slot by slot. No tool has run yet and nothing "
    "else is known about the photo. The inventory proposes tool inputs and hypotheses; tools "
    "locate and check, so give no coordinates.")

INVENTORY_PROMPT = """Fill every slot from the photo alone. An absent or unreadable slot is "" (or [], or "unknown"); never invent text you cannot read.

SLOTS
- text: every legible piece of writing (signs, shop and street names, plates, posters, house numbers, phone numbers, web addresses), most informative first, at most 20. s = verbatim as written, in its own script, never translated, completed or corrected. script = one of SCRIPT_LIST. lang = ISO 639-1 code of its language (de, es, ru, ...) or "" if unsure. grade = read (every character certain), partial (some characters unsure) or guess (shape only).
- driving_side: v = left, right or unknown; why = the visible cue (parked or moving cars, which side of the road signs face, road markings). No cue: unknown.
- plate: a licence plate in view. colour = its background colour (one of white, yellow, black, blue, red, green, orange) or ""; format = its character pattern with A for a letter and 0 for a digit (e.g. "AA-000-AA") or ""; text = its characters exactly, or "" unless every character is certain.
- furniture: bollards, poles (utility poles, lamp posts), road_lines (centre and edge line colours and dashes), signs (shapes, colours, backs, chevrons): short descriptions, "" when not visible.
- scene: setting (urban, suburban, rural, wild), terrain, vegetation, architecture (materials, roofs, style).
- sun: where the sun or the shadows point, if visible (a weak hemisphere hint), else "".
- towns: place names actually written in the photo (town entry and destination signs, station boards, addresses), as written. Never a place you only recognise or guess.
- countries: your 3 best countries, most likely first: name in English, p = probability 0-1, why = the slots behind it (e.g. "text: cyrillic, lang ru, read; driving_side right"). other = the probability left for every other country (the three p plus other sum to 1).

RULES
- No single slot decides. Weigh written text and its language first, then driving side and plates, then street furniture, then scenery.
- A script is used in many countries and a language rarely names one country: say so in why.
- Text you cannot read is not text: grade it guess or leave it out.

REPLY WITH ONE JSON OBJECT ONLY (no prose, no code fences), these keys exactly:
{"text": [{"s": "<as written>", "script": "<script>", "lang": "<code>", "grade": "read|partial|guess"}], "driving_side": {"v": "left|right|unknown", "why": "<cue>"}, "plate": {"colour": "", "format": "", "text": ""}, "furniture": {"bollards": "", "poles": "", "road_lines": "", "signs": ""}, "scene": {"setting": "", "terrain": "", "vegetation": "", "architecture": ""}, "sun": "", "towns": [], "countries": [{"name": "<country>", "p": 0.0, "why": "<slots>"}, {"name": "<country>", "p": 0.0, "why": "<slots>"}, {"name": "<country>", "p": 0.0, "why": "<slots>"}], "other": 0.0}""".replace(
    "SCRIPT_LIST", ", ".join(SCRIPTS))

INVENTORY_KEYS = ("text", "driving_side", "plate", "furniture", "scene", "sun", "towns",
                  "countries", "other")
FURNITURE_KEYS = ("bollards", "poles", "road_lines", "signs")
SCENE_KEYS = ("setting", "terrain", "vegetation", "architecture")


def inventory_messages():
    return [{"role": "system", "content": INVENTORY_SYSTEM},
            {"role": "user", "content": INVENTORY_PROMPT}]


def _clean(value, limit):
    """A one-line string of at most ``limit`` characters ('' for None, lists, dicts)."""
    if value is None or isinstance(value, (dict, list, tuple)):
        return ""
    text = " ".join(str(value).split())
    return "".join(char for char in text if char.isprintable())[:limit]


def _probability(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(min(max(number, 0.0), 1.0), 3) if number == number else None


def _slots(value, keys, limit=160):
    value = value if isinstance(value, dict) else {}
    return {key: _clean(value.get(key), limit) for key in keys}


def normalize_inventory(obj):
    """The inventory slots of a parsed reply, whitelisted, typed and capped; None when the
    object is not an inventory (none of its keys)."""
    if not isinstance(obj, dict) or not any(key in obj for key in INVENTORY_KEYS):
        return None
    text = []
    for item in obj.get("text") if isinstance(obj.get("text"), list) else []:
        if isinstance(item, str):
            item = {"s": item}
        if not isinstance(item, dict):
            continue
        said = _clean(item.get("s") or item.get("text"), 120)
        if not said:
            continue
        grade = _clean(item.get("grade"), 10).lower()
        text.append({"s": said, "script": _clean(item.get("script"), 24).lower(),
                     "lang": _clean(item.get("lang"), 12).lower(),
                     "grade": grade if grade in GRADES else "guess"})
        if len(text) >= TEXT_MAX:
            break
    side = obj.get("driving_side")
    side = side if isinstance(side, dict) else {"v": side}
    value = _clean(side.get("v"), 10).lower()
    towns = []
    for town in obj.get("towns") if isinstance(obj.get("towns"), list) else []:
        town = _clean(town, 80)
        if town and re.search(r"[^\W\d_]", town) and town not in towns:
            towns.append(town)
    countries = []
    for item in obj.get("countries") if isinstance(obj.get("countries"), list) else []:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = _clean(item.get("name") or item.get("country"), 60)
        if name:
            countries.append({"name": name, "p": _probability(item.get("p")),
                              "why": _clean(item.get("why"), 200)})
    return {"text": text,
            "driving_side": {"v": value if value in SIDES else "unknown",
                             "why": _clean(side.get("why"), 160)},
            "plate": _slots(obj.get("plate"), ("colour", "format", "text"), 40),
            "furniture": _slots(obj.get("furniture"), FURNITURE_KEYS),
            "scene": _slots(obj.get("scene"), SCENE_KEYS),
            "sun": _clean(obj.get("sun"), 160),
            "towns": towns[:TOWNS_MAX],
            "countries": countries[:COUNTRIES_MAX],
            "other": _probability(obj.get("other"))}


def parse_inventory(text):
    """(inventory, None) from a reply, else (None, why it is not one)."""
    from .loop import _json_objects
    objects = [obj for obj in _json_objects(text or "") if isinstance(obj, dict)]
    if not objects:
        return None, "no JSON object in the reply"
    for obj in objects:
        inventory = normalize_inventory(obj)
        if inventory is not None:
            return inventory, None
    return None, "no inventory keys (text, driving_side, plate, countries, ...) in the reply"


def is_quota_error(exc):
    """A brain out of quota for hours (an ``LLMQuotaError``): the run cannot go on, so the
    inventory passes it on instead of skipping it."""
    return type(exc).__name__ == "LLMQuotaError"


def take_inventory(llm, views, out, record, step):
    """The t=0 brain call: the inventory (also written to OUT/inventory.json), or None.

    A malformed reply or a failed call is logged (``inventory_error``) and skipped; a quota
    error (:func:`is_quota_error`) propagates to the caller.
    """
    started = time.time()
    try:
        reply = llm.complete(inventory_messages(), tools=None,
                             attachments=views.attachments())
    except Exception as exc:  # LLM boundary
        if is_quota_error(exc):
            raise
        record({"step": step, "phase": "inventory_error",
                "error": f"{type(exc).__name__}: {exc}"[:600]})
        return None
    reply = reply if isinstance(reply, dict) else {"text": str(reply or "")}
    meta = {"model": reply.get("model"), "backend": reply.get("backend"),
            "seconds": round(time.time() - started, 1),
            **({"cost_usd": reply["cost_usd"]} if reply.get("cost_usd") else {}),
            **({"tools_used": reply["tools_used"]} if reply.get("tools_used") else {})}
    inventory, problem = parse_inventory(reply.get("text"))
    if inventory is None:
        record({"step": step, "phase": "inventory_error", "error": problem,
                "reply": str(reply.get("text") or "")[:600], **meta})
        return None
    with open(os.path.join(out, INVENTORY_FILE), "w", encoding="utf-8") as handle:
        json.dump({"inventory": inventory, **meta}, handle, indent=2, ensure_ascii=False)
    record({"step": step, "phase": "inventory", "inventory": inventory, **meta})
    return inventory


def inventory_lines(inventory, limit=1800):
    """The inventory for the brain's prompt (compact JSON, truncated)."""
    if not inventory:
        return []
    text = json.dumps(inventory, ensure_ascii=False, separators=(",", ":"))
    return ["YOUR VISUAL INVENTORY (your first look, before any tool ran; it proposes, it "
            "never confirms; no single slot decides):",
            text if len(text) <= limit else text[:limit] + "..."]


# ---------------------------------------------------------------- inventory -> tool calls

def _texts(inventory, grades):
    return [item["s"] for item in inventory.get("text") or [] if item.get("grade") in grades]


def _script(value):
    value = (value or "").strip().lower().replace(" script", "")
    value = SCRIPT_ALIASES.get(value, value)
    return value if value in SCRIPTS else None


def _language(value):
    value = (value or "").strip().lower()
    value = LANGUAGE_NAMES.get(value, value)
    return re.split(r"[-_]", value)[0] if re.fullmatch(r"[a-z]{2,3}([-_][a-z0-9]+)?",
                                                       value) else None


PHONE = re.compile(r"(?:^|(?<=[\s:(]))(?:\+|00)\s?(\d[\d\s\-./()]{5,}\d)")
URL = re.compile(r"(?i)(?:https?://|\bwww\.)([a-z0-9-]+(?:\.[a-z0-9-]+)+)")
EMAIL = re.compile(r"(?i)\b[\w.+-]+@([a-z0-9-]+(?:\.[a-z0-9-]+)+)")


def _phones(text):
    out = []
    for match in PHONE.finditer(text):
        digits = re.sub(r"\D", "", match.group(1))
        if 7 <= len(digits) <= 15:
            out.append("+" + digits[:12])
    return out


def _domains(text):
    hosts = [match.group(1) for match in URL.finditer(text)]
    hosts += [match.group(1) for match in EMAIL.finditer(text)]
    return [("www." + host if not host.lower().startswith("www.") else host).lower()
            for host in hosts]


def _postcodes(text):
    """Postcode-shaped chunks (one or two words) with a letter or a dash besides digits: a
    bare number is as often a house number, a price or a year."""
    words = [word.strip(",;:()[]") for word in text.upper().split()]
    chunks = words + [f"{first} {second}" for first, second in zip(words, words[1:])]
    return [chunk for chunk in chunks if 4 <= len(chunk) <= 10 and re.search(r"\d", chunk)
            and (re.search(r"[A-Z]", chunk) or re.search(r"\d-\d", chunk))]


def _plate_colour(value):
    words = re.findall(r"[a-z]+", (value or "").lower())
    colours = [word for word in words if word in PLATE_COLOURS]
    return colours[-1] if colours else None  # "black on yellow": the background is last


def inventory_facts(inventory):
    """``clues-to-countries`` facts the inventory supports, each checked against its table:
    script and language of the text read (script also from partial reads), the driving
    side with a visible cue, a distinctive plate colour, the plate's pattern, and phone
    (+NN/00NN), web/e-mail domain and postcode hits in text graded read."""
    from ..clues.countries import country_set
    facts = []

    def add(kind, value, most=None):
        if not value or str(value).startswith("-") or f"{kind}={value}" in facts:
            return
        codes, _note = country_set(kind, value)
        if codes and (most is None or len(codes) <= most):
            facts.append(f"{kind}={value}")

    for item in inventory.get("text") or []:
        if item.get("grade") in ("read", "partial"):
            add("script", _script(item.get("script")))
        if item.get("grade") == "read":
            add("language", _language(item.get("lang")))
    side = inventory.get("driving_side") or {}
    if side.get("v") in SIDES and side.get("why"):
        add("driving_side", side["v"])
    plate = inventory.get("plate") or {}
    add("plate_colour", _plate_colour(plate.get("colour")), PLATE_COLOUR_SET_MAX)
    pattern = plate.get("format") or ""
    add("plate_format", _clean(plate.get("text"), 16) if _plate_text(plate) else
        pattern if re.fullmatch(r"[A0][A0 \-]{2,14}[A0]", pattern) else None)
    for said in _texts(inventory, ("read",)):
        for phone in _phones(said):
            add("phone", phone)
        for host in _domains(said):
            add("domain", host, DOMAIN_SET_MAX)
        for code in _postcodes(said):
            add("postcode", code, POSTCODE_SET_MAX)
    return facts


def _plate_text(plate):
    text = _clean((plate or {}).get("text"), 16)
    return text if len(re.sub(r"[^0-9A-Za-z]", "", text)) >= 4 else None


def fact_commands(inventory):
    """The fact-level tool calls of an inventory: one clues-to-countries, and plate."""
    if not inventory:
        return []
    commands = []
    facts = inventory_facts(inventory)
    if facts:
        tokens = ["clues-to-countries"]
        for fact in facts:
            tokens += ["--fact", fact]
        commands.append(shlex.join(tokens))
    plate = _plate_text(inventory.get("plate"))
    if plate and not plate.startswith("-"):
        commands.append(shlex.join(["plate", plate]))
    return commands


def _words(text):
    """Accent-free, case-folded words: 'Žďumbál nad Kvákavou' -> ['zdumbal', 'nad',
    'kvakavou']."""
    from ..util import fold
    return re.findall(r"[^\W_]+", fold(text))


def _read_in(name, texts):
    words = set(_words(name))
    return bool(words) and any(words <= set(_words(text)) for text in texts or [])


def town_commands(inventory, country=None, ocr_texts=()):
    """At most three ``geocode-name "TOWN, COUNTRY"`` for town names written in the photo
    (towns OCR also read first); a town the inventory itself graded a guess is left out."""
    if not inventory:
        return []
    guessed = {" ".join(_words(item["s"])) for item in inventory.get("text") or []
               if item.get("grade") == "guess"}
    sure = {" ".join(_words(item["s"])) for item in inventory.get("text") or []
            if item.get("grade") != "guess"}
    towns, seen = [], set()
    for town in inventory.get("towns") or []:
        key = " ".join(_words(town))
        if not key or key in seen or not re.search(r"[^\W\d_]{3,}", key) \
                or (key in guessed and key not in sure) or town.startswith("-"):
            continue
        seen.add(key)
        towns.append(town)
    towns.sort(key=lambda town: not _read_in(town, ocr_texts))  # stable: OCR-read first
    return [shlex.join(["geocode-name", f"{town}, {country}" if country else town])
            for town in towns[:DERIVED_TOWNS_MAX]]


# ---------------------------------------------------------------- named_place leads

def ocr_texts(result):
    """The texts one OCR result read (its items)."""
    from .region import unwrap
    data = unwrap(result)
    if not isinstance(data, dict):
        return []
    texts = [item.get("text") for item in data.get("items") or [] if isinstance(item, dict)]
    texts += list(data.get("lines") or []) if not texts else []
    return [text for text in texts if isinstance(text, str) and text.strip()]


def inventory_texts(inventory):
    """What the inventory read: its text graded read or partial. The towns slot carries no
    grade, so a town counts only inside one of those items (a word-subset match finds it
    there); a town graded a guess, or in no text item at all, was not read."""
    if not inventory:
        return []
    return _texts(inventory, ("read", "partial"))


def _hit_name(hit):
    """A hit's own name: Photon's name, else the first part of the label (the first two
    when the first is a house number)."""
    if hit.get("name"):
        return str(hit["name"])
    parts = [part.strip() for part in str(hit.get("label") or "").split(",") if part.strip()]
    if len(parts) > 1 and parts[0].replace(" ", "").isdigit():
        return f"{parts[0]} {parts[1]}"
    return parts[0] if parts else ""


def _fuzzy(hit, name):
    """A Photon hit is fuzzy when its name differs from the NAME read (Photon judged it
    against the whole query, which for "TOWN, COUNTRY" always differs); other hits keep
    their own flag."""
    if hit.get("source") == "photon" and hit.get("name"):
        from ..providers.photon import is_fuzzy
        return is_fuzzy(name, hit["name"])
    return bool(hit.get("fuzzy"))


def _hit_country(hit):
    from .region import canon_country, site_country
    if hit.get("country"):
        return canon_country(hit["country"])
    return site_country({"label": hit.get("label"), "lat": hit.get("lat"),
                         "lon": hit.get("lon")})


def _query(tokens):
    """(query, limit) of a geocode-name command, read by the CLI's own parser (so
    ``--limit=1`` and ``--lim 1`` count); (None, None) when it does not parse."""
    import contextlib
    import io
    from ..cli import build_parser
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            args = build_parser().parse_args(tokens)
    except SystemExit:
        return None, None
    return getattr(args, "query", None), getattr(args, "limit", None)


def named_place(command, result, read, countries):
    """(named_place record, None) for a geocode-name result, (None, why) when a name read in
    the photo still gives no lead, (None, None) when nobody read the name.

    ``read`` = {"ocr": [texts OCR read on the query photo], "vlm": [texts the inventory
    read, :func:`inventory_texts`]}; ``countries`` = the countries of the region table.
    The queried name (its part before the first comma) must be read in the photo: by
    OCR -> ``named_place_ocr``
    (25 km), else by the inventory only -> ``named_place_vlm`` (100 km). Its hit must be
    non-fuzzy, carry that name, lie in a country of the table, and have no same-named,
    nearly as prominent rival farther than the radius among the hits (a ``--limit`` below
    HITS_MIN could hide one: no record). A LEAD, never a confirmation.
    """
    from ..util import haversine_km
    from .region import canon_country, unwrap
    try:
        tokens = shlex.split(command or "")
    except ValueError:
        return None, None
    query, limit = _query(tokens) if tokens[:1] == ["geocode-name"] else (None, None)
    name = (query or "").split(",")[0].strip()
    if not re.search(r"[^\W\d_]{3,}", name):
        return None, None
    read = read or {}
    kind = ("named_place_ocr" if _read_in(name, read.get("ocr")) else
            "named_place_vlm" if _read_in(name, read.get("vlm")) else None)
    if kind is None:
        return None, None  # a name nobody read in the photo: an ordinary geocode
    if isinstance(limit, int) and limit < HITS_MIN:
        return None, (f"geocode-name --limit {limit}: too few hits to rule out a same-named "
                      f"place; run it without --limit (default {HITS_MIN})")
    data = unwrap(result)
    if isinstance(data, dict) and data.get("warning"):  # its namesakes were never listed
        return None, f"'{name}' was read in the photo, but {data['warning']}"
    hits = [hit for hit in (data.get("hits") if isinstance(data, dict) else None) or []
            if isinstance(hit, dict)]
    words = set(_words(name))
    named = [hit for hit in hits if not _fuzzy(hit, name)
             and words <= set(_words(_hit_name(hit)))
             and isinstance(hit.get("lat"), (int, float))
             and isinstance(hit.get("lon"), (int, float))]
    if not named:
        return None, (f"geocode-name '{name}' (read in the photo) has no non-fuzzy hit of that "
                      "name" if hits else None)
    table = {str(canon_country(country) or country).lower() for country in countries or []}
    inside = [(hit, country) for hit, country in ((hit, _hit_country(hit)) for hit in named)
              if country and country.lower() in table]
    if not inside:
        found = ", ".join(sorted({str(_hit_country(hit)) for hit in named}))
        return None, (f"'{name}' geocodes only outside the region table's countries "
                      f"({found})")
    (hit, country), radius = inside[0], NAMED_PLACE_KM[kind]
    weight = hit.get("importance")
    for other, _country in inside[1:]:
        distance = haversine_km(hit["lat"], hit["lon"], other["lat"], other["lon"])
        prominent = (not isinstance(weight, (int, float)) or not isinstance(
            other.get("importance"), (int, float))
            or other["importance"] >= RIVAL_IMPORTANCE * weight)
        if distance > radius and prominent:
            return None, (f"ambiguous: '{name}' also names {str(other.get('label'))[:80]} "
                          f"{distance:.0f} km away")
    reader = "OCR" if kind == "named_place_ocr" else "the vision model only (no OCR)"
    return {"kind": kind, "place": _hit_name(hit), "lat": hit["lat"], "lon": hit["lon"],
            "country": country, "name_read": name, "radius_km": radius,
            "detail": (f"geocode-name: '{name}', read in the photo by {reader}, geocodes "
                       f"(non-fuzzy, {hit.get('source')}) to {str(hit.get('label'))[:90]} in "
                       f"{country}; a lead within {radius:g} km, not a confirmation: a "
                       "written name often names another place (a destination, a "
                       "chain), and nothing checked the scene there")}, None
