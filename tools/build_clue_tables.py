"""Snapshot the open clue sources into small JSON tables under data/clues/.

Every source is fetched once (polite: 1 request per second, generic
User-Agent) and cached in .cache/clue_sources; the tables are pure data and
the licences/source URLs are written to data/clues/SOURCES.md.

Run: python tools/build_clue_tables.py [table ...]
     python tools/build_clue_tables.py plate_region=kfz250.utm32s.csv.zip   (a file you have)
"""
import collections
import fractions
import csv
import io
import json
import math
import os
import re
import sys
import time
import unicodedata
import urllib.request
import zipfile
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "clues")
CACHE = os.path.join(ROOT, ".cache", "clue_sources")
PYLIB = os.path.join(ROOT, ".cache", "pylib")
UA = "geochallenge/0.1 (OSINT geolocation framework)"
os.makedirs(DATA, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)
if PYLIB not in sys.path:
    sys.path.insert(0, PYLIB)

_last = [0.0]
SOURCES = {}


def fetch(url, name=None, min_interval=1.0):
    """Cached GET with one request per second and a generic User-Agent."""
    key = name or re.sub(r"[^A-Za-z0-9._-]+", "_", url)[-180:]
    path = os.path.join(CACHE, key)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as handle:
            return handle.read()
    wait = min_interval - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=60) as response:
        raw = response.read()
    _last[0] = time.time()
    with open(path, "wb") as handle:
        handle.write(raw)
    return raw


def write(name, obj, source=None, licence=None):
    path = os.path.join(DATA, name)
    with open(path, "w") as handle:
        json.dump(obj, handle, ensure_ascii=False, separators=(",", ":"))
    print(f"{name}: {os.path.getsize(path)} bytes", flush=True)
    if source:
        SOURCES[name] = {"source": source, "licence": licence or "see source"}


def country_codes():
    with open(os.path.join(ROOT, "data", "clues", "country_names.json")) as handle:
        names = json.load(handle)
    return {name: code for name, code in names.items()}


def territory_languages():
    """country code -> [(language, percent, official)] from Babel/CLDR."""
    from babel.core import get_global
    rows = get_global("territory_languages") or {}
    out = {}
    for territory, languages in rows.items():
        out[territory] = [(language, data.get("population_percent", 0),
                           bool(data.get("official_status")))
                          for language, data in languages.items()
                          if data.get("official_status")
                          or (data.get("population_percent") or 0) >= 5]
    return out


def language_countries():
    out = {}
    for territory, languages in territory_languages().items():
        for language, _percent, _official in languages:
            out.setdefault(language, set()).add(territory)
    return {language: sorted(codes) for language, codes in sorted(out.items())}


# --------------------------------------------------------------------------
# tables

def build_phone():
    import phonenumbers
    codes = {}
    for calling_code, regions in phonenumbers.COUNTRY_CODE_TO_REGION_CODE.items():
        codes[f"+{calling_code}"] = sorted(regions)
    write("phone.json", {"calling_codes": codes},
          "python phonenumbers (port of google/libphonenumber)", "Apache-2.0")


# locales with an alphabetic script worth reading; more is better but each one
# is a small file
LOCALES = [
    "uk", "ru", "be", "bg", "sr", "mk", "kk", "ky", "mn", "tg", "ba", "tt", "uz",
    "ar", "fa", "ur", "ps", "hi", "ne", "mr", "th", "ko", "el", "he", "ka", "hy",
    "es", "pt", "fr", "de", "it", "nl", "pl", "tr", "vi", "id", "ms", "sv", "no",
    "da", "fi", "is", "cs", "sk", "hu", "ro", "hr", "sl", "lt", "lv", "et", "sq",
    "az", "ca", "gl", "eu", "cy", "ga", "sw", "zu", "af", "qu", "ay", "ja", "zh",
    "bn", "ta", "te", "am", "my", "km", "lo", "si",
]
CLDR_URL = ("https://raw.githubusercontent.com/unicode-org/cldr-json/main/"
            "cldr-json/cldr-misc-full/main/{locale}/characters.json")


def _exemplar(locale):
    data = json.loads(fetch(CLDR_URL.format(locale=locale),
                            name=f"cldr_{locale}_characters.json"))
    main = data.get("main", {}).get(locale, {})
    raw = (main.get("characters") or {}).get("exemplarCharacters") or ""
    letters = []
    for token in re.findall(r"\{([^}]+)\}|(\S)", raw):
        piece = token[0] or token[1]
        for char in piece:
            if char.isalpha() and len(char) == 1:
                letters.append(char)
    return letters


def _script(char):
    name = unicodedata.name(char, "")
    if not name:
        return "unknown"
    first = name.split(" ")[0]
    return "han" if (first == "CJK" or "IDEOGRAPH" in name) else first.lower()


def build_letters():
    languages = language_countries()
    letter_table, script_table = {}, {}
    for locale in LOCALES:
        try:
            letters = _exemplar(locale)
        except Exception as exc:
            print("cldr", locale, "failed:", exc, flush=True)
            continue
        codes = languages.get(locale, [])
        for char in set(letters):
            entry = letter_table.setdefault(char, {"languages": [], "countries": []})
            if locale not in entry["languages"]:
                entry["languages"].append(locale)
            entry["countries"] = sorted(set(entry["countries"]) | set(codes))
            script = _script(char)
            script_table.setdefault(script, set()).update(codes)
    write("letter.json", letter_table,
          "Unicode CLDR exemplar characters (cldr-json)", "Unicode License V3")
    write("script.json", {key: sorted(value) for key, value in script_table.items()},
          "Unicode CLDR exemplars + Babel territory languages", "Unicode License V3")


def build_language():
    write("language.json", language_countries(),
          "Babel/CLDR territory_languages", "Unicode License V3")


PSL_URL = "https://publicsuffix.org/list/public_suffix_list.dat"
TLD_URL = "https://data.iana.org/TLD/tlds-alpha-by-domain.txt"


def build_domain():
    codes = country_codes()
    alpha2 = {code for code in codes.values()}
    text = fetch(PSL_URL, name="public_suffix_list.dat").decode("utf-8", "replace")
    domains = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        suffix = line.split()[0].lstrip("!")
        if suffix.startswith("*."):
            suffix = suffix[2:]
        last = suffix.rsplit(".", 1)[-1].upper()
        if last == "UK":
            last = "GB"
        if last in alpha2:
            domains.setdefault(suffix, set()).add(last)
    tlds = fetch(TLD_URL, name="iana_tlds.txt").decode("utf-8", "replace")
    known = {line.strip().upper() for line in tlds.splitlines()
             if line.strip() and not line.startswith("#")}
    domains = {suffix: sorted(value) for suffix, value in domains.items()
               if suffix.rsplit(".", 1)[-1].upper() in known
               or suffix.rsplit(".", 1)[-1].upper() == "UK"}
    write("domain.json", domains, "Public Suffix List + IANA TLD list", "MPL-2.0")


LIBPOSTAL_URL = ("https://raw.githubusercontent.com/openvenues/libpostal/master/"
                 "resources/dictionaries/{language}/street_types.txt")
STREET_LANGS = ["es", "fr", "pt", "it", "de", "nl", "pl", "id", "ms", "tr", "vi",
                "th", "ru", "uk", "ar", "hi", "sv", "da", "no", "fi", "cs", "sk",
                "hu", "ro", "hr", "sl", "lt", "lv", "et", "sq", "az", "ca", "eu",
                "gl", "cy", "ga", "sw", "zu", "af", "qu", "ay", "ja", "zh", "ko",
                "el", "he", "ka", "hy", "fa", "ur", "bn", "ta", "te", "my", "km",
                "lo", "si", "mn", "kk", "uz"]


def build_street_words():
    languages = language_countries()
    words = {}
    for language in STREET_LANGS:
        try:
            text = fetch(LIBPOSTAL_URL.format(language=language),
                         name=f"libpostal_{language}_street_types.txt").decode(
                             "utf-8", "replace")
        except Exception as exc:
            print("libpostal", language, "failed:", exc, flush=True)
            continue
        codes = languages.get(language, [])
        for line in text.splitlines():
            for word in line.split("|"):
                word = word.strip().lower()
                if len(word) < 3 or not word.isalpha():
                    continue
                entry = words.setdefault(word, {"languages": [], "countries": []})
                if language not in entry["languages"]:
                    entry["languages"].append(language)
                entry["countries"] = sorted(set(entry["countries"]) | set(codes))
    write("street_word.json", words, "libpostal street_types dictionaries", "MIT")


NSI_URL = ("https://raw.githubusercontent.com/osmlab/name-suggestion-index/main/"
           "data/brands/{category}/{file}.json")
NSI_CATEGORIES = [("shop", "supermarket"), ("shop", "convenience"),
                  ("shop", "bakery"), ("shop", "pharmacy"), ("amenity", "bank"),
                  ("amenity", "fuel"), ("shop", "car_repair")]


def build_brands():
    brands = {}
    codes = country_codes()
    alpha2 = set(codes.values())
    for category, name in NSI_CATEGORIES:
        try:
            data = json.loads(fetch(NSI_URL.format(category=category, file=name),
                                    name=f"nsi_{category}_{name}.json"))
        except Exception as exc:
            print("nsi", name, "failed:", exc, flush=True)
            continue
        for brand in data.get("items") or data.get("brands") or []:
            label = (brand.get("displayName")
                     or (brand.get("tags") or {}).get("brand") or "").strip().lower()
            include = ((brand.get("locationSet") or {}).get("include") or [])
            flat = []
            for code in include:
                if isinstance(code, str):
                    flat.append(code)
                elif isinstance(code, list):
                    flat.extend(part for part in code if isinstance(part, str))
            planned = [code.upper() for code in flat
                       if len(code) == 2 and code.upper() in alpha2]
            if label and planned:
                brands[label] = sorted(set(brands.get(label, [])) | set(planned))
    write("brand.json", brands, "Name Suggestion Index category files", "BSD-3-Clause")


PLATE_URL = ("https://en.wikipedia.org/w/index.php?title=Vehicle_registration_"
             "plates_of_{name}&action=raw")


def build_plates():
    codes = country_codes()
    names = ["United Kingdom", "Netherlands", "France", "Germany", "Spain",
             "Italy", "Portugal", "Belgium", "Switzerland", "Austria", "Poland",
             "Czechia", "Slovakia", "Hungary", "Romania", "Bulgaria", "Greece",
             "Sweden", "Norway", "Denmark", "Finland", "Ireland", "Iceland",
             "Ukraine", "Russia", "Turkey", "Brazil", "Argentina", "Chile", "Peru",
             "Colombia", "Mexico", "United States", "Canada", "India", "Japan",
             "South Korea", "Indonesia", "Malaysia", "Thailand", "Vietnam",
             "Australia", "New Zealand", "South Africa", "Kenya", "Morocco"]
    plates = {}
    aliases = {"Czechia": ["Czech Republic", "Czechia"],
               "United States": ["United States", "United States of America"]}
    for name in names:
        text = ""
        for alias in aliases.get(name, [name]):
            title = alias.replace(" ", "_")
            try:
                text = fetch(PLATE_URL.format(name=title),
                             name=f"wiki_plate_{title}.txt").decode("utf-8", "replace")
            except Exception as exc:
                print("plate page", alias, "failed:", exc, flush=True)
                continue
            for _ in range(2):  # follow wiki redirects (#REDIRECT [[target]])
                redirect = re.match(r"\s*#REDIRECT\s*\[\[([^\]]+)\]\]", text, re.I)
                if not redirect:
                    break
                target = redirect.group(1).replace(" ", "_")
                try:
                    text = fetch("https://en.wikipedia.org/w/index.php?title="
                                 + urllib.parse.quote(target) + "&action=raw",
                                 name=f"wiki_plate_{target}.txt").decode("utf-8", "replace")
                except Exception as exc:
                    print("plate redirect", target, "failed:", exc, flush=True)
                    text = ""
                    break
            if "{{" in text:
                break
        fields = {}
        for key in ("colour front", "colour rear", "serial_format", "countrycode"):
            found = re.search(r"\|\s*%s\s*=\s*([^\n|]+)" % re.escape(key), text)
            if found:
                fields[key.replace(" ", "_")] = found.group(1).strip()
        code = codes.get(name)
        if code and fields:
            plates[code] = fields
    write("plate.json", plates,
          "Wikipedia vehicle registration plate infoboxes", "CC BY-SA 4.0")


def build_postcode():
    import i18naddress
    folder = os.path.join(os.path.dirname(i18naddress.__file__), "data")
    table = {}
    if os.path.isdir(folder):
        for filename in sorted(os.listdir(folder)):
            if not filename.endswith(".json"):
                continue
            code = filename[:-5].upper()
            try:
                with open(os.path.join(folder, filename)) as handle:
                    data = json.load(handle)
            except (OSError, ValueError):
                continue
            if code in data and isinstance(data[code], dict):
                data = data[code]  # the files nest {CC: {...}}
            if data.get("zip"):
                table[code] = {"regex": data["zip"],
                               "examples": (data.get("zipex") or "").split(",")[:5]}
    write("postcode.json", table, "google-i18n-address data (Google address data)",
          "BSD-3-Clause code; data from Google's address service")


AMERICANA_URL = ("https://raw.githubusercontent.com/osm-americana/openstreetmap-"
                 "americana/main/src/js/shield_defs.js")


def build_road_refs():
    text = fetch(AMERICANA_URL, name="americana_shield_defs.js").decode("utf-8", "replace")
    networks = {}
    for match in re.finditer(r'shields\["([^"]+)"\]', text):
        network = match.group(1)
        prefix = network.split(":")[0].upper()
        if len(prefix) == 2 and prefix.isalpha():
            networks.setdefault(prefix, set()).add(network)
    write("road_ref.json", {key: sorted(value) for key, value in networks.items()},
          "OSM Americana shield definitions", "CC0-1.0")


def build_currency():
    from babel.core import get_global
    from babel.numbers import get_currency_symbol
    languages = territory_languages()
    symbols = {}
    for territory, rows in (get_global("territory_currencies") or {}).items():
        current = [row for row in rows if row[-1] and row[2] is None]
        if not current:
            continue
        currency = current[-1][0]
        first = (languages.get(territory) or [(None, 0, False)])[0][0]
        symbol = None
        for lang in [first, "en"]:
            if not lang:
                continue
            try:
                candidate = get_currency_symbol(currency, lang)
            except Exception:
                continue
            if candidate and candidate != currency:
                symbol = candidate
                break
        for label in {symbol, currency} - {None}:
            symbols.setdefault(label, set()).add(territory)
    write("currency_symbol.json", {key: sorted(value) for key, value in symbols.items()},
          "Babel/CLDR currency data", "Unicode License V3")


def build_guidebook():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("g-luo/geolocation-via-guidebook-grounding",
                           "dataset/guidebook.json",
                           cache_dir=os.path.join(ROOT, ".cache", "hub"))
    with open(path) as handle:
        data = json.load(handle)
    rows = []
    for entry in data if isinstance(data, list) else data.get("clues", []):
        text = entry.get("text") or entry.get("clue")
        countries = entry.get("countries") or entry.get("geoparsed_countries") or []
        if text:
            rows.append({"text": text, "countries": countries})
    write("guidebook.json", rows,
          "g-luo geolocation_via_guidebook_grounding", "Apache-2.0 (HF repo)")


IMAGE_CLUE_URL = ("https://datasets-server.huggingface.co/rows?dataset=Ericzz/image_clue"
                  "&config=default&split={split}&offset={offset}&length=100")


def build_image_clue():
    """Ericzz/image_clue captions (Apache-2.0 on HF): current per-country GeoGuessr tips
    (poles, line colours, plates, signs, vegetation). Only the captions are kept; the
    dataset viewer pages them, so the 560 MB of images are never downloaded."""
    rows = []
    for split, total in (("train", 1704), ("test", 426)):
        for offset in range(0, total, 100):
            data = json.loads(fetch(IMAGE_CLUE_URL.format(split=split, offset=offset),
                                    name=f"image_clue_{split}_{offset}.json"))
            for item in data.get("rows") or []:
                caption = ((item.get("row") or {}).get("caption") or "").strip()
                if caption:
                    rows.append({"text": caption, "countries": []})
    seen, unique = set(), []
    for row in rows:
        if row["text"] not in seen:
            seen.add(row["text"])
            unique.append(row)
    write("image_clue.json", unique, "Ericzz/image_clue (Hugging Face)", "Apache-2.0 (HF repo)")


TRAFFIC_URL = ("https://en.wikipedia.org/w/index.php?title=Left-_and_right-hand_"
               "traffic&action=raw")


def build_driving_side():
    text = fetch(TRAFFIC_URL, name="wiki_traffic.txt").decode("utf-8", "replace")
    codes = country_codes()
    sides = {"left": set(), "right": set()}
    current = None
    for line in text.splitlines():
        found = re.search(r"\{\{[Ff]lagcountry\|([^}|]+)", line)
        if found:
            current = found.group(1).strip()
            continue
        if not current:
            continue
        if re.search(r"\|\s*LHT", line):
            sides["left"].add(current)
            current = None
        elif re.search(r"\|\s*RHT", line):
            sides["right"].add(current)
            current = None
    table = {side: sorted({codes[name] for name in names if name in codes})
             for side, names in sides.items()}
    write("driving_side.json", table,
          "Wikipedia Left- and right-hand traffic table", "CC BY-SA 4.0")


MLEDOZE_URL = "https://raw.githubusercontent.com/mledoze/countries/master/countries.json"


def build_demonyms():
    rows = json.loads(fetch(MLEDOZE_URL, name="mledoze_countries.json"))
    table = {}
    for row in rows:
        code = (row.get("cca2") or "").upper()
        demonyms = ((row.get("demonyms") or {}).get("eng") or {})
        for form in {demonyms.get("m"), demonyms.get("f")}:
            if form and code:
                table.setdefault(form.lower(), set()).add(code)
    write("demonyms.json", {key: sorted(value) for key, value in table.items()},
          "mledoze/countries demonyms", "ODbL-1.0")


# Germany's federal mapping agency withdraws the product on 31.03.2027: data/clues keeps the
# snapshot, and a build without a file of your own fails from then on (the snapshot stays)
KFZ250_URL = ("https://daten.gdz.bkg.bund.de/produkte/sonstige/kfz250/aktuell/"
              "kfz250.utm32s.csv.zip")
KFZ250_LICENCE = ("Datenlizenz Deutschland - Namensnennung - Version 2.0 "
                  "(http://www.govdata.de/dl-de/by-2-0), credit in NOTICE")


ZIP_MEMBER_MAX = 5_000_000  # bytes a file of the zip may unpack to: the table is 100 kB


def _zip_member(archive, basename):
    names = [name for name in archive.namelist()
             if os.path.basename(name).lower() == basename.lower()]
    if len(names) != 1:
        raise ValueError(f"{basename}: {len(names)} files of that name in the zip")
    if archive.getinfo(names[0]).file_size > ZIP_MEMBER_MAX:
        raise ValueError(f"{basename}: too large to be the table")
    return archive.read(names[0])


def plate_region_table(raw, least=700):
    """(code -> [[district, district key ARS, kind], ...], state date) from the bytes of
    the KFZ250 zip. No coordinates: `geocode-name` gives the point at run time. Anything
    that is not the whole table (a column missing, fewer than ``least`` codes) is a ValueError,
    so that a bad download never replaces the snapshot."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"not the KFZ250 zip: {exc}") from None
    with archive:
        rows = list(csv.DictReader(io.StringIO(
            _zip_member(archive, "KFZ250.csv").decode("utf-8-sig")), delimiter=";"))
        state = re.search(r"KFZ-Kennzeichen\s+(\d\d\.\d\d\.\d{4})",
                          _zip_member(archive, "aktualitaet.txt").decode("utf-8-sig"))
    if not state:
        raise ValueError("aktualitaet.txt: no state date of the KFZ-Kennzeichen")
    table = {}
    for number, row in enumerate(rows, 2):
        missing = [key for key in ("NAME", "ARS", "OBA", "KFZ") if not (row.get(key) or "").strip()]
        if missing:
            raise ValueError(f"KFZ250.csv line {number}: no {', '.join(missing)}"
                             f" ({row.get('KFZ') or row.get('NAME') or 'empty'})")
        kind = re.search(r"\(([^)]+)\)", row["OBA"])   # "AX_KreisRegion (Landkreis)"
        kind = kind.group(1) if kind else row["OBA"].strip().removeprefix("AX_")
        for code in row["KFZ"].split():
            if not re.fullmatch(r"[A-ZÄÖÜ]{1,3}", code):
                raise ValueError(f"KFZ250.csv line {number}: {code!r} is no plate code")
            table.setdefault(code, []).append([row["NAME"].strip(), row["ARS"].strip(), kind])
    if len(table) < least:
        raise ValueError(f"KFZ250.csv: {len(table)} codes, at least {least} expected")
    return {code: sorted(table[code]) for code in sorted(table)}, state.group(1)


def plate_region_text(regions):
    """One code a line, so that a later state of the table shows as a readable diff."""
    countries = []
    for country, codes in regions.items():
        lines = [f"{json.dumps(code, ensure_ascii=False)}: "
                 f"{json.dumps(rows, ensure_ascii=False)}" for code, rows in codes.items()]
        countries.append(json.dumps(country) + ": {\n" + ",\n".join(lines) + "\n}")
    return "{" + ", ".join(countries) + "}\n"


GEONAMES_POSTCODES_URL = "https://download.geonames.org/export/zip/allCountries.zip"
POSTCODE_FILE_MAX = 400_000_000  # bytes the postcode file may unpack to (144 MB in 2026)
# as in `geochallenge.clues.countries` (a test holds the two together)
POSTCODE_FRONT = {"LV": "LV"}
# what only the list writes in front of a code: the country's own format has none
LISTED_FRONT = {"AZ": "AZ", "HT": "HT", "MD": "MD", "LU": "L"}
POSTCODE_FIRST_PART = {"GB": 0, "CA": 3, "IE": 3, "MT": 3, "NL": 3}
POSTCODE_LISTED = dict.fromkeys(("US", "PR", "GU", "VI", "AS", "MP", "MH", "FM", "PW"),
                                r"(\d{5})\d{4}")


def postcode_key(code, written):
    """As `geochallenge.clues.countries.postcode_key`."""
    text = "".join(str(unicodedata.decimal(char)) if char.isdecimal() else char
                   for char in str(written or ""))
    text = re.sub(r"[\s-]+", "", text).upper()
    if text.startswith(POSTCODE_FRONT.get(code, "\0")):
        text = text[len(POSTCODE_FRONT[code]):]
    longer = re.fullmatch(POSTCODE_LISTED.get(code, "(?!)"), text)
    if longer:
        text = longer.group(1)
    if code in POSTCODE_FIRST_PART:
        return text[:POSTCODE_FIRST_PART[code] or -3]
    return f"{len(text)}|{text[:3]}"


def _listed_key(code, listed, pattern):
    """The key of a code as the list holds it, None for one no written code can stand for:
    a code the country's own format (``pattern``) does not read, with or without what the
    list writes in front (a CEDEX address, another numbering); of a country listed by
    the first part of its codes, what is neither such a part nor a whole code."""
    text = listed.upper().strip()
    bare = re.sub(rf"^{LISTED_FRONT.get(code, chr(0))}[\s-]*", "", text)
    try:
        whole = next((form for form in (text, bare) if re.fullmatch(pattern, form)), None)
    except re.error:
        return None
    if whole:
        return postcode_key(code, whole)
    cut, part = POSTCODE_FIRST_PART.get(code), re.sub(r"[\s-]+", "", text)
    if cut is None or not re.fullmatch(r"[0-9A-Z]{2,4}", part) or len(part) < cut:
        return None
    return part[:cut or None]


def postcode_region_table(raw, formats, least=28000, least_countries=78):
    """{"CC|key": [region, share]} from the bytes of GeoNames' allCountries.zip: for the
    postcodes of a country with one key (`postcode_key`: their length and beginning), the
    first-order unit (state, province) that more than half of them lie in, by the name the
    list gives it, and the share that do. Postcodes are counted, not the places that share
    one: a postcode whose places lie in several units counts for each by the part of its
    places there, and its places without a unit lie in none. So does a place whose unit code
    is not the one code that more of the country's lines with that unit name carry than any
    other (a part that became a unit of its own under the old name; no code agrees with any,
    two codes as often as each other with none). The islands with country codes
    of their own that the list files under GB too make no GB row, nor those it files under
    US as a state "MH" a US row. ``formats`` = {country: pattern of
    its codes}, as `postcode.json` has them: only codes a written code can stand for make
    rows (`_listed_key`). No place names below the unit and no coordinates. What is plainly
    not the whole file (no zip, the list missing, packed in another way than stored or
    deflated, damaged or not UTF-8, fewer than ``least`` keys or ``least_countries`` countries) is a
    ValueError; a list thinned by a few percent is not told from a whole one."""
    places = {}  # key -> postcode -> Counter((region name, unit code) of each of its places)
    codes = {}  # (country, region name) -> Counter(the unit codes its lines carry)
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            found = [name for name in archive.namelist()
                     if os.path.basename(name) == "allCountries.txt"]
            if len(found) != 1:
                raise ValueError(f"allCountries.txt: {len(found)} files of that name in the zip")
            info = archive.getinfo(found[0])
            if info.file_size > POSTCODE_FILE_MAX:
                raise ValueError("allCountries.txt: too large to be the list")
            if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError("allCountries.txt: packed in another way than the list is")
            with archive.open(found[0]) as lines:
                for line in io.TextIOWrapper(lines, encoding="utf-8-sig"):
                    parts = [part.strip() for part in line.rstrip("\n").split("\t")]
                    if len(parts) < 2:
                        continue
                    country, code = parts[0], parts[1].upper()
                    unit = "".join(parts[3:4]), "".join(parts[4:5])
                    if all(unit):
                        codes.setdefault((country, unit[0]), collections.Counter())[unit[1]] += 1
                    part = _listed_key(country, code, formats[country]) \
                        if country in formats else None
                    if part is not None and not (
                            country == "GB" and code.startswith(("GY", "JE", "IM"))
                            or (country, unit[1]) == ("US", "MH")):
                        places.setdefault(f"{country}|{part}", {}).setdefault(
                            code, collections.Counter())[unit] += 1
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) as exc:
        raise ValueError(f"not the postcode zip of GeoNames: {exc}") from None
    for unit, counts in codes.items():  # the one code most lines of the name carry, or none
        (most, lines), *rest = counts.most_common(2)
        codes[unit] = None if rest and rest[0][1] == lines else most
    table = {}
    for key in sorted(places):
        units = collections.Counter()  # region name -> postcodes that lie in it, in parts
        for names in places[key].values():
            for (name, unit), count in names.items():
                if name and unit in ("", codes.get((key[:2], name))):
                    units[name] += fractions.Fraction(count, sum(names.values()))
        name, most = max(units.items(), key=lambda pair: pair[1], default=("", 0))
        share = most / len(places[key])
        if share > fractions.Fraction(1, 2) and name.casefold() != key[:2].casefold():
            # "As" is no name of a region; a share is cut, so only all is told as all
            table[key] = [name, max(0.51, math.floor(share * 100) / 100)]
    countries = len({key[:2] for key in table})
    if len(table) < least or countries < least_countries:
        raise ValueError(f"{len(table)} keys of postcodes in {countries} countries: "
                         "not the whole list")
    return table


def postcode_region_text(table):
    """One beginning a line, so that a later state of the table shows as a readable diff."""
    return "{\n" + ",\n".join(f"{json.dumps(key)}: {json.dumps(row, ensure_ascii=False)}"
                               for key, row in table.items()) + "\n}\n"


def build_postcode_region(path=None):
    cached = "geonames_postcodes_allCountries.zip"
    if path:
        with open(path, "rb") as handle:
            raw = handle.read()
    else:
        raw = fetch(GEONAMES_POSTCODES_URL, name=cached)
    with open(os.path.join(DATA, "postcode.json"), encoding="utf-8") as handle:
        formats = {code: entry.get("regex") or "" for code, entry in json.load(handle).items()}
    try:
        table = postcode_region_table(raw, formats)
    except ValueError as exc:  # the download stays: it may be the only copy there is
        raise ValueError(f"{exc} (read from {path or os.path.join(CACHE, cached)}; a cached "
                         "download is used again until that file is removed)") from None
    name = "postcode_region.json"
    with open(os.path.join(DATA, name), "w", encoding="utf-8") as handle:
        handle.write(postcode_region_text(table))
    countries = len({key[:2] for key in table})
    print(f"{name}: {len(table)} keys in {countries} countries", flush=True)
    SOURCES[name] = {
        "source": "country and key of a postcode (its length and first three characters; "
                  "where only the first part of a code is listed: of GB that part, of CA, "
                  "IE, MT and NL its first three characters) -> [first-order unit (state, "
                  "province; in a small country a town or parish) that more than half of "
                  "the listed postcodes with that key lie in, their share; a postcode whose "
                  "places lie in several units counts for each by the part of its places "
                  "there, a place whose unit code is not the one its unit's name mostly "
                  f"carries in the country for none], {len(table)} keys in {countries} "
                  "countries, "
                  "from the postal code file of GeoNames (allCountries.zip, table built "
                  f"{time.strftime('%Y-%m-%d')}); keys without such a majority, codes "
                  "the country's own format in `postcode.json` does not read, place names "
                  "below the unit and coordinates left out. Read by `clues/countries.py`",
        "licence": "CC BY 4.0, https://www.geonames.org/"}


def build_plate_region(path=None):
    if path:
        with open(path, "rb") as handle:
            raw = handle.read()
    else:
        raw = fetch(KFZ250_URL, name="kfz250.utm32s.csv.zip")
    table, state = plate_region_table(raw)
    name = "plate_region.json"
    with open(os.path.join(DATA, name), "w", encoding="utf-8") as handle:
        handle.write(plate_region_text({"DE": table}))
    print(f"{name}: {len(table)} codes, state {state}", flush=True)
    SOURCES[name] = {
        "source": "German plate code -> [district, official district key ARS, kind], "
                  f"{len(table)} codes as of {state}, from the table KFZ250 of the "
                  "Bundesamt für Kartographie und Geodäsie (data: Kraftfahrt-Bundesamt; "
                  "withdrawn on 31.03.2027, hence the snapshot); coordinates and outlines "
                  "left out. Read by `clues/plate.py`",
        "licence": KFZ250_LICENCE}


BUILDERS = {
    "phone": build_phone, "letters": build_letters, "language": build_language,
    "domain": build_domain, "street_words": build_street_words,
    "brands": build_brands, "plates": build_plates, "postcode": build_postcode,
    "road_refs": build_road_refs, "currency": build_currency,
    "guidebook": build_guidebook, "image_clue": build_image_clue,
    "driving_side": build_driving_side,
    "demonyms": build_demonyms, "plate_region": build_plate_region,
    "postcode_region": build_postcode_region,
}


def main(argv):
    wanted = argv or list(BUILDERS)
    for wanted_table in wanted:
        name, _, source_file = wanted_table.partition("=")   # plate_region=FILE
        builder = BUILDERS.get(name)
        if builder is None:
            print("unknown table:", name)
            continue
        try:
            builder(*([source_file] if source_file else []))
        except Exception as exc:  # one dead source must not kill the rest
            print(name, "failed:", type(exc).__name__, exc, flush=True)
    _update_sources(os.path.join(DATA, "SOURCES.md"))


def _update_sources(path):
    """Rewrite only the entries of the tables built in this run; keep every other line
    (a partial rebuild used to drop the other tables' licences)."""
    lines = open(path, encoding="utf-8").read().splitlines() if os.path.exists(path) else \
        ["# Clue table sources", ""]
    seen = set()
    for index, line in enumerate(lines):
        for name, info in SOURCES.items():
            if line.startswith(f"- `{name}`:"):
                lines[index] = f"- `{name}`: {info['source']} - {info['licence']}"
                seen.add(name)
    lines += [f"- `{name}`: {info['source']} - {info['licence']}"
              for name, info in SOURCES.items() if name not in seen]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
