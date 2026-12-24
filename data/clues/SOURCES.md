# Clue table sources

Each table is a JSON snapshot, built by `tools/build_clue_tables.py` or exported once.
The data keep their own licences (below); the repository's MIT licence covers the code.

- `phone.json`: python phonenumbers (port of google/libphonenumber) - Apache-2.0
- `letter.json`: Unicode CLDR exemplar characters (cldr-json) - Unicode License V3
- `script.json`: Unicode CLDR exemplars + Babel territory languages - Unicode License V3
- `language.json`: Babel/CLDR territory_languages - Unicode License V3
- `currency_symbol.json`: Babel/CLDR currency data - Unicode License V3
- `domain.json`: Public Suffix List + IANA TLD list - MPL-2.0
- `street_word.json`: libpostal street_types dictionaries - MIT
- `brand.json`: Name Suggestion Index category files - BSD-3-Clause
- `plate.json`: Wikipedia vehicle registration plate infoboxes - CC BY-SA 4.0
- `driving_side.json`: Wikipedia "Left- and right-hand traffic" table - CC BY-SA 4.0
- `postcode.json`: google-i18n-address data (Google address data) - BSD-3-Clause code; data from Google's address service
- `road_ref.json`: OSM Americana shield definitions - CC0-1.0
- `demonyms.json`: mledoze/countries demonyms - ODbL-1.0
- `country_names.json`: country name (ISO 3166-1 name, common name, official name) -> alpha-2 code, 270 entries, exported once from pycountry 26.2.16 (ISO 3166 data, LGPL-2.1 package). Read by `clues/countries.py` and `tools/build_clue_tables.py`.
- `../geonames_cities.json` (in `data/`): 34,006 cities [lat, lon, country code, name] exported once from geonamescache 3.0.2 (GeoNames data, CC BY 4.0). Read by `corridor.py` and `agent/region.py`.
- `guidebook.json` (not shipped): g-luo geolocation_via_guidebook_grounding (Apache-2.0 on its HF repo, but the hint texts come from third-party GeoGuessr guide sites with unclear rights). Build it locally with `.cache/venv/bin/python tools/build_clue_tables.py guidebook`; `clue-search` works without it.
- `image_clue.json` (not shipped): 2,065 captions of Ericzz/image_clue (Apache-2.0 on its HF repo; the captions quote GeoGuessr guide sites such as GeoApprentice, rights unclear), current per-country tips on poles, line colours, plates and signs. Build it locally with `.cache/venv/bin/python tools/build_clue_tables.py image_clue` (captions only, paged through the dataset viewer); `clue-search` searches it with the guidebook.
- `plate_region.json`: German plate code -> [district, official district key ARS, kind], 702 codes as of 11.01.2022, from the table KFZ250 of the Bundesamt für Kartographie und Geodäsie (data: Kraftfahrt-Bundesamt; withdrawn on 31.03.2027, hence the snapshot); coordinates and outlines left out. Read by `clues/plate.py` - Datenlizenz Deutschland - Namensnennung - Version 2.0 (http://www.govdata.de/dl-de/by-2-0), credit in NOTICE
- `postcode_region.json`: country and key of a postcode (its length and first three characters; where only the first part of a code is listed: of GB that part, of CA, IE, MT and NL its first three characters) -> [first-order unit (state, province; in a small country a town or parish) that more than half of the listed postcodes with that key lie in, their share; a postcode whose places lie in several units counts for each by the part of its places there, a place whose unit code is not the one its unit's name mostly carries in the country for none], 29644 keys in 79 countries, from the postal code file of GeoNames (allCountries.zip, table built 2026-12-25); keys without such a majority, codes the country's own format in `postcode.json` does not read, place names below the unit and coordinates left out. Read by `clues/countries.py` - CC BY 4.0, https://www.geonames.org/
