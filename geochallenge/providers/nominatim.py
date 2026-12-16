"""Nominatim (OpenStreetMap, no key needed): forward search and reverse geocoding.

Both go through util.polite_json: at most one request per second per host (Nominatim's
usage policy) and 429/503 back-off. Forward results are cached by `sites.geocode`
(GeocodeCache); the agent caches reverse lookups itself.
"""
from .. import util

SEARCH = "https://nominatim.openstreetmap.org/search"
REVERSE = "https://nominatim.openstreetmap.org/reverse"


def search(query, limit=3):
    """Raw jsonv2 rows for a free-form place query (RuntimeError on a network failure;
    an error object instead of a list is returned as is)."""
    return util.polite_json(SEARCH, {"q": query, "format": "jsonv2", "limit": limit,
                                     "addressdetails": 0})


def reverse(lat, lon, zoom=18, language="en"):
    # Nominatim's parameter is spelled with a hyphen: `accept_language` was silently ignored and
    # names came back in the local script.
    data = util.polite_json(util.with_params(REVERSE, lat=lat, lon=lon, format="jsonv2",
                                             zoom=zoom, addressdetails=1,
                                             **{"accept-language": language}))
    return {"display_name": data.get("display_name"), "address": data.get("address"),
            "osm_type": data.get("osm_type"), "osm_id": data.get("osm_id"),
            "lat": data.get("lat"), "lon": data.get("lon")}
