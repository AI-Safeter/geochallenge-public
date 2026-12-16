"""Panoramax: open street-level imagery search (no key needed)."""
import math

from ..util import get_json, with_params

API = "https://api.panoramax.xyz/api/search"


def search(lat, lon, radius_m=300, limit=10):
    dlat = radius_m / 111320.0
    dlon = radius_m / (111320.0 * max(0.05, math.cos(math.radians(lat))))
    bbox = f"{lon - dlon},{lat - dlat},{lon + dlon},{lat + dlat}"
    data = get_json(with_params(API, bbox=bbox, limit=limit))
    features = []
    for feature in data.get("features", []):
        coords = (feature.get("geometry") or {}).get("coordinates") or []
        props = feature.get("properties") or {}
        links = {link.get("rel"): link.get("href") for link in feature.get("links", [])}
        features.append({
            "id": feature.get("id"),
            "lat": coords[1] if len(coords) > 1 else None,
            "lon": coords[0] if coords else None,
            "datetime": props.get("datetime"),
            "license": links.get("license"),
            "viewer": f"https://api.panoramax.xyz/#focus=pic&pic={feature.get('id')}",
        })
    return {"source": "panoramax", "count": len(features), "features": features}
