"""Wikipedia geosearch: notable articles near a point."""
import re

from ..util import bearing_deg, get_json, with_params


def nearby(lat, lon, radius_m=1000, limit=20, lang="en"):
    api = f"https://{lang}.wikipedia.org/w/api.php"
    data = get_json(with_params(api, action="query", format="json", list="geosearch",
                                gscoord=f"{lat}|{lon}", gsradius=radius_m,
                                gslimit=limit))
    rows = data.get("query", {}).get("geosearch", [])
    titles = [row.get("title") for row in rows if row.get("title")]
    summaries = {}
    if titles:  # one extra batched call for one-line summaries
        try:
            extra = get_json(with_params(api, action="query", format="json",
                                         prop="extracts", exintro=1, explaintext=1,
                                         exchars=160, titles="|".join(titles[:20])))
            for page in (extra.get("query", {}).get("pages") or {}).values():
                extract = re.sub(r"\s+", " ", page.get("extract") or "").strip()
                if extract:
                    summaries[page.get("title")] = extract
        except Exception:  # summaries are optional
            summaries = {}
    items = []
    for item in rows:
        ilat, ilon = item.get("lat"), item.get("lon")
        items.append({
            "title": item.get("title"), "lat": ilat, "lon": ilon,
            "distance_m": item.get("dist"),
            "bearing": (round(bearing_deg(lat, lon, ilat, ilon), 1)
                        if ilat is not None and ilon is not None else None),
            "summary": summaries.get(item.get("title"))})
    return {"lang": lang, "count": len(items), "items": items}
