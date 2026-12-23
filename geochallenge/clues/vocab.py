"""Spanish vocabulary hints: words that lean toward certain countries."""
import unicodedata

# weight per country: how strongly the term points there
TERMS = [
    {"term": "botica", "weights": {"Peru": 3, "Bolivia": 1, "Ecuador": 1},
     "why": "'pharmacy', most characteristic of Peru"},
    {"term": "yape", "weights": {"Peru": 5}, "why": "Peruvian payment app"},
    {"term": "plin", "weights": {"Peru": 5}, "why": "Peruvian payment app"},
    {"term": "soles", "weights": {"Peru": 4}, "why": "Peruvian currency"},
    {"term": "hospedaje", "weights": {"Peru": 2, "Bolivia": 2, "Ecuador": 2, "Chile": 1},
     "why": "'lodging', common across the Andes"},
    {"term": "farmacia", "weights": {"Ecuador": 2, "Mexico": 2, "Chile": 2, "Peru": 1},
     "why": "generic 'pharmacy'"},
    {"term": "drogueria", "weights": {"Colombia": 3}, "why": "Colombian 'pharmacy'"},
    {"term": "caserita", "weights": {"Bolivia": 3}, "why": "Bolivian shopkeeper term"},
    {"term": "alameda", "weights": {"Peru": 1, "Chile": 1, "Mexico": 1},
     "why": "tree-lined avenue, common street name"},
    {"term": "mercado central", "weights": {"Peru": 1, "Bolivia": 1, "Ecuador": 1, "Chile": 1},
     "why": "common landmark in every Andean city"},
]


def _normalize(text):
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def hint(text):
    lowered = _normalize(text)
    scores = {}
    matched = []
    for entry in TERMS:
        term = _normalize(entry["term"])
        if term in lowered:
            matched.append({"term": entry["term"], "why": entry["why"]})
            for country, weight in entry["weights"].items():
                scores[country] = scores.get(country, 0) + weight
    ranking = sorted(scores.items(), key=lambda kv: -kv[1])
    out = {"text": text, "matched": matched,
           "ranking": [{"country": country, "score": score} for country, score in ranking]}
    if not ranking:
        out["note"] = "none of its Spanish words is in the text"
    return out
