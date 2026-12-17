"""Recurring proper names from result titles - text evidence, no image matching.

Reverse image search returns look-alike images, but the page titles around them
name places. A blind agent can only read text, so this module turns titles and
descriptions into a frequency table of proper-name n-grams (common names are
down-weighted, so distinctive names beat words like "castle" or "France") and lets
the caller geocode the top ones.
"""
import re

WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'’.\-]*")
# words that never carry a place on their own
GENERIC = {
    "the", "a", "an", "of", "in", "on", "at", "and", "or", "for", "from", "to",
    "by", "with", "image", "images", "photo", "photos", "picture", "pictures",
    "file", "files", "category", "media", "commons", "wikimedia", "wikipedia",
    "google", "maps", "map", "haritalar", "yandex", "search", "view", "stock",
    "gallery", "panoramic", "panorama", "attraction", "travel", "guide", "full",
    "show", "more", "similar", "album", "song", "project",
    # capitalised in result titles, never a place on their own (dev photos, Dec 2026:
    # "Roads", "Highway", "State" and "World" were geocoded as places)
    "road", "roads", "street", "streets", "highway", "highways", "route", "routes",
    "way", "drive", "driving", "world", "state", "land", "hd", "video", "videos", "blog",
    "review", "reviews", "updated", "official", "tour", "wiki", "home", "news",
    "footage", "timelapse",
}
# Sites and brands whose names lead or end result titles (a Lens tile reads
# "<site> <page title>"); a word here, or a domain like trip.com, ends a name run.
# Not here: brands that are also place words (Amazon River, Getty Center).
SITE_NAMES = {
    "instagram", "facebook", "youtube", "tiktok", "pinterest", "flickr", "twitter",
    "reddit", "linkedin", "tumblr", "quora", "naver", "weibo", "bilibili", "vk",
    "snapchat", "blogspot", "blogger", "wordpress", "tripadvisor", "expedia", "airbnb",
    "abritel", "vrbo", "agoda", "trivago", "skyscanner", "getyourguide", "viator",
    "klook", "justdial", "hostelworld", "holidaycheck", "shutterstock", "alamy",
    "dreamstime", "istock", "istockphoto", "unsplash", "pexels", "pixabay", "freepik",
    "depositphotos", "vecteezy", "magnific", "gopro", "zillow", "wikiloc", "komoot",
    "alltrails", "fandom", "ankiweb", "ebay", "etsy", "aliexpress", "mapillary",
    "kartaview", "geoguessr", "plonkit", "doopedia", "aaroads", "vimeo", "dailymotion",
    "google", "yandex", "wikimedia", "wikipedia", "wikivoyage",
}
DOMAIN = re.compile(r"^(www\.)?[a-z0-9-]+(\.[a-z0-9-]+)*\.(com|net|org|info|io|co|travel|"
                    r"[a-z]{2})$", re.I)
# First words of names ("San Telvaro", "Mount X"): alone they name nothing
PREFIX_ONLY = {"san", "santa", "santo", "saint", "st", "ste", "sao", "são", "mount", "mt",
               "port", "fort", "lake", "cape", "bay", "north", "south", "east",
               "west", "upper", "lower", "great", "little", "el", "al", "la", "le", "las",
               "los", "ben", "glen"}
CONNECTORS = {"of", "the", "and", "in", "on", "at", "de", "del", "la", "le",
              "los", "las", "el", "da", "do", "van", "von", "zu"}
# common nouns that describe a *kind* of place, not a place
TYPE_WORDS = {"broch", "cairn", "dun", "fort", "castle", "ruins", "ruin",
              "barrow", "tower", "house", "church", "beach", "mountain", "lake",
              "river", "island", "desert", "forest", "valley", "village", "town",
              "city", "tree", "trees", "palm", "palms", "field", "fields", "farm",
              "building", "bridge"}
MAX_WORDS = 4
# Country/region names and generic words: a place name must be more specific
# than these to outrank them, so they are down-weighted.
COMMON_NAMES = {
    "scotland", "ireland", "england", "wales", "united kingdom", "france",
    "spain", "italy", "germany", "united states", "canada", "australia",
    "china", "india", "peru", "mexico", "brazil", "argentina", "chile",
    "japan", "russia", "turkey", "greece", "portugal", "norway", "sweden",
    "finland", "denmark", "iceland", "netherlands", "belgium", "switzerland",
    "austria", "poland", "orkney", "kerry", "dingle", "iron", "age", "europe",
    "asia", "africa", "america",
}
COMMON_PENALTY = 0.3


# Result-title noise: a file/category prefix, a site suffix, an image extension.
FILE_PREFIX = re.compile(r"^(file|category|image|datei):\s*", re.I)
SITE_SUFFIX = re.compile(
    r"\s*[|–-]\s*(google haritalar|google maps|wikimedia commons|wikipedia|"
    r"wikivoyage|pinterest|youtube|facebook|instagram|flickr|shutterstock|"
    r"alamy|dreamstime|istock|getty images|adobe stock|travel guide.*)\s*$", re.I)
EXTENSION = re.compile(r"\.(jpe?g|png|gif|tiff?|webp|svg)$", re.I)


def strip_title(title):
    """A title without its file prefix, site suffix and image extension (always a str).

    `sites.clean_title` builds its searchable place phrase on top of this."""
    text = FILE_PREFIX.sub("", str(title or ""))
    text = SITE_SUFFIX.sub("", text)
    return EXTENSION.sub("", text).strip()


def _breaks(word):
    """A site/brand name or a domain: never part of a place name."""
    bare = word.strip(".'’")
    return bare.lower() in SITE_NAMES or bool(DOMAIN.match(bare))


def _runs(title):
    """Runs of capitalised words (lower-case connectors allowed inside); a site name or
    domain ends the run."""
    words = WORD.findall(strip_title(title))
    runs, current = [], []
    for word in words:
        if _breaks(word):
            if current:
                runs.append(current)
            current = []
        elif word[:1].isupper():
            current.append(word)
        elif current and word.lower() in CONNECTORS:
            current.append(word)
        else:
            if current:
                runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def _trim(words):
    words = list(words)
    while words and words[0].lower() in CONNECTORS:
        words.pop(0)
    while words and words[-1].lower() in CONNECTORS:
        words.pop()
    return words


def _contains(longer, shorter):
    """True when ``shorter`` is a contiguous word subsequence of ``longer``."""
    if not shorter or len(shorter) > len(longer):
        return False
    for start in range(len(longer) - len(shorter) + 1):
        if longer[start:start + len(shorter)] == shorter:
            return True
    return False


def proper_names(texts, top=15):
    """Ranked recurring proper names: [{name, count, score}]."""
    texts = [str(text) for text in texts if text]
    counts, display = {}, {}
    for text in texts:
        for run in _runs(text):
            run = _trim(run)
            for size in range(1, min(MAX_WORDS, len(run)) + 1):
                for start in range(len(run) - size + 1):
                    words = run[start:start + size]
                    if all(word.lower() in GENERIC for word in words):
                        continue
                    if words[0].lower() in CONNECTORS or words[-1].lower() in CONNECTORS:
                        continue
                    key = tuple(word.lower().strip(".'’") for word in words)
                    counts[key] = counts.get(key, 0) + 1
                    display.setdefault(key, " ".join(words))
    scored = []
    for key, count in counts.items():
        if len(key) == 1 and (key[0] in TYPE_WORDS or key[0] in PREFIX_ONLY):
            continue  # a kind of place, or the first word of a longer name
        if all(len(word) < 2 for word in key):
            continue  # letters ("K", "K K")
        weight = count
        if any(word in COMMON_NAMES for word in key):
            weight *= COMMON_PENALTY
        scored.append((weight, len(key), display.get(key, " ".join(key)), count))
    scored.sort(reverse=True)
    kept = []
    for weight, _size, name, count in scored:
        key = tuple(word.lower() for word in name.split())
        if any(_contains(tuple(other["name"].lower().split()), key) for other in kept):
            continue
        kept.append({"name": name, "count": count, "score": round(weight, 1)})
        if len(kept) >= top:
            break
    return kept
