"""Text-only visual verification: SIFT + ratio test + MAGSAC inliers.

Compares a query photo against candidate images and returns numbers only, so
an agent that cannot see images can still decide whether two views show the
same place. ``verdict`` turns the inlier count into noise / weak / candidate;
the default backend ("auto") ranks the images with MegaLoc VPR and runs RoMa
dense matching on the top ones (see ``deepmatch``), falling back to LoFTR and
then SIFT.
"""
from functools import lru_cache

MAX_SIDE = 1200
RATIO = 0.75
NOISE_MAX = 18
CANDIDATE_MIN = 30
MAD_FLOOR = 1.0  # clamps the z scale so a tiny pool cannot explode a z-score
# Max frac50 over 318 negatives measured by the examiner: 0.0010.
FRAC50_NEGATIVE_MAX = 0.001
# Zero false accepts with margin: 3x the negative maximum.
FRAC50_THRESHOLD = 0.003
# A same-place match also needs some near-certain matches (certainty > 0.9). Foliage
# gives broad lukewarm matches: six forest-road views 16 km from the true halt (a
# development photo)
# had frac50 0.003-0.010 but frac90 exactly 0, while the true references had
# 0.0013-0.0054. On the PC calibration this keeps 144/147 accepted positives.
FRAC90_MIN = 0.0001


def sharp(frac90):
    """True when a pair has near-certain matches (None: an old record, not gated)."""
    return frac90 is None or float(frac90) >= FRAC90_MIN


def _cv():
    import cv2
    return cv2


def _np():
    import numpy as np
    return np


def verdict(inliers):
    """Classify an inlier count: noise (<18), weak (18-29) or candidate (>=30)."""
    if inliers >= CANDIDATE_MIN:
        return "candidate"
    if inliers >= NOISE_MAX:
        return "weak"
    return "noise"


def relative_stats(scores):
    """Median/MAD of a sweep and the z-score of every candidate score.

    Returns (median, mad, zs) with z = (score - median) / (1.4826 * mad); the
    MAD is clamped to MAD_FLOOR so a tiny candidate pool cannot explode z.
    """
    np = _np()
    values = np.asarray(scores, dtype=float)
    if not len(values):
        return 0.0, 0.0, []
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = 1.4826 * max(mad, MAD_FLOOR)
    return median, mad, [float((value - median) / scale) for value in values]


def feats(path, max_side=MAX_SIDE):
    """SIFT keypoints/descriptors for an image, or None if it cannot be read."""
    cv2, np = _cv(), _np()
    cv2.setRNGSeed(0)  # deterministic descriptor sampling
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    scale = max_side / max(image.shape)
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    image = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
    height = image.shape[0]
    mask = np.zeros_like(image)
    mask[: int(height * 0.80)] = 255  # drop road/cars at the bottom
    keypoints, descriptors = cv2.SIFT_create(
        nfeatures=6000, contrastThreshold=0.02).detectAndCompute(image, mask)
    return keypoints, descriptors


def fundamental_fit(points0, points1):
    """(F, inlier mask) from MAGSAC for two matching point arrays."""
    cv2, np = _cv(), _np()
    if len(points0) < 8:
        return None, None
    cv2.setRNGSeed(0)  # deterministic MAGSAC sampling
    try:
        F, mask = cv2.findFundamentalMat(np.float32(points0), np.float32(points1),
                                        cv2.USAC_MAGSAC, 2.0, 0.999, 5000)
    except cv2.error:  # OpenCV 5 USAC asserts (!model.empty()) on degenerate point sets
        return None, None
    if F is None or mask is None:
        return None, None
    return F[:3, :3], mask.ravel().astype(bool)


def homography_fit(points0, points1, threshold=3.0):
    """(H, inlier mask) from MAGSAC for two matching point arrays."""
    cv2, np = _cv(), _np()
    if len(points0) < 4:
        return None, None
    cv2.setRNGSeed(0)
    try:
        H, mask = cv2.findHomography(np.float32(points0), np.float32(points1),
                                    cv2.USAC_MAGSAC, threshold, maxIters=5000)
    except cv2.error:  # degenerate point set (see fundamental_fit)
        return None, None
    if H is None or mask is None:
        return None, None
    return H, mask.ravel().astype(bool)


def score(query_feats, candidate_feats):
    """Ratio-test matches and fundamental-matrix inliers between two feature sets."""
    if (query_feats is None or candidate_feats is None
            or query_feats[1] is None or candidate_feats[1] is None
            or len(query_feats[0]) < 8 or len(candidate_feats[0]) < 8):
        return {"inliers": 0, "matches": 0}
    cv2, np = _cv(), _np()
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(query_feats[1], candidate_feats[1], k=2)
    good = [m for m, n in (pair for pair in knn if len(pair) == 2)
            if m.distance < RATIO * n.distance]
    if len(good) < 8:
        return {"inliers": 0, "matches": len(good)}
    a = np.float32([query_feats[0][m.queryIdx].pt for m in good])
    b = np.float32([candidate_feats[0][m.trainIdx].pt for m in good])
    mask = fundamental_fit(a, b)[1]
    count = int(mask.sum()) if mask is not None else 0
    if count == 0:  # identical/near-identical views are degenerate for F
        cv2.setRNGSeed(0)
        try:
            _, homography_inliers = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 2.0,
                                                      maxIters=5000)
        except cv2.error:  # degenerate point set
            homography_inliers = None
        count = int(homography_inliers.sum()) if homography_inliers is not None else 0
    return {"inliers": count, "matches": len(good)}


def _sift_match(query, images):
    try:
        query_feats = feats(query)
    except ImportError as exc:  # cv2 missing: report instead of crashing
        return {"error": f"opencv (cv2) is not installed: {exc}"}
    if query_feats is None:
        return {"error": f"cannot read query image: {query}"}
    rows = []
    for path in images:
        try:
            candidate = feats(path)
        except ImportError as exc:
            return {"error": f"opencv (cv2) is not installed: {exc}"}
        row = score(query_feats, candidate)
        row["image"] = path
        row["verdict"] = verdict(row["inliers"])
        row["backend"] = "sift"
        rows.append(row)
    rows.sort(key=lambda row: -row["inliers"])
    return rows


def two_stage(query, images, sky=None, deep_limit=150, backend="auto",
              sift_progress=None, deep_progress=None, session=None, groups=None):
    """SIFT every image, then LoFTR only the top N by SIFT z combined with sky.

    ``backend`` "auto", "roma" or "romav2" hands the whole job to ``_vpr_two_stage``
    (MegaLoc VPR, then dense matching); the steps below are the "loftr"/"sift" path.
    ``sky`` maps image path to a sky score in [0, 1] (defaults to 1). Returns
    {rows, median_sift, mad_sift, median, mad, device, deep, deep_error}:
    every row carries sift_inliers/sift_z, and the deep rows also carry
    inliers/z with backend "loftr". If the learned matcher fails, every row
    falls back to its SIFT numbers.
    """
    sky = sky or {}
    if backend in ("auto", "roma", "romav2"):
        return _vpr_two_stage(query, images, sky=sky, deep_limit=deep_limit,
                              backend="roma" if backend == "auto" else backend,
                              deep_progress=deep_progress, session=session,
                              groups=groups)
    try:
        query_feats = feats(query)
    except ImportError as exc:
        return {"error": f"opencv (cv2) is not installed: {exc}"}
    if query_feats is None:
        return {"error": f"cannot read query image: {query}"}
    sift_scores = []
    for path in images:
        sift_scores.append(score(query_feats, feats(path))["inliers"])
        if sift_progress:
            sift_progress(1)
    sift_median, sift_mad, sift_zs = relative_stats(sift_scores)
    rows = {}
    for path, inliers, z in zip(images, sift_scores, sift_zs):
        rows[path] = {"image": path, "sift_inliers": inliers, "sift_z": round(z, 2),
                      "inliers": None, "z": None, "backend": "sift"}
    out = {"rows": rows, "median_sift": sift_median, "mad_sift": sift_mad,
           "median": sift_median, "mad": sift_mad, "device": None, "deep": 0,
           "deep_error": None}
    if backend == "sift":
        for row in rows.values():
            row["inliers"], row["z"] = row["sift_inliers"], row["sift_z"]
        return out
    ranked = sorted(rows.values(),
                    key=lambda row: -(row["sift_z"] *
                                      (0.3 + 0.7 * sky.get(row["image"], 1.0))))
    selected = ([row["image"] for row in ranked[:deep_limit]]
                if deep_limit > 0 else [row["image"] for row in ranked])
    if not selected:
        return out
    if session is not None:
        reply = session.score(selected, progress=deep_progress)
    else:
        from .deepmatch import score_many
        reply = score_many(query, selected, progress=deep_progress)
    if "error" in reply:
        out["deep_error"] = reply["error"]
        for row in rows.values():  # learned matcher unavailable: SIFT everywhere
            row["inliers"], row["z"] = row["sift_inliers"], row["sift_z"]
        return out
    out["device"] = reply.get("device")
    out["deep"] = len(selected)
    by_path = {row["image"]: row for row in reply["results"]}
    deep_scores = [by_path.get(path, {}).get("inliers", 0) for path in selected]
    median, mad, zs = relative_stats(deep_scores)
    out["median"], out["mad"] = median, mad
    for path, inliers, z in zip(selected, deep_scores, zs):
        rows[path].update({"inliers": inliers, "z": round(z, 2), "backend": "loftr"})
    return out


def _query_frame(query):
    """(width, height, skyline) of the query photo, skyline best-effort."""
    import os
    try:
        stamp = os.path.getmtime(query)
    except OSError:
        stamp = 0.0
    return _cached_frame(query, stamp)


@lru_cache(maxsize=8)
def _cached_frame(query, _stamp):
    from PIL import Image
    from ..terrain import skyline_from_photo
    with Image.open(query) as image:
        width, height = image.size
    try:
        skyline = skyline_from_photo(query, None, None)
    except Exception:  # no Pillow/numpy or unreadable photo: no sky mask
        skyline = None
    return width, height, skyline


def _dense_rows(query, paths, by_path, similarities):
    """Per-path dense components, quality and combined score."""
    rows = {}
    for path in paths:
        dense = by_path.get(path)
        if dense is None or dense.get("error"):
            continue
        components = dense_components(query, dense)
        match_quality = components.pop("quality")
        similarity = similarities.get(path) or 0.0
        rows[path] = {**components, "vpr_similarity": similarity,
                      "frac50": dense.get("certainty_fraction") or 0.0,
                      "frac50_masked": dense.get("certainty_fraction_masked"),
                      "frac90": dense.get("certainty_frac90") or 0.0,
                      "quality": match_quality,
                      "score": round(float(dense.get("certainty_fraction") or 0.0), 4)}
    return rows


def dense_components(query, row):
    """Full dense components (quality, coverage, ratio...) of one reply row."""
    from .ranking import quality, score_dense
    width, height, skyline = _query_frame(query)
    components = score_dense(row.get("points", []), row.get("confidence", []),
                             width, height, skyline,
                             candidate_size=row.get("size"))
    components["quality"] = round(quality(
        components["inliers"], components["matches"], components["coverage"],
        components["mean_confidence"], components["median_error"] or 0.0), 3)
    return components


def _fetch_dense(session, backend, paths):
    return session.roma(paths) if backend != "romav2" else session.roma_v2(paths)


def _vpr_dense_match(query, images, backend, session=None):
    """MegaLoc on every image, then a dense matcher on the VPR top-K."""
    from .deepmatch import MatchSession
    from .ranking import DENSE_TOP
    own = session is None
    if own:
        session = MatchSession(query)
    try:
        vpr_reply = session.vpr(images)
        if "error" in vpr_reply:
            return vpr_reply
        similarities = dict(zip(images, vpr_reply["similarities"]))
        ranked = sorted([path for path in images if similarities.get(path) is not None],
                        key=lambda path: -similarities[path])
        top = ranked[:DENSE_TOP]
        if not top:
            return []
        reply = _fetch_dense(session, backend, top)
        if "error" in reply:
            return reply
        by_path = {row["image"]: row for row in reply.get("results", [])}
        device = reply.get("device") or vpr_reply.get("device")
    finally:
        if own:
            session.close()
    rows = []
    for path, components in _dense_rows(query, images, by_path, similarities).items():
        if components["frac50"] >= FRAC50_THRESHOLD:
            band = "candidate" if sharp(components.get("frac90")) else "diffuse"
        else:
            band = "weak" if components["frac50"] > FRAC50_NEGATIVE_MAX else "noise"
        rows.append({"image": path, **components, "verdict": band,
                     "backend": backend, "device": device})
    rows.sort(key=lambda row: -row["score"])
    return rows


def _early_found(scores):
    """Early-stop proxy: best dense z >= 10 and at least 3x the runner-up."""
    if len(scores) < 12:
        return False
    _median, _mad, zs = relative_stats(scores)
    ordered = sorted(zs, reverse=True)
    return ordered[0] >= 10.0 and ordered[0] >= 3.0 * max(ordered[1], 1.0)


def _vpr_two_stage(query, images, sky=None, deep_limit=150, backend="roma",
                   deep_progress=None, session=None, groups=None):
    """VPR stage A on every image, dense stage B on the top N; z over B inliers.

    ``groups`` maps image path to panorama id: at most two headings per
    panorama reach the dense stage, so all-around coverage does not multiply
    the matcher budget.
    """
    from .deepmatch import MatchSession
    from .ranking import DENSE_TOP
    if session is not None and getattr(session, "query", None) != query:
        if hasattr(session, "set_query"):
            session.set_query(query)
    own = session is None or getattr(session, "query", None) != query
    if own:
        session = MatchSession(query)
    try:
        vpr_reply = session.vpr(images)
        if "error" in vpr_reply:
            return {"error": vpr_reply["error"]}
        similarities = dict(zip(images, vpr_reply["similarities"]))
        rows = {path: {"image": path, "vpr_similarity": similarities[path],
                       "sift_inliers": None, "sift_z": None,
                       "inliers": None, "z": None, "backend": backend}
                for path in images if similarities.get(path) is not None}
        sky = sky or {}
        ranked = sorted(rows.values(),
                        key=lambda row: -(row["vpr_similarity"] *
                                          (0.3 + 0.7 * sky.get(row["image"], 1.0))))
        budget = deep_limit if deep_limit > 0 else DENSE_TOP
        selected = []
        per_group = {}
        for row in ranked:
            group = (groups or {}).get(row["image"]) or row["image"]
            if per_group.get(group, 0) >= 2:  # two headings per panorama at most
                continue
            per_group[group] = per_group.get(group, 0) + 1
            selected.append(row["image"])
            if len(selected) >= budget:
                break
        if not selected:
            return {"rows": rows, "median": 0.0, "mad": 0.0,
                    "device": vpr_reply.get("device"), "deep": 0}
        dense = {}
        scores = []
        for start in range(0, len(selected), 15):
            chunk = selected[start:start + 15]
            reply = _fetch_dense(session, backend, chunk)
            if "error" in reply:
                return {"error": reply["error"]}
            by_path = {row["image"]: row for row in reply.get("results", [])}
            for path, row in _dense_rows(query, chunk, by_path, similarities).items():
                dense[path] = row
                scores.append(row["frac50"])
            if _early_found(scores):  # gate already satisfied with a large margin
                break
        median, mad, zs = relative_stats(scores)
        for path, z in zip(dense, zs):
            rows[path].update({"inliers": dense[path]["inliers"], "z": round(z, 2),
                               "frac50": dense[path]["frac50"],
                               "frac90": dense[path]["frac90"],
                               "quality": dense[path]["quality"],
                               "score": dense[path]["score"],
                               "coverage": dense[path]["coverage"],
                               "inlier_ratio": dense[path]["inlier_ratio"],
                               "mean_confidence": dense[path]["mean_confidence"],
                               "median_error": dense[path]["median_error"]})
        if deep_progress:
            deep_progress(len(selected))
        return {"rows": rows, "median": median, "mad": mad,
                "device": reply.get("device") or vpr_reply.get("device"),
                "deep": len(dense)}
    finally:
        if own:
            session.close()


def match(query, images, backend="auto", session=None):
    """Score every image against the query; rows sorted by score, best first.

    ``backend`` is "auto" (VPR -> dense, then LoFTR, then SIFT), "roma"/
    "romav2" (dense verification), "loftr" or "sift". Dense rows carry
    the component scores; LoFTR and SIFT rows carry ``backend`` and an absolute
    verdict. ``session``: a MatchSession loaded with this query, kept open for the
    caller (e.g. for verify_pair on the best rows) instead of a session of its own.
    """
    if backend in ("auto", "roma", "romav2"):
        rows = _vpr_dense_match(query, images, backend, session=session)
        if not isinstance(rows, dict):
            return rows
        if backend != "auto":
            return rows
    if backend in ("auto", "loftr"):
        from .deepmatch import score_many
        result = score_many(query, images)
        if "error" not in result:
            rows = []
            for row in result["results"]:
                row["verdict"] = verdict(row["inliers"])
                row["backend"] = "loftr"
                rows.append(row)
            rows.sort(key=lambda row: -row["inliers"])
            return rows
        if backend == "loftr":
            return result
    return _sift_match(query, images)
