"""MegaLoc visual place recognition: rank images by similarity to a query.

MegaLoc (MIT, pretrained) embeds 322x322 ImageNet-normalised images into an
8448-d L2-normalised descriptor; similarity is the dot product. The model runs
in the on-demand venv through the shared neural worker, so this module stays
torch-free.
"""
from .deepmatch import MatchSession


def score(query, images):
    """Similarity of every image against the query, sorted best first."""
    session = MatchSession(query)
    try:
        reply = session.vpr(images)
    finally:
        session.close()
    if "error" in reply:
        return reply
    rows = [{"image": path, "similarity": similarity}
            for path, similarity in zip(images, reply["similarities"])
            if similarity is not None]
    rows.sort(key=lambda row: -row["similarity"])
    return rows
