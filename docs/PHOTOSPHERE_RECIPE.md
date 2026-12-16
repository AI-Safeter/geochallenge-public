# Fetching pixels for Google user photospheres (type-10 panos), keyless

Verified 2026-12-09 with one request per pano on two user photospheres (HTTP 200,
image/jpeg, 2048x1024 and 2560x1280).

## URL template

    https://lh3.ggpht.com/jsapi2/a/b/c/w{W}-h{H}/{panoid}

- Returns the WHOLE equirectangular panorama scaled to WxH (2:1). There are no
  yaw / pitch / fov parameters; crop a perspective view yourself.
- Tile form also works: `.../jsapi2/a/b/c/x{X}-y{Y}-z{Z}/{panoid}` (512x512 tiles;
  `x0-y0-z1` returned 200 for both panos earlier in the session).
- The template is NOT in the SingleImageSearch response. It is hard-coded in the
  streetlevel library (`streetlevel/streetview/streetview.py`,
  `_build_sized_third_party_image_url`). Only the pano id and sizes come from the response.
- Headers: none required beyond a User-Agent (sent `Mozilla/5.0`). No cookie, key or referer.
- Do NOT use `streetviewpixels-pa.googleapis.com` (tile or thumbnail) for these ids:
  it returns 400/403 or a 1 KB placeholder.

## Fields in the SingleImageSearch response (`d` = parsed JSON)

- `d[1][1]` = `[type, panoid]`; type 10 = user-contributed (route on this, not id length:
  one of the two user pano ids is 22 chars like an official one).
- `d[1][2][2]` = `[H, W]` full size; `d[1][2][3][0]` = list of `[[H, W]]` per zoom level.
  Use one of these sizes for `w{W}-h{H}`.
- `d[1][5][0][1][0]` = `[None, None, lat, lon]`; `d[1][5][0][1][2]` = `[heading, pitch, roll]`
  when present (present for one of the two panos, absent for the other).
- `d[1][6][7]` = capture date `[Y, M, D]`.

## Snippet

```python
import json, urllib.request
RPC = ("https://maps.googleapis.com/$rpc/google.internal.maps.mapsjs.v1."
       "MapsJsInternalService/SingleImageSearch")
def user_pano(lat, lon, radius=2000, out="pano.jpg", zoom=3):
    body = [["apiv3", None, None, None, "US"], [[None, None, lat, lon], float(radius)],
            [None, ["en", "US"], None, None, None, None, None, None, [2], None, [[[10, True, 2]]]],
            [[1, 2, 3, 4, 6, 8, 12], None, None, None, [], []]]
    req = urllib.request.Request(RPC, data=json.dumps(body).encode(), headers={
        "content-type": "application/json+protobuf", "User-Agent": "Mozilla/5.0"})
    d = json.loads(urllib.request.urlopen(req, timeout=30).read())
    if len(d) < 2: return None                      # "Search returned no images."
    kind, panoid = d[1][1]; sizes = d[1][2][3][0]
    h, w = sizes[min(zoom, len(sizes) - 1)][0]
    url = f"https://lh3.ggpht.com/jsapi2/a/b/c/w{w}-h{h}/{panoid}"
    img = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
    open(out, "wb").write(img)
    return {"panoid": panoid, "type": kind, "size": [w, h], "pos": d[1][5][0][1][0][2:], "date": d[1][6][7]}
```

## Caveats

- The search returns only the nearest pano; enumerate an area with a grid of queries.
- Undocumented internal endpoints: may break without notice. Imagery is contributor
  copyright under Google terms, not an open licence.
- Without a heading field the equirect's north offset is unknown; match against several yaw crops.
