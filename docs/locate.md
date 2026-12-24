# locate: what you give it and what you get

`locate` prints the place, the coordinates, a radius, the other places it could be and the clues it
saw. The run folder holds the same as a page with a map (`answer.html`), a file for map programs
(`answer.kml`) and everything for programs (`final.json`; `--json` prints it). When the camera
wrote its position into one of the photos, that position is the answer, also with `--quick` (still
a LEAD, as such a tag can be edited); what the model thinks is then on the page.

The answer is a **LEAD**, the best place known, with a radius that says how sure it is;
**CONFIRMED** means that a tool matched the exact place. Without `--quick` the run takes up to
`--max-seconds` (1200) and needs the [full installation](install.md).

- **Photos** as your phone or camera wrote them: JPEG, PNG, WebP or HEIC (iPhones).
- **Several photos** of one place (other directions, the signs nearby) go to the model together, a
  360 degree panorama as four views, in all at most 8 pictures. The tools of a full run work on
  one of them: the one that holds a GPS position, else the first.
- **`--hint TEXT`** is told to the model with the photos: a country, a year, whose trip it was.

**What leaves your computer.** The photo's pixels and the hint go to the model's provider
([what is sent](agent.md#vision-mode-default-and---text-only)). A full run also sends it the
file's path and what the tools read, among it the GPS position, time and camera model stored in
the file, and uploads the photo, without those, to Yandex's image search and, if you set it up,
Google's ([responsible use](../README.md#responsible-use)). The tools ask public
services (OpenStreetMap, Wikimedia, Google Street View) about the places they test, which
can include the photo's own GPS position, and OpenStreetMap for the address of an answer without a
name. The page with the map loads the map from openstreetmap.org when you open it.
