"""Solar position (NOAA algorithm) and shadow-based latitude estimation.

Inspired by Bellingcat's ShadowFinder: if you know (or can bound) when a photo
was taken and can measure the shadow direction and length ratio, you can
intersect the sun's possible positions to get candidate latitude bands.
"""
import math
from datetime import datetime, timedelta

from .util import clamp

STAMP = "%Y-%m-%d %H:%M"
SAME_SUN_DEG = 15.0  # the sun moved less between two shadows (an hour's turn): one band twice


def _rad(deg):
    return math.radians(deg)


def _deg(rad):
    return math.degrees(rad)


def solar_position(when_utc, lat, lon):
    """Sun (elevation, azimuth) in degrees for a naive UTC datetime."""
    epoch = datetime(1970, 1, 1)
    jd = 2440587.5 + (when_utc - epoch).total_seconds() / 86400.0
    jc = (jd - 2451545.0) / 36525.0
    l0 = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    center = (math.sin(_rad(m)) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
              + math.sin(_rad(2 * m)) * (0.019993 - 0.000101 * jc)
              + math.sin(_rad(3 * m)) * 0.000289)
    true_long = l0 + center
    omega = 125.04 - 1934.136 * jc
    app_long = true_long - 0.00569 - 0.00478 * math.sin(_rad(omega))
    eps0 = 23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0
    eps = eps0 + 0.00256 * math.cos(_rad(omega))
    decl = _deg(math.asin(math.sin(_rad(eps)) * math.sin(_rad(app_long))))
    y = math.tan(_rad(eps / 2.0)) ** 2
    eqtime = 4.0 * _deg(y * math.sin(2 * _rad(l0)) - 2 * ecc * math.sin(_rad(m))
                        + 4 * ecc * y * math.sin(_rad(m)) * math.cos(2 * _rad(l0))
                        - 0.5 * y * y * math.sin(4 * _rad(l0))
                        - 1.25 * ecc * ecc * math.sin(2 * _rad(m)))
    minutes = when_utc.hour * 60 + when_utc.minute + when_utc.second / 60.0
    true_solar = (minutes + eqtime + 4.0 * lon) % 1440.0
    hour_angle = true_solar / 4.0 - 180.0
    cos_zen = (math.sin(_rad(lat)) * math.sin(_rad(decl))
               + math.cos(_rad(lat)) * math.cos(_rad(decl)) * math.cos(_rad(hour_angle)))
    zenith = _deg(math.acos(clamp(cos_zen, -1.0, 1.0)))
    elevation = 90.0 - zenith
    azimuth = 0.0
    denom = math.cos(_rad(lat)) * math.sin(_rad(zenith))
    if abs(denom) > 1e-9:
        cos_az = (math.sin(_rad(decl)) - math.sin(_rad(lat)) * math.cos(_rad(zenith))) / denom
        azimuth = _deg(math.acos(clamp(cos_az, -1.0, 1.0)))
        if hour_angle > 0:
            azimuth = 360.0 - azimuth
    return elevation, azimuth


def angular_diff(a, b):
    diff = abs((a - b) % 360.0)
    return min(diff, 360.0 - diff)


def _targets(shadow_bearing, length_ratio):
    """The sun a shadow asks for, (elevation, azimuth) in degrees; None for a part that was
    not measured.

    shadow_bearing: compass direction (deg from north) the shadow points to.
    length_ratio:   shadow length / object height.
    """
    target_elev = (None if length_ratio is None
                   else _deg(math.atan(1.0 / max(length_ratio, 1e-6))))
    sun_azimuth = None if shadow_bearing is None else (shadow_bearing + 180.0) % 360.0
    return target_elev, sun_azimuth


def _measured(shadow_bearing, length_ratio):
    """_targets of a shadow of which the bearing, the ratio or both were measured."""
    if shadow_bearing is None and length_ratio is None:
        raise ValueError("nothing measured of the shadow: give its bearing, its ratio "
                         "(length / height of what throws it) or both")
    if length_ratio is not None and not length_ratio > 0:
        raise ValueError(f"a shadow's ratio (length / height) is above 0, not {length_ratio}")
    return _targets(shadow_bearing, length_ratio)


def _fit(elev, az, target_elev, sun_azimuth, elev_tol, az_tol):
    """None: the sun is down or its height does not fit; else whether its direction fits too.
    A target that is None (not measured) fits."""
    if elev <= 0 or (target_elev is not None and abs(elev - target_elev) > elev_tol):
        return None
    return sun_azimuth is None or angular_diff(az, sun_azimuth) <= az_tol


GRID_SOUTH, GRID_NORTH = -60, 70  # the latitudes every search walks


def _grid(utc, target_elev, sun_azimuth, elev_tol, az_tol):
    """The grid every search walks (1 deg of latitude, 3 of longitude): the points where the
    sun's height fits at that time, as (lat, lon, elevation, azimuth, direction fits too)."""
    for lat in range(GRID_SOUTH, GRID_NORTH + 1):
        for lon in range(-180, 180, 3):
            elev, az = solar_position(utc, lat, lon)
            full = _fit(elev, az, target_elev, sun_azimuth, elev_tol, az_tol)
            if full is not None:
                yield lat, lon, elev, az, full


def _bands(values, step=1):
    """Grid values merged into [low, high] runs of neighbours."""
    bands = []
    for value in sorted(set(values)):
        if bands and value == bands[-1][1] + step:
            bands[-1][1] = value
        else:
            bands.append([value, value])
    return bands


def _lon_bands(values):
    """Grid longitudes as bands; one that crosses the 180th meridian is [west end, east end]
    with the west end the larger number, e.g. [174, -177]."""
    bands = _bands(values, step=3)
    if len(bands) > 1 and bands[0][0] == -180 and bands[-1][1] == 177:
        bands[-1][1] = bands.pop(0)[1]
    return bands


def _report(cells, matches):
    """How a grid search tells its band: the count, the latitudes, a sample and a map.
    cells: {(lat, lon): "#" or "."}; matches: the rows of the "#" cells in grid order."""
    lines = []
    for lat0 in range(66, -66, -6):
        row = []
        for lon0 in range(-180, 180, 6):
            marks = {cells.get((la, lo)) for la in range(lat0, lat0 + 6)
                     for lo in range(lon0, lon0 + 6, 3)} - {None}
            row.append("#" if "#" in marks else "." if marks else " ")
        lines.append("".join(row))
    return {
        "n_matches": len(matches),
        "latitude_bands": _bands(match["lat"] for match in matches),
        "matches_sample": matches[:: max(1, len(matches) // 12)] if matches else [],
        "map": "\n".join(lines),
    }


def _rounded(value):
    return None if value is None else round(value, 1)


def shadow_search(date_str, time_str, utc_offset_hours, shadow_bearing, length_ratio,
                  elev_tol=2.5, az_tol=10.0):
    """Find lat/lon candidates matching an observed shadow.

    shadow_bearing: compass direction (deg from north) the shadow points to.
    length_ratio:   shadow length / object height.
    """
    day = datetime.strptime(date_str, "%Y-%m-%d")
    hour, minute = (int(part) for part in time_str.split(":"))
    utc = day.replace(hour=hour, minute=minute) - timedelta(minutes=round(utc_offset_hours * 60))
    target_elev, sun_azimuth = _targets(shadow_bearing, length_ratio)
    cells = {}
    matches = []
    for lat, lon, elev, az, full in _grid(utc, target_elev, sun_azimuth, elev_tol, az_tol):
        cells[(lat, lon)] = "#" if full else "."
        if full:
            matches.append({"lat": lat, "lon": lon,
                            "sun_elevation": round(elev, 1),
                            "sun_azimuth": round(az, 1)})
    return {
        "utc": utc.strftime(STAMP),
        "target_sun_elevation": round(target_elev, 1),
        "expected_sun_azimuth": round(sun_azimuth, 1),
        **_report(cells, matches),
    }


def _utc(text):
    """A UTC time as written, `2024-06-21 14:00` (or with T, seconds, Z or its own offset)."""
    text = str(text).strip()
    try:
        if len(text) < 16:  # a date alone would be read as midnight
            raise ValueError(text)
        when = datetime.fromisoformat(text[:-1] + "+00:00" if text[-1] in "Zz" else text)
    except ValueError:
        raise ValueError(f"not a UTC time like 2024-06-21 14:00: {text!r}") from None
    if when.tzinfo:
        when = (when - when.utcoffset()).replace(tzinfo=None)
    return when


def _sun_moved(first_utc, second_utc):
    """Degrees between the sun's two places over the earth: 0 at the same hour of the next
    day, 15 an hour on. From its height and direction at 0 N, 0 E (up, east, north)."""
    vectors = []
    for utc in (first_utc, second_utc):
        elev, az = (_rad(value) for value in solar_position(utc, 0.0, 0.0))
        vectors.append((math.sin(elev), math.cos(elev) * math.sin(az),
                        math.cos(elev) * math.cos(az)))
    return _deg(math.acos(clamp(sum(a * b for a, b in zip(*vectors)), -1.0, 1.0)))


def shadow_cross(first, second, elev_tol=2.5, az_tol=10.0):
    """The places that fit two shadows of the SAME place at two known times.

    first, second: (UTC time as `YYYY-MM-DD HH:MM`, shadow_bearing, length_ratio); the bearing
    or the ratio may be None (not measured). Each shadow alone gives the band `shadow_search`
    reports (`n_matches_each`); the answer is where the two bands cross on the same grid. Two
    ratios alone cross in two places, mirror images: both are reported. Shadows of nearly the
    same time of day are one band twice: `note` says so.
    """
    times, targets, walks = [], [], []
    for number, (utc_text, shadow_bearing, length_ratio) in enumerate((first, second), 1):
        try:
            times.append(_utc(utc_text))
            targets.append(_measured(shadow_bearing, length_ratio))
        except ValueError as exc:
            raise ValueError(f"shadow {number}: {exc}") from None
        walks.append({(lat, lon): (elev, az) for lat, lon, elev, az, full
                      in _grid(times[-1], *targets[-1], elev_tol, az_tol) if full})
    one, two = walks
    cells = {key: "#" if key in one and key in two else "." for key in (*one, *two)}
    matches = [{"lat": lat, "lon": lon,
                "sun_elevation": [round(one[lat, lon][0], 1), round(two[lat, lon][0], 1)],
                "sun_azimuth": [round(one[lat, lon][1], 1), round(two[lat, lon][1], 1)]}
               for lat, lon in one if (lat, lon) in two]
    moved = _sun_moved(*times)
    result = {
        "utc": [when.strftime(STAMP) for when in times],
        "target_sun_elevation": [_rounded(target[0]) for target in targets],
        "expected_sun_azimuth": [_rounded(target[1]) for target in targets],
        "n_matches_each": [len(one), len(two)],
        **_report(cells, matches),
        "longitude_bands": _lon_bands(match["lon"] for match in matches),
        "minutes_apart": round(abs((times[1] - times[0]).total_seconds()) / 60.0),
        "sun_moved_deg": round(moved, 1),
    }
    grid = f"latitudes {GRID_SOUTH} to {GRID_NORTH}"
    notes = []
    if not matches:
        notes.append(f"no place on the grid ({grid}) fits both shadows: the place may lie "
                     "beyond the grid; else check the two times, and that both shadows are "
                     "of one place")
    elif moved < SAME_SUN_DEG:
        notes.append("the two shadows are nearly the same time of day: the sun moved only "
                     f"{result['sun_moved_deg']} deg between them, so the two bands run "
                     f"alongside and do not cross well ({len(matches)} places fit both, "
                     f"{len(one)} and {len(two)} each alone); a second shadow some hours "
                     "earlier or later in the day narrows the place")
    if {match["lat"] for match in matches} & {GRID_SOUTH, GRID_NORTH}:
        notes.append(f"a band reaches the edge of the grid ({grid}): it may go on beyond, "
                     "where nothing was searched")
    if notes:
        result["note"] = "; ".join(notes)
    return result


def shadow_times(lat, lon, date_str, shadow_bearing=None, length_ratio=None,
                 utc_offset_hours=None, elev_tol=2.5, az_tol=10.0):
    """When on a known date did a known place throw this shadow?

    Scans the day minute by minute and merges the minutes that fit into windows (UTC, and
    local when a UTC offset is given). The day is the local one with an offset, else the
    place's own by the sun (midnight at lon / 15 hours from UTC). No window is an answer too:
    `note` says why. The bearing or the ratio may be None (not measured); a ratio alone
    usually fits twice, before and after noon.
    """
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"not a place: latitude {lat}, longitude {lon}")
    if utc_offset_hours is not None and not -12 <= utc_offset_hours <= 14:
        raise ValueError(f"not a UTC offset in hours (-12 to 14): {utc_offset_hours}")
    target_elev, sun_azimuth = _measured(shadow_bearing, length_ratio)
    hours = lon / 15.0 if utc_offset_hours is None else utc_offset_hours
    shift = timedelta(minutes=round(hours * 60))
    start = datetime.strptime(date_str, "%Y-%m-%d") - shift
    runs, sun_up, highest = [], 0, -90.0
    for minute in range(1440):
        elev, az = solar_position(start + timedelta(minutes=minute), lat, lon)
        highest = max(highest, elev)
        sun_up += elev > 0
        if not _fit(elev, az, target_elev, sun_azimuth, elev_tol, az_tol):
            continue
        if runs and runs[-1][1] == minute - 1:
            runs[-1][1] = minute
        else:
            runs.append([minute, minute])

    def stamps(run, moved=timedelta(0)):
        return [(start + moved + timedelta(minutes=minute)).strftime(STAMP) for minute in run]

    windows = []
    for run in runs:
        window = {"utc": stamps(run)}
        if utc_offset_hours is not None:
            window["local"] = stamps(run, shift)
        windows.append({**window, "minutes": run[1] - run[0] + 1})
    result = {
        "lat": lat, "lon": lon, "date": date_str,
        "day_utc": stamps([0, 1439]),
        "target_sun_elevation": _rounded(target_elev),
        "expected_sun_azimuth": _rounded(sun_azimuth),
        "sun_up_minutes": sun_up,
        "sun_elevation_max": round(highest, 1),
        "n_windows": len(windows),
        "windows": windows,
    }
    if not sun_up:
        result["note"] = "the sun stays below the horizon all day at this place: no shadow"
    elif not windows:
        result["note"] = (f"no minute of this day fits the shadow: the sun is up for {sun_up} "
                          f"min and at most {result['sun_elevation_max']} deg high")
    elif runs[0][0] == 0 or runs[-1][1] == 1439:
        result["note"] = ("a window that begins or ends at the edge of the day searched is "
                          "cut there: it goes on in the day before or after")
    return result
