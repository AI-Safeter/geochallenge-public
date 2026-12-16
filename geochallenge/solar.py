"""Solar position (NOAA algorithm) and shadow-based latitude estimation.

Inspired by Bellingcat's ShadowFinder: if you know (or can bound) when a photo
was taken and can measure the shadow direction and length ratio, you can
intersect the sun's possible positions to get candidate latitude bands.
"""
import math
from datetime import datetime, timedelta

from .util import clamp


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


def shadow_search(date_str, time_str, utc_offset_hours, shadow_bearing, length_ratio,
                  elev_tol=2.5, az_tol=10.0):
    """Find lat/lon candidates matching an observed shadow.

    shadow_bearing: compass direction (deg from north) the shadow points to.
    length_ratio:   shadow length / object height.
    """
    day = datetime.strptime(date_str, "%Y-%m-%d")
    hour, minute = (int(part) for part in time_str.split(":"))
    utc = day.replace(hour=hour, minute=minute) - timedelta(minutes=round(utc_offset_hours * 60))
    target_elev = _deg(math.atan(1.0 / max(length_ratio, 1e-6)))
    sun_azimuth = (shadow_bearing + 180.0) % 360.0
    cells = {}
    matches = []
    for lat in range(-60, 71):
        for lon in range(-180, 180, 3):
            elev, az = solar_position(utc, lat, lon)
            if elev <= 0:
                continue
            if abs(elev - target_elev) <= elev_tol:
                full = angular_diff(az, sun_azimuth) <= az_tol
                cells[(lat, lon)] = "#" if full else "."
                if full:
                    matches.append({"lat": lat, "lon": lon,
                                    "sun_elevation": round(elev, 1),
                                    "sun_azimuth": round(az, 1)})
    lat_values = sorted({match["lat"] for match in matches})
    bands = []
    for lat in lat_values:
        if bands and lat == bands[-1][1] + 1:
            bands[-1][1] = lat
        else:
            bands.append([lat, lat])
    lines = []
    for lat0 in range(66, -66, -6):
        row = []
        for lon0 in range(-180, 180, 6):
            marks = {cells.get((la, lo)) for la in range(lat0, lat0 + 6)
                     for lo in range(lon0, lon0 + 6, 3)} - {None}
            row.append("#" if "#" in marks else "." if marks else " ")
        lines.append("".join(row))
    sample = matches[:: max(1, len(matches) // 12)] if matches else []
    return {
        "utc": utc.strftime("%Y-%m-%d %H:%M"),
        "target_sun_elevation": round(target_elev, 1),
        "expected_sun_azimuth": round(sun_azimuth, 1),
        "n_matches": len(matches),
        "latitude_bands": bands,
        "matches_sample": sample,
        "map": "\n".join(lines),
    }
