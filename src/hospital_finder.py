"""
Finds nearby hospitals using OpenStreetMap's free, keyless APIs:
- Nominatim: geocodes a place name (city, address, area) to lat/lon
- Overpass: queries OSM for amenity=hospital nodes/ways within a radius

No API key needed. Biased toward India by default (countrycodes="in"),
since Nominatim otherwise ranks global results and can silently return
a same-named place in the wrong country for ambiguous Indian place
names. Pass country_bias="" to search globally instead.

Distances are approximate (straight-line, via the haversine formula),
not driving distance.

Two Overpass mirrors are tried in order, since the main public
instance (overpass-api.de) is a shared free service that frequently
rate-limits or times out under load.
"""
import math
import requests

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
HEADERS = {"User-Agent": "medbot-research-project/1.0 (student project, hospital lookup)"}


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def geocode_location(place: str, country_bias: str = "in"):
    """Returns (lat, lon) for a place name, or None if not found/failed.

    country_bias: ISO 3166-1 alpha-2 code (lowercase) to restrict
    results to, e.g. "in" for India. Pass "" to search globally.
    """
    params = {"q": place, "format": "json", "limit": 1}
    if country_bias:
        params["countrycodes"] = country_bias
    try:
        resp = requests.get(NOMINATIM_URL, params=params, headers=HEADERS, timeout=8)
        resp.raise_for_status()
        results = resp.json()
    except (requests.RequestException, ValueError):
        return None
    if not results:
        # Fall back to an unrestricted search if the biased search found
        # nothing (e.g. the place name doesn't match India in Nominatim's
        # index), rather than returning empty when a global search might
        # still resolve it.
        if country_bias:
            return geocode_location(place, country_bias="")
        return None
    return float(results[0]["lat"]), float(results[0]["lon"])


def _query_overpass(query: str):
    """Tries each Overpass mirror in turn, returns elements list or []."""
    for url in OVERPASS_URLS:
        try:
            resp = requests.post(url, data={"data": query}, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            return resp.json().get("elements", [])
        except (requests.RequestException, ValueError):
            continue
    return []


def find_nearby_hospitals(place: str, radius_km: float = 10, max_results: int = 5,
                           country_bias: str = "in") -> list:
    """Returns up to max_results hospitals near `place`, sorted by
    approximate distance, as a list of {name, address, distance_km}.
    Returns an empty list (never raises) if geocoding or the lookup
    fails, so this never breaks a chat turn."""
    coords = geocode_location(place, country_bias)
    if not coords:
        return []
    lat, lon = coords
    radius_m = int(radius_km * 1000)

    query = f"""
    [out:json][timeout:10];
    (
      node["amenity"="hospital"](around:{radius_m},{lat},{lon});
      way["amenity"="hospital"](around:{radius_m},{lat},{lon});
    );
    out center {max_results * 4};
    """
    elements = _query_overpass(query)

    hospitals = []
    for el in elements:
        tags = el.get("tags", {})
        name = tags.get("name")
        if not name:
            continue
        el_lat = el.get("lat") or el.get("center", {}).get("lat")
        el_lon = el.get("lon") or el.get("center", {}).get("lon")
        if el_lat is None or el_lon is None:
            continue
        dist = _haversine_km(lat, lon, el_lat, el_lon)
        address_parts = [tags.get(k) for k in
                          ("addr:housenumber", "addr:street", "addr:city") if tags.get(k)]
        address = ", ".join(address_parts) if address_parts else "(address not available)"
        hospitals.append({"name": name, "address": address, "distance_km": round(dist, 1)})

    hospitals.sort(key=lambda h: h["distance_km"])
    # de-dupe by name (OSM sometimes has both a node and a way for the same hospital)
    seen_names, deduped = set(), []
    for h in hospitals:
        if h["name"] not in seen_names:
            seen_names.add(h["name"])
            deduped.append(h)

    return deduped[:max_results]