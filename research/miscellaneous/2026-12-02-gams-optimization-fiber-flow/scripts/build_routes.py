"""Cache loaded and empty truck routes and screen them against study boundaries."""

import argparse
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from pyproj import Geod, Transformer
from shapely.geometry import LineString, MultiLineString, box
from shapely import transform as transform_arrays, union_all

ROOT = Path(__file__).resolve().parents[1]
SPATIAL = ROOT / "data/spatial"
ROUTING = ROOT / "data/routing"
PROCESSED = ROOT / "data/processed"
ENDPOINT = "https://valhalla1.openstreetmap.de/route"
EXTERNAL_ORIGINS = {"abHinton": {"bc90"}, "mnFalls": {"on2114", "on1301", "on2590"}}
# Wave Place is tagged access=no on the industrial side. The route terminates on its
# public approach, approximately 700 m from the official Harmac facility point.
ROAD_APPROACH = {"bc488": (-123.86754, 49.13286)}
PROVINCES = {"BC": "British Columbia", "ON": "Ontario", "AB": "Alberta", "MN": "Minnesota"}
GEOD = Geod(ellps="WGS84")
PROJECT = Transformer.from_crs(4326, 3347, always_xy=True).transform
UNPROJECT = Transformer.from_crs(3347, 4326, always_xy=True).transform


def decode(shape):
    """Decode Valhalla's six-decimal encoded polyline into longitude/latitude."""
    last = [0, 0]
    cursor = 0
    coords = []
    while cursor < len(shape):
        for coordinate in range(2):
            value = shift = 0
            while True:
                code = ord(shape[cursor]) - 63
                cursor += 1
                value |= (code & 31) << shift
                if code < 32:
                    break
                shift += 5
            last[coordinate] += ~(value >> 1) if value & 1 else value >> 1
        coords.append([last[1] / 1e6, last[0] / 1e6])
    return coords


def get_route(session, origin, destination, endpoint):
    coordinates = [ROAD_APPROACH.get(site.facility_id, (site.longitude, site.latitude))
                   for site in (origin, destination, origin)]
    locations = [{"lon": lon, "lat": lat, "type": "break"} for lon, lat in coordinates]
    payload = {"locations": locations, "costing": "truck", "units": "kilometers",
               "costing_options": {"truck": {"height": 4.1, "width": 2.6, "length": 22.0, "weight": 38.0,
                                             "axle_load": 9.0, "exclude_unpaved": True, "use_ferry": 0}},
               "directions_type": "instructions"}
    reply = session.get(endpoint, params={"json": json.dumps(payload, separators=(",", ":"))}, timeout=35)
    stamp = datetime.now(timezone.utc).isoformat()
    if reply.status_code in (400, 404):
        try:
            error = reply.json()
        except ValueError:
            reply.raise_for_status()
        if "error_code" in error:
            return {"error": error.get("error", "Unroutable"), "retrieved_utc": stamp}
    reply.raise_for_status()
    data = reply.json()
    legs = data["trip"]["legs"]
    ferry = any(m.get("type") in (28, 29) or m.get("travel_type") == "ferry"
                for leg in legs for m in leg.get("maneuvers", []))
    return {"legs": [{"km": leg["summary"]["length"], "seconds": leg["summary"]["time"],
                      "shape": decode(leg["shape"])} for leg in legs],
            "ferry": ferry, "retrieved_utc": stamp, "endpoint": endpoint, "request": payload}


def eligibility(origin, destination, distance):
    if destination.facility_id in EXTERNAL_ORIGINS:
        return "" if origin.facility_id in EXTERNAL_ORIGINS[destination.facility_id] else "Outside external scenario"
    if (origin.region == "Vancouver Island") != (destination.region == "Vancouver Island"):
        return "Island–mainland ferry excluded"
    if (origin.facility_id, destination.facility_id) == ("on3401", "on3412"):
        return "Adjacent integrated transfer reserved outside study"
    if distance > (365 if origin.study_province == "BC" else 405):
        return "Outside geodesic acquisition screen"
    return ""


def screened(route, origin, destination, allowed, geodesic):
    if "error" in route:
        return "Routing service: " + route["error"]
    if route["ferry"]:
        return "Ferry detected"
    if len(route["legs"]) != 2:
        return "Incomplete round trip"
    for index, leg in enumerate(route["legs"]):
        way = leg["shape"]
        line = LineString(way)
        endpoints = (origin.geometry, destination.geometry)
        if index:
            endpoints = endpoints[::-1]
        if max(abs(GEOD.inv(*expected.coords[0], *actual)[2]) for expected, actual in zip(endpoints, (way[0], way[-1]))) > 1700:
            return "Facility point too far from routed endpoint"
        if leg["km"] < geodesic - 3.4:
            return "Route shorter than geodesic after snap allowance"
        mapped = abs(GEOD.line_length(*zip(*way))) / 1000
        if abs(mapped - leg["km"]) > max(0.7, 0.03 * leg["km"]):
            return "Geometry length differs from service distance"
        if transform_arrays(line, PROJECT, interleaved=False).difference(allowed).length > 1500:
            return "Route leaves allowed jurisdiction (generalized boundary screen)"
    cap = 750 if destination.province == "AB" else 660
    if sum(leg["km"] for leg in route["legs"]) > 2 * cap:
        return f"Outside {cap} km round-trip average operating envelope"
    return ""


def run(refresh, endpoint):
    facilities = gpd.read_file(SPATIAL / "facilities.geojson").to_crs(4326)
    bounds = gpd.read_file(SPATIAL / "boundaries.geojson").to_crs(3347)
    geometries = {r.name: r.geometry for r in bounds.itertuples(index=False)}
    # Natural Earth's generalized border can misclassify Canadian road segments
    # near the 49th parallel in southeastern BC. Admit only the inland strip
    # north of 49.001°N, using the International Boundary Commission reference.
    strip_wgs84 = box(-120.85, 49.001, -114.08, 49.13).segmentize(0.05)
    kootenay_strip = gpd.GeoSeries([strip_wgs84], crs=4326).to_crs(3347).iloc[0]
    cache_path = ROUTING / "route_cache.json.gz"
    cache = json.loads(gzip.decompress(cache_path.read_bytes())) if cache_path.exists() else {}
    rows, lines = [], []
    last = 0.0
    with requests.Session() as session:
        session.headers["User-Agent"] = "FibreFlowResearch/1.0 (static research reproducibility; sequential)"
        for origin in facilities[facilities.facility_type == "sawmill"].itertuples(index=False):
            destinations = facilities[(facilities.study_province == origin.study_province) & (facilities.facility_type != "sawmill")]
            for dest in destinations.itertuples(index=False):
                key = f"{origin.facility_id}-{dest.facility_id}"
                distance = GEOD.inv(origin.longitude, origin.latitude, dest.longitude, dest.latitude)[2] / 1000
                row = {"route_id": key, "study_province": origin.study_province, "origin": origin.facility_id,
                       "destination": dest.facility_id, "geodesic_km": distance,
                       "configuration": "domestic" if origin.province == dest.province else "extended"}
                reason = eligibility(origin, dest, distance)
                stored = cache.get(key, {})
                locations = stored.get("request", {}).get("locations")
                route_point = ROAD_APPROACH.get(dest.facility_id, (dest.longitude, dest.latitude))
                if key in cache and (locations is None and dest.facility_id in ROAD_APPROACH or
                                     locations and (locations[1]["lon"], locations[1]["lat"]) != route_point):
                    cache.pop(key)
                if not reason and key not in cache and refresh:
                    time.sleep(max(0, 1.15 + last - time.monotonic()))
                    last = time.monotonic()
                    try:
                        cache[key] = get_route(session, origin, dest, endpoint)
                        cache_path.write_bytes(gzip.compress(json.dumps(cache, separators=(",", ":")).encode(), mtime=0))
                    except requests.RequestException as error:
                        print(f"{key}: {error}", flush=True)
                    else:
                        print(key, len(cache), flush=True)
                if not reason and key in cache:
                    allowed = union_all([geometries[PROVINCES[p]] for p in {origin.province, dest.province}]).buffer(4500)
                    if origin.province == dest.province == "BC":
                        allowed = allowed.union(kootenay_strip)
                    result = cache[key]
                    reason = screened(result, origin, dest, allowed, distance)
                    row["retrieved_utc"] = result["retrieved_utc"]
                    if not reason:
                        row.update(loaded_km=result["legs"][0]["km"], empty_km=result["legs"][1]["km"],
                                   loaded_hours=result["legs"][0]["seconds"] / 3600,
                                   empty_hours=result["legs"][1]["seconds"] / 3600,
                                   method="Valhalla truck; recommended path; OSM" +
                                   ("; public approach only" if dest.facility_id in ROAD_APPROACH else ""))
                        source = MultiLineString([leg["shape"] for leg in result["legs"]])
                        plotted = transform_arrays(source, PROJECT, interleaved=False).simplify(70, preserve_topology=True)
                        lines.append({**row, "geometry": transform_arrays(plotted, UNPROJECT, interleaved=False)})
                elif not reason:
                    reason = "No cached response available"
                rows.append({**row, "eligible": not reason, "exclusion_reason": reason})
    pd.DataFrame(rows).to_csv(ROUTING / "distance_matrix.csv", index=False)
    gpd.GeoDataFrame(lines, crs=4326).to_file(SPATIAL / "routes.geojson", driver="GeoJSON")
    cache_path.write_bytes(gzip.compress(json.dumps(cache, separators=(",", ":")).encode(), mtime=0))
    print(pd.DataFrame(rows).groupby(["study_province", "eligible", "exclusion_reason"], dropna=False).size())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Request missing routes, sequentially; retain the cache.")
    parser.add_argument("--endpoint", default=ENDPOINT, help="Valhalla endpoint, including /route.")
    args = parser.parse_args()
    run(args.fetch, args.endpoint)
