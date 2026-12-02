"""Generate compact projected map paths and a static source catalogue."""

import csv
import json
from pathlib import Path

import geopandas as gpd
from pyproj import Transformer
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
SPATIAL = ROOT / "data/spatial"
RESULTS = ROOT / "results"
LABELS = {
    "BC": [("Prince George", -122.75, 53.917, 10, -10), ("Quesnel", -122.49, 52.98, 10, -7),
           ("Williams Lake", -122.14, 52.13, -10, -5), ("Kamloops", -120.33, 50.68, -10, 13),
           ("Castlegar", -117.66, 49.33, -8, 14), ("Radium", -116.1, 50.625, 9, -7),
           ("Nanaimo", -123.95, 49.16, -9, -9), ("Crofton", -123.66, 48.87, 10, 13),
           ("STRAIT OF GEORGIA", -123.95, 49.88, -4, -2), ("ALBERTA", -116.3, 52.52, 0, 0),
           ("WASHINGTON", -119.7, 48.6, 0, 0), ("Hinton", -117.569, 53.415, 8, -8)],
    "ON": [("Dryden", -92.84, 49.78, -8, -8), ("Ignace", -91.76, 49.42, -8, -9),
           ("Atikokan", -91.64, 48.76, -9, 15), ("Thunder Bay", -89.27, 48.38, 8, 13),
           ("Hornepayne", -84.67, 49.21, 8, 15), ("Hearst", -83.67, 49.69, -11, -9),
           ("Kapuskasing", -82.42, 49.41, 8, -10), ("Chapleau", -83.43, 47.84, 8, 13),
           ("Timmins", -81.35, 48.48, 8, -8), ("LAKE SUPERIOR", -87.4, 47.6, 0, 0),
           ("MINNESOTA", -93.0, 47.97, 0, 0), ("International Falls", -93.3867, 48.6005, -9, 15)],
}


def province_maps():
    facilities = gpd.read_file(SPATIAL / "facilities.geojson")
    boundaries = gpd.read_file(SPATIAL / "boundaries.geojson")
    routes = gpd.read_file(SPATIAL / "routes.geojson")
    inland_strip = box(-120.85, 49.001, -114.08, 49.13).segmentize(.05)
    bc = boundaries.name == "British Columbia"
    south = boundaries.name.isin(("Washington", "Idaho", "Montana"))
    boundaries.loc[bc, "geometry"] = boundaries.loc[bc, "geometry"].union(inland_strip)
    boundaries.loc[south, "geometry"] = boundaries.loc[south, "geometry"].difference(inland_strip)
    output = {}
    for province, crs, name in (("BC", 3005, "British Columbia"), ("ON", 3347, "Ontario")):
        sites = facilities[facilities.study_province == province].to_crs(crs)
        xmin, ymin, xmax, ymax = sites.total_bounds
        mid_x, mid_y = (xmin + xmax) / 2, (ymin + ymax) / 2
        # Keep common map extents across all views and some space for labels.
        scale = min(455 / (xmax - xmin), 270 / (ymax - ymin))
        world_clip = box(mid_x - 290 / scale, mid_y - 195 / scale, mid_x + 290 / scale, mid_y + 195 / scale)

        def pixel(x, y):
            return [round(280 + (x - mid_x) * scale, 2), round(185 - (y - mid_y) * scale, 2)]

        def path_string(coordinates, close=False):
            return "M" + "L".join(f"{a:g},{b:g}" for a, b in (pixel(x, y) for x, y in coordinates)) + ("Z" if close else "")

        background = []
        for row in boundaries.to_crs(crs).itertuples(index=False):
            polys = row.geometry.intersection(world_clip).simplify(550)
            if polys.is_empty:
                continue
            paths = []
            for item in getattr(polys, "geoms", [polys]):
                if item.geom_type == "Polygon":
                    paths.extend(path_string(ring.coords, True) for ring in (item.exterior, *item.interiors))
            background.append({"name": row.name, "focus": row.name == name, "path": "".join(paths)})
        links = {r.route_id: path_string(r.geometry.geoms[0].simplify(160).coords) for r in
                 routes[routes.study_province == province].to_crs(crs).itertuples(index=False)}
        coder = Transformer.from_crs(4326, crs, always_xy=True)
        place = [{"label": label, "position": pixel(*coder.transform(lon, lat)), "dx": dx, "dy": dy,
                  "region": label.isupper()} for label, lon, lat, dx, dy in LABELS[province]]
        output[province] = {"bounds": background, "routes": links, "labels": place, "projection": f"EPSG:{crs}",
                            "sites": {r.facility_id: pixel(r.geometry.x, r.geometry.y) for r in sites.itertuples(index=False)},
                            "km100": scale * 100_000}
    return output


if __name__ == "__main__":
    with (ROOT / "sources.csv").open(encoding="utf8", newline="") as file:
        reader = csv.DictReader(file)
        refs = list(reader)
    assert reader.fieldnames and all(None not in row and None not in row.values() for row in refs)
    payload = {"maps": province_maps(), "sources": refs}
    (RESULTS / "web-data.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
