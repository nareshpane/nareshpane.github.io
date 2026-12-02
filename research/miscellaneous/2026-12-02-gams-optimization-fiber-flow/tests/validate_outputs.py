"""Recompute publication metrics directly from the exported allocations."""

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def rows(path):
    with (ROOT / path).open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def match(a, b, absolute=1e-4):
    assert math.isclose(a, b, abs_tol=absolute, rel_tol=1e-9), (a, b)


facilities = rows("data/processed/facilities.csv")
names = {r["facility_id"]: r for r in facilities}
assert len(names) == len(facilities)
manifest = {row["source_id"] for row in rows("sources.csv")}
for facility in facilities:
    assert facility["data_source_id"] in manifest and facility["coordinate_source"] in manifest
    assert -130 < float(facility["longitude"]) < -75 and 40 < float(facility["latitude"]) < 59
    if facility["facility_type"] == "sawmill":
        mass = sum(float(facility["mass_" + f]) for f in ("lumber", "chips", "fines", "bark", "other"))
        match(mass, float(facility["mass_dry_log_input"]))

matrix = rows("data/routing/distance_matrix.csv")
eligible = {r["route_id"]: r for r in matrix if r["eligible"] == "True"}
paths = {r["properties"]["route_id"] for r in read_json("data/spatial/routes.geojson")["features"]}
cache = json.loads(gzip.decompress((ROOT / "data/routing/route_cache.json.gz").read_bytes()))
assert set(eligible) == paths and paths <= set(cache)
web = read_json("results/web-data.json")
study = read_json("results/study.json")
for province, result in study["studies"].items():
    code = province.lower()
    projected = web["maps"][province]
    assert set(projected["routes"]) == {key for key, r in eligible.items() if r["study_province"] == province}
    for scope in ("domestic", "extended"):
        a = rows(f"results/{code}-{scope}-allocation.csv")
        summary = result["summary"][scope]
        assert len(a) == len(result[scope]) == summary["arcs"]
        assert len({r["route_id"] for r in a}) == summary["pairs"]
        for label in ("reference", "optimized"):
            used, served = defaultdict(float), defaultdict(float)
            cost = payloads = distances = carbon = trips = 0.0
            for row, published in zip(a, result[scope], strict=True):
                key = row["route_id"]
                material = row["fibre"]
                sent = float(row[label + "_odmt"])
                assert row["arc_id"] == published["arc_id"] and key in eligible
                assert material in names[row["destination"]]["accepted_fibre_types"].split("|")
                assert sent >= -1e-6 and sent <= float(row["cap_odmt"]) + 1e-4
                assert float(row["loaded_km"]) + 3.4 >= float(eligible[key]["geodesic_km"])
                match(float(row["loaded_km"]), cache[key]["legs"][0]["km"])
                match(float(row["empty_km"]), cache[key]["legs"][1]["km"])
                match(sent, published[label + "_odmt"])
                used[row["origin"], material] += sent
                served[row["destination"], material] += sent
                cost += sent * float(row["cost_cad_odmt"])
                carbon += sent * float(row["co2_t_odmt"])
                payloads += sent
                distances += sent * float(row["loaded_km"])
                trips += sent / float(row["payload_odmt"])
            match(cost, summary[label]["cost"])
            match(carbon, summary[label]["emissions"])
            match(payloads, summary[label]["allocated"])
            match(distances, summary[label]["tonne_km"])
            match(trips, summary[label]["truckloads"])
            for nodes, prefix in ((used, "supply"), (served, "demand")):
                assert all(q <= float(names[site][prefix + "_" + fibre]) + 1e-4 for (site, fibre), q in nodes.items())
        assert summary["reference"]["cost"] >= summary["optimized"]["cost"]
        match(summary["reference"]["allocated"], summary["optimized"]["allocated"])
        if summary["validation"]["solver_status"]:
            assert summary["validation"]["solver_status"]["model"] == 1
            assert summary["validation"]["gams_highs_difference_cad"] < 0.02
    cases = result["scenarios"]
    retained = [s for s in cases if s["family"] == "contract"]
    assert all(a["cost"] <= b["cost"] + .001 for a, b in zip(retained, retained[1:]))
    for scenario in retained:
        match(scenario["allocated"], result["summary"]["domestic"]["optimized"]["allocated"])
    loss = next(s for s in cases if s["family"] == "disruption")
    match(sum(r["disruption_odmt"] for r in result["domestic"]), loss["allocated"])
    assert sum(r["disruption_odmt"] for r in result["domestic"] if r["destination"] == result["closed_facility"]) < 1e-4

print(f"Validated {len(facilities)} facility IDs, {len(eligible)} routed pairs and four allocations against their exported values.")
