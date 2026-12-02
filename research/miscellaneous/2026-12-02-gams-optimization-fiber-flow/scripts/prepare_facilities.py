"""Join physical sites to provincial geometry and derive the sample margins."""

import csv
import io
import json
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
from openpyxl import load_workbook
from pyproj import Geod
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
DATA = ROOT / "data/processed"
SPATIAL = ROOT / "data/spatial"
YEAR = "2025"
GEOS = ("British Columbia", "British Columbia coast", "British Columbia interior", "Ontario")
FUELS = {"BC": "Vancouver, British Columbia", "ON": "Toronto, Ontario"}
FIBRES = ("chips", "fines", "bark")
GEOD = Geod(ellps="WGS84")
DESTINATION_MIX = {"pulp": {"chips": 1.0}, "panel": {"fines": 1.08},
                   "pellet": {"fines": 0.90}, "bioenergy": {"bark": 0.65, "fines": 0.35}}
EXTERNAL = {
    "abHinton": (-117.568992, 53.414597, "Hinton", "AB", "CA"),
    "mnFalls": (-93.3867, 48.6005, "International Falls", "MN", "US"),
}


def annual_tables():
    records = []
    for table in ("chips", "lumber", "diesel"):
        with zipfile.ZipFile(RAW / f"{table}.zip") as archive:
            name = next(name for name in archive.namelist() if not name.endswith("MetaData.csv"))
            for row in csv.DictReader(io.TextIOWrapper(archive.open(name), encoding="utf-8-sig", errors="replace")):
                if row["REF_DATE"][:4] != YEAR:
                    continue
                product = row.get("North American Product Classification System (NAPCS)", row.get("Type of fuel"))
                if table == "diesel":
                    eligible = row["GEO"] in FUELS.values() and product == "Diesel fuel at self service filling stations"
                else:
                    eligible = row["GEO"] in GEOS and (
                        "production" in product or table == "chips" and ("shipments" in product or "stocks" in product)
                    )
                if eligible:
                    records.append({"table": table, "month": row["REF_DATE"], "geography": row["GEO"],
                                    "series": product, "unit": row["UOM"], "scale": row["SCALAR_FACTOR"],
                                    "value": row["VALUE"], "quality": row["STATUS"]})
    if records:
        pd.DataFrame(records).to_csv(DATA / "monthly_anchors.csv", index=False)


def margins():
    monthly = pd.read_csv(DATA / "monthly_anchors.csv")
    groups = monthly.groupby(["table", "geography", "series", "unit", "scale"], dropna=False)
    annual = groups.value.agg(months="count", sum="sum", mean="mean").reset_index()
    annual.loc[annual.months != 12, ["sum", "mean"]] = None
    stock_mask = annual.series.str.contains("stocks")
    annual.loc[stock_mask, ["sum", "mean"]] = None
    december = monthly[monthly.month == f"{YEAR}-12"][["geography", "series", "value"]]
    december = december[december.series.str.contains("stocks")].rename(columns={"value": "december_stock"})
    annual = annual.merge(december, on=["geography", "series"], how="left")
    annual.to_csv(DATA / "annual_anchors.csv", index=False)

    def metric(table, geography, series):
        out = annual[(annual.table == table) & (annual.geography == geography) &
                     annual.series.str.startswith(series) & (annual.months == 12)]
        return float(out.iloc[0]["mean" if table == "diesel" else "sum"]) if len(out) else None

    def december_chips(geography):
        row = annual[(annual.table == "chips") & (annual.geography == geography) &
                     annual.series.str.startswith("Softwood chips, stocks")].december_stock.dropna()
        return float(row.iloc[0]) if not row.empty else None

    lumber = {geo: metric("lumber", geo, "Total softwood, production") for geo in GEOS}
    chips = {geo: metric("chips", geo, "Softwood chips, production") for geo in GEOS}
    interior = chips[GEOS[2]] / lumber[GEOS[2]]
    parameters = {
        "year": int(YEAR), "lumber_km3": lumber, "chips_kodmt": chips,
        "chips_shipments_kodmt": {geo: metric("chips", geo, "Softwood chips, shipments") for geo in GEOS},
        "chips_december_stock_kodmt": {geo: december_chips(geo) for geo in GEOS},
        "chip_per_lumber_m3": {"Interior": interior, "Coast": interior * 0.90, "Ontario": 0.23},
        "diesel_cad_l": {province: metric("diesel", geo, "Diesel fuel") / 100 for province, geo in FUELS.items()},
        "recovery": 0.50, "dry_lumber_odmt_m3": 0.43, "fines_odmt_m3": 0.095, "bark_odmt_m3": 0.065,
        "ontario_corporate_anchors": {"greenfirst_actual_mmfbm": 401.1, "greenfirst_capacity_mmfbm": 525,
                                       "domtar_nw_capacity_mmfbm": 514},
    }
    (DATA / "parameters.json").write_text(json.dumps(parameters, indent=2, allow_nan=False) + "\n")
    return parameters


def inventory(parameters):
    bc = gpd.read_file(RAW / "bc.geojson").to_crs(4326)
    on = gpd.read_file(RAW / "on.geojson").to_crs(4326)
    roster = pd.read_csv(DATA / "roster.csv", keep_default_na=False)
    workbook = load_workbook(RAW / "on-2024.xlsx", read_only=True)
    sheet_rows = iter(workbook.active.values)
    headings = next(sheet_rows)
    licences = {str(row[0]): dict(zip(headings, row)) for row in sheet_rows if row[0] is not None}
    workbook.close()
    source_inventory = []
    for province, published in (("BC", bc), ("ON", on)):
        for _, row in published.iterrows():
            source_inventory.append({
                "province": province, "source_id": "bc-inventory" if province == "BC" else "on-inventory",
                "source_facility_code": row.get("MILL_ID", row.get("FACILITY_CODE")),
                "company": row.get("COMPANY_NAME", row.get("FACILITY_COMPANY_NAME")),
                "municipality": row.get("LOCALITY", row.get("LOCATION")),
                "product_or_type": row.get("PRODUCT_CODE", row.get("FACILITY_TYPE")),
                "published_status": row.get("STATUS", row.get("OPERATING_STATUS")),
                "geometry": row.geometry,
            })
    gpd.GeoDataFrame(source_inventory, crs=4326).to_file(SPATIAL / "published_inventory.geojson", driver="GeoJSON")
    rows = []
    for r in roster.to_dict("records"):
        key = r["id"]
        licence = {}
        offset = None
        inventory_status = inventory_date = ""
        if key in EXTERNAL:
            lon, lat, town, province, country = EXTERNAL[key]
            geo = Point(lon, lat)
            location_source = "hinton-loc" if key == "abHinton" else "pca-loc"
        elif r["group"] == "BC":
            code = key.removeprefix("bc").removesuffix("panel")
            record = bc[(bc.MILL_ID == code) & (bc.PRODUCT_CODE == r["product"])].iloc[0]
            geo, town, province, country = record.geometry, record.LOCALITY, "BC", "CA"
            location_source = "bc-inventory"
            inventory_status = record.STATUS
            inventory_date = datetime.fromtimestamp(record.DATE_UPDATED / 1000, timezone.utc).date().isoformat()
            if r["capacity"] == "":
                r["capacity"] = record.EST_AN_CAP_MLN_BOARD_FT if r["kind"] == "sawmill" else record.EST_AN_CAP_000_TONNES * 1000
        else:
            record = on[on.FACILITY_CODE == key.removeprefix("on")].iloc[0]
            assert len(record.geometry.geoms) == 1, key
            geo, town, province, country = record.geometry.geoms[0], record.LOCATION, "ON", "CA"
            location_source = "on-inventory"
            inventory_status = record.OPERATING_STATUS
            inventory_date = datetime.fromtimestamp(record.EFFECTIVE_DATETIME / 1000, timezone.utc).date().isoformat()
            licence = licences.get(key.removeprefix("on"), {})
            if licence.get("Longitude") is not None:
                offset = GEOD.inv(geo.x, geo.y, licence["Longitude"], licence["Latitude"])[2]
        capacity = float(r["capacity"])
        if r["source"] == "greenfirst":
            anchor = parameters["ontario_corporate_anchors"]
            output = capacity * anchor["greenfirst_actual_mmfbm"] / anchor["greenfirst_capacity_mmfbm"]
        else:
            output = float(r["actual"]) if r["actual"] != "" else capacity * float(r["utilization"])
        material = defaultdict(float)
        supply = {f: 0.0 for f in FIBRES}
        demand = supply.copy()
        if r["kind"] == "sawmill":
            # One million board feet is 2,359.737216 nominal cubic metres.
            volume = output * 2359.737216
            area = "Ontario" if province == "ON" else "Coast" if r["region"] == "Vancouver Island" else "Interior"
            chip_rate = parameters["chip_per_lumber_m3"][area]
            material.update(lumber=volume * parameters["dry_lumber_odmt_m3"],
                            chips=volume * chip_rate, fines=volume * parameters["fines_odmt_m3"],
                            bark=volume * parameters["bark_odmt_m3"])
            material["dry_log_input"] = material["lumber"] / parameters["recovery"]
            material["other"] = material["dry_log_input"] - sum(material[f] for f in ("lumber", *FIBRES))
            if material["other"] < 0:
                raise ValueError(f"Mass balance failed for {key}")
            supply = {f: material[f] * float(r["contestable"]) for f in FIBRES}
        else:
            # ADMT refers to pulp at 90% dry matter. The 47% kraft yield is an engineering assumption.
            multiplier = 0.90 / 0.47 if r["kind"] == "pulp" else 1.0
            if key == "on3506":
                multiplier = 0.9 * 0.74 / 0.86  # paper dry fraction, virgin mechanical share and pulping yield
            if key == "mnFalls":
                multiplier = 1.0  # scenario already specified in ODMT chips
            demand.update({f: output * float(r["contestable"]) * multiplier * share
                           for f, share in DESTINATION_MIX[r["kind"]].items()})
            if key == "bc948":
                demand["bark"] = output * float(r["contestable"]) * 0.12  # bark as process fuel, separately from pellet fines
        rows.append({
            "facility_id": key, "facility_name": r["facility_name"], "company_name": r["company_name"],
            "facility_type": r["kind"], "study_province": r["group"], "province": province, "country": country,
            "municipality": town, "region": r["region"], "latitude": geo.y, "longitude": geo.x,
            "coordinate_source": location_source, "coordinate_precision": "approximate plant vicinity" if key in EXTERNAL else "published point; gate accuracy unverified",
            "published_inventory_status": inventory_status, "published_inventory_date": inventory_date,
            "licence_workbook_company": licence.get("Facility Name", ""), "licence_location_offset_m": offset,
            "operational_status": r["status"], "status_verification_date": "2026-12-02",
            "production_capacity": capacity, "capacity_unit": r["capacity_unit"],
            "capacity_observation_status": "assumed" if "scenario" in r["capacity_unit"] else "reported (may be a published estimate)",
            "actual_production": r["actual"], "estimated_output": output, "production_reference_year": YEAR,
            "capacity_utilization": output / capacity, "contestable_share": float(r["contestable"]),
            "primary_feedstock": "softwood sawlogs" if r["kind"] == "sawmill" else "wood fibre; see model-grade fields",
            "accepted_fibre_types": "|".join(f for f in FIBRES if demand[f]),
            "estimated_residue_supply": sum(supply.values()), "estimated_residue_demand": sum(demand.values()),
            "data_source_id": r["source"], "observation_status": "reported site; derived or assumed annual fibre margins",
            "confidence_classification": "scenario" if key in EXTERNAL else "public site; uncertain margins", "geometry": geo,
            **{f"supply_{f}": supply[f] for f in FIBRES},
            **{f"demand_{f}": demand[f] for f in FIBRES},
            **{f"mass_{f}": material[f] for f in ("dry_log_input", "lumber", *FIBRES, "other")},
        })
    facilities = gpd.GeoDataFrame(rows, crs=4326)
    assert facilities.facility_id.is_unique
    facilities.to_file(SPATIAL / "facilities.geojson", driver="GeoJSON")
    facilities.drop(columns="geometry").to_csv(DATA / "facilities.csv", index=False)
    return facilities


def boundaries(facilities):
    world = gpd.read_file(f"zip://{RAW / 'boundaries.zip'}").to_crs(4326)
    names = ["British Columbia", "Ontario", "Alberta", "Manitoba", "Quebec", "Washington",
             "Idaho", "Montana", "Minnesota", "Michigan", "Wisconsin", "New York"]
    world.loc[world.name == "Québec", "name"] = "Quebec"
    context = world.loc[world.name.isin(names), ["name", "geometry"]].copy()
    assert set(context.name) == set(names)
    geocheck = context.to_crs(3347)
    geocheck.geometry = geocheck.geometry.buffer(6000)
    points = facilities.to_crs(3347)
    joined = gpd.sjoin(points, geocheck, predicate="within")
    provinces = {"BC": "British Columbia", "ON": "Ontario", "AB": "Alberta", "MN": "Minnesota"}
    valid = joined[joined.province.map(provinces) == joined.name]
    if set(valid.facility_id) != set(facilities.facility_id):
        raise ValueError(f"Boundary screen failed: {set(facilities.facility_id) - set(valid.facility_id)}")
    context.geometry = context.geometry.simplify(0.015, preserve_topology=True)
    context.to_file(SPATIAL / "boundaries.geojson", driver="GeoJSON")


if __name__ == "__main__":
    if all((RAW / f"{table}.zip").exists() for table in ("chips", "lumber", "diesel")):
        annual_tables()
    boundaries(inventory(margins()))
