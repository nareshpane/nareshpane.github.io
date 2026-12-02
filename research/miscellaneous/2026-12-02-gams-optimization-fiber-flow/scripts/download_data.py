"""Retrieve dated public inputs. Network access is required only for acquisition."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
QUERY = "/query?where=1%3D1&outFields=*&outSR=4326&f=geojson"
SOURCES = {
    "bc.geojson": "https://delivery.maps.gov.bc.ca/arcgis/rest/services/whse/bcgw_pub_whse_imagery_and_base_maps/MapServer/55" + QUERY,
    "on.geojson": "https://ws.lioservices.lrc.gov.on.ca/arcgis2/rest/services/LIO_OPEN_DATA/LIO_Open07/MapServer/22" + QUERY,
    "on-2024.xlsx": "https://data.ontario.ca/dataset/d320749e-093a-41ea-97ec-0b01c916a5e5/resource/e672ed0f-384c-475a-988b-eb51ae9cc28e/download/forest_resource_mills_2023-24-en.xlsx",
    "chips.zip": "https://www150.statcan.gc.ca/n1/tbl/csv/16100046-eng.zip",
    "lumber.zip": "https://www150.statcan.gc.ca/n1/tbl/csv/16100017-eng.zip",
    "diesel.zip": "https://www150.statcan.gc.ca/n1/tbl/csv/18100001-eng.zip",
    "boundaries.zip": "https://naturalearth.s3.amazonaws.com/50m_cultural/ne_50m_admin_1_states_provinces_lakes.zip",
}


def fetch(item):
    name, url = item
    target = RAW / name
    if not target.exists():
        response = requests.get(url, timeout=45)
        response.raise_for_status()
        if name.endswith("geojson"):
            payload = response.json()
            if payload.get("type") != "FeatureCollection" or payload.get("exceededTransferLimit"):
                raise ValueError(f"Incomplete feature collection: {name}")
        target.write_bytes(response.content)
    return name, {
        "url": url,
        "bytes": target.stat().st_size,
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "retrieved_utc": datetime.fromtimestamp(target.stat().st_mtime, timezone.utc).isoformat(),
    }


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "retrieval.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch, item): item[0] for item in SOURCES.items()}
        errors = []
        for future, name in futures.items():
            try:
                key, result = future.result()
                manifest[key] = result
                print(key, result["bytes"])
            except Exception as error:
                errors.append(f"{name}: {error}")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if errors:
        raise SystemExit("\n".join(errors))
