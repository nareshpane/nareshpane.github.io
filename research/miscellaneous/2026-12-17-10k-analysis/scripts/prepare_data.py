"""Extract identified historic and current rows with filing-vintage provenance."""
import csv
import json
import re
from datetime import date, timedelta
from pathlib import Path

import pymupdf

from financial_specs import SPECS, OLD, HISTORY_KEYS
from inspect_pdfs import lines
from xbrl_check import corroborate

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/metadata"
OUT = ROOT / "data/processed"
MONEY = re.compile(r"(?<!\w)(?:\(?-?\d[\d,]*(?:\.\d+)?\)?|[—–])(?=\s|\$|$)")
STATEMENTS = ("Income or operations", "Balance sheet", "Cash flows")
POSITIVE = {"capex", "buybacks", "dividends", "tax", "interest"}


def canonical(string):
    return string.casefold().replace("’", "'").replace("ﬁ", "fi").replace("ﬂ", "fl")


def number(token):
    if token in {"—", "–"}:
        return 0
    cleaned = token.replace(",", "")
    if cleaned.startswith("("):
        cleaned = "-" + cleaned[1:-1]
    return float(cleaned) if "." in cleaned else int(cleaned)


def row_hit(page, prefix, columns):
    """Select a named row and preserve its PDF ordinate and original values."""
    occurrence = 1
    if "#" in prefix:
        prefix, occurrence = prefix.split("#")
        occurrence = int(occurrence)
    candidates = []
    for y, line in lines(page):
        if not canonical(line).startswith(canonical(prefix)):
            continue
        matches = list(MONEY.finditer(line))
        if len(matches) < columns:
            continue
        matches = matches[-columns:]
        candidates.append((y, line[:matches[0].start()].rstrip(" $"), [number(m.group()) for m in matches]))
    return candidates[occurrence - 1] if len(candidates) >= occurrence else None


def sources():
    manifest = json.loads((META / "documents.json").read_text(encoding="utf-8"))
    return {m["ticker"]: m for m in manifest}


def from_statements(registry):
    observations = {}
    overlaps = []
    problems = []
    for ticker, (files, page_sets, ends, specs) in SPECS.items():
        issuer = registry[ticker]
        for variant, basename in enumerate(files):
            asset = next(a for a in issuer["assets"] if Path(a["local"]).name == basename)
            with pymupdf.open(ROOT / asset["local"]) as pdf:
                for statement, page_number, mappings in zip(STATEMENTS, page_sets[variant], specs.split("|")):
                    count = 2 if statement == "Balance sheet" else 3
                    page = pdf[page_number - 1]
                    for key, prefix in (line.split("=", 1) for line in mappings.splitlines() if line):
                        if variant and key not in HISTORY_KEYS:
                            continue
                        selected = row_hit(page, OLD.get(ticker, {}).get(key, prefix) if variant else prefix, count)
                        if selected is None:
                            problems.append((ticker, basename, key, prefix))
                            continue
                        y, row_label, numbers = selected
                        for index, amount in enumerate(numbers):
                            offset = 2 * variant + index
                            period = ends[offset]
                            start = None
                            if statement != "Balance sheet":
                                start = ((date.fromisoformat(ends[offset + 1]) + timedelta(days=1)).isoformat()
                                         if offset < 4 else {"AAPL": "2021-09-26", "WMT": "2021-02-01"}.get(ticker, "2021-01-01"))
                            datum = dict(ticker=ticker, period_end=period, period_start=start, metric=key,
                                         value=abs(amount) if key in POSITIVE else amount, displayed_value=amount,
                                         unit="USD/share" if key == "eps" else "USD millions",
                                         scope="See statement label for ownership attribution", statement=statement,
                                         label=row_label, accession=asset.get("accession", issuer["accession"]),
                                         filed=asset.get("filed", issuer["filed"]), sec_url=asset.get("sec_url", issuer["sec_url"]),
                                         pdf_url=asset["url"] + f"#page={page_number}", file_sha256=asset["sha256"],
                                         pdf_page=page_number, pdf_y=round(y, 1), printed_page=None,
                                         source_unit="USD/share" if key == "eps" else "USD millions", xbrl_tag=None,
                                         extraction="Published financial statement row")
                            ident = (ticker, period, key)
                            if ident in observations:
                                original = observations[ident]
                                overlaps.append(dict(ticker=ticker, period_end=period, metric=key,
                                                     selected=original["value"], alternative=datum["value"],
                                                     selected_accession=original["accession"], alternative_accession=datum["accession"]))
                            else:
                                observations[ident] = datum
    earliest = json.loads((META / "earliest-stocks.json").read_text(encoding="utf-8"))
    stock_labels = {"assets": "Total assets", "equity": "Total equity",
                    "parentEquity": "Parent-attributable equity", "liabilities": "Total liabilities",
                    "mezz": "Redeemable noncontrolling interest"}
    for ticker, record in earliest.items():
        period = SPECS[ticker][2][-1]
        for key, amount in record["stocks"].items():
            observations[ticker, period, key] = dict(ticker=ticker, period_end=period, period_start=None,
                metric=key, value=amount/1000 if record["unit"] == "USD thousands" else amount,
                displayed_value=amount, unit="USD millions", source_unit=record["unit"],
                scope="See statement label for ownership attribution", statement="Balance sheet",
                label=stock_labels[key], accession=record["accession"], filed=record["filed"], sec_url=record["url"],
                pdf_url=None, file_sha256=None, pdf_page=None, pdf_y=None, printed_page=record["page"],
                xbrl_tag=None, extraction="Transcribed comparative column from EDGAR HTML")
    return list(observations.values()), overlaps, problems


def pivot(data, registry):
    view = {}
    for ticker, (_, _, ends, _) in SPECS.items():
        by_date = {end: {"end": end, "values": {}, "source": {}, "filings": {}}
                   for end in reversed(ends)}
        for row in data:
            if row["ticker"] != ticker:
                continue
            period = by_date[row["period_end"]]
            period["values"][row["metric"]] = row["value"]
            period["source"][row["metric"]] = row["accession"]
            period["filings"][row["metric"]] = row["sec_url"]
        periods = list(by_date.values())
        for prior, period in zip([None] + periods, periods):
            row = period["values"]
            if ticker == "WMT" and all(k in row for k in ("assets", "equity", "mezz")):
                row["liabilities"] = row["assets"] - row["equity"] - row["mezz"]
            if ticker == "AAPL":
                for relation, label in (("profit", "parentProfit"), ("equity", "parentEquity")):
                    if relation in row:
                        row[label] = row[relation]
            if ticker != "JPM" and all(k in row for k in ("cfo", "capex")):
                row["fcf"] = row["cfo"] - row["capex"]
            if ticker != "JPM" and all(k in row for k in ("cfo", "profit")):
                row["accruals"] = row["profit"] - row["cfo"]
            if "op" in row and "revenue" in row:
                row["operatingMargin"] = row["op"] / row["revenue"]
            if prior:
                p = prior["values"]
                if "assets" in row and "assets" in p and "profit" in row:
                    row["avgAssets"] = (row["assets"] + p["assets"]) / 2
                    row["roa"] = row["profit"] / row["avgAssets"]
                if ticker != "JPM" and "parentEquity" in row and "parentEquity" in p and "parentProfit" in row:
                    row["avgParentEquity"] = (row["parentEquity"] + p["parentEquity"]) / 2
                    if row["avgParentEquity"] > 0:
                        row["roe"] = row["parentProfit"] / row["avgParentEquity"]
                if ticker != "JPM" and all(x in row for x in ("ca", "cl")):
                    row["nwc"] = row["ca"] - row["cl"]
        view[ticker] = {"issuer": registry[ticker], "periods": periods}
    return view


def json_file(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def csv_file(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    registry = sources()
    data, overlaps, problems = from_statements(registry)
    tag_matches = corroborate(data, registry, ROOT)
    result = pivot(data, registry)
    csv_file(OUT / "observations.csv", data)
    json_file(OUT / "financial.json", result)
    csv_file(OUT / "vintage-comparison.csv", overlaps)
    csv_file(OUT / "ratios.csv", [
        dict(ticker=ticker, end=p["end"], **{key: p["values"].get(key) for key in
             ("operatingMargin", "roa", "roe", "nwc", "fcf", "accruals")})
        for ticker, group in result.items() for p in group["periods"]])
    for problem in problems:
        print("Missing named row", *problem, sep=" | ")
    print(f"{len(data)} observations; {len(overlaps)} overlapping observations checked; {tag_matches} iXBRL corroborations")


if __name__ == "__main__":
    main()
