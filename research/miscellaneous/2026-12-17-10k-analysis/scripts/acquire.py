"""Cache research copies outside publication via per-directory ignore rules."""
import argparse
import hashlib
import json
import os
from datetime import datetime, UTC
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = "2026-12-17"
COMPANIES = {
    "AAPL": ("apple", "Apple Inc.", "0000320193", "2026-09-26", "2026-11-03", "0000320193-26-000026", "aapl-20260926.htm"),
    "XOM": ("exxon-mobil", "Exxon Mobil Corporation", "0000034088", "2025-12-31", "2026-02-18", "0000034088-26-000045", "xom-20251231.htm"),
    "WMT": ("walmart", "Walmart Inc.", "0000104169", "2026-01-31", "2026-03-13", "0000104169-26-000055", "wmt-20260131.htm"),
    "RCL": ("royal-caribbean", "Royal Caribbean Cruises Ltd.", "0000884887", "2025-12-31", "2026-02-11", "0000884887-26-000007", "rcl-20251231.htm"),
    "JPM": ("jpmorgan-chase", "JPMorgan Chase & Co.", "0000019617", "2025-12-31", "2026-02-13", "0001628280-26-008131", "jpm-20251231.htm"),
}
APPLE_CDN = "https://s2.q4cdn.com/470004039/files"
XOM_IR = "https://investor.exxonmobil.com/sec-filings/all-sec-filings/content"
WMT_IR = "https://stock.walmart.com/sec-filings/all-sec-filings/content"
WMT_CDN = "https://corporate.walmart.com/content/dam/corporate/documents/newsroom"
JPM_IR = "https://www.jpmorganchase.com/content/dam/jpmc/jpmorgan-chase-and-co/investor-relations/documents"
RCL_ARS = "https://www.sec.gov/Archives/edgar/data/884887/000114036126015411/ef20070162_ars.pdf"
RCL_RENDER = "https://stocklight.com/stocks/us/nyse-rcl/royal-caribbean-cruises/annual-reports/nyse-rcl-2026-10K-26622084.pdf"
MIRRORS = {
    "AAPL": "https://d18rn0p25nwr6d.cloudfront.net/CIK-0000320193/02604af3-8474-4e86-a4e3-ee40435b42e7.html",
    "XOM": f"{XOM_IR}/0000034088-26-000045/xom-20251231.htm",
    "WMT": f"{WMT_IR}/0000104169-26-000055/wmt-20260131.htm",
    "JPM": "https://jpmorganchaseco.gcs-web.com/node/851861/html",
}
PDFS = {
    "AAPL": (f"{APPLE_CDN}/doc_earnings/2026/q4/filing/10K-Q4-2026-as-filed.pdf", "issuer 10-K PDF"),
    "XOM": (f"{XOM_IR}/0000034088-26-000045/0000034088-26-000045.pdf", "issuer-hosted complete submission PDF"),
    "WMT": (f"{WMT_IR}/0000104169-26-000055/0000104169-26-000055.pdf", "issuer-hosted complete submission PDF"),
    "RCL": (RCL_ARS, "Form ARS PDF containing the filing"),
    "JPM": (f"{JPM_IR}/annualreport-2025.pdf", "issuer shareholder annual report containing the filing"),
}
HISTORICAL = {
    "AAPL": (2024, "2024-09-28", "2024-11-01", "0000320193-24-000123", "aapl-20240928.htm",
             f"{APPLE_CDN}/doc_financials/2024/q4/c87043b9-5d89-4717-9f49-c4f9663d0061.pdf", "issuer 10-K PDF"),
    "XOM": (2023, "2023-12-31", "2024-02-28", "0000034088-24-000018", "xom-20231231.htm",
            f"{XOM_IR}/0000034088-24-000018/0000034088-24-000018.pdf", "issuer-hosted complete submission PDF"),
    "WMT": (2024, "2024-01-31", "2024-03-15", "0000104169-24-000056", "wmt-20240131.htm",
            f"{WMT_IR}/0000104169-24-000056/0000104169-24-000056.pdf", "issuer-hosted complete submission PDF"),
    "RCL": (2023, "2023-12-31", "2024-02-21", "0000884887-24-000075", "rcl-20231231.htm",
            "https://stocklight.com/stocks/us/nyse-rcl/royal-caribbean-group/annual-reports/nyse-rcl-2024-10K-24660972.pdf",
            "third-party rendering of EDGAR filing"),
    "JPM": (2023, "2023-12-31", "2024-02-16", "0000019617-24-000225", "jpm-20231231.htm",
            f"{JPM_IR}/annualreport-2023.pdf", "issuer shareholder annual report containing the filing"),
}
LEXICON = "https://drive.usercontent.google.com/download?id=1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF&export=download&confirm=t"


def archive_url(cik, accession):
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}"


def acquire(url, dest, kind):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return True
    headers = {"User-Agent": os.environ["TENK_USER_AGENT"], "Accept-Encoding": "identity"}
    for attempt in range(3):
        time.sleep(0.55 if attempt == 0 else 2 ** attempt)
        try:
            with urlopen(Request(url, headers=headers), timeout=22) as response:
                raw = response.read(80_000_001)
            valid = {"pdf": raw.startswith(b"%PDF-"),
                     "html": b"<html" in raw[:20000].lower() and b"10-k" in raw.lower(),
                     "json": raw.lstrip().startswith(b"{"),
                     "csv": b"Uncertainty" in raw[:5000]}[kind]
            if not valid or len(raw) > 80_000_000:
                raise ValueError("Unexpected response format or size")
            temp = dest.with_suffix(dest.suffix + ".part")
            temp.write_bytes(raw)
            temp.replace(dest)
            print(f"{dest.name} {len(raw):,} bytes", flush=True)
            return True
        except (HTTPError, URLError, TimeoutError, ValueError) as error:
            print(f"{url}: {error}", flush=True)
            if isinstance(error, (HTTPError, ValueError)) and getattr(error, "code", None) not in (429, 500, 502, 503, 504):
                break
    return False


def fetch(cik_selection, sec, facts, historical):
    manifest_path = ROOT / "data/metadata/documents.json"
    prior = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    output = {row["ticker"]: row for row in prior}
    for ticker in cik_selection:
        slug, name, cik, end, filed, acc, filename = COMPANIES[ticker]
        base = archive_url(cik, acc)
        suffix = "html" if ticker == "AAPL" else "htm"
        docs = ROOT / "documents" / slug
        raw = ROOT / "data/raw"
        record = dict(ticker=ticker, slug=slug, company=name, cik=cik, accession=acc, form="10-K",
                      fiscal_end=end, filed=filed, sec_url=f"{base}/{filename}",
                      index=f"{base}/{acc}-index.{suffix}", assets=[],
                      amendments="No matching amendment surfaced in public search. Complete submissions-feed verification unavailable.")
        def preserve(url, local, fmt, role):
            path = docs / local
            relative = path.relative_to(ROOT).as_posix()
            recorded = next((a for a in output.get(ticker, {}).get("assets", []) if a["local"] == relative), None)
            if path.exists() and recorded and recorded["url"] != url:
                return False
            if acquire(url, path, fmt):
                date = datetime.fromtimestamp(path.stat().st_mtime, UTC).date().isoformat()
                record["assets"].append(dict(url=url, local=relative,
                    format=fmt, classification=role, acquired_utc=date,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    redistribution="Local research copy. Official public link provided."))
                return True
            return False
        got_sec = sec and preserve(record["sec_url"], filename, "html", "original EDGAR HTML/iXBRL")
        if not got_sec and ticker in MIRRORS:
            preserve(MIRRORS[ticker], f"{ticker.lower()}-issuer.htm", "html", "issuer-hosted copy of filing HTML")
        url, role = PDFS[ticker]
        pdf_name = f"{ticker.lower()}.pdf"
        if ticker == "RCL":
            preserve(url, pdf_name, "pdf", role) or preserve(RCL_RENDER, pdf_name, "pdf", "third-party rendering of EDGAR filing")
        else:
            preserve(url, pdf_name, "pdf", role)
        if ticker == "JPM":
            preserve("https://jpmorganchaseco.gcs-web.com/static-files/a672aa50-ee93-45fc-9005-516b1c80b6ba",
                     "jpm-10k.pdf", "pdf", "issuer-hosted complete submission PDF") or preserve(
                     "https://ise-prodnr-eu-west-1-data-integration.s3-eu-west-1.amazonaws.com/202602/b5fa3369-b571-4e17-8a4e-bf85c1361033.pdf",
                     "jpm-10k.pdf", "pdf", "third-party hosted PDF of issuer Form 10-K")
        if facts:
            for label, source in (("submissions", f"https://data.sec.gov/submissions/CIK{cik}.json"),
                                  ("companyfacts", f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")):
                path = raw / f"{ticker.lower()}-{label}.json"
                if acquire(source, path, "json") and label == "submissions":
                    filings = json.loads(path.read_text(encoding="utf-8"))["filings"]["recent"]
                    pairs = list(zip(filings["form"], filings["reportDate"], filings["filingDate"], filings["accessionNumber"]))
                    annual = sorted(x for x in pairs if x[0] == "10-K" and x[2] <= CUTOFF)
                    assert max(annual, key=lambda row: row[2]) == ("10-K", end, filed, acc)
                    record["amendments"] = [dict(zip(("form", "report", "filed", "accession"), x))
                                            for x in pairs if x[0] == "10-K/A" and x[1] == end and x[2] <= CUTOFF]
        if historical:
            year, prior_end, prior_filed, prior_acc, prior_file, prior_url, prior_role = HISTORICAL[ticker]
            if preserve(prior_url, f"{ticker.lower()}-{year}.pdf", "pdf", prior_role):
                record["assets"][-1].update(accession=prior_acc, fiscal_end=prior_end, filed=prior_filed,
                    sec_url=f"{archive_url(cik, prior_acc)}/{prior_file}", historical=True)
        if ticker in output:
            combined = {x["local"]: x for x in output[ticker]["assets"] + record["assets"]}
            record["assets"] = list(combined.values())
            if isinstance(output[ticker]["amendments"], list) and isinstance(record["amendments"], str):
                record["amendments"] = output[ticker]["amendments"]
        output[ticker] = record
    manifest_path.write_text(json.dumps([output[t] for t in COMPANIES if t in output], indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tickers", nargs="*", default=list(COMPANIES))
    parser.add_argument("--sec", action="store_true", help="Try original SEC HTML")
    parser.add_argument("--facts", action="store_true", help="Try SEC submissions and company facts")
    parser.add_argument("--dictionary", action="store_true")
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("TENK_USER_AGENT"):
        parser.error("Set TENK_USER_AGENT to your institutional name and contact")
    fetch(args.tickers, args.sec, args.facts, args.historical)
    if args.dictionary:
        acquire(LEXICON, ROOT / "data/raw/loughran-mcdonald-1993-2025.csv", "csv")
