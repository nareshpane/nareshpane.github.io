"""Render selected source regions and derive bounded dictionary-based text measures."""
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re

from PIL import Image
import pymupdf

from inspect_pdfs import lines
from prepare_data import OUT, META, ROOT, sources, json_file, csv_file

# One-based PDF page and vertical viewport fractions. Every crop renders original PDF content.
STANDARD = {
    # cover, contents, risk, balance, income, cash, audit, equity
    "AAPL": (1, 3, (8, .73, .84), 37, 35, 39, 57, 38),
    "XOM": (1, 2, (4, .16, .23), 75, 73, 76, 72, 77),
    "WMT": (1, 3, (13, .055, .13), 54, 52, 56, 49, 55),
    "RCL": (3, 4, (27, .08, .16), 79, 78, 80, 76, 82),
    "JPM": (1, 2, (11, .08, .16), 169, 167, 171, 164, 170),
}
EXTRA = {
    "AAPL": [("apple", "Item 7", "Product and service net sales", 29, .05, .245),
             ("apple", "Item 8 · Note 10", "Term debt maturity ladder", 52, .435, .60),
             ("apple", "Item 7", "Geographic segment sales", 28, .42, .55)],
    "XOM": [("exxon", "Item 8", "Changes in cash and financing", 76, .47, .72),
            ("exxon", "Item 8", "Property and resource assets", 75, .15, .36)],
    "WMT": [("walmart", "Item 7", "Walmart U.S. operating results", 39, .20, .36),
            ("walmart", "Item 8 · Note 6", "Long-term debt maturities", 67, .30, .397)],
    "RCL": [("cruise", "Item 1", "Passengers, capacity and occupancy", 17, .09, .17),
            ("cruise", "Item 7", "Debt, leases and ship orders", 59, .15, .363)],
    "JPM": [("jpm", "Item 7", "Regulatory capital and risk-weighted assets", 96, .17, .40),
            ("jpm", "Item 8", "Loans and credit loss allowance", 169, .22, .346)],
}
# Source window coordinates in PDF points. The larger statement figures retain
# the dates, units and key total rows. Wide company-case crops use 300 DPI.
REGIONS_PT = {
    "AAPL": {
        "contents": (39, 545), "balances": (39, 745), "income": (39, 575), "cash": (39, 378),
        "apple-29": (39, 206), "apple-52": (343, 475), "apple-28": (326, 451),
    },
    "XOM": {
        "contents": (54, 596), "balances": (57, 570), "income": (58, 400), "cash": (54, 293),
        "exxon-76": (54, 647), "exxon-75": (57, 280),
    },
    "WMT": {
        "contents": (42, 442), "balances": (42, 523), "income": (49, 378), "cash": (43, 231),
    },
    "RCL": {
        "contents": (65, 435), "balances": (65, 592), "income": (65, 581), "cash": (38, 320.5),
    },
    "JPM": {
        "contents": (56, 423), "balances": (23, 410), "income": (23, 414), "cash": (24, 252),
        "audits": (24, 63), "jpm-96": (63, 320), "jpm-169": (23, 184.8),
    },
}
PRINTED_OVERRIDES = {("RCL", 27): "23", ("RCL", 76): "F-2", ("RCL", 80): "F-6"}
# These PDF renderings place some headings and rightmost digits close to the paper edges.
WIDE_PAGE_MARGINS = {"XOM", "WMT"}
# Capture complete chosen analysis windows except initial and final partial pages.
TEXT_WINDOWS = {
    "AAPL": {"Business": [(4, 300), (5, 42)], "Risk Factors": [(8, 601), (9, 42)], "MD&A": [(27, 85), (28, 42)]},
    "XOM": {"Business": [(3, 94)], "Risk Factors": [(4, 151), (5, 45)], "MD&A": [(40, 74), (41, 50)]},
    "WMT": {"Business": [(6, 77), (7, 47)], "Risk Factors": [(13, 70), (14, 47)], "MD&A": [(33, 79), (34, 47)]},
    "RCL": {"Business": [(6, 83), (7, 66)], "Risk Factors": [(27, 84), (28, 67)], "MD&A": [(40, 87), (41, 67)]},
    "JPM": {"Business": [(3, 85), (4, 55)], "Risk Factors": [(11, 84), (12, 55)], "MD&A": [(48, 50), (49, 50)]},
}
ITEM_LINE = re.compile(r"^Item\s+(\d+[A-C]?)\.?\s+.+?\s{2,}([A-Z]?-?\d+(?:[–-]\d+)?)$", re.I)


def file_for(issuer):
    ticker = issuer["ticker"].lower()
    name = "jpm-10k.pdf" if ticker == "jpm" else f"{ticker}.pdf"
    return next(a for a in issuer["assets"] if Path(a["local"]).name == name)


def clean_tokens(pdf, windows):
    selected = []
    for num, top in windows:
        page = pdf[num - 1]
        for y, line in lines(page):
            if y < top or y > page.rect.height - 40:
                continue
            words = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?", line)
            if len(words) < 5 or len(re.findall(r"\d", line)) > len(words):
                continue
            if line.casefold().startswith(("item ", "continued on ", "source:", "table of contents")):
                continue
            if line.isupper():
                continue
            selected.append(" ".join(words))
    return re.findall(r"[A-Z]+(?:'[A-Z]+)?", " ".join(selected).replace("’", "'").upper())


def build():
    lexicon_path = ROOT / "data/raw/loughran-mcdonald-1993-2025.csv"
    categories = ("Positive", "Negative", "Uncertainty", "Litigious")
    with lexicon_path.open(encoding="utf-8-sig", newline="") as file:
        words = {row["Word"]: tuple(c for c in categories if int(row[c] or "0") > 0)
                 for row in csv.DictReader(file)}
    lexicon_hash = hashlib.sha256(lexicon_path.read_bytes()).hexdigest()
    text_rows = []
    captures = []
    maps = {}
    for ticker, issuer in sources().items():
        source = file_for(issuer)
        cover, toc, risk, balance, income, cash, audit, equity = STANDARD[ticker]
        configs = [
            ("covers", "Cover", "Registrant and fiscal year", cover, .055, .445),
            ("contents", "Contents", "Filing structure", toc, .085, .44),
            ("risks", "Item 1A", "Risk factors at the item opening", *risk),
            ("balances", "Item 8", "Assets and financing claims", balance, .095, .79 if ticker == "AAPL" else .68),
            ("income", "Item 8", "Revenue and net income", income, .085, .59),
            ("cash", "Item 8", "Operating cash flow and major adjustments", cash, .14, .47),
            ("audits", "Item 8", "Independent auditor report heading", audit, .05, .105),
        ]
        if ticker == "AAPL":
            configs.append(("equity", "Item 8", "Changes in shareholders’ equity", equity, .33, .64))
        configs.extend(EXTRA[ticker])
        with pymupdf.open(ROOT / source["local"]) as pdf:
            toc_rows = [line for _, line in lines(pdf[toc - 1])]
            maps[ticker] = {m.group(1).upper(): m.group(2) for line in toc_rows if (m := ITEM_LINE.match(line))}
            maps[ticker]["pdfPages"] = len(pdf)
            maps[ticker]["sourcePdf"] = source["url"]
            if ticker == "RCL":
                maps[ticker]["5"] = "26"
            for group, item, title, num, a, b in configs:
                page = pdf[num - 1]
                page_lines = lines(page)
                footer = re.fullmatch(r"(?:(?:.*?Form 10-K)[ |]+)?((?:F-)?\d{1,3})", page_lines[-1][1])
                printed = PRINTED_OVERRIDES.get((ticker, num), footer[1] if footer else None)
                if ticker == "JPM" and num > 2:
                    printed = str(num - 2)
                key = f"{group}-{num}"
                regions = REGIONS_PT[ticker]
                region = regions.get(key, regions.get(group))
                top, bottom = region or (page.rect.height * a, page.rect.height * b)
                wider = ticker in WIDE_PAGE_MARGINS
                dpi = 300 if group in {"apple", "exxon", "jpm"} else 260 if region or wider else 220
                margin = .03 if wider else .055
                rect = pymupdf.Rect(page.rect.width * margin, top, page.rect.width * (1 - margin), bottom)
                if group in {"audits", "risks"} and not region:
                    # Keep the excerpt to its heading and immediate surrounding lines.
                    rect.y1 = min(rect.y1, rect.y0 + 48)
                image = page.get_pixmap(dpi=dpi, clip=rect, alpha=False)
                dest = ROOT / "screenshots" / issuer["slug"] / f"{key}.webp"
                dest.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(BytesIO(image.tobytes("png"))) as photo:
                    photo.save(dest, "WEBP", quality=88, method=6)
                captures.append(dict(group=group, item=item, title=title, ticker=ticker,
                                     page=num, printed_page=printed, path=dest.relative_to(ROOT).as_posix(), width=image.width,
                                     height=image.height, sec_url=issuer["sec_url"],
                                     source=f'{source["url"]}#page={num}', fiscal_end=issuer["fiscal_end"],
                                     crop=[round(v, 2) for v in rect], dpi=dpi))
            for item, windows in TEXT_WINDOWS[ticker].items():
                tokens = clean_tokens(pdf, windows)
                counts = dict.fromkeys(categories, 0)
                for token in tokens:
                    for category in words.get(token, ()):
                        counts[category] += 1
                n = len(tokens)
                assert n > 250, (ticker, item, n)
                text_rows.append(dict(ticker=ticker, scope=item, accession=issuer["accession"],
                    pages="; ".join(f"{num} from y={top} pt" for num, top in windows),
                    tokens=n, positive=counts["Positive"], negative=counts["Negative"],
                    uncertainty=counts["Uncertainty"], litigious=counts["Litigious"],
                    tone=(counts["Positive"] - counts["Negative"]) / n,
                    source=issuer["sec_url"], rendering=f'{source["url"]}#page={windows[0][0]}',
                    dictionary_sha256=lexicon_hash, document_sha256=source["sha256"]))
    json_file(META / "screenshots.json", captures)
    json_file(META / "items.json", maps)
    csv_file(OUT / "text-measures.csv", text_rows)
    json_file(OUT / "text-measures.json", text_rows)
    print(f"{len(captures)} captures, {len(text_rows)} filing samples, {sum(s['tokens'] for s in text_rows):,} tokens")


if __name__ == "__main__":
    build()
