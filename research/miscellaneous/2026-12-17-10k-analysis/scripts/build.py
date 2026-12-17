"""Assemble the static monograph and locally hosted browser data."""
from html import escape
import json
from pathlib import PurePosixPath
import re

from prepare_data import ROOT, META, OUT, sources
from illustrated import diagram

BASE = ROOT.name
PARTS = ("I", "II", "III", "IV", "V", "VI")
COMPANY = {
    "AAPL": ("Apple", "Technology and consumer electronics", "Products and Services · outsourced assembly · capital returns"),
    "XOM": ("ExxonMobil", "Integrated energy", "Resource reserves · long investment cycles · commodity exposure"),
    "WMT": ("Walmart", "Retail and wholesale", "High inventory throughput · thin margins · supplier credit"),
    "RCL": ("Royal Caribbean", "Cruise tourism and hospitality", "Fixed ship capacity · advance deposits · fuel exposure"),
    "JPM": ("JPMorganChase", "Banking and financial services", "Deposit funding · credit provisions · regulatory capital"),
}
LAB = {
    "items": ("Explore the four parts and 23 items", "Regulatory evidence"),
    "documentMatrix": ("Locate comparable disclosures", "Filing evidence"),
    "business": ("Follow the operating cycle", "Conceptual animation"),
    "balance": ("Change the opening balance sheet", "Hypothetical"),
    "income": ("From revenue to earnings", "Filing data"),
    "cash": ("Operating, investing and financing flows", "Filing data"),
    "ledger": ("Post a transaction", "Hypothetical"),
    "depreciation": ("Book value and economic value", "Hypothetical"),
    "appleMix": ("Apple product and service sales", "Filing data"),
    "appleAllocation": ("Apple cash allocation", "Filing data"),
    "commodity": ("Commodity prices and a partial downstream offset", "Hypothetical"),
    "retail": ("Price, unit volume and stock turnover", "Hypothetical"),
    "ship": ("The economics of a cruise ship", "Conceptual illustration"),
    "cruise": ("Occupancy and operating leverage", "Hypothetical"),
    "bank": ("Interest income, funding costs and credit losses", "Hypothetical"),
    "cet1": ("Risk weights and regulatory capital", "Hypothetical"),
    "compare": ("Compare economic scale and funding", "Filing data"),
    "mix": ("Five revenue classifications", "Filing data"),
    "returns": ("Reported and calculated profitability", "Filing data and calculations"),
    "dupont": ("Margin × turnover × leverage", "Filing calculations"),
    "working": ("Retail conversion days and cruise deposits", "Filing calculations"),
    "debt": ("When principal comes due", "Filing data"),
    "allocation": ("Operating cash, reinvestment and distributions", "Filing data and calculations"),
    "history": ("Follow the five fiscal years", "Historical filing data"),
    "risk": ("Risk channels across the five filings", "Interpretation of Item 1A"),
    "narrative": ("Compare management’s explanation with the statements", "Filing evidence"),
    "sensitivity": ("Stress an operating or financing channel", "Hypothetical"),
    "accrual": ("From profit to cash realization", "Filing calculations"),
    "dcf": ("Discount-rate and terminal-growth sensitivity", "Hypothetical"),
    "text": ("Sentiment and disclosure genre", "Computed text measures"),
    "entropy": ("Category shares and entropy", "Hypothetical"),
    "synthesis": ("One concept, five business models", "Comparative interpretation"),
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def option_date(end):
    return f'<time datetime="{end}">{end}</time>'


def case_panel(ticker, issuer):
    name, industry, architecture = COMPANY[ticker]
    slug = issuer["slug"]
    return f'''<section class="case case--{ticker.lower()}">
      <svg viewBox="0 0 180 105" aria-hidden="true"><use href="{BASE}/illustrations/industries.svg#{slug}"/></svg>
      <h2><span class="ticker">{ticker}</span>{escape(name)}</h2>
      <p>{escape(industry)}</p><p>Fiscal end {option_date(issuer["fiscal_end"])}</p>
      <p class="case-architecture">{escape(architecture)}</p>
      <div class="case-links"><a href="#{slug}">Case study <span aria-hidden="true">↗</span></a><a href="{issuer["sec_url"]}">Form 10-K</a></div>
      </section>'''


def capture_card(shot, n):
    title = shot["title"]
    file = f'{BASE}/{shot["path"]}'
    caption = f'{shot["ticker"]} · FY end {shot["fiscal_end"]} · {shot["item"]} · PDF p. {shot["page"]}'
    if shot.get("printed_page"):
        caption += f' · printed p. {shot["printed_page"]}'
    return f'''<figure class="shot">
      <button type="button" data-enlarge="{file}" data-caption="{escape(caption)}" aria-label="Enlarge {escape(title)} for {shot["ticker"]}">
      <img src="{file}" loading="lazy" width="{shot["width"]}" height="{shot["height"]}" alt="{escape(shot["ticker"] + ' original filing crop showing ' + title.lower())}"></button>
      <figcaption><strong>Figure {n}. {escape(title)}</strong>{escape(caption)}<br>
      <a href="{shot["sec_url"]}">EDGAR filing</a> · <a href="{shot["source"]}">Rendering page</a></figcaption></figure>'''


def archive(issuers, shots):
    cards = []
    for ticker, issuer in issuers.items():
        cover = next(s for s in shots if s["ticker"] == ticker and s["group"] == "covers")
        official = next((a["url"] for a in issuer["assets"] if a["format"] == "pdf"
                         and a["classification"].startswith("issuer") and not a.get("historical")), "")
        if ticker == "RCL":
            official = "https://www.sec.gov/Archives/edgar/data/884887/000114036126015411/ef20070162_ars.pdf"
        if ticker == "JPM":
            official = "https://jpmorganchaseco.gcs-web.com/static-files/a672aa50-ee93-45fc-9005-516b1c80b6ba"
        cards.append(f'''<section class="tile"><h5>{escape(issuer["company"])} · {ticker}</h5>
          <img width="{cover["width"]}" height="{cover["height"]}" loading="lazy" src="{BASE}/{cover["path"]}" alt="{ticker} Form 10-K cover excerpt">
          <p>Fiscal end {issuer["fiscal_end"]}<br>Filed {issuer["filed"]}<br>CIK {issuer["cik"]}<br>Accession {issuer["accession"]}</p>
          <p><a href="{issuer["index"]}">Filing index</a> · <a href="{issuer["sec_url"]}">EDGAR HTML</a> ·
          <a href="{official}">Official PDF source</a> · <a href="{BASE}/data/processed/{ticker.lower()}.json">Financial series</a> · <a href="#{issuer["slug"]}">Case study</a></p></section>''')
    return ('<p>Full documents are linked to the official public hosts. The manifest records local research copies, '
            'their acquisition routes and checksums. Public screenshots are selected crops used for analysis.</p>'
            f'<div class="tiles archive-grid">{"".join(cards)}</div>')


def downloads():
    rows = [
        ("Financial observations and provenance", "data/processed/observations.csv"),
        ("Historical financial series", "data/processed/financial.json"),
        ("Analytical ratios", "data/processed/ratios.csv"),
        ("Overlap across filing vintages", "data/processed/vintage-comparison.csv"),
        ("Textual analysis", "data/processed/text-measures.csv"),
        ("Source document manifest", "data/metadata/documents.json"),
        ("Document capture manifest", "data/metadata/screenshots.json"),
        ("Research and reproduction guide", "README.md"),
        ("Acquisition script", "scripts/acquire.py"),
        ("Financial extraction script", "scripts/prepare_data.py"),
        ("Text and screenshot script", "scripts/evidence.py"),
    ]
    links = "".join(f'<li><a href="{BASE}/{path}">{name}</a></li>' for name, path in rows)
    sample = '''rr = periods[t]
prev = periods[t - 1]
average_assets = (rr["assets"] + prev["assets"]) / 2
cash_pp_and_e = abs(rr["reported_cash_spend_for_pp_and_e"])
free_cash_flow = rr["cfo"] - cash_pp_and_e
roa = rr["consolidated_net_income"] / average_assets'''
    return f'<ul>{links}</ul><details><summary>Python example for cash reinvestment and ROA</summary><pre><code>{escape(sample)}</code></pre></details>'


def main():
    issuers = sources()
    shots = load(META / "screenshots.json")
    shots_by_name = {PurePosixPath(shot["path"]).stem: shot for shot in shots}
    financial = load(OUT / "financial.json")
    for ticker, row in financial.items():
        (OUT / f"{ticker.lower()}.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    data = dict(financial=financial, text=load(OUT / "text-measures.json"),
                map=load(META / "items.json"), supplements=load(META / "supplemental.json"))
    (OUT / "browser-data.js").write_text("window.TENK = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")

    toc = []
    body = []
    shown_shots = 0

    def numbered_capture(shot):
        nonlocal shown_shots
        shown_shots += 1
        return capture_card(shot, shown_shots)

    def include(match):
        action = match[1]
        key = match[2]
        if action == "widget":
            title, basis = LAB[key]
            return (f'<section class="widget" data-widget="{key}"><h4>{escape(title)}</h4>'
                    f'<p class="basis" data-type="{basis.lower()}">{escape(basis)}</p>'
                    '<div class="workspace"></div><noscript>Enable JavaScript for the interactive figure.</noscript></section>')
        if action == "shot":
            return numbered_capture(shots_by_name[key])
        if action == "shots":
            cards = [numbered_capture(shot) for shot in shots if shot["group"] == key]
            style = "stack" if key == "equity" else "pair"
            return f'<div class="shot-grid shot-grid--{style}" data-gallery="{key}">{"".join(cards)}</div>'
        if action == "diagram":
            return diagram(key, BASE, issuers)
        if action == "source":
            issuer = issuers[key]
            return f'<a class="filing-ref" href="{issuer["sec_url"]}">{key} Form 10-K</a>'
        if action == "archive":
            return archive(issuers, shots)
        if action == "downloads":
            return downloads()
        if action == "references":
            extra = (ROOT / "references/bibliography.html").read_text(encoding="utf-8")
            filings = "".join(f'<li>{escape(i["company"])} (2026). Form 10-K for the fiscal year ended {i["fiscal_end"]}. '
                              f'<a href="{i["index"]}">EDGAR filing detail</a></li>' for i in issuers.values())
            return f'<h4>Primary filings</h4><ul class="refs">{filings}</ul>{extra}'
        raise AssertionError(action)

    groups = sorted((ROOT / "methodology").glob("parts-*.html"))
    part_number = section_number = subsections = 0
    for group in groups:
        for line in group.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                if part_number:
                    toc.append("</details>")
                    body.append("</section></section>")
                roman = PARTS[part_number]
                title = line[2:]
                part_number += 1
                toc.append(f'<details class="toc-group" data-part="{roman}" open><summary>{roman} · {escape(title)}</summary>')
                body.append(f'<section class="part" data-part="{roman}"><header class="part-head"><span class="part-num">Part {roman}</span><h2>{escape(title)}</h2></header>')
            elif line.startswith("## "):
                if body[-1] and not body[-1].endswith("</header>"):
                    body.append("</section>")
                anchor, title = line[3:].split(" | ", 1)
                section_number += 1
                toc.append(f'<a href="#{anchor}">{section_number}. {escape(title)}</a>')
                body.append(f'<section class="chapter" id="{anchor}"><h3><span>{section_number:02}</span>{escape(title)}</h3>')
            elif line.startswith("### "):
                anchor, title = line[4:].split(" | ", 1)
                toc.append(f'<a class="sub" href="#{anchor}">{escape(title)}</a>')
                body.append(f'<h4 id="{anchor}">{escape(title)}</h4>')
                subsections += 1
            else:
                if line.strip():
                    body.append(re.sub(r"\{\{([a-z]+)(?::([\w-]+))?\}\}", include, line))
    body.append("</section></section>")
    toc.append("</details>")
    cases = "\n".join(case_panel(t, i) for t, i in issuers.items())
    katex = f"{BASE}/vendor/katex"
    document = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="A comparative financial, accounting, mathematical and text analysis of five verified Form 10-K annual filings.">
<title>Understanding Form 10-K</title>
<link rel="icon" type="image/svg+xml" href="{BASE}/illustrations/favicon.svg">
<link rel="stylesheet" href="{katex}/katex.min.css">
<link rel="stylesheet" href="{BASE}/styles/study.css">
<script defer src="{katex}/katex.min.js"></script>
<script defer src="{katex}/auto-render.min.js"></script>
<script defer src="{OUT.relative_to(ROOT.parent).as_posix()}/browser-data.js"></script>
<script defer src="{BASE}/scripts/models.js"></script>
<script defer src="{BASE}/scripts/explore.js"></script>
<script defer src="{BASE}/scripts/study.js"></script>
</head>
<body>
<a class="skip" href="#main">Skip to the research</a>
<div class="layout">
<aside class="sidebar"><details id="contents" open><summary><span class="side-label">Contents</span>Form 10-K</summary>
<nav class="toc" aria-label="Table of contents">{"".join(toc)}</nav></details></aside>
<main id="main">
<header class="hero" id="top">
<div class="hero-title">
<div class="hero-heading"><h1>Understanding <span>Form 10-K</span></h1></div>
<p class="subtitle">A Comparative Financial, Mathematical and Economic Investigation of Five Global Corporations</p>
<dl class="meta" aria-label="Creation metadata">
<div><dt><span aria-hidden="true">🗓️</span> Created:</dt><dd><time datetime="2026-12-17">December 17, 2026</time></dd></div>
<div><dt><span aria-hidden="true">🧰</span> Harness:</dt><dd>Codex on Windows</dd></div>
<div><dt><span aria-hidden="true">📑</span> Model:</dt><dd>GPT Sol-6.2</dd></div>
<div><dt><span aria-hidden="true">🧠</span> Reasoning:</dt><dd>High</dd></div>
</dl>
</div>
<p class="lede">A Form 10-K records how a business earns revenue, finances its assets and accounts for the risks it takes. Read across five original annual filings, from the first sale or deposit through the financial statements, then test what their numbers and language can tell us.</p>
<div class="cases">{cases}</div>
</header>
<article aria-label="Research monograph">
{chr(10).join(body)}
</article>
<footer><a href="#top">Back to the title ↑</a></footer>
</main></div>
<dialog id="source-lightbox" aria-labelledby="lightbox-caption"><div class="dialog-head"><strong id="lightbox-caption"></strong><form method="dialog"><button>Close image</button></form></div><img alt=""></dialog>
</body></html>
'''
    (ROOT.parent / f"{BASE}.html").write_text(document, encoding="utf-8")
    print(f"{section_number} chapters, {subsections} labelled subsections, {shown_shots} unique filing figures, {len(LAB)} interactive components")


if __name__ == "__main__":
    main()
