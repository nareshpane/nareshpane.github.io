# Understanding Form 10-K

The static monograph compares five original filings at the December 17, 2026 research cutoff. Read the sibling HTML file through any static web server. The browser uses local scripts, data, fonts, illustrations and screenshots.

| Registrant | CIK | Fiscal end | Filed | Original accession |
|---|---|---|---|---|
| Apple Inc. | 0000320193 | 2026-09-26 | 2026-11-03 | 0000320193-26-000026 |
| Exxon Mobil Corporation | 0000034088 | 2025-12-31 | 2026-02-18 | 0000034088-26-000045 |
| Walmart Inc. | 0000104169 | 2026-01-31 | 2026-03-13 | 0000104169-26-000055 |
| Royal Caribbean Cruises Ltd. | 0000884887 | 2025-12-31 | 2026-02-11 | 0000884887-26-000007 |
| JPMorgan Chase & Co. | 0000019617 | 2025-12-31 | 2026-02-13 | 0001628280-26-008131 |

## Provenance and redistribution

EDGAR indexes identify the originals. Public searching did not surface a matching 10-K/A. The SEC submissions and full-text search endpoints were unavailable for a complete cutoff check. The manifest retains that limitation. Separate ARS shareholder reports, proxy statements and 8-K earnings releases have different filing roles. Part III can incorporate specified definitive proxy disclosures by reference.

The local archive contains five selected 10-K PDF copies, five historical PDFs, three issuer-hosted HTML files and one additional JPMorgan shareholder annual-report PDF. The latter contains opening shareholder communications and later corporate data. Its PDF pages 197–201 contain the Item 8 consolidated income, balance sheet and cash flow statements used for extraction. The separate JPMorgan 10-K PDF supplies the filing cover, business and risk sections used in the evidence gallery. Apple, ExxonMobil and Walmart PDF versions append material after the main filing. Royal Caribbean’s local PDF is a third-party rendering with two added pages from the provider. The official Form ARS PDF contains the filing and is separately linked.

Full copies are ignored by version control and retained for research. The public archive links to official hosts and includes limited attributable excerpts and documentary crops. A filing’s availability does not establish a republication licence for embedded corporate photographs, artwork or passages. See [17 U.S.C. § 107](https://www.copyright.gov/title17/92chap1.html#107). Original conceptual SVGs use no issuer promotional artwork. KaTeX is licensed under its included MIT licence. The [Loughran–McDonald dictionary](https://sraf.nd.edu/loughranmcdonald-master-dictionary/) remains in the local raw cache under its academic-use terms. Aggregate results and the dictionary checksum are public.

The acquisition script caches responses, waits at least 550 ms between requests and uses backoff on transient errors. Set TENK_USER_AGENT to your name or institution and contact before acquiring sources. When the SEC endpoints are reachable, flags --sec and --facts retrieve originals and check metadata against the SEC submissions feed. Direct network requests returned HTTP 403 here, including to Company Facts. See [SEC EDGAR access guidance](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data).

## Reproduction

Run the following from this asset folder. Use Python 3.11+, Node and Chrome. Playwright and Chrome are needed only for browser validation.

~~~powershell
python -m pip install pymupdf pillow playwright
python scripts/acquire.py --historical --dictionary
python scripts/prepare_data.py
python scripts/evidence.py
python scripts/build.py
node scripts/validate.cjs
python scripts/browser_check.py
~~~

To preview from the repository root, run python -m http.server 8765 --bind 127.0.0.1 and open /research/miscellaneous/2026-12-17-10k-analysis.html.

## Financial measurements

- Observations preserve units, original displayed signs, monetary normalization, period dates, issuer scope, accessions, statement labels, PDF page coordinates, source links, checksums, and iXBRL concepts when confirmed against compatible concepts, dimensions, contexts and values.
- Five annual periods are covered per issuer. Later statement vintages take precedence for overlapping periods and both observations are retained in the overlap audit. Earliest historical stocks were transcribed from the five additional SEC HTML filings referenced in data/metadata/earliest-stocks.json. The earliest Royal Caribbean balance sheet uses USD thousands. The processed series converts to millions without losing the source precision.
- ExxonMobil comparisons use sales and other operating revenue except where the full statement bridge labels its larger top line. JPMorgan’s reported net revenue nets interest expense. Royal Caribbean independently rounds statement components. Bank CapEx/FCF, industrial cash conversion and operating margin are outside the measurement perimeter. ExxonMobil does not present the other industrial issuers’ operating income subtotal.
- CFO minus positive cash PP&E gives analytical FCF. Net income minus CFO gives broad accruals. ROA uses consolidated income over the mean of opening and closing assets. DuPont decomposes parent ROE with parent income and parent book equity. Walmart liabilities derive as total assets less permanent equity and separately reported redeemable noncontrolling interest. JPMorgan’s reported common ROE and its CET1 ratios use distinct regulatory or company definitions.
- The interactive simulations display stated assumptions and include safeguards for impossible transactions, zero or invalid denominators and Gordon terminal growth at or above the discount rate. Fiscal timing, acquisitions, currencies, changes in presentation and divergent business models limit cross-company inference.

## Text measurement

The evidence script renders selected PDF regions to WebP at 220–300 DPI and records the DPI, crop coordinates, page indexes and source URLs. The enlarged Apple, ExxonMobil and JPMorgan company exhibits use 300 DPI. The expanded filing-contents and statement crops use 260 DPI. The JPMorgan auditor figure uses the independent auditor’s report on PDF page 164, and its loans figure includes the allowance and the net loans row on PDF page 169. The text study selects bounded windows of Business, Risk Factors and MD&A. It filters numeric-heavy rows, headings and obvious page furniture and counts alphabetic tokens with possible internal apostrophes. Tone divides the difference between positive and negative matches by all retained tokens. The CSV reports different category counts independently. Column layout and line breaks can affect filtering. The computed results describe selected windows and do not estimate a population or infer improper conduct.

FinBERT, abnormal sentiment, conditional mutual information, text novelty, modified Jones, Beneish and Altman appear as scholarly methods. No contextual classifier, panel regression or distress score is estimated on these five case studies.

## Files

- **documents/** and **data/raw/** preserve ignored local research inputs.
- **screenshots/**, **illustrations/**, **styles/** and **vendor/** contain presentation assets.
- **data/processed/** and **data/metadata/** contain derivatives and manifests.
- **methodology/**, **references/** and **scripts/** contain chapter source, bibliography, acquisition, preparation and validation.
