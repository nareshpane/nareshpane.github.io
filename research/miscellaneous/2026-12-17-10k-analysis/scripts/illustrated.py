"""Build the study's illustrated sequences and its checked XBRL example."""
from html import escape

DISCLOSURE = (
    ("purchase", "teal", "Orders, contracts and transactions", "A purchase, payment or agreement creates a commercial record."),
    ("ledger", "peach", "Ledgers and accrual estimates", "Entries classify activity and assign it to a reporting period."),
    ("audit", "spring", "Consolidation and audit", "Consolidation eliminates internal balances. Auditors examine the statements and supporting evidence."),
    ("archive", "lavender", "Form 10-K and EDGAR", "The registrant submits its annual filing for public access."),
    ("research", "ocean", "Investor analysis", "Readers compare results, reconcile claims and test assumptions."),
)
SUBMISSION = (
    ("ledger", "teal", "Corporate accounting system", "Ledger balances and disclosures feed the annual statements."),
    ("tagged", "peach", "Form 10-K with inline XBRL", "The filing embeds machine-readable facts in its human-readable presentation."),
    ("archive", "lavender", "SEC EDGAR", "The public filing index identifies the submission, period, and accession."),
)
EDGAR_ROUTES = (
    ("research", "ocean", "Read and interpret", "Investors and analysts read the statement alongside the notes and management’s explanation."),
    ("dataset", "spring", "Extract and compare", "Computational applications transform tagged facts into structured records for analysis."),
)
ENERGY_INPUTS = (
    ("geology", "peach", "Exploration and development", "Identify reservoirs and invest in appraisal, wells and production capacity."),
    ("derrick", "teal", "Upstream production", "Extract oil and gas and prepare the output for shipment or sale."),
    ("pipeline", "ocean", "Transport, storage and trade", "Move feedstocks to processing plants or external customers. Facilities can also buy feedstocks from third parties."),
)
ENERGY_PATHS = (
    ("refining", "spring", "Energy Products", "Refine and market fuels and other petroleum products."),
    ("chemical", "peach", "Chemical Products", "Convert feedstocks into petrochemicals for industrial customers."),
    ("specialty", "lavender", "Specialty Products", "Supply differentiated products such as lubricants and specialty materials."),
)
RETAIL = (
    ("parcels", "peach", "Suppliers", "Buy merchandise. Invoices can create trade payables before settlement."),
    ("warehouse", "teal", "Distribution centres", "Consolidate shipments and hold inventory until it moves to fulfillment."),
    ("fulfillment", "spring", "Stores and digital fulfillment", "Use store shelves, pickup, delivery or shipping to complete orders."),
    ("customer", "peach", "Customers", "Record sales when the applicable recognition criteria are met."),
    ("payments", "teal", "Cash and supplier settlement", "Collect cash or payment receivables and pay invoices on their terms."),
)
FUNDING = (
    ("households", "ocean", "Households and businesses", "Customer deposits are liabilities. Deposit interest and servicing affect funding costs."),
    ("payments", "peach", "Wholesale and other funding", "Market borrowing supplies funding with different costs, maturities and collateral requirements."),
)
BANK = (
    ("institution", "lavender", "Bank balance sheet", "Loans and securities are assets. Deposits and borrowings are liabilities. Equity supplies a loss-absorbing residual claim."),
)
ASSETS = (
    ("contract", "spring", "Loans to borrowers", "Credit creates a loan asset and can create a matching deposit. Loans earn interest and can incur losses."),
    ("securities", "teal", "Securities and capital markets", "Securities earn interest, change in value and can provide liquidity or collateral."),
)
BANK_OUTCOMES = (
    ("payments", "ocean", "Interest and other revenue", "Interest earned less funding interest is net interest income. Fees and trading revenues are separate."),
    ("capital", "peach", "Credit losses, liquidity and capital", "Provisions affect earnings and the allowance. Liquidity meets cash outflows. Regulatory capital absorbs losses and constrains risk-taking."),
)


def pictogram(base, icon):
    return (f'<svg class="flow-art" viewBox="0 0 128 80" aria-hidden="true">'
            f'<use href="{base}/illustrations/economics.svg#{icon}"/></svg>')


def flow_arrow(kind):
    return (f'<svg class="flow-arrow flow-arrow--{kind}" viewBox="0 0 36 12" preserveAspectRatio="none" aria-hidden="true">'
            '<path class="arrow-shaft" d="M2 6H33"/><path d="M26 1L34 6L26 11"/></svg>')


def panels(base, entries, layout="", arrows=()):
    cards = "".join(
        f'<li class="flow-card tone-{tone}">{flow_arrow(arrows[i]) if arrows and arrows[i] else ""}{pictogram(base, icon)}'
        f'<strong>{escape(title)}</strong><p>{escape(copy)}</p></li>'
        for i, (icon, tone, title, copy) in enumerate(entries)
    )
    return f'<ol class="flow-panels {layout}">{cards}</ol>'


def issuer_link(issuers, ticker, label, fragment=""):
    return f'<a href="{escape(issuers[ticker]["sec_url"] + fragment, quote=True)}">{escape(label)}</a>'


def diagram(key, base, issuers):
    if key == "disclosure":
        return ('<figure class="economic-figure" aria-label="Five stages of financial disclosure">'
                f'{panels(base, DISCLOSURE, "flow-sequence")}</figure>')
    if key == "edgar":
        tag = ('<ix:nonFraction unitRef="usd" contextRef="c-20"\n'
               '  decimals="-6" name="us-gaap:Assets"\n'
               '  format="ixt:num-dot-decimal" scale="6"\n'
               '  id="f-175">448,980</ix:nonFraction>')
        xom = issuer_link(issuers, "XOM", "ExxonMobil Form 10-K, Item 8, p. 73", "#f-175")
        return f'''<figure class="economic-figure" aria-labelledby="edgar-figure-caption">
{panels(base, SUBMISSION, "flow-sequence flow-three")}
<div class="flow-connector flow-connector--branch"><span><b aria-hidden="true">↓</b> Two ways to use the same filing</span></div>
{panels(base, EDGAR_ROUTES, "flow-two")}
<figcaption id="edgar-figure-caption">A Form 10-K travels through one filing system. Inline XBRL lets readers and software use the same disclosure through different interfaces.</figcaption>
</figure>
<div class="xbrl-example" aria-label="Verified ExxonMobil total assets fact">
<div class="xbrl-panels">
<section class="flow-card tone-teal">
<h4>Human-readable statement</h4><p>ExxonMobil consolidated balance sheet, millions of dollars</p>
<table><thead><tr><th scope="col">Assets</th><th scope="col" class="num">Dec. 31, 2025</th><th scope="col" class="num">Dec. 31, 2024</th></tr></thead>
<tbody><tr><th scope="row">Total assets</th><td class="num">$448,980</td><td class="num">$453,475</td></tr></tbody></table>
</section>
<section class="flow-card tone-lavender">
<h4>Machine-readable fact</h4><pre><code>{escape(tag)}</code></pre>
</section>
</div>
<dl class="xbrl-fields">
<div><dt>Taxonomy concept</dt><dd><code>us-gaap:Assets</code> identifies the accounting measure.</dd></div>
<div><dt>Context and reporting period</dt><dd><code>c-20</code> identifies ExxonMobil (CIK 0000034088) at the instant December 31, 2025.</dd></div>
<div><dt>Measurement unit and precision</dt><dd><code>usd</code> references <code>iso4217:USD</code>. A scale of 6 multiplies the shown number by 10<sup>6</sup>. <code>decimals="-6"</code> states precision to the nearest million.</dd></div>
</dl>
<p class="xbrl-record"><strong>Structured observation</strong> <span>XOM · 2025-12-31 · Assets · USD 448,980,000,000</span></p>
<p class="source">Statement fragment and inline fact from the same filing. {xom}</p>
</div>'''
    if key == "energy":
        return rf'''<figure class="economic-figure energy-figure" aria-labelledby="energy-figure-caption">
{panels(base, ENERGY_INPUTS, "flow-three flow-linked", (None, "goods", "goods"))}
<div class="energy-branch">
<svg class="energy-path" viewBox="0 0 1200 88" preserveAspectRatio="none" aria-hidden="true">
<path class="energy-wide" d="M1200 0V14Q1200 18 1196 18H604Q600 18 600 22V27 M600 47V84 M0 84V62H1200V84 M-8 76L0 84L8 76 M592 76L600 84L608 76 M1192 76L1200 84L1208 76"/>
<path class="energy-compact" d="M600 0V84 M579 72L600 84L621 72"/>
</svg>
<span>Selected processing and commercial pathways</span>
</div>
{panels(base, ENERGY_PATHS, "flow-three")}
<div class="energy-distribution">
<svg class="energy-path" viewBox="0 0 1200 32" preserveAspectRatio="none" aria-hidden="true">
<path class="energy-wide" d="M0 0V8Q0 12 4 12H1196Q1200 12 1200 8V0 M600 0V29 M592 21L600 29L608 21"/>
<path class="energy-compact" d="M600 0V29 M579 19L600 29L621 19"/>
</svg>
<span>Distribution to wholesale, retail and industrial markets</span>
</div>
<figcaption id="energy-figure-caption">Illustrative petroleum and manufacturing flows. Output can be sold before processing, traded or blended with third-party inputs. The product branches use the filing’s business names. The operating sequence and accounting segment boundaries serve different purposes. {issuer_link(issuers, "XOM", "ExxonMobil Form 10-K, Item 1")}</figcaption>
<div class="reserve-bridge">
<strong>What changes proved reserves?</strong>
<div class="equation">\[R_t=R_{{t-1}}+D_t+I_t+A_t+V_t-Q_t-S_t\]</div>
<p>\(D_t\) represents extensions and discoveries, \(I_t\) improved recovery, \(A_t\) purchases, and \(V_t\) signed revisions. \(Q_t\) is production and \(S_t\) is sales of reserves. The terms follow the filing’s supplemental oil and gas tables and describe reserve volumes in consistent units. {issuer_link(issuers, "XOM", "ExxonMobil Form 10-K, Oil and Gas Reserves")}</p>
</div>
</figure>'''
    if key == "retail":
        return f'''<figure class="economic-figure retail-figure" aria-labelledby="retail-figure-caption">
{panels(base, RETAIL, "flow-linked flow-retail", (None, "goods", "goods", "goods", "cash"))}
<div class="retail-return">
<svg class="retail-return-wide" viewBox="0 0 1200 28" preserveAspectRatio="none" aria-hidden="true">
<path class="arrow-shaft" d="M1200 1V17Q1200 22 1195 22H5Q0 22 0 17V3"/><path d="M-7 11L0 3L7 11"/>
</svg>
<svg class="retail-return-compact" viewBox="0 0 42 12" aria-hidden="true">
<path class="arrow-shaft" d="M40 6H3"/><path d="M10 1L2 6L10 11"/>
</svg>
<strong>Supplier settlement</strong><span>Cash returns to suppliers on agreed invoice terms.</span>
</div>
<figcaption id="retail-figure-caption"><span class="flow-key"><b class="goods-key"></b> Merchandise <b class="cash-key"></b> Payments and settlement</span>
<span>Inventories tie up funds while goods are held. Payment receivables can defer cash collection, and payable terms determine when cash leaves the retailer. Merchandise can be sold before payment to the supplier falls due. This is a conceptual cycle. {issuer_link(issuers, "WMT", "Walmart Form 10-K, Items 1 and 7")}</span></figcaption>
</figure>'''
    if key == "bank":
        return f'''<figure class="economic-figure" aria-labelledby="bank-figure-caption">
{panels(base, FUNDING, "flow-two")}
<div class="flow-connector flow-connector--branch flow-connector--cash"><span><b aria-hidden="true">↓</b> Funding claims and liquidity</span></div>
{panels(base, BANK, "flow-central")}
<div class="flow-connector flow-connector--branch"><span><b aria-hidden="true">↓</b> Interest-earning asset positions</span></div>
{panels(base, ASSETS, "flow-two")}
<div class="flow-connector flow-connector--cash"><span><b aria-hidden="true">↓</b> Income, losses and balance-sheet constraints</span></div>
{panels(base, BANK_OUTCOMES, "flow-two")}
<figcaption id="bank-figure-caption">The arrows represent aggregate positions and cash flows. Loan origination can create a new deposit, and later payments can move deposits across institutions. Managing these flows requires sufficient funding and liquidity as well as capacity under capital rules. The illustration describes the economic relationships at the level of the bank as a whole. {issuer_link(issuers, "JPM", "JPMorganChase Form 10-K, Items 1 and 7")}</figcaption>
</figure>'''
    raise ValueError(key)
