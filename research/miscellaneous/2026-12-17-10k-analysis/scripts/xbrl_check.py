"""Match selected statement figures to visible, dimension-free iXBRL facts.

The PDF rows remain the source of the observations. A tag is recorded only when
the concept, monetary unit, reporting context and normalized number agree.
"""
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from html import unescape
import re

TAGS = {
    "assets": ("Assets",), "liabilities": ("Liabilities",),
    "equity": ("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "StockholdersEquity"),
    "parentEquity": ("StockholdersEquity",),
    "profit": ("ProfitLoss", "NetIncomeLoss"), "parentProfit": ("NetIncomeLoss",),
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    "op": ("OperatingIncomeLoss",), "cogs": ("CostOfRevenue", "CostOfGoodsAndServicesSold"),
    "rd": ("ResearchAndDevelopmentExpense",), "gross": ("GrossProfit",),
    "cfo": ("NetCashProvidedByUsedInOperatingActivities",),
    "cfi": ("NetCashProvidedByUsedInInvestingActivities",),
    "cff": ("NetCashProvidedByUsedInFinancingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "inventory": ("InventoryNet",), "ca": ("AssetsCurrent",), "cl": ("LiabilitiesCurrent",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",), "sbc": ("ShareBasedCompensation",),
    "ppe": ("PropertyPlantAndEquipmentNet",), "pretax": ("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",),
}
ATTR = re.compile(r'([\w:-]+)\s*=\s*["\']([^"\']*)["\']')
XML_CONTEXT = re.compile(r"<(?:[\w-]+:)?context(?=\s)([^>]*)>(.*?)</(?:[\w-]+:)?context>", re.I | re.S)
IX_FACT = re.compile(r"<ix:nonfraction(?=\s)([^>]*)>(.*?)</ix:nonfraction>", re.I | re.S)


def read_attrs(text):
    return {k.lower(): unescape(v) for k, v in ATTR.findall(text)}


def index_facts(markup):
    contexts = {}
    for attributes, contents in XML_CONTEXT.findall(markup):
        if re.search(r"<(?:[\w-]+:)?(?:explicitMember|typedMember)\b", contents, re.I):
            continue
        period = {}
        for key, value in re.findall(r"<(?:[\w-]+:)?(instant|startDate|endDate)>([\d-]+)", contents, re.I):
            period[key.lower()] = value
        start = period.get("startdate")
        stop = period.get("enddate") or period.get("instant")
        if stop:
            contexts[read_attrs(attributes).get("id")] = (start,stop)
    facts = defaultdict(list)
    for attributes, body in IX_FACT.findall(markup):
        info = read_attrs(attributes)
        interval = contexts.get(info.get("contextref"))
        unit = info.get("unitref", "")
        if not interval or unit.lower() not in {"usd", "u-usd", "u1"}:
            continue
        tag = info.get("name", "")
        if not tag.startswith("us-gaap:"):
            continue
        body = unescape(re.sub(r"<[^>]*>", "", body))
        body = re.sub(r"[\s,]", "", body)
        try:
            display = Decimal(body) if body not in {"—", "–", "-"} else Decimal(0)
            raw = display * Decimal(10) ** int(info.get("scale", "0"))
        except (InvalidOperation, ValueError):
            continue
        if info.get("sign") == "-":
            raw = -raw
        facts[(tag.split(":")[-1], interval)].append((raw, tag, info.get("id"), info.get("contextref")))
    return facts


def corroborate(observations, registry, root):
    indexes = {}
    for ticker, issuer in registry.items():
        asset = next((a for a in issuer["assets"] if a["format"] == "html" and (root / a["local"]).exists()), None)
        if asset:
            markup = (root / asset["local"]).read_text(encoding="utf-8", errors="replace")
            indexes[ticker, issuer["accession"]] = index_facts(markup)
    for row in observations:
        row["xbrl_fact_id"] = None
        row["xbrl_context"] = None
        if row["unit"] != "USD millions" or row["metric"] not in TAGS:
            continue
        index = indexes.get((row["ticker"], row["accession"]), {})
        interval = row["period_start"], row["period_end"]
        target = Decimal(str(row["value"]))*1_000_000
        for concept in TAGS[row["metric"]]:
            candidates = [f for f in index.get((concept,interval), []) if f[0] == target]
            if candidates:
                _, row["xbrl_tag"], row["xbrl_fact_id"], row["xbrl_context"] = candidates[0]
                break
    return sum(bool(r["xbrl_tag"]) for r in observations)
