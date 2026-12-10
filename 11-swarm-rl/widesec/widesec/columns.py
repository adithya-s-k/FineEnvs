"""The column menu: what a task can ask for about each company, where its gold value comes from, and the label that
must sit next to it in the filing for the value to count as grounded."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Column:
    id: str
    title: str  # how a request names it
    kind: str  # "money", "number" (plain count), "per_share", "text"
    source: str  # "10-K" or "DEF 14A"
    tags: tuple[str, ...] = ()  # XBRL tags, in priority order; values of later tags are accepted alternatives
    period: str = "duration"  # "duration" (a fiscal-year flow) or "instant" (fiscal-year-end balance)
    label: str = ""  # regex for the line-item label
    fsn_tag: str = ""  # tagged text/number from the Financial Statement and Notes sets
    min_abs: float = 0.0  # smaller values are too easy to match by coincidence
    prior: bool = False  # the prior fiscal year's value, as the same filing reports it (for growth columns)
    hidden: bool = False  # used to compute other columns, never asked for directly
    sign_free: bool = False  # filings print it either way (capex: positive in XBRL, "(1,595)" in cash flows)
    ns: str = "us-gaap"  # XBRL namespace of `tags` ("dei" for cover-page facts)
    unit: str = "USD"  # XBRL unit of `tags`: "USD", "USD/shares", "shares"
    family: str = "general"  # who reports it: "general", "bank", "insurer"
    v2: bool = False  # added for the v2 generator (v1 tasks never use it)
    alias: tuple[str, ...] = ()  # other ways a request may name it (same meaning)

    @property
    def label_re(self) -> re.Pattern:
        return re.compile(self.label, re.I)


def _c(*a, **k) -> Column:
    return Column(*a, v2=True, **k)


_CF = r"\b(net\s+)?cash\s+(flows?\s+)?(provided\s+by|used\s+in|\(used\s+in\)|from|generated\s+(by|from)|provided\s+by\s+\(used\s+in\)|\(used\s+in\)\s+provided\s+by)[^\n]{0,30}"
V2_COLUMNS = [
    # income statement, fiscal-year flows
    _c("gross_profit", "gross profit", "money", "10-K", ("GrossProfit",), label=r"\bgross\s+(profit|margin)\b", min_abs=1e5),
    _c("cost_of_revenue", "cost of revenue", "money", "10-K",
       ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"),
       label=r"\bcost\s+of\s+(total\s+)?(net\s+)?(revenues?|sales|goods|products|services)", min_abs=1e5,
       alias=("cost of sales", "cost of goods sold")),
    _c("operating_expenses", "total operating expenses", "money", "10-K", ("OperatingExpenses",),
       label=r"\btotal\s+(operating\s+)?(costs\s+and\s+)?(operating\s+)?expenses\b", min_abs=1e5),
    _c("interest_expense", "interest expense", "money", "10-K",
       ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"),
       label=r"\binterest\s+expense", min_abs=1e5, sign_free=True),
    _c("pretax_income", "income (loss) before income taxes", "money", "10-K",
       ("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"),
       label=r"\b(income|loss|earnings|\(loss\))[^\n]{0,40}\bbefore\s+(provision\s+for\s+|\(?benefit\)?\s+)?(from\s+)?income\s+tax",
       min_abs=1e5, alias=("pre-tax income", "income before taxes")),
    _c("income_tax", "income tax expense (benefit)", "money", "10-K", ("IncomeTaxExpenseBenefit",),
       label=r"\bincome\s+tax(es)?\b", min_abs=1e5, sign_free=True, alias=("provision for income taxes",)),
    _c("d_and_a", "depreciation and amortization", "money", "10-K",
       ("DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet", "DepreciationAndAmortization"),
       label=r"\bdepreciation(,\s+depletion)?(\s+and\s+amortization)?\b", min_abs=1e5, sign_free=True),
    _c("stock_comp", "stock-based compensation expense", "money", "10-K",
       ("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"),
       label=r"\b(stock|share|equity)[-\s]based\s+compensation|\bstock\s+compensation", min_abs=1e5, sign_free=True,
       alias=("share-based compensation",)),
    # cash flow statement
    _c("investing_cash_flow", "net cash from investing activities", "money", "10-K",
       ("NetCashProvidedByUsedInInvestingActivities",), label=_CF + r"investing\s+activities", min_abs=1e5),
    _c("financing_cash_flow", "net cash from financing activities", "money", "10-K",
       ("NetCashProvidedByUsedInFinancingActivities",), label=_CF + r"financing\s+activities", min_abs=1e5),
    _c("buybacks", "share repurchases (cash paid to buy back common stock)", "money", "10-K",
       ("PaymentsForRepurchaseOfCommonStock",),
       label=r"\b(repurchases?|purchases?|buy-?backs?)\s+of\s+(the\s+company's\s+)?(common\s+|treasury\s+)?(stock|shares)|\btreasury\s+stock",
       min_abs=1e5, sign_free=True, alias=("stock buybacks",)),
    _c("dividends_paid", "cash dividends paid", "money", "10-K", ("PaymentsOfDividends", "PaymentsOfDividendsCommonStock"),
       label=r"\bdividends?\s+paid|\bpayments?\s+of\s+(cash\s+)?dividends|\bcash\s+dividends|\bdividends\s+to\s+(common\s+)?(stock|share)holders",
       min_abs=1e5, sign_free=True),
    # balance sheet, fiscal-year-end balances
    _c("equity", "total stockholders' equity at fiscal year end", "money", "10-K", ("StockholdersEquity",), period="instant",
       label=r"\btotal\s+(stockholders|shareholders)['’]?\s+(equity|deficit|\(deficit\)|equity\s+\(deficit\))", min_abs=1e5,
       alias=("shareholders' equity",)),
    _c("current_assets", "total current assets at fiscal year end", "money", "10-K", ("AssetsCurrent",), period="instant",
       label=r"\btotal\s+current\s+assets\b", min_abs=1e5),
    _c("current_liabilities", "total current liabilities at fiscal year end", "money", "10-K", ("LiabilitiesCurrent",),
       period="instant", label=r"\btotal\s+current\s+liabilities\b", min_abs=1e5),
    _c("inventory", "inventories at fiscal year end", "money", "10-K", ("InventoryNet",), period="instant",
       label=r"\binventor(y|ies)\b", min_abs=1e5),
    _c("receivables", "accounts receivable, net, at fiscal year end", "money", "10-K", ("AccountsReceivableNetCurrent",),
       period="instant", label=r"\b(accounts|trade)\s+(and\s+other\s+)?receivables?\b", min_abs=1e5),
    _c("accounts_payable", "accounts payable at fiscal year end", "money", "10-K", ("AccountsPayableCurrent",),
       period="instant", label=r"\b(trade\s+)?accounts\s+payable\b", min_abs=1e5),
    _c("goodwill", "goodwill at fiscal year end", "money", "10-K", ("Goodwill",), period="instant",
       label=r"\bgoodwill\b", min_abs=1e5),
    _c("intangibles", "intangible assets other than goodwill, net, at fiscal year end", "money", "10-K",
       ("IntangibleAssetsNetExcludingGoodwill", "FiniteLivedIntangibleAssetsNet"), period="instant",
       label=r"\bintangible\s+assets\b|\bintangibles\b", min_abs=1e5),
    _c("ppe_net", "property and equipment, net, at fiscal year end", "money", "10-K", ("PropertyPlantAndEquipmentNet",),
       period="instant", label=r"\bproperty(,|\s+and)\s+(plant\s+)?(and\s+)?equipment\b", min_abs=1e5),
    _c("retained_earnings", "retained earnings (an accumulated deficit as a negative number) at fiscal year end", "money",
       "10-K", ("RetainedEarningsAccumulatedDeficit",), period="instant",
       label=r"\b(retained\s+earnings|accumulated\s+deficit|\(accumulated\s+deficit\))", min_abs=1e5),
    _c("lease_liabilities", "operating lease liabilities (total) at fiscal year end", "money", "10-K",
       ("OperatingLeaseLiability",), period="instant", label=r"\b(total\s+)?operating\s+lease\s+liabilit", min_abs=1e5),
    _c("assets_prev", "total assets at the prior fiscal year end", "money", "10-K", ("Assets",), period="instant",
       label=r"\btotal\s+assets\b", min_abs=1e5, prior=True, hidden=True),
    # per share and share counts
    _c("eps_basic", "basic earnings (loss) per share", "per_share", "10-K", ("EarningsPerShareBasic",), unit="USD/shares",
       label=r"\bbasic\b", min_abs=0.01),
    _c("eps_diluted", "diluted earnings (loss) per share", "per_share", "10-K", ("EarningsPerShareDiluted",),
       unit="USD/shares", label=r"\bdiluted\b", min_abs=0.01),
    _c("dividends_per_share", "dividends declared per common share", "per_share", "10-K",
       ("CommonStockDividendsPerShareDeclared", "CommonStockDividendsPerShareCashPaid"), unit="USD/shares",
       label=r"\bdividends?\b[^\n]{0,60}\bper\s+(common\s+)?share|\bper\s+(common\s+)?share\b[^\n]{0,40}\bdividends?\b|\bdividends?\s+(declared|paid)\b",
       min_abs=0.01),
    _c("diluted_shares", "weighted-average diluted shares outstanding", "number", "10-K",
       ("WeightedAverageNumberOfDilutedSharesOutstanding",), unit="shares", label=r"\bdiluted\b", min_abs=1e5),
    _c("employees", "number of employees (as stated in the annual report)", "number", "10-K", fsn_tag="EntityNumberOfEmployees",
       label=r"\bemployees\b|\bfull[-\s]time\b|\bheadcount\b|\bemployed\b|\bworkforce\b", min_abs=10, alias=("headcount",)),
    _c("public_float", "aggregate market value of common equity held by non-affiliates (as stated on the cover page)",
       "money", "10-K", ("EntityPublicFloat",), ns="dei", period="any",
       label=r"\baggregate\s+market\s+value\b|\bnon-?affiliates\b", min_abs=1e6, alias=("public float",)),
    # banks and insurers
    _c("net_interest_income", "net interest income", "money", "10-K", ("InterestIncomeExpenseNet",),
       label=r"\bnet\s+interest\s+income\b", min_abs=1e5, family="bank"),
    _c("noninterest_income", "total noninterest income", "money", "10-K", ("NoninterestIncome",),
       label=r"\b(total\s+)?non-?interest\s+income\b", min_abs=1e5, family="bank"),
    _c("deposits", "total deposits at fiscal year end", "money", "10-K", ("Deposits",), period="instant",
       label=r"\btotal\s+deposits\b", min_abs=1e5, family="bank"),
    _c("credit_loss_provision", "provision for credit losses", "money", "10-K",
       ("ProvisionForLoanLeaseAndOtherLosses", "ProvisionForLoanAndLeaseLosses", "ProvisionForCreditLossesNet"),
       label=r"\bprovision\s+for\s+(\(?recovery\s+of\)?\s+)?(credit|loan)", min_abs=1e4, sign_free=True, family="bank"),
    _c("premiums_earned", "net premiums earned", "money", "10-K", ("PremiumsEarnedNet",),
       label=r"\b(net\s+)?premiums\s+earned\b", min_abs=1e5, family="insurer"),
    # computed from two grounded cells of the same filing (percent, within 0.5 points)
    _c("gross_margin", "gross margin (gross profit as a percent of total revenue)", "percent", "10-K"),
    _c("operating_margin", "operating margin (operating income as a percent of total revenue)", "percent", "10-K"),
    _c("net_margin", "net margin (net income as a percent of total revenue)", "percent", "10-K"),
    _c("rd_intensity", "R&D expense as a percent of total revenue", "percent", "10-K"),
    _c("liabilities_to_assets", "total liabilities as a percent of total assets", "percent", "10-K"),
    _c("asset_growth", "growth in total assets from the prior fiscal year end, in percent", "percent", "10-K"),
    # tagged text
    _c("exchange", "stock exchange its common stock trades on", "text", "10-K", fsn_tag="SecurityExchangeName"),
]

# Computed percent columns: (numerator, denominator, how). "ratio" = num / den * 100, "growth" = (num - den) / |den| * 100.
DERIVED = {
    "revenue_growth": ("revenue", "revenue_prev", "growth"),
    "gross_margin": ("gross_profit", "revenue", "ratio"),
    "operating_margin": ("operating_income", "revenue", "ratio"),
    "net_margin": ("net_income", "revenue", "ratio"),
    "rd_intensity": ("rd", "revenue", "ratio"),
    "liabilities_to_assets": ("total_liabilities", "total_assets", "ratio"),
    "asset_growth": ("total_assets", "assets_prev", "growth"),
}

# XBRL exchange codes -> the names a cover page prints (first is the gold, the rest are accepted)
EXCHANGES = {"NASDAQ": ["Nasdaq", "The Nasdaq Stock Market", "Nasdaq Global Select Market", "Nasdaq Global Market",
                        "Nasdaq Capital Market"],
             "NYSE": ["New York Stock Exchange", "NYSE"], "NYSEAMER": ["NYSE American"], "NYSEArca": ["NYSE Arca"],
             "CBOE": ["Cboe BZX Exchange", "Cboe"]}


COLUMNS: dict[str, Column] = {c.id: c for c in [
    Column("revenue", "total revenue", "money", "10-K",
           ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"),
           label=r"\b(total\s+)?(net\s+)?(operating\s+)?(revenues?|sales)\b", min_abs=1e5),
    Column("revenue_prev", "prior-year total revenue", "money", "10-K",
           ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"),
           label=r"\b(total\s+)?(net\s+)?(operating\s+)?(revenues?|sales)\b", min_abs=1e5, prior=True, hidden=True),
    Column("net_income", "net income (loss)", "money", "10-K", ("NetIncomeLoss", "ProfitLoss"),
           label=r"\bnet\s+(income|loss|earnings|\(loss\)|income\s*\(loss\)|loss\s+and\s+comprehensive\s+loss)", min_abs=1e5),
    Column("rd", "research and development expense", "money", "10-K",
           ("ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"),
           label=r"\bresearch(,|\s+and)\s+development\b|\bR&D\b", min_abs=1e5),
    Column("operating_income", "operating income (loss)", "money", "10-K", ("OperatingIncomeLoss",),
           label=r"\b(operating\s+(income|loss|earnings|profit|\(loss\))|(income|loss|earnings|profit|\(loss\))[^\n]{0,20}\bfrom\s+operations)", min_abs=1e5),
    Column("sga", "selling, general and administrative expense", "money", "10-K",
           ("SellingGeneralAndAdministrativeExpense", "GeneralAndAdministrativeExpense"),
           label=r"\b(selling,?\s+)?general\s+(and|&)\s+administrative\b|\bSG&A\b", min_abs=1e5),
    Column("cash", "cash and cash equivalents at fiscal year end", "money", "10-K",
           ("CashAndCashEquivalentsAtCarryingValue",), period="instant",
           label=r"\bcash,?\s+(and\s+)?(cash\s+)?equivalents\b|\bcash\s+and\s+due\s+from\s+banks\b", min_abs=1e5),
    Column("total_assets", "total assets at fiscal year end", "money", "10-K", ("Assets",), period="instant",
           label=r"\btotal\s+assets\b", min_abs=1e5),
    Column("total_liabilities", "total liabilities at fiscal year end", "money", "10-K", ("Liabilities",),
           period="instant", label=r"\btotal\s+liabilities\b(?!\s+and)", min_abs=1e5),
    Column("long_term_debt", "long-term debt, non-current", "money", "10-K", ("LongTermDebtNoncurrent",),
           period="instant", label=r"\blong[-\s]term\s+debt\b", min_abs=1e5),
    Column("operating_cash_flow", "net cash from operating activities", "money", "10-K",
           ("NetCashProvidedByUsedInOperatingActivities",),
           label=r"\b(net\s+)?cash\s+(flows?\s+)?(provided\s+by|used\s+in|\(used\s+in\)|from|generated\s+(by|from)|provided\s+by\s+\(used\s+in\))[^\n]{0,30}operating\s+activities",
           min_abs=1e5),
    Column("capex", "capital expenditures (purchases of property and equipment)", "money", "10-K",
           ("PaymentsToAcquirePropertyPlantAndEquipment",),
           label=r"\b(purchases?\s+of|additions\s+to|acquisitions?\s+of|investments?\s+in|capital\s+expenditures|payments\s+(for|to\s+acquire))[^\n]{0,40}(property|equipment|plant)|\bcapital\s+expenditures\b",
           min_abs=1e4, sign_free=True),
    Column("revenue_growth", "revenue growth from the prior fiscal year, in percent (e.g. 12.3%)", "percent", "10-K"),
    Column("auditor", "independent auditor", "text", "10-K", fsn_tag="AuditorName"),
    Column("auditor_city", "auditor's city", "text", "10-K", fsn_tag="AuditorLocation"),
    Column("hq_city", "headquarters city", "text", "10-K", fsn_tag="EntityAddressCityOrTown"),
    Column("incorporation_state", "state of incorporation", "text", "10-K", fsn_tag="EntityIncorporationStateCountryCode"),
    Column("ceo_pay", "CEO total compensation (pay-versus-performance table of the 2025 proxy, latest year)", "money", "DEF 14A",
           fsn_tag="PeoTotalCompAmt", label=r"\b(total|summary\s+compensation)", min_abs=1e4),
    Column("ceo_name", "CEO name (as named in the proxy)", "text", "DEF 14A", fsn_tag="PeoName"),
    *V2_COLUMNS,
]}

# Two-letter codes that cover pages use for the state of incorporation; the full name is what the text usually says.
STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia", "PR": "Puerto Rico",
    "E9": "Cayman Islands", "D0": "Bermuda", "D8": "British Virgin Islands", "L2": "Ireland", "A6": "Canada (Ontario)",
}
