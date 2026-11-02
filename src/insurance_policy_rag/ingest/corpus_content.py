"""Content generators for the 35-document synthetic policy corpus.

Every insurer, product, regulator and jurisdiction here is invented. Documents imitate the
*structure* of real filings (SEC Form N-4 / N-6 prospectuses, specimen contracts, NAIC-style
buyer's guides, state replacement regulations) but none of the text, names or numbers describe a
real company, product or law. Parameters are drawn from a seeded RNG so the corpus is identical
on every machine.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

from insurance_policy_rag.ingest.corpus_model import DocBuilder, DocSpec

ISSUERS = {
    "AUR": "Aurelian Life Assurance Company",
    "COR": "Corvane Mutual Life Insurance Company",
    "HAL": "Halvorsen Life & Annuity Company",
    "PEL": "Pellucid Financial Life Insurance Company",
    "TES": "Tessaro Life Insurance Company",
    "QUI": "Quillon Annuity & Life Corporation",
}
ISSUER_SHORT = {
    "AUR": "Aurelian",
    "COR": "Corvane",
    "HAL": "Halvorsen",
    "PEL": "Pellucid",
    "TES": "Tessaro",
    "QUI": "Quillon",
}
GUIDE_PUBLISHER = "Consumer Insurance Education Council"

NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}
ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh"}


def money(x: float) -> str:
    return f"${x:,.2f}" if x != int(x) else f"${int(x):,}"


def pct(x: float, places: int = 2) -> str:
    return f"{x:.{places}f}%"


@dataclass(frozen=True)
class Product:
    doc_id: str
    issuer: str
    name: str
    aliases: tuple[str, ...]
    family: str
    forced: dict[str, object] = field(default_factory=dict)


VA_PRODUCTS = [
    Product(
        "aur-va-horizon",
        "AUR",
        "Horizon Variable Annuity",
        ("Horizon VA",),
        "variable_annuity",
        {
            "schedule": [7, 7, 6, 5, 4, 3, 2],
            "glwb": True,
            "stepup": True,
            "nursing_home": True,
            "free_look": 20,
        },
    ),
    Product(
        "cor-va-summit",
        "COR",
        "Summit Choice Variable Annuity",
        ("Summit Choice VA",),
        "variable_annuity",
        {"stepup": True, "glwb": True, "free_look": 10},
    ),
    Product(
        "hal-va-keystone",
        "HAL",
        "Keystone Flex Variable Annuity",
        ("Keystone Flex VA",),
        "variable_annuity",
        {"glwb": False, "nursing_home": False},
    ),
    Product(
        "pel-va-lumen",
        "PEL",
        "Lumen Advisor Variable Annuity",
        ("Lumen Advisor VA",),
        "variable_annuity",
        {"glwb": True},
    ),
    Product(
        "tes-va-tidewater",
        "TES",
        "Tidewater Income Variable Annuity",
        ("Tidewater Income VA",),
        "variable_annuity",
        {"glwb": True, "nursing_home": True},
    ),
    Product(
        "qui-va-granite",
        "QUI",
        "Granite Path Variable Annuity",
        ("Granite Path VA",),
        "variable_annuity",
        {"glwb": False, "stepup": False},
    ),
    Product(
        "aur-va-evergreen",
        "AUR",
        "Evergreen Select Variable Annuity",
        ("Evergreen Select VA",),
        "variable_annuity",
        {"nursing_home": False},
    ),
    Product(
        "cor-va-cobalt",
        "COR",
        "Cobalt Retirement Variable Annuity",
        ("Cobalt Retirement VA",),
        "variable_annuity",
        {"glwb": True, "stepup": False},
    ),
]
VUL_PRODUCTS = [
    Product("hal-vul-atlas", "HAL", "Atlas Variable Universal Life", ("Atlas VUL",), "vul"),
    Product(
        "pel-vul-beacon",
        "PEL",
        "Beacon Survivorship Variable Universal Life",
        ("Beacon Survivorship VUL", "Beacon VUL"),
        "vul",
        {"survivorship": True},
    ),
    Product("tes-vul-cascade", "TES", "Cascade Variable Universal Life", ("Cascade VUL",), "vul"),
    Product(
        "qui-vul-orion",
        "QUI",
        "Orion Accumulator Variable Universal Life",
        ("Orion Accumulator VUL", "Orion VUL"),
        "vul",
    ),
]
FIXED_PRODUCTS = [
    Product(
        "aur-fa-steadyrate",
        "AUR",
        "SteadyRate 5 Fixed Annuity",
        ("SteadyRate 5",),
        "fixed_annuity",
        {"period": 5, "mva": False, "nursing_home": False},
    ),
    Product(
        "cor-fa-anchor",
        "COR",
        "Anchor MYGA 7 Annuity",
        ("Anchor MYGA 7", "Anchor MYGA"),
        "fixed_annuity",
        {"period": 7, "mva": True},
    ),
    Product(
        "hal-fa-bastion",
        "HAL",
        "Bastion Guaranteed Annuity",
        ("Bastion Annuity",),
        "fixed_annuity",
        {"period": 5, "mva": True, "nursing_home": True},
    ),
    Product(
        "pel-fa-prism",
        "PEL",
        "Prism Fixed Deferred Annuity",
        ("Prism Fixed Annuity",),
        "fixed_annuity",
        {"period": 3, "mva": False},
    ),
    Product(
        "tes-fa-lantern",
        "TES",
        "Lantern MYGA 5 Annuity",
        ("Lantern MYGA 5", "Lantern MYGA"),
        "fixed_annuity",
        {"period": 5, "mva": True},
    ),
    Product(
        "qui-fa-ridgeline",
        "QUI",
        "Ridgeline Fixed Annuity",
        ("Ridgeline Annuity",),
        "fixed_annuity",
        {"period": 7, "mva": False, "nursing_home": True},
    ),
]
LIFE_PRODUCTS = [
    Product(
        "aur-tl-sentinel",
        "AUR",
        "Sentinel Term 20",
        ("Sentinel Term",),
        "term_life",
        {"term": 20, "adb": True},
    ),
    Product(
        "hal-tl-compass",
        "HAL",
        "Compass Term 30",
        ("Compass Term",),
        "term_life",
        {"term": 30, "adb": False},
    ),
    Product(
        "tes-tl-bridgeway",
        "TES",
        "Bridgeway Term 10",
        ("Bridgeway Term",),
        "term_life",
        {"term": 10, "adb": True},
    ),
    Product(
        "cor-wl-heritage", "COR", "Heritage Whole Life", (), "whole_life", {"participating": True}
    ),
    Product(
        "qui-wl-foundation",
        "QUI",
        "Foundation Whole Life",
        (),
        "whole_life",
        {"participating": False, "adb": False},
    ),
    Product("pel-ul-legacy", "PEL", "Legacy Universal Life", ("Legacy UL",), "universal_life"),
    Product(
        "aur-ul-pinnacle",
        "AUR",
        "Pinnacle Guaranteed Universal Life",
        ("Pinnacle GUL", "Pinnacle Guaranteed UL"),
        "universal_life",
        {"adb": True},
    ),
]

EFFECTIVE_DATES = [
    "2026-05-01",
    "2026-06-01",
    "2026-07-01",
    "2026-08-01",
    "2026-09-01",
    "2026-10-01",
]
_MONTHS = [
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def long_date(iso: str) -> str:
    y, m, d = (int(x) for x in iso.split("-"))
    return f"{_MONTHS[m]} {d}, {y}"


ASSET_CLASSES = [
    ("Large Cap Index", "Long-term capital growth"),
    ("Mid Cap Growth", "Capital appreciation"),
    ("Small Cap Value", "Long-term capital appreciation"),
    ("International Equity", "Long-term growth of capital"),
    ("Emerging Markets", "Capital appreciation"),
    ("Core Bond", "Current income and preservation of capital"),
    ("High Yield Bond", "High current income"),
    ("Government Money Market", "Current income and liquidity"),
    ("Balanced Allocation", "Total return"),
    ("Conservative Allocation", "Current income with some growth"),
    ("Real Estate Securities", "Total return"),
    ("Dividend Income", "Income and capital growth"),
    ("Inflation-Protected Bond", "Real return"),
    ("Global Allocation", "Total return"),
]

VA_RISKS = [
    "Investment Risk. The value of the Subaccounts will go up and down with the performance of "
    "the underlying Portfolios. You bear the investment risk and could lose money, including "
    "loss of principal.",
    "Long-Term Investment. The Contract is designed for long-term retirement savings. It is not "
    "suitable for short-term investment because surrender charges and tax penalties may apply to "
    "early withdrawals.",
    "Insurance Company Risk. Guarantees under the Contract, including any death benefit and rider "
    "guarantees, are subject to the claims-paying ability of the issuing insurance company.",
    "Liquidity Risk. Withdrawals reduce the Contract Value and may reduce optional benefits by "
    "more than the amount withdrawn.",
    "Tax Risk. Earnings are taxed as ordinary income when withdrawn. Withdrawals taken before age "
    "59½ may be subject to a federal tax penalty in addition to ordinary income tax.",
    "Cybersecurity Risk. Our operations rely on computer systems that may be affected by system "
    "failures or cyberattacks, which could delay the processing of transactions.",
]
LIFE_BOILERPLATE = [
    "This policy is a legal contract between the Owner and the Company. Please read it carefully.",
    "All payments made by the Company under this policy are payable at its Home Office.",
    "Any change to this policy must be in writing and approved by an officer of the Company. No "
    "financial professional has authority to change this policy or waive any of its provisions.",
    "The Owner may name or change a Beneficiary by written request while the Insured is living. "
    "A change takes effect on the date the request was signed, subject to any payment made before "
    "the request is recorded.",
    "If the age or sex of the Insured has been misstated, the death benefit will be adjusted to "
    "the amount that the most recent premium would have purchased at the correct age and sex.",
    "This policy does not participate in any surplus distribution unless the Policy Data Page "
    "states otherwise.",
]


def _rng(seed: int, doc_id: str) -> random.Random:
    return random.Random(f"{seed}:{doc_id}")


def _new_spec(prod: Product, doc_type: str, fmt: str, form: str, eff: str, title: str) -> DocSpec:
    return DocSpec(
        doc_id=prod.doc_id,
        title=title,
        issuer=ISSUERS[prod.issuer],
        form_number=form,
        effective_date=eff,
        doc_type=doc_type,
        family=prod.family,
        fmt=fmt,
        product=prod.name,
        aliases=list(prod.aliases),
    )


def _flag(prod: Product, rng: random.Random, key: str, p: float) -> bool:
    if key in prod.forced:
        return bool(prod.forced[key])
    return rng.random() < p


def _fund_table(b: DocBuilder, rng: random.Random, short: str, n_rows: int) -> None:
    rows = []
    for cls, objective in rng.sample(ASSET_CLASSES, n_rows):
        exp = rng.choice([0.18, 0.24, 0.31, 0.45, 0.58, 0.66, 0.79, 0.88, 0.97, 1.08, 1.21])
        rows.append([f"{short} {cls} Portfolio", objective, pct(exp)])
    b.table(
        "Table A-1. Available Portfolios", ["Portfolio", "Investment Objective", "Expenses"], rows
    )


# --------------------------------------------------------------------------------------------
# Variable annuity prospectus (Form N-4)
# --------------------------------------------------------------------------------------------
SC_SCHEDULES = [
    [7, 7, 6, 5, 4, 3, 2],
    [8, 7, 6, 5, 4, 3, 2],
    [7, 6, 5, 4, 3, 2, 1],
    [6, 6, 5, 5, 4, 3, 2],
    [8, 8, 7, 6, 5, 4, 3],
    [7, 7, 7, 6, 5, 4, 3],
    [9, 8, 7, 6, 5, 4, 3],
    [6, 5, 4, 3, 2, 1, 1],
]
GLWB_BANDS = ["55-59", "60-64", "65-69", "70-74", "75 and older"]


def build_va(prod: Product, seed: int, idx: int) -> DocSpec:
    rng = _rng(seed, prod.doc_id)
    short = ISSUER_SHORT[prod.issuer]
    form = f"{prod.issuer}-N4-{rng.randint(100, 999)}"
    eff = EFFECTIVE_DATES[idx % len(EFFECTIVE_DATES)]
    spec = _new_spec(prod, "sec_form_n4_prospectus", "pdf", form, eff, f"{prod.name} Prospectus")
    b = DocBuilder(spec)
    name = prod.name
    schedule = list(prod.forced.get("schedule", rng.choice(SC_SCHEDULES)))  # type: ignore[call-overload]
    free_look = int(prod.forced.get("free_look", rng.choice([10, 15, 20, 30])))  # type: ignore[call-overload]
    repl_look = rng.choice([30, 45]) if free_look < 30 else 45
    min_init = rng.choice([5000, 10000, 15000, 25000])
    min_sub = rng.choice([100, 250, 500])
    max_age = rng.choice([80, 85, 86, 90])
    me = rng.choice([1.15, 1.20, 1.25, 1.30, 1.35, 1.40])
    admin = rng.choice([0.10, 0.15, 0.20])
    fee = rng.choice([30, 35, 40, 50])
    waive = rng.choice([50000, 75000, 100000])
    fwp = rng.choice([10, 10, 15])
    free_transfers = rng.choice([12, 15, 20])
    transfer_fee = rng.choice([15, 20, 25])
    n_sub = rng.randint(32, 76)
    fund_min = rng.choice([0.18, 0.24, 0.28, 0.33, 0.41])
    fund_max = rng.choice([1.38, 1.52, 1.62, 1.85, 2.04])
    rop_fee = rng.choice([0.15, 0.20, 0.25])
    annuitize_age = rng.choice([95, 100])
    glwb = _flag(prod, rng, "glwb", 0.6)
    stepup = _flag(prod, rng, "stepup", 0.6)
    nursing = _flag(prod, rng, "nursing_home", 0.6)
    terminal = rng.random() < 0.5
    spec.features = {
        k
        for k, v in {
            "glwb": glwb,
            "stepup_death_benefit": stepup,
            "nursing_home_waiver": nursing,
            "terminal_illness_waiver": terminal,
        }.items()
        if v
    }
    spec.params = {"schedule": schedule, "free_look": free_look}

    f = b.fact
    f("free_look_days", "free look period", f"{free_look} days", "days", free_look)
    f(
        "replacement_free_look_days",
        "free look period when the contract replaces an existing contract",
        f"{repl_look} days",
        "days",
        repl_look,
    )
    f("min_initial_payment", "minimum initial purchase payment", money(min_init), "$", min_init)
    f("min_subsequent_payment", "minimum subsequent purchase payment", money(min_sub), "$", min_sub)
    f("max_issue_age", "maximum issue age", str(max_age), "age", max_age)
    f("me_charge", "mortality and expense risk charge", pct(me), "%", me)
    f("admin_charge", "administrative charge", pct(admin), "%", admin)
    f("annual_contract_fee", "annual contract fee", money(fee), "$", fee)
    f(
        "fee_waiver_threshold",
        "contract value at which the annual contract fee is waived",
        money(waive),
        "$",
        waive,
    )
    f("free_withdrawal_pct", "free withdrawal amount", f"{fwp}%", "%", fwp)
    f("free_transfers", "number of free transfers per contract year", str(free_transfers), "count")
    f("transfer_fee", "fee for each additional transfer", money(transfer_fee), "$", transfer_fee)
    f("surrender_period", "length of the surrender charge period", "seven", "years", 7)
    f("max_surrender_charge", "maximum surrender charge", f"{schedule[0]}%", "%", schedule[0])
    for yr, v in enumerate(schedule, start=1):
        f(f"surrender_y{yr}", f"surrender charge in contract year {yr}", f"{v}%", "%", v, year=yr)
    f("fund_exp_min", "minimum total annual fund operating expenses", pct(fund_min), "%", fund_min)
    f("fund_exp_max", "maximum total annual fund operating expenses", pct(fund_max), "%", fund_max)
    f("gmdb_rop_fee", "annual charge for the Return of Premium Death Benefit", pct(rop_fee), "%")
    f("n_subaccounts", "number of Subaccounts", str(n_sub), "count", n_sub)
    f("max_annuitization_age", "latest annuity commencement age", f"{annuitize_age}th", "age")

    # --- Overview -------------------------------------------------------------------------
    b.h1("Overview of the Contract")
    b.p(
        f"This prospectus describes the {name}, an individual flexible premium deferred variable "
        f"annuity contract issued by {spec.issuer}. The Contract is designed to help you "
        f"accumulate assets for retirement on a tax-deferred basis and to provide annuity income."
    )
    b.p(
        f"The Contract offers {n_sub} Subaccounts, each investing in a Portfolio described in "
        f"Appendix A, and a Fixed Account. Please read this prospectus carefully and keep it for "
        f"future reference.",
        "n_subaccounts",
    )
    b.p(
        "The Securities and Exchange Commission has not approved or disapproved these securities "
        "or determined if this prospectus is accurate or complete. Any representation to the "
        "contrary is a criminal offense."
    )
    # --- Fee table ------------------------------------------------------------------------
    b.h1("Fee Table")
    b.p(
        "The following tables describe the fees and expenses that you will pay when buying, "
        "owning, and surrendering or making withdrawals from the Contract."
    )
    rows = [
        ["Maximum Surrender Charge (% of Purchase Payments withdrawn)", f"{schedule[0]}%"],
        [f"Transfer Fee (after {free_transfers} free transfers per year)", money(transfer_fee)],
        ["Annual Contract Fee", money(fee)],
        ["Mortality and Expense Risk Charge (annual)", pct(me)],
        ["Administrative Charge (annual)", pct(admin)],
    ]
    rf: dict[int, tuple[str, ...]] = {
        0: ("max_surrender_charge",),
        1: ("transfer_fee",),
        2: ("annual_contract_fee",),
        3: ("me_charge",),
        4: ("admin_charge",),
    }
    if glwb:
        glwb_cur = rng.choice([0.95, 1.05, 1.10, 1.20, 1.25, 1.35])
        glwb_max = rng.choice([1.75, 2.00, 2.25])
        f("glwb_fee", "current annual charge for the GLWB rider", pct(glwb_cur), "%", glwb_cur)
        f("glwb_max_fee", "maximum annual charge for the GLWB rider", pct(glwb_max), "%", glwb_max)
        rows.append(["Guaranteed Lifetime Withdrawal Benefit Charge (maximum)", pct(glwb_max)])
        rf[5] = ("glwb_max_fee",)
    b.table("Table 1. Transaction and Annual Contract Expenses", ["Expense", "Amount"], rows, rf)
    # --- Key terms ------------------------------------------------------------------------
    b.h1("Key Terms")
    cy_anchor = rng.choice(["Contract Date", "Issue Date", "Contract Effective Date"])
    f("def_contract_year", "definition of Contract Year", cy_anchor, "text", term="Contract Year")
    b.p(
        f"Contract Year: Each 12-month period beginning on the {cy_anchor} and on each "
        f"anniversary of that date.",
        "def_contract_year",
    )
    fw_basis = rng.choice(
        ["total Purchase Payments", "Contract Value as of the prior Contract Anniversary"]
    )
    f(
        "def_free_withdrawal_amount",
        "definition of Free Withdrawal Amount",
        fw_basis,
        "text",
        term="Free Withdrawal Amount",
    )
    b.p(
        f"Free Withdrawal Amount: The amount you may withdraw each Contract Year without a "
        f"surrender charge, equal to {fwp}% of {fw_basis}.",
        "def_free_withdrawal_amount",
        "free_withdrawal_pct",
    )
    office = rng.choice(["Service Center", "Annuity Service Office", "Administrative Office"])
    f("def_good_order", "definition of Good Order", office, "text", term="Good Order")
    b.p(
        f"Good Order: Notice received at our {office} that contains all information we require "
        f"to process a request, including any signatures we require.",
        "def_good_order",
    )
    b.p(
        "Accumulation Unit: A unit of measure used to calculate the value of your interest in a "
        "Subaccount before annuity payments begin."
    )
    b.p(
        "Purchase Payment: An amount paid to us for the Contract, less any applicable premium "
        "taxes."
    )
    # --- Principal risks ------------------------------------------------------------------
    b.h1("Principal Risks of Investing in the Contract")
    for risk in rng.sample(VA_RISKS, 4):
        b.p(risk)
    # --- Purchasing -----------------------------------------------------------------------
    b.h1("Purchasing the Contract")
    b.h2("Purchase Payments")
    b.p(
        f"The minimum initial Purchase Payment is {money(min_init)}. Subsequent Purchase Payments "
        f"must be at least {money(min_sub)}. We must approve in advance any Purchase Payment that "
        f"would cause total Purchase Payments to exceed $1,000,000.",
        "min_initial_payment",
        "min_subsequent_payment",
    )
    b.p(
        f"We will not issue the Contract if the Owner or Annuitant is older than age {max_age} on "
        f"the Contract Date.",
        "max_issue_age",
    )
    b.h2("Right to Cancel (Free Look)")
    b.p(
        f"You may cancel the Contract within {free_look} days after you receive it by returning it "
        f"to our {office} or to the financial professional who sold it.",
        "free_look_days",
    )
    b.p(
        f"If the Contract replaces an existing annuity or life insurance contract, the free look "
        f"period is {repl_look} days.",
        "replacement_free_look_days",
    )
    b.p(
        "We will refund the Contract Value as of the date we receive the returned Contract in "
        "Good Order, unless state law requires us to return your Purchase Payments."
    )
    # --- Charges --------------------------------------------------------------------------
    b.h1("Charges and Deductions")
    b.h2("Surrender Charge")
    b.p(
        "We deduct a surrender charge from withdrawals and surrenders that exceed the Free "
        "Withdrawal Amount. The surrender charge period is seven Contract Years, measured from the "
        "Contract Date. The charge is a percentage of the Purchase Payments withdrawn and declines "
        "according to the schedule below.",
        "surrender_period",
    )
    sc_rows = [[str(yr), f"{v}%"] for yr, v in enumerate(schedule, start=1)]
    sc_rows.append(["8 and later", "0%"])
    b.table(
        "Table 2. Surrender Charge Schedule",
        ["Contract Year", "Surrender Charge"],
        sc_rows,
        {i: (f"surrender_y{i + 1}",) for i in range(7)},
    )
    b.p(
        f"Each Contract Year you may withdraw up to {fwp}% of {fw_basis} without a surrender "
        f"charge. Amounts withdrawn in excess of the Free Withdrawal Amount are subject to the "
        f"surrender charge.",
        "free_withdrawal_pct",
    )
    if nursing:
        nh_days = rng.choice([60, 90, 180])
        f(
            "nursing_home_days",
            "confinement period required for the nursing home waiver",
            f"{nh_days} consecutive days",
            "days",
            nh_days,
        )
        b.p(
            f"Nursing Home Waiver. We will waive the surrender charge if the Owner is confined to "
            f"a qualified nursing facility for at least {nh_days} consecutive days that begin "
            f"after the first Contract Year.",
            "nursing_home_days",
        )
    if terminal:
        ti_months = rng.choice([12, 24])
        f(
            "terminal_illness_months",
            "life expectancy required for the terminal illness waiver",
            f"{ti_months} months",
            "months",
            ti_months,
        )
        b.p(
            f"Terminal Illness Waiver. We will waive the surrender charge if a physician certifies "
            f"that the Owner has a life expectancy of {ti_months} months or less.",
            "terminal_illness_months",
        )
    b.h2("Mortality and Expense Risk Charge")
    b.p(
        f"We deduct a daily mortality and expense risk charge equal, on an annual basis, to "
        f"{pct(me)} of the average daily net assets of each Subaccount. This charge compensates us "
        f"for the mortality risks we assume under the annuity payment and death benefit "
        f"guarantees and for the risk that our expenses will exceed the charges we collect.",
        "me_charge",
    )
    b.h2("Administrative Charges")
    b.p(
        f"We deduct a daily administrative charge equal, on an annual basis, to {pct(admin)} of "
        f"the average daily net assets of each Subaccount.",
        "admin_charge",
    )
    b.p(
        f"We also deduct an annual contract fee of {money(fee)} on each Contract Anniversary and "
        f"upon full surrender. We waive the annual contract fee if the Contract Value is at least "
        f"{money(waive)} on the Contract Anniversary.",
        "annual_contract_fee",
        "fee_waiver_threshold",
    )
    b.h2("Transfer Fee")
    b.p(
        f"You may make {free_transfers} transfers among the Subaccounts each Contract Year without "
        f"charge. We assess a fee of {money(transfer_fee)} for each additional transfer in that "
        f"Contract Year.",
        "free_transfers",
        "transfer_fee",
    )
    b.h2("Optional Rider Charges")
    rider_rows = [["Return of Premium Death Benefit", pct(rop_fee), pct(rop_fee)]]
    rider_facts: dict[int, tuple[str, ...]] = {0: ("gmdb_rop_fee",)}
    if stepup:
        su_cur = rng.choice([0.30, 0.35, 0.40, 0.45])
        su_max = rng.choice([0.60, 0.75])
        f(
            "gmdb_stepup_fee",
            "current annual charge for the Annual Step-Up Death Benefit",
            pct(su_cur),
            "%",
        )
        rider_rows.append(["Annual Step-Up Death Benefit", pct(su_cur), pct(su_max)])
        rider_facts[len(rider_rows) - 1] = ("gmdb_stepup_fee",)
    if glwb:
        rider_rows.append(["Guaranteed Lifetime Withdrawal Benefit", pct(glwb_cur), pct(glwb_max)])
        rider_facts[len(rider_rows) - 1] = ("glwb_fee", "glwb_max_fee")
    b.table(
        "Table 3. Optional Rider Charges",
        ["Rider", "Current Annual Charge", "Maximum Annual Charge"],
        rider_rows,
        rider_facts,
    )
    b.p(
        "Death benefit rider charges are a percentage of the Contract Value. Any lifetime "
        "withdrawal rider charge is a percentage of the Benefit Base. Rider charges are deducted "
        "quarterly in arrears and are not deducted after annuity payments begin."
    )
    b.h2("Underlying Portfolio Expenses")
    b.table(
        "Table 4. Annual Portfolio Operating Expenses",
        ["Expense Measure", "Minimum", "Maximum"],
        [["Total annual Portfolio operating expenses", pct(fund_min), pct(fund_max)]],
        {0: ("fund_exp_min", "fund_exp_max")},
    )
    b.p(
        "Expenses are deducted from Portfolio assets and are shown before any fee waiver or "
        "expense reimbursement. More detail is available in each Portfolio's prospectus."
    )
    # --- Death benefit ----------------------------------------------------------------------
    b.h1("Death Benefit")
    b.h2("Standard Death Benefit")
    b.p(
        "If the Owner dies before the Annuity Commencement Date, we will pay the Beneficiary the "
        "greater of the Contract Value and total Purchase Payments reduced proportionally for "
        "withdrawals."
    )
    b.p(
        f"The Return of Premium Death Benefit is included with every Contract for an annual charge "
        f"of {pct(rop_fee)} of the Contract Value.",
        "gmdb_rop_fee",
    )
    if stepup:
        su_age = rng.choice([80, 81, 85])
        f(
            "stepup_last_age",
            "age after which the death benefit step-ups stop",
            str(su_age),
            "age",
            su_age,
        )
        b.h2("Annual Step-Up Death Benefit")
        b.p(
            f"On each Contract Anniversary before the Owner's {su_age}th birthday, the step-up "
            f"value is increased to the Contract Value if that value is higher. No step-ups occur "
            f"on or after the Owner's {su_age}th birthday.",
            "stepup_last_age",
        )
    # --- GLWB -----------------------------------------------------------------------------
    if glwb:
        b.h1("Guaranteed Lifetime Withdrawal Benefit")
        elect_min = rng.choice([45, 50, 55])
        elect_max = rng.choice([80, 85])
        f(
            "glwb_issue_ages",
            "ages at which the GLWB rider may be elected",
            f"{elect_min} and {elect_max}",
            "text",
        )
        b.p(
            "The Guaranteed Lifetime Withdrawal Benefit (GLWB) rider guarantees annual withdrawals "
            "for the life of the Covered Person even if the Contract Value is reduced to zero, as "
            "long as withdrawals do not exceed the guaranteed annual amount.",
        )
        b.p(
            f"The rider may be elected at issue if the Covered Person is between ages "
            f"{elect_min} and {elect_max}. The current annual rider charge is {pct(glwb_cur)} of "
            f"the Benefit Base and may be increased to no more than {pct(glwb_max)}.",
            "glwb_issue_ages",
            "glwb_fee",
            "glwb_max_fee",
        )
        base = rng.choice([3.5, 4.0])
        lwp_rows = []
        lwp_facts: dict[int, tuple[str, ...]] = {}
        for i, band in enumerate(GLWB_BANDS):
            single = base + 0.5 * i
            joint = single - 0.5
            key_s, key_j = f"lwp_single_{i}", f"lwp_joint_{i}"
            f(
                key_s,
                f"single life withdrawal percentage for ages {band}",
                pct(single, 1),
                "%",
                single,
                band=band,
            )
            f(
                key_j,
                f"joint life withdrawal percentage for ages {band}",
                pct(joint, 1),
                "%",
                joint,
                band=band,
            )
            lwp_rows.append([band, pct(single, 1), pct(joint, 1)])
            lwp_facts[i] = (key_s, key_j)
        b.table(
            "Table 5. Lifetime Withdrawal Percentage",
            ["Age at First Withdrawal", "Single Life", "Joint Life"],
            lwp_rows,
            lwp_facts,
        )
        b.p(
            "Withdrawals in a Contract Year that exceed the guaranteed annual amount are excess "
            "withdrawals. An excess withdrawal reduces the Benefit Base proportionally and may "
            "significantly reduce or eliminate the guarantee."
        )
    # --- Withdrawals and annuity payments -------------------------------------------------------
    b.h1("Withdrawals")
    b.p(
        "You may withdraw all or part of the Contract Value before the Annuity Commencement Date. "
        "Systematic withdrawals of at least $100 may be taken monthly, quarterly, or annually."
    )
    b.p(VA_RISKS[4])
    b.h1("Annuity Payments")
    b.p(
        f"The latest Annuity Commencement Date is the Contract Anniversary following the "
        f"Annuitant's {annuitize_age}th birthday.",
        "max_annuitization_age",
    )
    b.p(
        "Annuity options include a life annuity, a life annuity with payments guaranteed for 10 "
        "or 20 years, a joint and survivor annuity, and payments for a designated period of 5 to "
        "30 years."
    )
    b.h1("Other Information")
    b.p(
        f"The financial statements of {spec.issuer} are included in the Statement of Additional "
        f"Information, which is available without charge upon request."
    )
    b.p(
        "There are no pending legal proceedings that are likely to have a material adverse effect "
        "on the separate account or on our ability to meet our obligations under the Contract."
    )
    b.h1("Appendix A: Portfolios Available Under the Contract")
    b.p("The following Portfolios are available as investment options under the Contract.")
    _fund_table(b, rng, short, rng.randint(9, 12))
    return spec


# --------------------------------------------------------------------------------------------
# Variable universal life prospectus (Form N-6)
# --------------------------------------------------------------------------------------------
VUL_SC = [
    [45, 40, 35, 28, 21, 14, 7],
    [38, 34, 30, 25, 19, 12, 6],
    [52, 47, 41, 34, 26, 17, 8],
    [41, 37, 32, 26, 20, 13, 6],
]


def build_vul(prod: Product, seed: int, idx: int) -> DocSpec:
    rng = _rng(seed, prod.doc_id)
    short = ISSUER_SHORT[prod.issuer]
    form = f"{prod.issuer}-N6-{rng.randint(100, 999)}"
    eff = EFFECTIVE_DATES[(idx + 2) % len(EFFECTIVE_DATES)]
    spec = _new_spec(prod, "sec_form_n6_prospectus", "pdf", form, eff, f"{prod.name} Prospectus")
    b = DocBuilder(spec)
    name = prod.name
    survivorship = bool(prod.forced.get("survivorship", False))
    sc = VUL_SC[idx % len(VUL_SC)]
    premium_load = rng.choice([5, 6, 7, 8])
    policy_fee = rng.choice([7.5, 10, 12, 15])
    me = rng.choice([0.45, 0.60, 0.75, 0.90])
    min_face = rng.choice([100000, 250000])
    grace = rng.choice([61, 62])
    nlg = rng.choice([5, 10, 15, 20])
    loan_rate = rng.choice([4.0, 5.0, 6.0])
    max_loan = rng.choice([85, 90])
    reinstate = rng.choice([3, 5])
    max_age = rng.choice([75, 80, 85])
    free_look = rng.choice([10, 20, 30])
    f = b.fact
    f("free_look_days", "free look period", f"{free_look} days", "days", free_look)
    f("min_specified_amount", "minimum Specified Amount", money(min_face), "$", min_face)
    f("premium_load", "premium load", f"{premium_load}%", "%", premium_load)
    f("monthly_policy_fee", "monthly policy fee", money(policy_fee), "$", policy_fee)
    f("me_charge", "mortality and expense risk charge", pct(me), "%", me)
    f("grace_days", "grace period", f"{grace} days", "days", grace)
    f("no_lapse_years", "no-lapse guarantee period", f"{nlg} Policy Years", "years", nlg)
    f("loan_rate", "policy loan interest rate", pct(loan_rate), "%", loan_rate)
    f("max_loan_pct", "maximum loan amount", f"{max_loan}%", "%", max_loan)
    f("reinstatement_years", "reinstatement period", f"{reinstate} years", "years", reinstate)
    f("max_issue_age", "maximum issue age", str(max_age), "age", max_age)
    f("contestability_years", "contestability period", "two (2) years", "years", 2)
    f("suicide_years", "suicide exclusion period", "two (2) years", "years", 2)
    f("surrender_period", "length of the surrender charge period", "seven", "years", 7)
    for yr, v in enumerate(sc, start=1):
        f(
            f"surrender_y{yr}",
            f"surrender charge per $1,000 of Specified Amount in policy year {yr}",
            money(v),
            "$",
            v,
            year=yr,
        )
    insured = "the younger Insured" if survivorship else "the Insured"
    spec.features = {"policy_loans", "no_lapse_guarantee"} | (
        {"survivorship"} if survivorship else set()
    )
    spec.params = {"schedule": sc}

    kind = (
        "survivorship flexible premium variable universal life insurance policy"
        if (survivorship)
        else "flexible premium variable universal life insurance policy"
    )
    b.h1("Overview of the Policy")
    b.p(
        f"This prospectus describes the {name}, a {kind} issued by {spec.issuer}. The Policy "
        f"provides life insurance protection and a Policy Account Value that varies with the "
        f"investment performance of the Subaccounts you select."
    )
    if survivorship:
        b.p(
            "The Policy insures two lives and pays the death benefit upon the death of the last "
            "surviving Insured."
        )
    b.p(
        "Life insurance is not a short-term investment. The Policy may lapse if the Net Cash "
        "Surrender Value is insufficient to cover the monthly deductions."
    )
    b.h1("Fee Table")
    b.p(
        "The following tables describe the fees and expenses that you will pay when buying, "
        "owning, and surrendering the Policy."
    )
    b.table(
        "Table 1. Transaction Fees",
        ["Charge", "When Deducted", "Amount"],
        [
            ["Premium Load", "Upon receipt of each premium", f"{premium_load}% of each premium"],
            [
                "Maximum Surrender Charge",
                "Upon full surrender or lapse",
                f"{money(sc[0])} per $1,000 of Specified Amount",
            ],
            ["Monthly Policy Fee", "Monthly", money(policy_fee)],
            ["Mortality and Expense Risk Charge", "Daily (annual rate)", pct(me)],
            ["Policy Loan Interest", "Annually", pct(loan_rate)],
        ],
        {0: ("premium_load",), 2: ("monthly_policy_fee",), 3: ("me_charge",), 4: ("loan_rate",)},
    )
    b.h1("Key Terms")
    sa_anchor = rng.choice(["Policy Data Page", "most recent Policy specifications page"])
    f(
        "def_specified_amount",
        "definition of Specified Amount",
        sa_anchor,
        "text",
        term="Specified Amount",
    )
    b.p(
        f"Specified Amount: The amount of life insurance coverage shown on the {sa_anchor}, "
        f"which is used to determine the death benefit.",
        "def_specified_amount",
    )
    md_anchor = rng.choice(["Policy Date", "Issue Date"])
    f("def_monthly_date", "definition of Monthly Date", md_anchor, "text", term="Monthly Date")
    b.p(
        f"Monthly Date: The same date in each month as the {md_anchor}. Monthly deductions are "
        f"made on each Monthly Date.",
        "def_monthly_date",
    )
    b.p("Net Premium: The premium paid less the premium load.")
    b.p(
        "Policy Account Value: The total of the amounts in the Subaccounts, the Fixed Account and "
        "the Loan Account."
    )
    b.h1("Premiums")
    b.p(
        f"The minimum Specified Amount is {money(min_face)}. We will not issue the Policy if "
        f"{insured} is older than age {max_age} on the Policy Date.",
        "min_specified_amount",
        "max_issue_age",
    )
    b.p(
        f"We deduct a premium load of {premium_load}% from each premium before allocating the Net "
        f"Premium to the Subaccounts and the Fixed Account.",
        "premium_load",
    )
    b.p(
        "You may pay premiums at any time and in any amount, subject to our minimum of $50 per "
        "payment and to tax limits that preserve the Policy's status as life insurance."
    )
    b.h1("Charges and Deductions")
    b.h2("Surrender Charge")
    b.p(
        "If you surrender the Policy or it lapses during the first seven Policy Years, we deduct a "
        "surrender charge. The surrender charge is stated per $1,000 of initial Specified Amount "
        "and declines as shown below.",
        "surrender_period",
    )
    rows = [[str(yr), money(v)] for yr, v in enumerate(sc, start=1)]
    rows.append(["8 and later", "$0"])
    b.table(
        "Table 2. Surrender Charge per $1,000 of Specified Amount",
        ["Policy Year", "Surrender Charge"],
        rows,
        {i: (f"surrender_y{i + 1}",) for i in range(7)},
    )
    b.h2("Monthly Deductions")
    b.p(
        f"On each Monthly Date we deduct the cost of insurance charge, a monthly policy fee of "
        f"{money(policy_fee)}, and the charges for any riders.",
        "monthly_policy_fee",
    )
    b.p(
        f"We also deduct a daily mortality and expense risk charge equal, on an annual basis, to "
        f"{pct(me)} of the assets in the Subaccounts.",
        "me_charge",
    )
    b.h1("Death Benefit")
    b.p(
        "You may choose Death Benefit Option A, under which the death benefit equals the Specified "
        "Amount, or Option B, under which the death benefit equals the Specified Amount plus the "
        "Policy Account Value."
    )
    b.p(
        "You may change the death benefit option once per Policy Year after the first Policy "
        "Year, subject to our underwriting rules."
    )
    b.h1("Lapse and Grace Period")
    b.p(
        f"If the Net Cash Surrender Value on a Monthly Date is not enough to cover the monthly "
        f"deductions, the Policy enters a grace period of {grace} days. We will mail a notice "
        f"stating the premium required to keep the Policy in force.",
        "grace_days",
    )
    b.p(
        f"No-Lapse Guarantee. The Policy will not lapse during the first {nlg} Policy Years if the "
        f"cumulative premiums paid, less withdrawals and loans, at least equal the cumulative "
        f"no-lapse guarantee premium.",
        "no_lapse_years",
    )
    b.p(
        f"A lapsed Policy may be reinstated within {reinstate} years after lapse, subject to "
        f"evidence of insurability and payment of the required premium.",
        "reinstatement_years",
    )
    b.h1("Policy Loans")
    b.p(
        f"You may borrow up to {max_loan}% of the Cash Surrender Value. Loan interest accrues "
        f"daily at an annual rate of {pct(loan_rate)} and is due on each Policy Anniversary.",
        "max_loan_pct",
        "loan_rate",
    )
    b.p(
        "Outstanding loans reduce the death benefit and the Cash Surrender Value and may cause the "
        "Policy to lapse."
    )
    b.h1("Incontestability and Suicide Exclusion")
    b.p(
        f"We will not contest the validity of the Policy after it has been in force during the "
        f"lifetime of {insured} for two (2) years from the Issue Date.",
        "contestability_years",
    )
    b.p(
        "If the Insured dies by suicide, while sane or insane, within two (2) years from the Issue "
        "Date, our liability is limited to the premiums paid less any loans and withdrawals.",
        "suicide_years",
    )
    b.h1("Right to Examine the Policy")
    b.p(
        f"You may return the Policy within {free_look} days after you receive it. We will refund "
        f"the premiums paid or the Policy Account Value, as required by state law.",
        "free_look_days",
    )
    b.h1("Appendix A: Portfolios Available Under the Policy")
    _fund_table(b, rng, short, rng.randint(8, 11))
    return spec


# --------------------------------------------------------------------------------------------
# Fixed deferred annuity specimen contract
# --------------------------------------------------------------------------------------------
FIXED_SC = [
    [7, 6, 5, 4, 3, 2, 1],
    [8, 7, 6, 5, 4, 3, 2],
    [9, 8, 7, 6, 5, 4, 3],
    [6, 6, 5, 4, 3, 2, 1],
    [7, 7, 6, 6, 5, 4, 2],
    [8, 8, 7, 6, 5, 4, 3],
]


def build_fixed(prod: Product, seed: int, idx: int) -> DocSpec:
    rng = _rng(seed, prod.doc_id)
    form = f"{prod.issuer}-FA-{rng.randint(1000, 9999)}"
    eff = EFFECTIVE_DATES[(idx + 1) % len(EFFECTIVE_DATES)]
    spec = _new_spec(prod, "specimen_contract", "pdf", form, eff, f"{prod.name} Specimen Contract")
    b = DocBuilder(spec, l1_format="Section {n}. {title}")
    period = int(prod.forced.get("period", 5))  # type: ignore[call-overload]
    rate = rng.choice([3.85, 4.10, 4.35, 4.60, 4.85, 5.15])
    min_rate = rng.choice([1.00, 1.50, 2.00, 2.50, 3.00])
    min_premium = rng.choice([5000, 10000, 25000])
    max_age = rng.choice([85, 90])
    free_look = rng.choice([10, 20, 30])
    fwp = rng.choice([10, 10, 5])
    sc = FIXED_SC[idx % len(FIXED_SC)]
    mva = bool(prod.forced.get("mva", False))
    nursing = _flag(prod, rng, "nursing_home", 0.5)
    annuitize_age = rng.choice([95, 100])
    spec.features = {k for k, v in {"mva": mva, "nursing_home_waiver": nursing}.items() if v}
    spec.params = {"schedule": sc}
    f = b.fact
    f("initial_rate", "initial guaranteed interest rate", pct(rate), "%", rate)
    f("guarantee_period", "initial guarantee period", f"{period} years", "years", period)
    f("min_guaranteed_rate", "minimum guaranteed interest rate", pct(min_rate), "%", min_rate)
    f("min_premium", "minimum single premium", money(min_premium), "$", min_premium)
    f("max_issue_age", "maximum issue age", str(max_age), "age", max_age)
    f("free_look_days", "free look period", f"{free_look} days", "days", free_look)
    f("free_withdrawal_pct", "free withdrawal amount", f"{fwp}%", "%", fwp)
    f("surrender_period", "length of the withdrawal charge period", "seven", "years", 7)
    f("max_annuitization_age", "latest annuity commencement age", f"{annuitize_age}th", "age")
    for yr, v in enumerate(sc, start=1):
        f(f"surrender_y{yr}", f"withdrawal charge in contract year {yr}", f"{v}%", "%", v, year=yr)

    b.h1("Contract Data Page")
    b.p(
        f"This is a specimen of the {prod.name}, a single premium deferred fixed annuity contract "
        f"issued by {spec.issuer}. Values shown are those that apply to Contracts issued on or "
        f"after {long_date(eff)}."
    )
    b.table(
        "Table 1. Contract Data",
        ["Item", "Value"],
        [
            ["Contract Number", "SPECIMEN"],
            ["Initial Guaranteed Interest Rate", pct(rate)],
            ["Initial Guarantee Period", f"{period} years"],
            ["Minimum Guaranteed Interest Rate", pct(min_rate)],
            ["Minimum Single Premium", money(min_premium)],
            ["Maximum Issue Age", str(max_age)],
        ],
        {
            1: ("initial_rate",),
            2: ("guarantee_period",),
            3: ("min_guaranteed_rate",),
            4: ("min_premium",),
            5: ("max_issue_age",),
        },
    )
    b.h1("Definitions")
    av_anchor = rng.choice(
        ["Single Premium plus interest credited", "premium paid plus all interest credited"]
    )
    f("def_account_value", "definition of Account Value", av_anchor, "text", term="Account Value")
    b.p(
        f"Account Value: The {av_anchor}, less withdrawals and any Withdrawal Charges and Market "
        f"Value Adjustments previously applied.",
        "def_account_value",
    )
    gp_anchor = rng.choice(["at least one year", "a period we declare in advance"])
    f(
        "def_guarantee_period",
        "definition of Guarantee Period",
        gp_anchor,
        "text",
        term="Guarantee Period",
    )
    b.p(
        f"Guarantee Period: A period of {gp_anchor} for which we guarantee the interest rate "
        f"credited to the Account Value. The Initial Guarantee Period is shown on the Contract "
        f"Data Page.",
        "def_guarantee_period",
    )
    b.p(
        "Contract Year: Each 12-month period beginning on the Contract Date and on each Contract "
        "Anniversary."
    )
    b.h1("General Provisions")
    b.p(
        "This Contract, any attached riders or endorsements, and the application form the entire "
        "contract. Only our President or Secretary may agree to change it."
    )
    b.p(
        "We will not contest this Contract. If the age of the Annuitant has been misstated, any "
        "annuity payments will be adjusted to those the Account Value would have purchased at the "
        "correct age."
    )
    b.h1("Premium and Issue")
    b.p(
        f"The minimum Single Premium is {money(min_premium)}. We will not issue this Contract if "
        f"the Owner or Annuitant is older than age {max_age} on the Contract Date.",
        "min_premium",
        "max_issue_age",
    )
    b.h1("Interest Crediting")
    b.p(
        f"We credit interest daily at the initial guaranteed interest rate of {pct(rate)} for the "
        f"Initial Guarantee Period of {period} years.",
        "initial_rate",
        "guarantee_period",
    )
    b.p(
        f"At the end of each Guarantee Period a new Guarantee Period begins and we will declare a "
        f"renewal rate. The renewal rate will never be less than the minimum guaranteed interest "
        f"rate of {pct(min_rate)}.",
        "min_guaranteed_rate",
    )
    b.h1("Withdrawals")
    b.p(
        f"Beginning in the second Contract Year, you may withdraw up to {fwp}% of the Account "
        f"Value each Contract Year without a Withdrawal Charge.",
        "free_withdrawal_pct",
    )
    b.p(
        "The minimum partial withdrawal is $500, and the Account Value remaining after a partial "
        "withdrawal must be at least $2,000."
    )
    b.h1("Withdrawal Charges")
    b.p(
        "A Withdrawal Charge applies to withdrawals in excess of the free withdrawal amount and to "
        "a full surrender during the first seven Contract Years. The Withdrawal Charge is a "
        "percentage of the amount withdrawn.",
        "surrender_period",
    )
    rows = [[str(yr), f"{v}%"] for yr, v in enumerate(sc, start=1)]
    rows.append(["8 and later", "0%"])
    b.table(
        "Table 2. Withdrawal Charge Schedule",
        ["Contract Year", "Withdrawal Charge"],
        rows,
        {i: (f"surrender_y{i + 1}",) for i in range(7)},
    )
    if mva:
        mva_days = rng.choice([30, 45])
        f(
            "mva_window_days",
            "window after a Guarantee Period during which no MVA applies",
            f"{mva_days} days",
            "days",
            mva_days,
        )
        b.h1("Market Value Adjustment")
        b.p(
            "A Market Value Adjustment (MVA) applies to withdrawals and surrenders that are "
            "subject to a Withdrawal Charge. The MVA may increase or decrease the amount you "
            "receive, depending on how current interest rates compare with rates when the "
            "Guarantee Period began."
        )
        b.p(
            f"No MVA applies to withdrawals taken within {mva_days} days after the end of a "
            f"Guarantee Period, to the free withdrawal amount, or to death benefits.",
            "mva_window_days",
        )
    if nursing:
        nh_days = rng.choice([60, 90, 180])
        f(
            "nursing_home_days",
            "confinement period required for the nursing home waiver",
            f"{nh_days} consecutive days",
            "days",
            nh_days,
        )
        b.h1("Waiver of Withdrawal Charges")
        b.p(
            f"We will waive Withdrawal Charges if the Owner is confined to a licensed nursing "
            f"facility for at least {nh_days} consecutive days beginning after the Contract "
            f"Date.",
            "nursing_home_days",
        )
    b.h1("Right to Examine")
    b.p(
        f"You may return this Contract within {free_look} days after you receive it. We will "
        f"refund the Single Premium, less any withdrawals.",
        "free_look_days",
    )
    b.h1("Annuity Payments")
    b.p(
        f"Annuity payments must begin no later than the Contract Anniversary following the "
        f"Annuitant's {annuitize_age}th birthday.",
        "max_annuitization_age",
    )
    b.table(
        "Table 3. Annuity Payment Options",
        ["Option", "Description"],
        [
            ["Option 1", "Life annuity"],
            ["Option 2", "Life annuity with 10 years certain"],
            ["Option 3", "Joint and survivor life annuity"],
            ["Option 4", "Payments for a fixed period of 5 to 30 years"],
        ],
    )
    b.h1("Death Benefit")
    b.p(
        "If the Owner dies before annuity payments begin, we will pay the Beneficiary the Account "
        "Value. No Withdrawal Charge or Market Value Adjustment applies to the death benefit."
    )
    return spec


# --------------------------------------------------------------------------------------------
# Life insurance specimen policies (term, whole life, universal life)
# --------------------------------------------------------------------------------------------
UL_SC = [[32, 29, 25, 21, 16, 11, 5], [36, 32, 27, 22, 17, 11, 6]]


def build_life(prod: Product, seed: int, idx: int) -> DocSpec:
    rng = _rng(seed, prod.doc_id)
    fam = prod.family
    form = f"{prod.issuer}-{'TL' if fam == 'term_life' else 'WL' if fam == 'whole_life' else 'UL'}"
    form += f"-{rng.randint(1000, 9999)}"
    eff = EFFECTIVE_DATES[(idx + 3) % len(EFFECTIVE_DATES)]
    spec = _new_spec(prod, "specimen_policy", "pdf", form, eff, f"{prod.name} Specimen Policy")
    b = DocBuilder(spec, l1_format="Part {n}. {title}")
    name = prod.name
    grace = rng.choice([31, 61]) if fam != "universal_life" else 61
    suicide = rng.choice([1, 2])
    reinstate = rng.choice([3, 5])
    free_look = rng.choice([10, 20, 30])
    min_face = rng.choice([50000, 100000, 250000])
    max_age = rng.choice([65, 70, 75, 80])
    adb = _flag(prod, rng, "adb", 0.5)
    f = b.fact
    f("grace_days", "grace period", f"{grace} days", "days", grace)
    f("contestability_years", "contestability period", "two (2) years", "years", 2)
    word = NUMBER_WORDS[suicide]
    f(
        "suicide_years",
        "suicide exclusion period",
        f"{word} ({suicide}) year" + ("s" if suicide > 1 else ""),
        "years",
        suicide,
    )
    f("reinstatement_years", "reinstatement period", f"{reinstate} years", "years", reinstate)
    f("free_look_days", "free look period", f"{free_look} days", "days", free_look)
    f("min_face_amount", "minimum face amount", money(min_face), "$", min_face)
    f("max_issue_age", "maximum issue age", str(max_age), "age", max_age)
    features: set[str] = set()
    data_rows = [
        ["Policy Number", "SPECIMEN"],
        ["Minimum Face Amount", money(min_face)],
        ["Issue Ages", f"18 to {max_age}"],
    ]
    data_facts: dict[int, tuple[str, ...]] = {1: ("min_face_amount",), 2: ("max_issue_age",)}
    if fam == "term_life":
        term = int(prod.forced["term"])  # type: ignore[call-overload]
        conv_age = rng.choice([65, 70, 75])
        f("level_term_years", "level premium period", f"{term} years", "years", term)
        f(
            "conversion_age",
            "age by which the policy must be converted",
            str(conv_age),
            "age",
            conv_age,
        )
        data_rows.append(["Level Premium Period", f"{term} years"])
        data_facts[3] = ("level_term_years",)
        features.add("conversion")
        kind = f"level premium {term}-year term life insurance policy"
    elif fam == "whole_life":
        loan_rate = rng.choice([5.0, 6.0, 8.0])
        paid_up = rng.choice([100, 121])
        f("loan_rate", "policy loan interest rate", pct(loan_rate), "%", loan_rate)
        f("paid_up_age", "age at which the policy endows", str(paid_up), "age", paid_up)
        data_rows.append(["Premium Payable to Age", str(paid_up)])
        data_facts[3] = ("paid_up_age",)
        features |= {"policy_loans", "cash_value"}
        kind = "whole life insurance policy"
        if prod.forced.get("participating"):
            features.add("dividends")
            kind = "participating whole life insurance policy"
    else:
        loan_rate = rng.choice([5.0, 6.0])
        min_rate = rng.choice([1.5, 2.0, 2.5])
        policy_fee = rng.choice([8, 10, 12])
        sc = UL_SC[idx % len(UL_SC)]
        f("loan_rate", "policy loan interest rate", pct(loan_rate), "%", loan_rate)
        f("min_guaranteed_rate", "minimum guaranteed interest rate", pct(min_rate), "%", min_rate)
        f("monthly_policy_fee", "monthly policy fee", money(policy_fee), "$", policy_fee)
        f("surrender_period", "length of the surrender charge period", "seven", "years", 7)
        for yr, v in enumerate(sc, start=1):
            f(
                f"surrender_y{yr}",
                f"surrender charge per $1,000 of Face Amount in policy year {yr}",
                money(v),
                "$",
                v,
                year=yr,
            )
        data_rows.append(["Minimum Guaranteed Interest Rate", pct(min_rate)])
        data_facts[3] = ("min_guaranteed_rate",)
        features |= {"policy_loans", "cash_value"}
        kind = "flexible premium universal life insurance policy"
        spec.params = {"schedule": sc}
    spec.features = features | ({"accelerated_death_benefit"} if adb else set())

    b.h1("Policy Data Page")
    b.p(
        f"This is a specimen {kind} issued by {spec.issuer} under the name {name}. Policy values "
        f"are based on the Insured's issue age, sex and risk class."
    )
    b.table("Table 1. Policy Data", ["Item", "Value"], data_rows, data_facts)
    b.h1("Definitions")
    aa_anchor = rng.choice(["nearest birthday", "last birthday"])
    f("def_attained_age", "definition of Attained Age", aa_anchor, "text", term="Attained Age")
    b.p(
        f"Attained Age: The Insured's age on the {aa_anchor} as of the Policy Date, plus the "
        f"number of completed Policy Years.",
        "def_attained_age",
    )
    pa_anchor = rng.choice(["Policy Date", "Date of Issue"])
    f(
        "def_policy_anniversary",
        "definition of Policy Anniversary",
        pa_anchor,
        "text",
        term="Policy Anniversary",
    )
    b.p(
        f"Policy Anniversary: The same day and month as the {pa_anchor} in each year after the "
        f"first Policy Year.",
        "def_policy_anniversary",
    )
    b.p(
        "Insured: The person whose life is insured under this policy, as named on the Policy Data "
        "Page."
    )
    b.h1("General Provisions")
    b.h2("Entire Contract")
    b.p(LIFE_BOILERPLATE[0])
    b.p(LIFE_BOILERPLATE[2])
    b.h2("Incontestability")
    b.p(
        "Except for nonpayment of premium, we will not contest this policy after it has been in "
        "force during the Insured's lifetime for two (2) years from the Date of Issue.",
        "contestability_years",
    )
    b.h2("Suicide")
    plural = "s" if suicide > 1 else ""
    b.p(
        f"If the Insured dies by suicide, while sane or insane, within {word} ({suicide}) "
        f"year{plural} from the Date of Issue, our liability is limited to the premiums paid.",
        "suicide_years",
    )
    b.h2("Misstatement of Age or Sex")
    b.p(LIFE_BOILERPLATE[4])
    b.h1("Premiums and Grace Period")
    b.p(
        f"A grace period of {grace} days is allowed for payment of each premium after the first. "
        f"The policy stays in force during the grace period. If the Insured dies during the grace "
        f"period, we will deduct the overdue premium from the death benefit.",
        "grace_days",
    )
    b.p(
        f"If this policy lapses, it may be reinstated within {reinstate} years after the date of "
        f"lapse, provided the Insured is living, evidence of insurability satisfactory to us is "
        f"provided, and all overdue premiums are paid with interest.",
        "reinstatement_years",
    )
    if fam == "term_life":
        b.h1("Conversion Privilege")
        b.p(
            f"While this policy is in force, the Owner may convert it, without evidence of "
            f"insurability, to a permanent life insurance policy we then offer. Conversion must "
            f"occur before the Policy Anniversary nearest the Insured's {conv_age}th birthday "
            f"and before the end of the level premium period.",
            "conversion_age",
        )
        b.p(
            f"After the level premium period of {term} years, premiums increase each year and "
            f"are shown in the Table of Annual Premiums.",
            "level_term_years",
        )
        b.p("This policy has no cash value and no loan value.")
    elif fam == "whole_life":
        b.h1("Cash Values and Policy Loans")
        b.p(
            f"This policy has cash values. Premiums are payable until the Insured's Attained Age "
            f"{paid_up}, when the policy endows.",
            "paid_up_age",
        )
        b.p(
            f"The Owner may borrow up to the loan value of this policy. Loan interest accrues at a "
            f"fixed annual rate of {pct(loan_rate)}, payable in arrears on each Policy "
            f"Anniversary.",
            "loan_rate",
        )
        b.p(
            "If the policy loan plus accrued interest exceeds the cash value, the policy will "
            "terminate 31 days after we mail notice to the Owner."
        )
        if "dividends" in features:
            b.p(
                "This is a participating policy. Dividends, if any, are determined annually and "
                "are not guaranteed."
            )
        b.h1("Nonforfeiture Options")
        b.p(
            "If a premium remains unpaid at the end of the grace period, the Owner may choose "
            "cash surrender, reduced paid-up insurance, or extended term insurance. If no option "
            "is chosen, extended term insurance applies."
        )
    else:
        b.h1("Account Value and Charges")
        b.p(
            f"We credit interest to the Account Value at rates we declare, which will never be "
            f"less than the minimum guaranteed interest rate of {pct(min_rate)}.",
            "min_guaranteed_rate",
        )
        b.p(
            f"On each Monthly Date we deduct the cost of insurance, a monthly policy fee of "
            f"{money(policy_fee)}, and charges for any riders.",
            "monthly_policy_fee",
        )
        b.h2("Surrender Charge")
        b.p(
            "A surrender charge applies if the policy is surrendered during the first seven "
            "Policy Years. The charge is stated per $1,000 of Face Amount.",
            "surrender_period",
        )
        rows = [[str(yr), money(v)] for yr, v in enumerate(sc, start=1)]
        rows.append(["8 and later", "$0"])
        b.table(
            "Table 2. Surrender Charge per $1,000 of Face Amount",
            ["Policy Year", "Surrender Charge"],
            rows,
            {i: (f"surrender_y{i + 1}",) for i in range(7)},
        )
        b.h2("Policy Loans")
        b.p(
            f"The Owner may borrow against the Cash Surrender Value. Loan interest accrues at an "
            f"annual rate of {pct(loan_rate)}.",
            "loan_rate",
        )
    if adb:
        adb_pct = rng.choice([50, 75, 80])
        adb_cap = rng.choice([250000, 500000])
        adb_months = rng.choice([12, 24])
        f(
            "adb_max_pct",
            "maximum accelerated death benefit percentage",
            f"{adb_pct}%",
            "%",
            adb_pct,
        )
        f(
            "adb_max_amount",
            "maximum accelerated death benefit amount",
            money(adb_cap),
            "$",
            adb_cap,
        )
        f(
            "adb_life_expectancy",
            "life expectancy required for the accelerated death benefit",
            f"{adb_months} months",
            "months",
            adb_months,
        )
        b.h1("Accelerated Death Benefit Rider")
        b.p(
            f"If the Insured is diagnosed with a terminal illness with a life expectancy of "
            f"{adb_months} months or less, the Owner may request an accelerated payment of up to "
            f"{adb_pct}% of the death benefit, not to exceed {money(adb_cap)}.",
            "adb_life_expectancy",
            "adb_max_pct",
            "adb_max_amount",
        )
        b.p(
            "The accelerated payment is a lien against the death benefit. There is no charge for "
            "this rider until a benefit is paid."
        )
    b.h1("Beneficiary and Settlement")
    b.p(LIFE_BOILERPLATE[3])
    b.p(LIFE_BOILERPLATE[1])
    b.h1("Right to Examine Policy")
    b.p(
        f"The Owner may return this policy within {free_look} days after receiving it. We will "
        f"refund all premiums paid, and the policy will be void from the beginning.",
        "free_look_days",
    )
    return spec


# --------------------------------------------------------------------------------------------
# Buyer's guides (Markdown)
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SimpleDoc:
    doc_id: str
    title: str
    issuer: str
    family: str
    doc_type: str
    aliases: tuple[str, ...]
    jurisdiction: str | None = None


GUIDES = [
    SimpleDoc(
        "guide-fixed-annuity",
        "Buyer's Guide to Fixed Deferred Annuities",
        GUIDE_PUBLISHER,
        "guide",
        "buyers_guide",
        ("Fixed Annuity Buyer's Guide",),
    ),
    SimpleDoc(
        "guide-variable-annuity",
        "Buyer's Guide to Variable Annuities",
        GUIDE_PUBLISHER,
        "guide",
        "buyers_guide",
        ("Variable Annuity Buyer's Guide",),
    ),
    SimpleDoc(
        "guide-life-insurance",
        "Life Insurance Buyer's Guide",
        GUIDE_PUBLISHER,
        "guide",
        "buyers_guide",
        ("Life Insurance Guide",),
    ),
]
GLOSSARY = {
    "guide-fixed-annuity": [
        (
            "Surrender Charge",
            "a fee charged if you take money out of the annuity during the surrender period",
            "surrender period",
        ),
        (
            "Market Value Adjustment",
            "an increase or decrease in the amount you receive on a "
            "surrender, based on changes in interest rates since you bought the annuity",
            "changes in interest rates",
        ),
        (
            "Free Look Period",
            "the period after you receive the contract during which you may "
            "cancel it and receive a refund",
            "cancel it and receive a refund",
        ),
        (
            "Guaranteed Minimum Interest Rate",
            "the lowest rate the insurer will ever credit to "
            "your annuity, as stated in the contract",
            "lowest rate the insurer will ever credit",
        ),
        (
            "Annuitization",
            "converting the value of the annuity into a stream of periodic income payments",
            "stream of periodic income payments",
        ),
    ],
    "guide-variable-annuity": [
        (
            "Subaccount",
            "an investment option within a variable annuity that invests in an "
            "underlying portfolio",
            "underlying portfolio",
        ),
        (
            "Mortality and Expense Risk Charge",
            "a charge that compensates the insurer for "
            "insurance risks and costs it assumes under the contract",
            "insurance risks and costs",
        ),
        (
            "Living Benefit",
            "an optional rider that guarantees minimum withdrawals, income or "
            "account value regardless of investment performance",
            "regardless of investment performance",
        ),
        (
            "Benefit Base",
            "a value used to calculate rider benefits and charges that is not "
            "available for withdrawal as cash",
            "not available for withdrawal as cash",
        ),
        (
            "Surrender Charge",
            "a charge deducted from withdrawals of purchase payments made "
            "within a stated number of years",
            "within a stated number of years",
        ),
    ],
    "guide-life-insurance": [
        (
            "Term Life Insurance",
            "insurance that pays a death benefit only if the insured dies within a stated period",
            "within a stated period",
        ),
        (
            "Cash Value",
            "the savings element of a permanent policy that grows over time and can "
            "be borrowed against",
            "savings element of a permanent policy",
        ),
        (
            "Grace Period",
            "the time after a premium due date during which the policy stays in "
            "force even though the premium has not been paid",
            "stays in force",
        ),
        (
            "Contestability Period",
            "the period during which the insurer may deny a claim because "
            "of a material misstatement in the application",
            "material misstatement",
        ),
        (
            "Rider",
            "an amendment that adds benefits to, or changes the terms of, a policy",
            "adds benefits",
        ),
    ],
}


def build_guide(doc: SimpleDoc, seed: int, idx: int) -> DocSpec:
    rng = _rng(seed, doc.doc_id)
    spec = DocSpec(
        doc_id=doc.doc_id,
        title=doc.title,
        issuer=doc.issuer,
        form_number=f"CIEC-BG-{10 + idx}",
        effective_date=EFFECTIVE_DATES[idx],
        doc_type=doc.doc_type,
        family=doc.family,
        fmt="md",
        aliases=list(doc.aliases),
    )
    b = DocBuilder(spec)
    f = b.fact
    min_fl = rng.choice([10, 15])
    f(
        "guide_min_free_look",
        "minimum free look period most states require",
        f"{min_fl} days",
        "days",
        min_fl,
    )
    b.h1("About This Guide")
    b.p(
        f"This guide is published by the {doc.issuer} to help consumers understand the product "
        f"before they buy. It is not an endorsement of any insurer or product and is not "
        f"financial advice."
    )
    b.p(
        "Read the contract or prospectus for the product you are considering. The contract, not "
        "this guide, determines your rights and the insurer's obligations."
    )
    if doc.doc_id == "guide-fixed-annuity":
        b.h1("What Is a Fixed Deferred Annuity?")
        b.p(
            "A fixed deferred annuity is a contract with an insurance company that credits a "
            "guaranteed interest rate during an accumulation period and can later provide income "
            "payments."
        )
        b.p(
            "Some fixed annuities guarantee the initial rate for several years, often called a "
            "multi-year guaranteed annuity. Others guarantee the initial rate for one year only."
        )
        b.h1("Charges and Adjustments")
        b.p(
            "Most fixed deferred annuities have surrender charges for the first several contract "
            "years. Surrender charge periods of five to ten years are common, and the charge "
            "usually declines each year."
        )
        b.p(
            "A market value adjustment may increase or decrease what you receive if you surrender "
            "during the guarantee period."
        )
    elif doc.doc_id == "guide-variable-annuity":
        b.h1("How Variable Annuities Work")
        b.p(
            "A variable annuity is a securities product as well as an insurance contract. Your "
            "account value rises and falls with the performance of the subaccounts you choose, "
            "and you can lose money."
        )
        b.p(
            "Variable annuities must be sold with a prospectus. The prospectus fee table shows "
            "the maximum charges the insurer can deduct."
        )
        b.h1("Fees and Charges")
        b.p(
            "Typical charges include surrender charges, mortality and expense risk charges, "
            "administrative fees, underlying portfolio expenses, and charges for optional riders. "
            "Combined annual charges above 2% of account value are not unusual when riders are "
            "added."
        )
        b.p(
            "Living benefit riders such as guaranteed lifetime withdrawal benefits usually charge "
            "a percentage of a benefit base rather than of the account value."
        )
    else:
        b.h1("Types of Life Insurance")
        b.p(
            "Term life insurance provides coverage for a stated period and usually has no cash "
            "value. Permanent life insurance, such as whole life and universal life, provides "
            "lifetime coverage and builds cash value."
        )
        b.p(
            "Universal life insurance lets you change premium payments and the death benefit "
            "within limits. Variable universal life adds investment risk through subaccounts."
        )
        b.h1("Common Policy Provisions")
        b.p(
            "Most policies allow a grace period of at least 30 days for late premiums. Most "
            "policies are contestable for two years after issue, and most exclude suicide during "
            "the first one or two years."
        )
    b.h1("Your Right to Cancel")
    b.p(
        f"Most states require a free look period of at least {min_fl} days, during which you can "
        f"cancel the contract and receive a refund. Some states require longer periods for "
        f"replacements or for older buyers.",
        "guide_min_free_look",
    )
    b.h1("Questions to Ask Before You Buy")
    for q in [
        "What are all of the fees and charges, and when do they apply?",
        "How long is the surrender charge period, and what is the charge in each year?",
        "Is the product suitable for my financial objectives and time horizon?",
        "If I am replacing an existing policy or annuity, what benefits will I give up?",
    ]:
        b.p(q)
    b.h1("Glossary")
    for term, definition, anchor in GLOSSARY[doc.doc_id]:
        key = "def_" + term.lower().replace(" ", "_")
        f(key, f"definition of {term}", anchor, "text", term=term)
        b.p(f"{term}: {definition[0].upper()}{definition[1:]}.", key)
    return spec


# --------------------------------------------------------------------------------------------
# State regulations (Markdown) — fictional jurisdictions
# --------------------------------------------------------------------------------------------
REGULATIONS = [
    SimpleDoc(
        "reg-aldervale-replacement",
        "State of Aldervale Regulation 47-12: Replacement of Life Insurance and Annuities",
        "Aldervale Department of Insurance",
        "regulation",
        "state_regulation",
        ("Aldervale Regulation 47-12", "Aldervale replacement regulation"),
        "Aldervale",
    ),
    SimpleDoc(
        "reg-brightwater-free-look",
        "State of Brightwater Rule 12-104: Free Look Periods for Life Insurance and Annuities",
        "Brightwater Office of the Insurance Commissioner",
        "regulation",
        "state_regulation",
        ("Brightwater Rule 12-104", "Brightwater free look rule"),
        "Brightwater",
    ),
    SimpleDoc(
        "reg-cedarplains-replacement",
        "State of Cedar Plains Rule 211: Annuity Replacement and Suitability",
        "Cedar Plains Insurance Division",
        "regulation",
        "state_regulation",
        ("Cedar Plains Rule 211",),
        "Cedar Plains",
    ),
    SimpleDoc(
        "reg-dunmore-replacement",
        "Commonwealth of Dunmore Regulation 9: Life Insurance and Annuity Replacements",
        "Dunmore Bureau of Insurance",
        "regulation",
        "state_regulation",
        ("Dunmore Regulation 9",),
        "Dunmore",
    ),
]


def build_regulation(doc: SimpleDoc, seed: int, idx: int) -> DocSpec:
    rng = _rng(seed, doc.doc_id)
    juris = doc.jurisdiction or ""
    spec = DocSpec(
        doc_id=doc.doc_id,
        title=doc.title,
        issuer=doc.issuer,
        form_number=doc.aliases[0].replace(f"{juris} ", ""),
        effective_date=EFFECTIVE_DATES[(idx + 4) % len(EFFECTIVE_DATES)],
        doc_type=doc.doc_type,
        family=doc.family,
        fmt="md",
        aliases=list(doc.aliases),
        jurisdiction=juris,
    )
    b = DocBuilder(spec, l1_format="Section {n}. {title}")
    f = b.fact
    notice_days = rng.choice([3, 5, 10])
    repl_fl = rng.choice([30, 45, 60])
    retention = rng.choice([5, 6, 7, 10])
    penalty = rng.choice([5000, 10000, 25000])
    senior_age = rng.choice([60, 65])
    senior_fl = rng.choice([30, 35])
    fl_life = rng.choice([10, 15, 20])
    fl_fixed = rng.choice([15, 20, 30])
    fl_va = rng.choice([10, 20, 30])
    f(
        "reg_notice_days",
        "deadline for the replacing insurer to notify the existing insurer",
        f"{notice_days} business days",
        "days",
        notice_days,
    )
    f(
        "reg_replacement_free_look_days",
        "free look period for replacement contracts",
        f"{repl_fl} days",
        "days",
        repl_fl,
    )
    f("reg_retention_years", "record retention period", f"{retention} years", "years", retention)
    f("reg_penalty", "maximum penalty per violation", money(penalty), "$", penalty)
    f(
        "reg_senior_age",
        "age at which the senior free look period applies",
        str(senior_age),
        "age",
        senior_age,
    )
    f(
        "reg_senior_free_look_days",
        "free look period for senior consumers",
        f"{senior_fl} days",
        "days",
        senior_fl,
    )
    f(
        "reg_fl_life",
        "minimum free look period for individual life insurance",
        f"{fl_life} days",
        "days",
        fl_life,
    )
    f(
        "reg_fl_fixed",
        "minimum free look period for fixed annuities",
        f"{fl_fixed} days",
        "days",
        fl_fixed,
    )
    f(
        "reg_fl_va",
        "minimum free look period for variable annuities",
        f"{fl_va} days",
        "days",
        fl_va,
    )
    spec.features = {"replacement_rules"}

    b.h1("Authority and Purpose")
    b.p(
        f"This rule is adopted by the {doc.issuer} under the insurance code of {juris}. Its "
        f"purpose is to protect consumers by establishing minimum standards of conduct when a "
        f"life insurance policy or annuity contract is replaced, and by setting minimum free look "
        f"periods."
    )
    b.h1("Definitions")
    repl_anchor = rng.choice(
        ["lapsed, forfeited, surrendered", "terminated, surrendered, converted"]
    )
    f("def_replacement", "definition of Replacement", repl_anchor, "text", term="Replacement")
    b.p(
        f"Replacement: A transaction in which a new policy or contract is to be purchased and, as "
        f"a result, an existing policy or contract has been or is to be {repl_anchor}, or "
        f"otherwise terminated.",
        "def_replacement",
    )
    b.p("Existing Insurer: The insurance company whose policy or contract is or will be replaced.")
    b.p(
        "Replacing Insurer: The insurance company that issues or proposes to issue a new policy or "
        "contract that replaces an existing policy or contract."
    )
    b.h1("Exemptions")
    b.p(
        "This rule does not apply to group life insurance, credit life insurance, or to an "
        "existing policy that is converted under a conversion privilege contained in that "
        "policy."
    )
    b.h1("Duties of Producers")
    b.p(
        "A producer who initiates an application shall submit a statement signed by the applicant "
        "as to whether the applicant has existing policies or contracts, and shall present and "
        "read to the applicant a Notice Regarding Replacement."
    )
    b.p(
        "The producer shall leave with the applicant the original or a copy of all printed sales "
        "materials used in the presentation."
    )
    b.h1("Duties of Replacing Insurers")
    b.p(
        f"The replacing insurer shall send a copy of the Notice Regarding Replacement and a policy "
        f"summary to the existing insurer within {notice_days} business days of receipt of the "
        f"completed application.",
        "reg_notice_days",
    )
    b.p(
        f"The replacing insurer shall provide the applicant a free look period of not less than "
        f"{repl_fl} days on any replacement policy or contract, during which the applicant may "
        f"return the policy or contract for an unconditional refund of all premiums paid.",
        "reg_replacement_free_look_days",
    )
    b.h1("Minimum Free Look Periods")
    b.p(
        "Unless a longer period applies to a replacement, the following minimum free look periods "
        "apply to individual policies and contracts delivered in this state."
    )
    b.table(
        "Table 1. Minimum Free Look Periods",
        ["Product Type", "Minimum Free Look Period"],
        [
            ["Individual life insurance", f"{fl_life} days"],
            ["Fixed annuity", f"{fl_fixed} days"],
            ["Variable annuity", f"{fl_va} days"],
            [
                f"Any policy or contract sold to a consumer age {senior_age} or older",
                f"{senior_fl} days",
            ],
        ],
        {
            0: ("reg_fl_life",),
            1: ("reg_fl_fixed",),
            2: ("reg_fl_va",),
            3: ("reg_senior_age", "reg_senior_free_look_days"),
        },
    )
    b.h1("Record Retention")
    b.p(
        f"Each insurer shall maintain evidence of compliance with this rule, including signed "
        f"replacement notices, for {retention} years after the policy or contract is issued.",
        "reg_retention_years",
    )
    b.h1("Penalties")
    b.p(
        f"A violation of this rule is subject to a civil penalty of up to {money(penalty)} per "
        f"violation, in addition to any other penalty provided by law.",
        "reg_penalty",
    )
    return spec


# --------------------------------------------------------------------------------------------
# Rider supplements (Markdown)
# --------------------------------------------------------------------------------------------
SUPPLEMENTS = [
    ("aur-sup-horizon-glwb", "aur-va-horizon", "GLWB Rider Supplement"),
    ("cor-sup-summit-riders", "cor-va-summit", "Death Benefit Rider Supplement"),
    ("hal-sup-atlas-riders", "hal-vul-atlas", "Supplemental Rider Schedule"),
]


def build_supplement(sup_id: str, base: DocSpec, label: str, seed: int, idx: int) -> DocSpec:
    rng = _rng(seed, sup_id)
    issuer_code = sup_id.split("-")[0].upper()
    spec = DocSpec(
        doc_id=sup_id,
        title=f"{base.product} {label}",
        issuer=base.issuer,
        form_number=f"{issuer_code}-SUP-{rng.randint(100, 999)}",
        effective_date=EFFECTIVE_DATES[(idx + 5) % len(EFFECTIVE_DATES)],
        doc_type="rider_supplement",
        family="supplement",
        fmt="md",
        product=base.product,
        aliases=list(base.aliases),
    )
    b = DocBuilder(spec)
    f = b.fact
    b.h1("Purpose of This Supplement")
    b.p(
        f"This supplement describes additional terms of optional riders available with the "
        f"{base.product} issued by {base.issuer}. It should be read together with the "
        f"prospectus. Capitalized terms have the meanings given in the prospectus."
    )
    if sup_id == "aur-sup-horizon-glwb":
        rollup = rng.choice([5, 6, 7])
        years = rng.choice([10, 12])
        equity = rng.choice([60, 70, 80])
        fixed_min = 100 - equity
        f("rollup_rate", "GLWB roll-up rate", f"{rollup}%", "%", rollup)
        f(
            "rollup_years",
            "number of contract years with roll-up credits",
            f"{years} Contract Years",
            "years",
            years,
        )
        f(
            "max_equity_pct",
            "maximum equity allocation while the GLWB is in effect",
            f"{equity}%",
            "%",
            equity,
        )
        f(
            "min_fixed_income_pct",
            "minimum fixed income allocation while the GLWB is in effect",
            f"{fixed_min}%",
            "%",
            fixed_min,
        )
        b.h1("Benefit Base Roll-Up")
        b.p(
            f"For each of the first {years} Contract Years in which no withdrawal is taken, we "
            f"will increase the Benefit Base by a roll-up credit equal to {rollup}% of the "
            f"Benefit Base at the start of that Contract Year.",
            "rollup_rate",
            "rollup_years",
        )
        b.p(
            "Roll-up credits end after the first withdrawal. The Benefit Base is not a cash value "
            "and cannot be withdrawn as a lump sum."
        )
        b.h1("Investment Restrictions")
        b.p(
            "While the rider is in effect, your Contract Value must be allocated according to the "
            "limits below. We rebalance quarterly to keep your allocation within these limits."
        )
        b.table(
            "Table 1. Allocation Limits While the Rider Is in Effect",
            ["Allocation Category", "Minimum", "Maximum"],
            [
                ["Equity Portfolios", "0%", f"{equity}%"],
                ["Fixed Income Portfolios", f"{fixed_min}%", "100%"],
            ],
            {0: ("max_equity_pct",), 1: ("min_fixed_income_pct",)},
        )
        b.h1("Rider Termination")
        b.p(
            "The rider terminates when the Contract is surrendered, when annuity payments begin, "
            "or upon the death of the Covered Person. Once terminated, the rider cannot be "
            "reinstated."
        )
    elif sup_id == "cor-sup-summit-riders":
        eeb = rng.choice([0.25, 0.30, 0.35])
        eeb_pct = rng.choice([25, 40])
        f("eeb_fee", "annual charge for the Enhanced Earnings Benefit", pct(eeb), "%", eeb)
        f(
            "eeb_pct",
            "Enhanced Earnings Benefit percentage of earnings",
            f"{eeb_pct}%",
            "%",
            eeb_pct,
        )
        b.h1("Enhanced Earnings Benefit")
        b.p(
            f"The Enhanced Earnings Benefit adds to the death benefit an amount equal to "
            f"{eeb_pct}% of Contract earnings, up to a maximum of 100% of Purchase Payments.",
            "eeb_pct",
        )
        b.table(
            "Table 1. Death Benefit Rider Charges",
            ["Rider", "Annual Charge"],
            [["Enhanced Earnings Benefit", pct(eeb)]],
            {0: ("eeb_fee",)},
        )
        b.h1("Step-Up Processing")
        b.p(
            "Step-ups under the Annual Step-Up Death Benefit are processed automatically on each "
            "Contract Anniversary. You do not need to submit a request."
        )
    else:
        wmd = rng.choice([4, 5, 6])
        adb_rate = rng.choice([0.06, 0.08, 0.10])
        child = rng.choice([4, 5, 6])
        f("wmd_rate", "charge for the Waiver of Monthly Deduction rider", f"{wmd}%", "%", wmd)
        f(
            "adb_rider_rate",
            "monthly charge for the Accidental Death Benefit rider per $1,000",
            money(adb_rate),
            "$",
            adb_rate,
        )
        f(
            "child_rider_rate",
            "monthly charge per unit of the Children's Term rider",
            money(child),
            "$",
            child,
        )
        b.h1("Rider Charges")
        b.p(
            "The following monthly charges apply to optional riders attached to the Policy. "
            "Charges are deducted on each Monthly Date as part of the monthly deduction."
        )
        b.table(
            "Table 1. Supplemental Rider Charges",
            ["Rider", "Monthly Charge"],
            [
                ["Waiver of Monthly Deduction", f"{wmd}% of the monthly deduction"],
                ["Accidental Death Benefit", f"{money(adb_rate)} per $1,000 of coverage"],
                ["Children's Term", f"{money(child)} per unit"],
            ],
            {0: ("wmd_rate",), 1: ("adb_rider_rate",), 2: ("child_rider_rate",)},
        )
        b.h1("Rider Eligibility")
        b.p(
            "Riders may be added at issue only. The Waiver of Monthly Deduction rider is not "
            "available if the Insured is older than age 55 on the Policy Date."
        )
    return spec


def build_all_specs(seed: int) -> list[DocSpec]:
    """Build all 35 document specs in a fixed order."""
    specs: list[DocSpec] = []
    builders: list[tuple[list[Product], Callable[[Product, int, int], DocSpec]]] = [
        (VA_PRODUCTS, build_va),
        (VUL_PRODUCTS, build_vul),
        (FIXED_PRODUCTS, build_fixed),
        (LIFE_PRODUCTS, build_life),
    ]
    for products, fn in builders:
        for i, prod in enumerate(products):
            specs.append(fn(prod, seed, i))
    for i, guide in enumerate(GUIDES):
        specs.append(build_guide(guide, seed, i))
    for i, reg in enumerate(REGULATIONS):
        specs.append(build_regulation(reg, seed, i))
    by_id = {s.doc_id: s for s in specs}
    for i, (sup_id, base_id, label) in enumerate(SUPPLEMENTS):
        specs.append(build_supplement(sup_id, by_id[base_id], label, seed, i))
    return specs
