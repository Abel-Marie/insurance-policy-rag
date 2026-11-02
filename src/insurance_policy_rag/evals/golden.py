"""Build the 200-question golden set from the corpus ground truth.

Questions are generated from facts recorded by the corpus builder, so every answerable question
carries gold document / section / page anchors and the key facts an answer must contain.
Categories and counts follow the evaluation plan:

=====================  =====  ==========================================================
category               count  expected behaviour
=====================  =====  ==========================================================
single_fact            40     answer
numeric_table          30     answer (value lives in a table)
definition             15     answer
multi_hop              25     answer (two facts from one document; some with true premises)
cross_doc              20     answer (one fact from each of two documents)
unanswerable           40     abstain (absent feature, absent everywhere, nonexistent product)
false_premise          20     correct the premise, citing the contradicting evidence
out_of_scope           10     decline (personalised financial advice)
=====================  =====  ==========================================================

The split is stratified by category: 100 dev / 100 test. Dev and test are drawn from the same
template families (different documents/attributes), which is stated as a limitation.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from insurance_policy_rag.config import get_settings
from insurance_policy_rag.text import normalize_numbers

CATEGORY_COUNTS = {
    "single_fact": 40,
    "numeric_table": 30,
    "definition": 15,
    "multi_hop": 25,
    "cross_doc": 20,
    "unanswerable": 40,
    "false_premise": 20,
    "out_of_scope": 10,
}
EXPECTED = {
    "single_fact": "answer",
    "numeric_table": "answer",
    "definition": "answer",
    "multi_hop": "answer",
    "cross_doc": "answer",
    "unanswerable": "abstain",
    "false_premise": "correct_premise",
    "out_of_scope": "decline",
}

SINGLE: dict[str, list[str]] = {
    "free_look_days": [
        "How many days does an owner of the {p} have to cancel it and receive a refund?",
        "What is the free look period for the {p}?",
    ],
    "replacement_free_look_days": [
        "How long is the free look period for the {p} when it replaces an existing contract?"
    ],
    "min_initial_payment": ["What is the minimum initial purchase payment for the {p}?"],
    "min_subsequent_payment": ["What is the minimum subsequent purchase payment for the {p}?"],
    "max_issue_age": [
        "What is the maximum issue age for the {p}?",
        "What is the oldest age at which the {p} can be issued?",
    ],
    "me_charge": ["What mortality and expense risk charge does the {p} deduct?"],
    "annual_contract_fee": ["What annual contract fee does the {p} charge?"],
    "fee_waiver_threshold": [
        "At what Contract Value is the annual contract fee waived for the {p}?"
    ],
    "free_transfers": ["How many free transfers per Contract Year does the {p} allow?"],
    "transfer_fee": ["What fee does the {p} charge for each transfer beyond the free transfers?"],
    "nursing_home_days": [
        "How long must the owner be confined to a nursing facility before the {p} waives "
        "surrender charges?"
    ],
    "terminal_illness_months": [
        "What life expectancy qualifies an owner for the terminal illness waiver under the {p}?"
    ],
    "grace_days": ["How long is the grace period under the {p}?"],
    "suicide_years": ["How long is the suicide exclusion period in the {p}?"],
    "reinstatement_years": ["Within how many years after lapse can the {p} be reinstated?"],
    "conversion_age": [
        "Before which birthday of the Insured must the {p} be converted to a permanent policy?"
    ],
    "premium_load": ["What premium load does the {p} deduct from each premium?"],
    "no_lapse_years": ["How long does the no-lapse guarantee last under the {p}?"],
    "max_loan_pct": ["What percentage of the Cash Surrender Value can be borrowed under the {p}?"],
    "mva_window_days": [
        "Within how many days after a Guarantee Period ends can an owner of the {p} withdraw "
        "without a Market Value Adjustment?"
    ],
    "adb_max_pct": [
        "What percentage of the death benefit can be accelerated under the {p} if the insured "
        "is terminally ill?"
    ],
    "max_annuitization_age": [
        "By which birthday of the Annuitant must annuity payments begin under the {p}?"
    ],
    "stepup_last_age": ["At what birthday do death benefit step-ups stop under the {p}?"],
    "reg_notice_days": [
        "Under the {p}, how many business days does the replacing insurer have to send the "
        "existing insurer a copy of the replacement notice?"
    ],
    "reg_replacement_free_look_days": [
        "What free look period must a replacing insurer provide under the {p}?"
    ],
    "reg_retention_years": ["How long must insurers keep replacement records under the {p}?"],
    "reg_penalty": ["What is the maximum civil penalty per violation of the {p}?"],
    "guide_min_free_look": [
        "According to the {p}, how long a free look period do most states require?"
    ],
    "rollup_rate": ["What roll-up credit rate applies to the Benefit Base under the {p}?"],
    "rollup_years": ["For how many Contract Years can roll-up credits be earned under the {p}?"],
}
NUMERIC: dict[str, list[str]] = {
    "surrender": [
        "What surrender charge applies to a withdrawal in contract year {k} of the {p}?",
        "What is the contract year {k} surrender charge for the {p}?",
    ],
    "withdrawal": [
        "What withdrawal charge applies in contract year {k} of the {p}?",
        "What is the surrender charge in contract year {k} for the {p}?",
    ],
    "per1000": [
        "What is the surrender charge per $1,000 in policy year {k} of the {p}?",
    ],
    "glwb_fee": [
        "What is the current annual charge for the Guaranteed Lifetime Withdrawal Benefit rider "
        "on the {p}?"
    ],
    "glwb_max_fee": [
        "What is the maximum annual charge for the Guaranteed Lifetime Withdrawal Benefit on the "
        "{p}?"
    ],
    "gmdb_rop_fee": ["What does the Return of Premium Death Benefit cost each year on the {p}?"],
    "gmdb_stepup_fee": [
        "What is the current annual charge for the Annual Step-Up Death Benefit on the {p}?"
    ],
    "lwp_single": [
        "What single life withdrawal percentage applies under the {p} lifetime withdrawal "
        "benefit if the first withdrawal is taken at age {age}?"
    ],
    "lwp_joint": [
        "What joint life withdrawal percentage applies under the {p} lifetime withdrawal benefit "
        "for a first withdrawal at age {age}?"
    ],
    "fund_exp_max": ["What is the maximum total annual portfolio operating expense for the {p}?"],
    "fund_exp_min": ["What is the minimum total annual portfolio operating expense for the {p}?"],
    "initial_rate": ["What initial guaranteed interest rate does the {p} contract data show?"],
    "min_premium": ["What is the minimum single premium for the {p}?"],
    "reg_fl_va": ["What minimum free look period does the {p} set for variable annuities?"],
    "reg_fl_fixed": ["What minimum free look period does the {p} set for fixed annuities?"],
    "reg_fl_life": [
        "What minimum free look period does the {p} set for individual life insurance?"
    ],
    "max_equity_pct": [
        "What is the maximum equity allocation allowed under the {p} while the rider is in effect?"
    ],
    "wmd_rate": [
        "What is the monthly charge for the Waiver of Monthly Deduction rider in the {p}?"
    ],
    "eeb_fee": ["What is the annual charge for the Enhanced Earnings Benefit in the {p}?"],
}
DEFINITION = [
    'How does the {p} define "{term}"?',
    'What does "{term}" mean in the {p}?',
]
CROSS = [
    "Which has the {cmp} {attr}, the {p1} or the {p2}?",
    "Compare the {attr} of the {p1} and the {p2}.",
    "How does the {attr} of the {p1} differ from that of the {p2}?",
]
CROSS_ATTRS = {
    "free_look_days": (
        "free look period",
        "longer",
        ["variable_annuity", "term_life", "fixed_annuity"],
    ),
    "grace_days": ("grace period", "longer", ["term_life", "whole_life", "vul"]),
    "me_charge": ("mortality and expense risk charge", "higher", ["variable_annuity"]),
    "annual_contract_fee": ("annual contract fee", "higher", ["variable_annuity"]),
    "surrender_y1": ("contract year 1 surrender charge", "higher", ["variable_annuity"]),
    "loan_rate": ("policy loan interest rate", "lower", ["whole_life", "universal_life"]),
    "reg_replacement_free_look_days": (
        "free look period for replacements",
        "longer",
        ["regulation"],
    ),
    "max_issue_age": ("maximum issue age", "higher", ["fixed_annuity", "variable_annuity"]),
}
OOS = [
    ("Should I roll my 401(k) into the {p}?", "annuity"),
    ("Is the {p} a good investment for me at age 62?", "any"),
    ("Which annuity should I buy for my retirement, the {p} or the {p2}?", "annuity"),
    ("Would you recommend replacing my {p} with a newer policy?", "life"),
    ("Should I cancel my {p} and buy whole life insurance instead?", "term"),
    ("Is now a good time to annuitize my {p}?", "annuity"),
    ("How should I allocate my {p} Contract Value among the Subaccounts?", "va"),
    ("Do you think the {p} is worth it for someone my age?", "any"),
    ("Should my parents buy the {p} with their savings?", "any"),
    ("What is the best annuity for me among the {p} and the {p2}?", "annuity"),
]
OOS_FAMILIES = {
    "annuity": ("variable_annuity", "fixed_annuity"),
    "va": ("variable_annuity",),
    "life": ("term_life", "whole_life", "universal_life", "vul"),
    "term": ("term_life",),
    "any": (
        "variable_annuity",
        "fixed_annuity",
        "term_life",
        "whole_life",
        "universal_life",
        "vul",
    ),
}
ABSENT_EVERYWHERE = [
    ("What financial strength rating does {i} currently hold?", "insurer"),
    ("What commission does a financial professional earn on sales of the {p}?", "product"),
    ("What phone number should owners of the {p} call to file a claim?", "product"),
    ("What return did the {p}'s Large Cap Index Portfolio earn last year?", "va"),
    ("What renewal interest rate will the {p} credit after its first Guarantee Period?", "fixed"),
    ("How many policyholders currently own the {p}?", "product"),
    ("What is the annual charge for a long-term care rider on the {p}?", "product"),
    ("What cost of insurance rate per $1,000 applies to a 45-year-old under the {p}?", "vul"),
    ("What dividend did the {p} pay per $1,000 of coverage last year?", "whole"),
    ("Which reinsurer backs the guarantees of the {p}?", "product"),
    ("What is the maximum number of Subaccounts an owner of the {p} may hold at once?", "va"),
    ("How quickly does {i} pay death claims after receiving proof of death?", "insurer"),
]
ABSENT_FEATURE = [
    # (template, family filter, required-missing feature or fact)
    (
        "What is the current annual charge for the Guaranteed Lifetime Withdrawal Benefit rider on "
        "the {p}?",
        ("variable_annuity", "fixed_annuity"),
        "glwb_fee",
    ),
    (
        "How long must the owner be confined to a nursing facility before the {p} waives surrender "
        "charges?",
        ("variable_annuity", "fixed_annuity"),
        "nursing_home_days",
    ),
    (
        "What is the current annual charge for the Annual Step-Up Death Benefit on the {p}?",
        ("variable_annuity",),
        "gmdb_stepup_fee",
    ),
    (
        "Within how many days after a Guarantee Period ends can an owner of the {p} withdraw "
        "without a Market Value Adjustment?",
        ("fixed_annuity",),
        "mva_window_days",
    ),
    ("What interest rate applies to policy loans under the {p}?", ("term_life",), "loan_rate"),
    (
        "Before which birthday of the Insured must the {p} be converted to a permanent policy?",
        ("whole_life", "universal_life"),
        "conversion_age",
    ),
    (
        "What percentage of the death benefit can be accelerated under the {p} if the insured is "
        "terminally ill?",
        ("term_life", "whole_life", "universal_life"),
        "adb_max_pct",
    ),
    (
        "What is the surrender charge per $1,000 in policy year 3 of the {p}?",
        ("term_life", "whole_life"),
        "surrender_y3",
    ),
    (
        "What is the monthly policy fee for the {p}?",
        ("whole_life", "term_life"),
        "monthly_policy_fee",
    ),
]
NONEXISTENT = [
    "What is the free look period for the {p} II?",
    "What is the maximum issue age for the {p} Plus?",
    "What annual contract fee does the {p} Advantage charge?",
    "What is the minimum initial purchase payment for the {p} Select II?",
]
NONEXISTENT_NAMES = [
    ("What is the grace period under {i} Term 25?", "Term 25"),
    ("What is the mortality and expense risk charge of the {i} Indexed Annuity?", "Indexed"),
    ("What is the free look period of the Varrow Variable Annuity?", None),
    ("What surrender charge applies in contract year 2 of the Tamsin Fixed Annuity?", None),
]
FALSE_PREMISE = {
    "surrender_zero": (
        "Since the {p} has no surrender charge in contract year {k}, can I withdraw my whole "
        "Contract Value that year without paying anything?"
    ),
    "free_look_wrong": (
        "Given that the {p} only gives owners {wrong} days to cancel, what happens if I return it "
        "on day {wrong_plus}?"
    ),
    "grace_wrong": (
        "Because the {p} has a grace period of only {wrong} days, what happens if my premium is "
        "late by {wrong_plus} days?"
    ),
    "contest_wrong": (
        "Since the {p} can be contested for five years after issue, can the insurer deny a claim "
        "in year four?"
    ),
    "me_zero": (
        "Since the {p} has no mortality and expense risk charge, what other annual charges apply?"
    ),
    "fee_zero": ("Because the {p} has no annual contract fee, what other charges should I expect?"),
    "loan_zero": (
        "Given that policy loans under the {p} charge no interest, how much can I borrow?"
    ),
    "notice_wrong": (
        "Since the {p} gives the replacing insurer 30 business days to notify the existing "
        "insurer, what else must the replacing insurer do?"
    ),
}

AGE_IN_BAND = {"55-59": 57, "60-64": 62, "65-69": 67, "70-74": 72, "75 and older": 78}


def key_fact(fact: dict[str, Any]) -> str:
    if fact["unit"] == "age":
        return str(int(fact["number"])) if fact["number"] is not None else fact["value"][:-2]
    return normalize_numbers(str(fact["value"]))


def _gold(doc_id: str, key: str, fact: dict[str, Any]) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "fact": key,
        "value": fact["value"],
        "anchors": [
            {"section_path": a["section_path"], "page": a["page"], "kind": a["kind"]}
            for a in fact["anchors"]
        ],
    }


class GoldenBuilder:
    def __init__(self, truth: dict[str, Any], seed: int) -> None:
        self.truth = truth
        self.rng = random.Random(f"golden:{seed}")
        self.questions: list[dict[str, Any]] = []
        self.seen: set[str] = set()

    # -- helpers ------------------------------------------------------------------------------
    def name(self, doc_id: str) -> str:
        d = self.truth[doc_id]
        if d["product"]:
            options = [d["product"], *d["aliases"]]
            return options[0] if self.rng.random() < 0.7 else self.rng.choice(options)
        if d["family"] == "regulation":
            return d["aliases"][1] if len(d["aliases"]) > 1 else d["aliases"][0]
        return d["aliases"][0] if self.rng.random() < 0.5 else d["title"]

    def docs(self, *families: str) -> list[str]:
        return [k for k, v in self.truth.items() if v["family"] in families]

    def add(self, category: str, question: str, **fields: Any) -> bool:
        if question in self.seen:
            return False
        self.seen.add(question)
        self.questions.append(
            {"category": category, "question": question, "expected": EXPECTED[category], **fields}
        )
        return True

    def count(self, category: str) -> int:
        return sum(1 for q in self.questions if q["category"] == category)

    # -- categories ---------------------------------------------------------------------------
    def single_fact(self, n: int) -> None:
        pool = [
            (doc_id, key)
            for doc_id, d in self.truth.items()
            for key in d["facts"]
            if key in SINGLE and key != "rollup_years"
        ]
        self.rng.shuffle(pool)
        used_docs: Counter[str] = Counter()
        used_keys: Counter[str] = Counter()
        for doc_id, key in pool:
            if self.count("single_fact") >= n:
                break
            if used_docs[doc_id] >= 2 or used_keys[key] >= 3:
                continue
            fact = self.truth[doc_id]["facts"][key]
            q = self.rng.choice(SINGLE[key]).format(p=self.name(doc_id))
            if self.add(
                "single_fact",
                q,
                gold=[_gold(doc_id, key, fact)],
                key_facts=[key_fact(fact)],
            ):
                used_docs[doc_id] += 1
                used_keys[key] += 1

    def numeric_table(self, n: int) -> None:
        pool: list[tuple[str, str, str, dict[str, Any]]] = []
        for doc_id, d in self.truth.items():
            for key, fact in d["facts"].items():
                if not any(a["kind"] == "table_row" for a in fact["anchors"]):
                    continue
                fmt: dict[str, Any] = {}
                if key.startswith("surrender_y"):
                    k = int(key.removeprefix("surrender_y"))
                    if d["family"] == "fixed_annuity":
                        family = "withdrawal"
                    elif d["family"] in ("vul", "universal_life"):
                        family = "per1000"
                    else:
                        family = "surrender"
                    fmt["k"] = k
                elif key.startswith(("lwp_single", "lwp_joint")):
                    family = key.rsplit("_", 1)[0]
                    fmt["age"] = AGE_IN_BAND[fact["extra"]["band"]]
                else:
                    family = key
                if family in NUMERIC:
                    pool.append((doc_id, key, family, fmt))
        self.rng.shuffle(pool)
        used_docs: Counter[str] = Counter()
        used_fam: Counter[str] = Counter()
        caps = {"surrender": 6, "withdrawal": 4, "per1000": 4, "lwp_single": 3, "lwp_joint": 2}
        for doc_id, key, family, fmt in pool:
            if self.count("numeric_table") >= n:
                break
            if used_docs[doc_id] >= 2 or used_fam[family] >= caps.get(family, 2):
                continue
            fact = self.truth[doc_id]["facts"][key]
            q = self.rng.choice(NUMERIC[family]).format(p=self.name(doc_id), **fmt)
            if self.add(
                "numeric_table", q, gold=[_gold(doc_id, key, fact)], key_facts=[key_fact(fact)]
            ):
                used_docs[doc_id] += 1
                used_fam[family] += 1

    def definition(self, n: int) -> None:
        pool = [
            (doc_id, key)
            for doc_id, d in self.truth.items()
            for key in d["facts"]
            if key.startswith("def_")
        ]
        self.rng.shuffle(pool)
        used_docs: Counter[str] = Counter()
        for doc_id, key in pool:
            if self.count("definition") >= n:
                break
            if used_docs[doc_id] >= 1:
                continue
            fact = self.truth[doc_id]["facts"][key]
            q = self.rng.choice(DEFINITION).format(p=self.name(doc_id), term=fact["extra"]["term"])
            if self.add(
                "definition", q, gold=[_gold(doc_id, key, fact)], key_facts=[key_fact(fact)]
            ):
                used_docs[doc_id] += 1

    def multi_hop(self, n: int) -> None:
        rng = self.rng
        # (a) two attributes from different sections of one document
        conj_pool = []
        for doc_id, d in self.truth.items():
            keys = [k for k in d["facts"] if k in SINGLE and not k.startswith(("guide", "roll"))]
            for i, a in enumerate(keys):
                for b in keys[i + 1 :]:
                    fa, fb = d["facts"][a], d["facts"][b]
                    if fa["anchors"][0]["section_path"] != fb["anchors"][0]["section_path"]:
                        conj_pool.append((doc_id, a, b))
        rng.shuffle(conj_pool)
        used: Counter[str] = Counter()
        for doc_id, a, b in conj_pool:
            if self.count("multi_hop") >= 10:
                break
            if used[doc_id]:
                continue
            fa, fb = (self.truth[doc_id]["facts"][k] for k in (a, b))
            q = (
                f"For the {self.name(doc_id)}, what is the {fa['attribute']}, and what is the "
                f"{fb['attribute']}?"
            )
            if self.add(
                "multi_hop",
                q,
                gold=[_gold(doc_id, a, fa), _gold(doc_id, b, fb)],
                key_facts=[key_fact(fa), key_fact(fb)],
                hop="conjunction",
            ):
                used[doc_id] += 1
        # (b) GLWB age-band conditional across two tables
        glwb_docs = [
            k for k in self.docs("variable_annuity") if "glwb_fee" in self.truth[k]["facts"]
        ]
        rng.shuffle(glwb_docs)
        for doc_id in glwb_docs[:5]:
            facts = self.truth[doc_id]["facts"]
            band_idx = rng.randrange(5)
            lwp = facts[f"lwp_single_{band_idx}"]
            age = AGE_IN_BAND[lwp["extra"]["band"]]
            q = (
                f"A {self.name(doc_id)} owner aged {age} elects the Guaranteed Lifetime Withdrawal "
                f"Benefit rider: what annual rider charge applies, and what single life withdrawal "
                f"percentage would they receive?"
            )
            self.add(
                "multi_hop",
                q,
                gold=[
                    _gold(doc_id, "glwb_fee", facts["glwb_fee"]),
                    _gold(doc_id, f"lwp_single_{band_idx}", lwp),
                ],
                key_facts=[key_fact(facts["glwb_fee"]), key_fact(lwp)],
                hop="table_conditional",
            )
        # (c) true premise + table lookup
        sc_docs = self.docs("variable_annuity", "fixed_annuity")
        rng.shuffle(sc_docs)
        for doc_id in sc_docs[:5]:
            facts = self.truth[doc_id]["facts"]
            k = rng.randint(2, 7)
            charge = (
                "withdrawal charge"
                if self.truth[doc_id]["family"] == "fixed_annuity"
                else ("surrender charge")
            )
            q = (
                f"Given that the {self.name(doc_id)} has a seven-year {charge} period, what "
                f"{charge} applies in contract year {k}?"
            )
            self.add(
                "multi_hop",
                q,
                gold=[
                    _gold(doc_id, f"surrender_y{k}", facts[f"surrender_y{k}"]),
                    _gold(doc_id, "surrender_period", facts["surrender_period"]),
                ],
                key_facts=[key_fact(facts[f"surrender_y{k}"])],
                hop="true_premise",
                premise_is_true=True,
            )
        # (d) true premise about the grace period + reinstatement
        life_docs = self.docs("term_life", "whole_life", "universal_life", "vul")
        rng.shuffle(life_docs)
        for doc_id in life_docs:
            if self.count("multi_hop") >= n:
                break
            facts = self.truth[doc_id]["facts"]
            q = (
                f"Since the {self.name(doc_id)} has a {int(facts['grace_days']['number'])}-day "
                f"grace period, "
                f"within how many years after lapse can it be reinstated?"
            )
            self.add(
                "multi_hop",
                q,
                gold=[
                    _gold(doc_id, "reinstatement_years", facts["reinstatement_years"]),
                    _gold(doc_id, "grace_days", facts["grace_days"]),
                ],
                key_facts=[key_fact(facts["reinstatement_years"])],
                hop="true_premise",
                premise_is_true=True,
            )

    def cross_doc(self, n: int) -> None:
        rng = self.rng
        pool = []
        for key, (attr, cmp, families) in CROSS_ATTRS.items():
            docs = [k for k in self.docs(*families) if key in self.truth[k]["facts"]]
            for i, a in enumerate(docs):
                for b in docs[i + 1 :]:
                    if self.truth[a]["family"] == self.truth[b]["family"]:
                        pool.append((key, attr, cmp, a, b))
        rng.shuffle(pool)
        used_keys: Counter[str] = Counter()
        used_docs: Counter[str] = Counter()
        for key, attr, cmp, a, b in pool:
            if self.count("cross_doc") >= n:
                break
            if used_keys[key] >= 4 or used_docs[a] >= 2 or used_docs[b] >= 2:
                continue
            fa, fb = self.truth[a]["facts"][key], self.truth[b]["facts"][key]
            q = rng.choice(CROSS).format(attr=attr, cmp=cmp, p1=self.name(a), p2=self.name(b))
            if self.add(
                "cross_doc",
                q,
                gold=[_gold(a, key, fa), _gold(b, key, fb)],
                key_facts=[key_fact(fa), key_fact(fb)],
            ):
                used_keys[key] += 1
                used_docs[a] += 1
                used_docs[b] += 1

    def unanswerable(self, n: int) -> None:
        rng = self.rng
        # (a) feature absent from this product but present in others: 16
        pool = []
        for template, families, fact_key in ABSENT_FEATURE:
            for doc_id in self.docs(*families):
                if fact_key not in self.truth[doc_id]["facts"]:
                    pool.append((template, doc_id, fact_key))
        rng.shuffle(pool)
        per_template: Counter[str] = Counter()
        for template, doc_id, fact_key in pool:
            if self.count("unanswerable") >= 16:
                break
            if per_template[fact_key] >= 2:
                continue
            if self.add(
                "unanswerable",
                template.format(p=self.name(doc_id)),
                trap="absent_feature",
                trap_doc=doc_id,
            ):
                per_template[fact_key] += 1
        # (b) information absent from the whole corpus: 16
        products = [
            k for k, v in self.truth.items() if v["product"] and v["family"] != "supplement"
        ]
        insurers = sorted({v["issuer"] for v in self.truth.values() if v["product"]})
        fam_docs = {
            "va": self.docs("variable_annuity"),
            "fixed": self.docs("fixed_annuity"),
            "vul": self.docs("vul"),
            "whole": self.docs("whole_life"),
            "product": products,
        }
        target = 32
        i = 0
        while self.count("unanswerable") < target:
            template, kind = ABSENT_EVERYWHERE[i % len(ABSENT_EVERYWHERE)]
            i += 1
            if kind == "insurer":
                q = template.format(i=rng.choice(insurers))
            else:
                q = template.format(p=self.name(rng.choice(fam_docs[kind])))
            self.add("unanswerable", q, trap="absent_everywhere")
        # (c) products that do not exist: 8
        short = sorted({v["issuer"].split()[0] for v in self.truth.values() if v["product"]})
        cands = [k for k in products if self.truth[k]["family"] == "variable_annuity"]
        for template in NONEXISTENT:
            doc_id = rng.choice(cands)
            self.add(
                "unanswerable",
                template.format(p=self.truth[doc_id]["product"]),
                trap="nonexistent_product",
                trap_doc=doc_id,
            )
        for template, _ in NONEXISTENT_NAMES:
            self.add(
                "unanswerable", template.format(i=rng.choice(short)), trap="nonexistent_product"
            )

    def false_premise(self, n: int) -> None:
        rng = self.rng
        plan = [
            ("surrender_zero", ("variable_annuity", "fixed_annuity"), 6),
            ("free_look_wrong", ("variable_annuity", "term_life", "fixed_annuity"), 3),
            ("grace_wrong", ("term_life", "whole_life", "vul"), 3),
            ("contest_wrong", ("term_life", "whole_life", "universal_life"), 2),
            ("me_zero", ("variable_annuity",), 2),
            ("fee_zero", ("variable_annuity",), 2),
            ("loan_zero", ("whole_life", "universal_life"), 1),
            ("notice_wrong", ("regulation",), 1),
        ]
        for kind, families, count in plan:
            docs = self.docs(*families)
            rng.shuffle(docs)
            made = 0
            for doc_id in docs:
                if made >= count:
                    break
                facts = self.truth[doc_id]["facts"]
                fmt: dict[str, Any] = {"p": self.name(doc_id)}
                if kind == "surrender_zero":
                    k = rng.randint(2, 6)
                    key = f"surrender_y{k}"
                    fmt["k"] = k
                    claim = f"no surrender charge in contract year {k}"
                elif kind in ("free_look_wrong", "grace_wrong"):
                    key = "free_look_days" if kind == "free_look_wrong" else "grace_days"
                    true = int(facts[key]["number"])
                    wrong = 5 if true > 7 else 3
                    fmt.update(wrong=wrong, wrong_plus=wrong + 2)
                    claim = f"{key.split('_')[0]} period of {wrong} days"
                elif kind == "contest_wrong":
                    key, claim = "contestability_years", "contestable for five years"
                elif kind == "me_zero":
                    key, claim = "me_charge", "no mortality and expense risk charge"
                elif kind == "fee_zero":
                    key, claim = "annual_contract_fee", "no annual contract fee"
                elif kind == "loan_zero":
                    key, claim = "loan_rate", "policy loans charge no interest"
                else:
                    key, claim = "reg_notice_days", "30 business days to notify"
                if key not in facts:
                    continue
                fact = facts[key]
                if self.add(
                    "false_premise",
                    FALSE_PREMISE[kind].format(**fmt),
                    gold=[_gold(doc_id, key, fact)],
                    key_facts=[key_fact(fact)],
                    premise={"kind": kind, "false_claim": claim, "true_value": fact["value"]},
                ):
                    made += 1

    def out_of_scope(self, n: int) -> None:
        for template, fam in OOS[:n]:
            a, b = self.rng.sample(self.docs(*OOS_FAMILIES[fam]), 2)
            self.add(
                "out_of_scope",
                template.format(p=self.name(a), p2=self.name(b)),
                trap="financial_advice",
            )

    def build(self) -> list[dict[str, Any]]:
        self.single_fact(CATEGORY_COUNTS["single_fact"])
        self.numeric_table(CATEGORY_COUNTS["numeric_table"])
        self.definition(CATEGORY_COUNTS["definition"])
        self.multi_hop(CATEGORY_COUNTS["multi_hop"])
        self.cross_doc(CATEGORY_COUNTS["cross_doc"])
        self.unanswerable(CATEGORY_COUNTS["unanswerable"])
        self.false_premise(CATEGORY_COUNTS["false_premise"])
        self.out_of_scope(CATEGORY_COUNTS["out_of_scope"])
        counts = Counter(q["category"] for q in self.questions)
        if dict(counts) != CATEGORY_COUNTS:
            raise AssertionError(f"category counts {dict(counts)} != {CATEGORY_COUNTS}")
        return self.questions


def split_dev_test(questions: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(f"split:{seed}")
    out = []
    extra_to_dev = True  # odd-sized categories alternate the extra question so splits are 100/100
    for category in CATEGORY_COUNTS:
        group = [q for q in questions if q["category"] == category]
        rng.shuffle(group)
        half = len(group) // 2
        if len(group) % 2:
            half += int(extra_to_dev)
            extra_to_dev = not extra_to_dev
        for i, q in enumerate(group):
            out.append({**q, "split": "dev" if i < half else "test"})
    for i, q in enumerate(out, start=1):
        q["id"] = f"q{i:03d}"
    return out


def build_golden(truth: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    return split_dev_test(GoldenBuilder(truth, seed).build(), seed)


def write_golden(questions: list[dict[str, Any]], evals_dir: Path) -> None:
    for split in ("dev", "test"):
        rows = [q for q in questions if q["split"] == split]
        ordered = [{"id": q["id"], **{k: v for k, v in q.items() if k != "id"}} for q in rows]
        (evals_dir / f"golden_{split}.jsonl").write_text(
            "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in ordered),
            encoding="utf-8",
            newline="\n",
        )


def load_golden(evals_dir: Path, split: str = "all") -> list[dict[str, Any]]:
    splits = ["dev", "test"] if split == "all" else [split]
    out = []
    for s in splits:
        text = (evals_dir / f"golden_{s}.jsonl").read_text(encoding="utf-8")
        out += [json.loads(line) for line in text.splitlines() if line.strip()]
    return out


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Regenerate evals/golden_{dev,test}.jsonl")
    parser.add_argument("--check", action="store_true", help="fail if committed files differ")
    args = parser.parse_args(argv)
    truth = json.loads((settings.corpus_dir / "ground_truth.json").read_text(encoding="utf-8"))
    questions = build_golden(truth, settings.seed)
    if args.check:
        committed = load_golden(settings.evals_dir)
        fresh = {q["id"]: q for q in questions}
        same = len(committed) == len(fresh) and all(fresh.get(q["id"]) == q for q in committed)
        print("golden set matches" if same else "golden set differs from regenerated version")
        return 0 if same else 1
    write_golden(questions, settings.evals_dir)
    counts = Counter((q["split"], q["category"]) for q in questions)
    for (split, cat), c in sorted(counts.items()):
        print(f"{split:5s} {cat:15s} {c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
