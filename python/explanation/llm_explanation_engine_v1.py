"""
ADIS — LLM Explanation Engine V1.0
===================================

Purpose
-------
Convert structured ADIS decisions into grounded, human-readable
explanations.

IMPORTANT ARCHITECTURE RULE
---------------------------
Python determines:
    - risk
    - evidence
    - scores
    - forecast availability
    - What-If availability
    - recommended action
    - governance

This layer only explains those facts.

The explanation layer MUST NOT:
    - invent numbers
    - calculate new statistics
    - change risk levels
    - change recommended actions
    - create unsupported causes
    - interpret scenarios as predictions
"""

from pathlib import Path
import json
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
)

REPORTS_DIR = BASE_DIR / "reports"

DECISION_DIR = (
    REPORTS_DIR / "decision_intelligence"
)

PREDICTION_DIR = (
    REPORTS_DIR / "prediction"
)

WHAT_IF_DIR = (
    REPORTS_DIR / "what_if"
)

EXPLANATION_DIR = (
    REPORTS_DIR / "explanation"
)

EXPLANATION_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# INPUTS
# ============================================================

DECISION_FILE = (
    DECISION_DIR /
    "seller_decisions_v1_2.csv"
)

PREDICTION_FILE = (
    PREDICTION_DIR /
    "seller_final_forecast_v4.csv"
)

WHAT_IF_FILE = (
    WHAT_IF_DIR /
    "seller_what_if_scenarios_v1_3.csv"
)


# ============================================================
# OUTPUTS
# ============================================================

EXPLANATIONS_FILE = (
    EXPLANATION_DIR /
    "seller_explanations_v1.csv"
)

TOP_EXPLANATIONS_FILE = (
    EXPLANATION_DIR /
    "top_explanations_v1.csv"
)

EXPLANATION_SUMMARY_FILE = (
    EXPLANATION_DIR /
    "explanation_summary_v1.csv"
)

PROMPT_FILE = (
    EXPLANATION_DIR /
    "llm_prompt_packets_v1.jsonl"
)

REPORT_FILE = (
    EXPLANATION_DIR /
    "llm_explanation_report_v1.json"
)


# ============================================================
# EXPECTED POPULATIONS
# ============================================================

EXPECTED_DECISIONS = 3095
EXPECTED_FORECAST = 719
EXPECTED_WHAT_IF = 4879


# ============================================================
# AUTHORITATIVE EVIDENCE FIELDS
# ============================================================

SIGNAL_COLUMNS = [
    "value_decline_signal",
    "order_decline_signal",
    "latest_month_decline_signal",
    "forecast_decline_signal",
]

PERCENTAGE_COLUMNS = [
    "value_change_pct",
    "order_change_pct",
    "latest_month_change_pct",
    "forecast_vs_recent3_pct",
]


# ============================================================
# HELPERS
# ============================================================

def fail(message):

    print()
    print("=" * 72)
    print("ERROR")
    print("=" * 72)
    print(message)

    raise SystemExit(1)


def safe_float(value):

    if pd.isna(value):
        return None

    try:
        return float(value)

    except Exception:
        return None


def format_pct(value):

    value = safe_float(value)

    if value is None:
        return "not available"

    return f"{value:.2f}%"


def format_number(value):

    value = safe_float(value)

    if value is None:
        return "not available"

    return f"{value:,.2f}"


def clean_text(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def load_csv(path, name):

    if not path.exists():

        fail(
            f"{name} file not found:\n"
            f"{path}"
        )

    try:

        return pd.read_csv(path)

    except Exception as exc:

        fail(
            f"Could not read {name}:\n"
            f"{exc}"
        )


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 72)
print("ADIS LLM EXPLANATION ENGINE V1.0")
print("Evidence-Grounded Decision Explanation")
print("=" * 72)

print()
print("Loading upstream intelligence...")


decisions = load_csv(
    DECISION_FILE,
    "Decision Intelligence V1.2",
)

forecast = load_csv(
    PREDICTION_FILE,
    "Prediction V4.1",
)

what_if = load_csv(
    WHAT_IF_FILE,
    "What-If V1.3",
)


print(
    f"Decision rows : {len(decisions):,}"
)

print(
    f"Forecast rows : {len(forecast):,}"
)

print(
    f"What-If rows  : {len(what_if):,}"
)


# ============================================================
# VALIDATION
# ============================================================

required_decision_columns = [

    "decision_id",
    "seller_id",
    "segment_label",
    "risk_level",
    "risk_score",

    *SIGNAL_COLUMNS,
    *PERCENTAGE_COLUMNS,

    "evidence_count",
    "evidence_strength",
    "evidence_description",

    "priority_score",
    "priority_class",

    "recommended_action",
    "decision_confidence",
    "governance",

    "official_forecast_available",
    "what_if_available",

    "decision_rationale",
]


missing = [
    c
    for c in required_decision_columns
    if c not in decisions.columns
]

if missing:

    fail(
        "Decision Intelligence output is missing "
        "required columns:\n"
        + "\n".join(
            f"  - {c}"
            for c in missing
        )
    )


if len(decisions) != EXPECTED_DECISIONS:

    fail(
        f"Expected {EXPECTED_DECISIONS:,} "
        f"decision rows but found "
        f"{len(decisions):,}."
    )


if len(forecast) != EXPECTED_FORECAST:

    fail(
        f"Expected {EXPECTED_FORECAST:,} "
        f"forecast rows but found "
        f"{len(forecast):,}."
    )


if len(what_if) != EXPECTED_WHAT_IF:

    fail(
        f"Expected {EXPECTED_WHAT_IF:,} "
        f"What-If rows but found "
        f"{len(what_if):,}."
    )


# ============================================================
# SELLER ID NORMALIZATION
# ============================================================

for df in [
    decisions,
    forecast,
    what_if,
]:

    df["seller_id"] = (
        df["seller_id"]
        .astype(str)
        .str.strip()
    )


# ============================================================
# COVERAGE SETS
# ============================================================

forecast_sellers = set(
    forecast["seller_id"]
)

what_if_sellers = set(
    what_if["seller_id"]
)


# ============================================================
# EXPLANATION BUILDER
# ============================================================

def get_evidence_list(row):

    evidence = []

    if bool(row["value_decline_signal"]):

        evidence.append(
            "historical transaction value decline"
        )

    if bool(row["order_decline_signal"]):

        evidence.append(
            "order-volume decline"
        )

    if bool(
        row["latest_month_decline_signal"]
    ):

        evidence.append(
            "latest-month deterioration"
        )

    if bool(
        row["forecast_decline_signal"]
    ):

        evidence.append(
            "official forecast below the "
            "recent three-month average"
        )

    return evidence


def build_evidence_detail(row):

    details = []

    if bool(row["value_decline_signal"]):

        details.append(
            "Historical value change: "
            + format_pct(
                row["value_change_pct"]
            )
        )

    if bool(row["order_decline_signal"]):

        details.append(
            "Order change: "
            + format_pct(
                row["order_change_pct"]
            )
        )

    if bool(
        row["latest_month_decline_signal"]
    ):

        details.append(
            "Latest-month change: "
            + format_pct(
                row["latest_month_change_pct"]
            )
        )

    if bool(
        row["forecast_decline_signal"]
    ):

        details.append(
            "Forecast vs recent 3-month average: "
            + format_pct(
                row["forecast_vs_recent3_pct"]
            )
        )

    return details


def build_risk_explanation(row):

    risk_level = clean_text(
        row["risk_level"]
    )

    risk_score = format_number(
        row["risk_score"]
    )

    evidence_count = int(
        safe_float(
            row["evidence_count"]
        ) or 0
    )

    evidence_strength = clean_text(
        row["evidence_strength"]
    )

    if risk_level == "UNKNOWN":

        return (
            "The seller is included in the decision "
            "population, but a Risk V1.3 score is not "
            "available. The available evidence is "
            "therefore insufficient for a risk-based "
            "decision."
        )

    if evidence_count == 0:

        return (
            f"The seller has a {risk_level} risk level "
            f"with a risk score of {risk_score}. "
            "No deterioration signals are active in "
            "the authoritative Risk V1.3 signal set."
        )

    evidence_word = (
        "signal"
        if evidence_count == 1
        else "signals"
    )

    return (
        f"The seller has a {risk_level} risk level "
        f"with a risk score of {risk_score}. "
        f"{evidence_count} deterioration {evidence_word} "
        f"are active, giving {evidence_strength.lower()} "
        "evidence strength."
    )


def build_forecast_explanation(row):

    available = bool(
        row["official_forecast_available"]
    )

    if not available:

        return (
            "No official V4.1 forecast is available "
            "for this seller."
        )

    if bool(row["forecast_decline_signal"]):

        return (
            "The seller has an official V4.1 forecast "
            "and the Risk V1.3 forecast signal indicates "
            "that the forecast is below the recent "
            "three-month average."
        )

    return (
        "The seller has an official V4.1 forecast. "
        "The forecast does not activate the Risk V1.3 "
        "forecast-decline signal."
    )


def build_what_if_explanation(row):

    available = bool(
        row["what_if_available"]
    )

    if not available:

        return (
            "No V1.3 What-If scenario coverage is "
            "available for this seller."
        )

    return (
        "The seller is covered by the V1.3 What-If "
        "scenario engine. Scenario results represent "
        "controlled sensitivity analysis and should "
        "not be interpreted as additional forecasts."
    )


def build_action_explanation(row):

    action = clean_text(
        row["recommended_action"]
    )

    governance = clean_text(
        row["governance"]
    )

    confidence = clean_text(
        row["decision_confidence"]
    )

    return (
        f"The recommended action is {action}. "
        f"Decision confidence is {confidence}. "
        f"Governance status is {governance}."
    )


def build_human_review_note(row):

    governance = clean_text(
        row["governance"]
    )

    if governance == "HUMAN_APPROVAL":

        return (
            "Human approval is required before "
            "acting on this decision."
        )

    if governance == "HUMAN_REVIEW":

        return (
            "Human review is required because the "
            "available evidence is insufficient for "
            "fully automated decision handling."
        )

    return (
        "The decision is designated for monitoring "
        "under the current governance policy."
    )


# ============================================================
# COMPLETE EXPLANATION
# ============================================================

def build_full_explanation(row):

    seller_id = clean_text(
        row["seller_id"]
    )

    segment = clean_text(
        row["segment_label"]
    )

    risk_text = build_risk_explanation(
        row
    )

    evidence = get_evidence_list(
        row
    )

    evidence_detail = build_evidence_detail(
        row
    )

    forecast_text = (
        build_forecast_explanation(row)
    )

    what_if_text = (
        build_what_if_explanation(row)
    )

    action_text = (
        build_action_explanation(row)
    )

    review_note = (
        build_human_review_note(row)
    )

    if evidence:

        evidence_sentence = (
            "The active evidence consists of "
            + ", ".join(evidence)
            + "."
        )

    else:

        evidence_sentence = (
            "No deterioration evidence is currently "
            "active."
        )

    detail_sentence = ""

    if evidence_detail:

        detail_sentence = (
            " Documented measurements: "
            + "; ".join(evidence_detail)
            + "."
        )

    return (
        f"Seller {seller_id} belongs to the "
        f"{segment} segment. "
        f"{risk_text} "
        f"{evidence_sentence}"
        f"{detail_sentence} "
        f"{forecast_text} "
        f"{what_if_text} "
        f"{action_text} "
        f"{review_note}"
    )


# ============================================================
# BUILD LLM PROMPT PACKET
# ============================================================

def build_llm_prompt_packet(row):

    evidence_details = (
        build_evidence_detail(row)
    )

    packet = {

        "system_instruction": (
            "You are the explanation layer of ADIS. "
            "Explain only the evidence provided in the "
            "structured input. Do not calculate new "
            "statistics. Do not invent causes. Do not "
            "change risk levels, scores, recommended "
            "actions, or governance. Treat What-If "
            "results as scenarios, not forecasts."
        ),

        "seller": {
            "seller_id":
                clean_text(row["seller_id"]),

            "segment":
                clean_text(row["segment_label"]),
        },

        "decision": {

            "risk_level":
                clean_text(row["risk_level"]),

            "risk_score":
                safe_float(row["risk_score"]),

            "priority_score":
                safe_float(
                    row["priority_score"]
                ),

            "priority_class":
                clean_text(
                    row["priority_class"]
                ),

            "recommended_action":
                clean_text(
                    row["recommended_action"]
                ),

            "decision_confidence":
                clean_text(
                    row["decision_confidence"]
                ),

            "governance":
                clean_text(
                    row["governance"]
                ),
        },

        "evidence": {

            "evidence_count":
                int(
                    safe_float(
                        row["evidence_count"]
                    ) or 0
                ),

            "evidence_strength":
                clean_text(
                    row["evidence_strength"]
                ),

            "signals": {

                "value_decline":
                    bool(
                        row[
                            "value_decline_signal"
                        ]
                    ),

                "order_decline":
                    bool(
                        row[
                            "order_decline_signal"
                        ]
                    ),

                "latest_month_decline":
                    bool(
                        row[
                            "latest_month_decline_signal"
                        ]
                    ),

                "forecast_decline":
                    bool(
                        row[
                            "forecast_decline_signal"
                        ]
                    ),
            },

            "documented_measurements":
                evidence_details,
        },

        "coverage": {

            "official_forecast":
                bool(
                    row[
                        "official_forecast_available"
                    ]
                ),

            "what_if":
                bool(
                    row[
                        "what_if_available"
                    ]
                ),
        },

        "required_output": {

            "summary":
                "Brief evidence-grounded summary.",

            "why_flagged":
                "Explain only documented signals.",

            "recommended_action":
                "Repeat the Python-generated action.",

            "human_review":
                "Explain the governance requirement.",

            "limitations":
                "State that association/evidence does "
                "not establish causality and that "
                "What-If is scenario analysis.",

        },
    }

    return packet


# ============================================================
# BUILD EXPLANATION OUTPUT
# ============================================================

print()
print("Generating grounded explanations...")


explanation_rows = []

prompt_packets = []


for _, row in decisions.iterrows():

    full_explanation = (
        build_full_explanation(row)
    )

    evidence_details = (
        build_evidence_detail(row)
    )

    packet = (
        build_llm_prompt_packet(row)
    )

    explanation_rows.append({

        "decision_id":
            clean_text(
                row["decision_id"]
            ),

        "seller_id":
            clean_text(
                row["seller_id"]
            ),

        "segment_label":
            clean_text(
                row["segment_label"]
            ),

        "risk_level":
            clean_text(
                row["risk_level"]
            ),

        "risk_score":
            safe_float(
                row["risk_score"]
            ),

        "evidence_count":
            int(
                safe_float(
                    row["evidence_count"]
                ) or 0
            ),

        "evidence_strength":
            clean_text(
                row["evidence_strength"]
            ),

        "evidence_description":
            clean_text(
                row["evidence_description"]
            ),

        "evidence_measurements":
            " | ".join(
                evidence_details
            ),

        "priority_score":
            safe_float(
                row["priority_score"]
            ),

        "priority_class":
            clean_text(
                row["priority_class"]
            ),

        "recommended_action":
            clean_text(
                row["recommended_action"]
            ),

        "decision_confidence":
            clean_text(
                row["decision_confidence"]
            ),

        "governance":
            clean_text(
                row["governance"]
            ),

        "official_forecast_available":
            bool(
                row[
                    "official_forecast_available"
                ]
            ),

        "what_if_available":
            bool(
                row[
                    "what_if_available"
                ]
            ),

        "risk_explanation":
            build_risk_explanation(row),

        "forecast_explanation":
            build_forecast_explanation(row),

        "what_if_explanation":
            build_what_if_explanation(row),

        "action_explanation":
            build_action_explanation(row),

        "human_review_note":
            build_human_review_note(row),

        "full_explanation":
            full_explanation,

    })

    prompt_packets.append(
        json.dumps(
            packet,
            ensure_ascii=False,
        )
    )


explanations = pd.DataFrame(
    explanation_rows
)


# ============================================================
# TOP EXPLANATIONS
# ============================================================

top_explanations = (
    explanations
    .sort_values(
        [
            "priority_score",
            "evidence_count",
            "risk_score",
        ],
        ascending=[
            False,
            False,
            False,
        ],
    )
    .head(100)
    .copy()
)


# ============================================================
# EXPLANATION SUMMARY
# ============================================================

summary_rows = [

    {
        "metric":
            "decision_rows",
        "value":
            len(explanations),
    },

    {
        "metric":
            "strong_evidence_explanations",
        "value":
            int(
                (
                    explanations[
                        "evidence_strength"
                    ]
                    == "STRONG"
                ).sum()
            ),
    },

    {
        "metric":
            "moderate_evidence_explanations",
        "value":
            int(
                (
                    explanations[
                        "evidence_strength"
                    ]
                    == "MODERATE"
                ).sum()
            ),
    },

    {
        "metric":
            "limited_evidence_explanations",
        "value":
            int(
                (
                    explanations[
                        "evidence_strength"
                    ]
                    == "LIMITED"
                ).sum()
            ),
    },

    {
        "metric":
            "no_evidence_explanations",
        "value":
            int(
                (
                    explanations[
                        "evidence_strength"
                    ]
                    == "NONE"
                ).sum()
            ),
    },

    {
        "metric":
            "human_approval_explanations",
        "value":
            int(
                (
                    explanations[
                        "governance"
                    ]
                    == "HUMAN_APPROVAL"
                ).sum()
            ),
    },

    {
        "metric":
            "human_review_explanations",
        "value":
            int(
                (
                    explanations[
                        "governance"
                    ]
                    == "HUMAN_REVIEW"
                ).sum()
            ),
    },

    {
        "metric":
            "forecast_covered",
        "value":
            int(
                explanations[
                    "official_forecast_available"
                ].sum()
            ),
    },

    {
        "metric":
            "what_if_covered",
        "value":
            int(
                explanations[
                    "what_if_available"
                ].sum()
            ),
    },

]


explanation_summary = pd.DataFrame(
    summary_rows
)


# ============================================================
# GROUNDING VALIDATION
# ============================================================

print()
print("=" * 72)
print("GROUNDING VALIDATION")
print("=" * 72)


checks = {}


# Population
checks[
    "decision_population_3095"
] = (
    len(explanations)
    == EXPECTED_DECISIONS
)


# Unique decision IDs
checks[
    "unique_decision_ids"
] = (
    explanations["decision_id"]
    .is_unique
)


# Every explanation exists
checks[
    "all_explanations_present"
] = (
    explanations[
        "full_explanation"
    ]
    .notna()
    .all()
    and
    (
        explanations[
            "full_explanation"
        ]
        .str.len()
        > 0
    ).all()
)


# Risk values preserved
risk_merge = explanations.merge(
    decisions[
        [
            "decision_id",
            "risk_level",
            "risk_score",
        ]
    ],
    on="decision_id",
    suffixes=(
        "_explanation",
        "_source",
    ),
)


checks[
    "risk_level_preserved"
] = (
    risk_merge[
        "risk_level_explanation"
    ]
    ==
    risk_merge[
        "risk_level_source"
    ]
).all()


checks[
    "risk_score_preserved"
] = np.allclose(
    risk_merge[
        "risk_score_explanation"
    ].fillna(-999999),
    risk_merge[
        "risk_score_source"
    ].fillna(-999999),
)


# Action preserved
action_merge = explanations.merge(
    decisions[
        [
            "decision_id",
            "recommended_action",
        ]
    ],
    on="decision_id",
    suffixes=(
        "_explanation",
        "_source",
    ),
)


checks[
    "recommended_action_preserved"
] = (
    action_merge[
        "recommended_action_explanation"
    ]
    ==
    action_merge[
        "recommended_action_source"
    ]
).all()


# Governance preserved
governance_merge = explanations.merge(
    decisions[
        [
            "decision_id",
            "governance",
        ]
    ],
    on="decision_id",
    suffixes=(
        "_explanation",
        "_source",
    ),
)


checks[
    "governance_preserved"
] = (
    governance_merge[
        "governance_explanation"
    ]
    ==
    governance_merge[
        "governance_source"
    ]
).all()


# Evidence count preserved
evidence_merge = explanations.merge(
    decisions[
        [
            "decision_id",
            "evidence_count",
        ]
    ],
    on="decision_id",
    suffixes=(
        "_explanation",
        "_source",
    ),
)


checks[
    "evidence_count_preserved"
] = (
    evidence_merge[
        "evidence_count_explanation"
    ]
    ==
    evidence_merge[
        "evidence_count_source"
    ]
).all()


# No missing explanation text
checks[
    "no_empty_explanations"
] = (
    explanations[
        "full_explanation"
    ]
    .str.strip()
    .ne("")
    .all()
)


# ============================================================
# VALIDATION RESULT
# ============================================================

for check, passed in checks.items():

    status = (
        "PASS"
        if passed
        else
        "FAIL"
    )

    print(
        f"{status} {check}"
    )


passed = sum(
    bool(v)
    for v in checks.values()
)

total = len(checks)

if passed == total:

    verdict = "PRODUCTION_READY"

else:

    verdict = "REVIEW_REQUIRED"


print()
print(
    f"Validation : "
    f"{passed}/{total}"
)

print(
    f"VERDICT    : "
    f"{verdict}"
)


# ============================================================
# SAVE OUTPUTS
# ============================================================

explanations.to_csv(
    EXPLANATIONS_FILE,
    index=False,
)

top_explanations.to_csv(
    TOP_EXPLANATIONS_FILE,
    index=False,
)

explanation_summary.to_csv(
    EXPLANATION_SUMMARY_FILE,
    index=False,
)


with open(
    PROMPT_FILE,
    "w",
    encoding="utf-8",
) as f:

    for packet in prompt_packets:

        f.write(
            packet
            + "\n"
        )


# ============================================================
# JSON REPORT
# ============================================================

report = {

    "engine":
        "ADIS LLM Explanation Engine",

    "version":
        "V1.0",

    "verdict":
        verdict,

    "purpose":
        (
            "Convert structured ADIS decisions into "
            "evidence-grounded human-readable "
            "explanations."
        ),

    "architecture_rule":
        (
            "Python determines evidence and decisions; "
            "the explanation layer communicates them."
        ),

    "input_population":
        len(decisions),

    "forecast_population":
        len(forecast),

    "what_if_population":
        len(what_if),

    "grounding_policy": {

        "risk_source":
            "Risk V1.3",

        "prediction_source":
            "Prediction V4.1",

        "scenario_source":
            "What-If V1.3",

        "decision_source":
            "Decision Intelligence V1.2",

        "numerical_recalculation":
            False,

        "risk_modification":
            False,

        "action_modification":
            False,

        "causal_claim_generation":
            False,

        "what_if_as_prediction":
            False,

    },

    "validation": {

        "passed":
            passed,

        "total":
            total,

        "checks":
            {
                k: bool(v)
                for k, v
                in checks.items()
            },

    },

    "outputs": {

        "seller_explanations":
            str(
                EXPLANATIONS_FILE
            ),

        "top_explanations":
            str(
                TOP_EXPLANATIONS_FILE
            ),

        "summary":
            str(
                EXPLANATION_SUMMARY_FILE
            ),

        "llm_prompt_packets":
            str(
                PROMPT_FILE
            ),

        "report":
            str(
                REPORT_FILE
            ),

    },

}


with open(
    REPORT_FILE,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 72)
print("OUTPUTS")
print("=" * 72)

print(
    EXPLANATIONS_FILE
)

print(
    TOP_EXPLANATIONS_FILE
)

print(
    EXPLANATION_SUMMARY_FILE
)

print(
    PROMPT_FILE
)

print(
    REPORT_FILE
)

print()
print("=" * 72)

if verdict == "PRODUCTION_READY":

    print(
        "LLM EXPLANATION ENGINE V1.0 "
        "PRODUCTION READY"
    )

else:

    print(
        "LLM EXPLANATION ENGINE V1.0 "
        "REQUIRES REVIEW"
    )

print("=" * 72)