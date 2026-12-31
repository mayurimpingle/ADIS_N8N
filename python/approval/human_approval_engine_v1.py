"""
ADIS — Human Approval Workflow Engine V1.1

Purpose
-------
Creates an auditable human-governance layer on top of:

    Decision Intelligence V1.2
    LLM Explanation V1.0

Governance principle
--------------------
This engine NEVER changes:

    - risk score
    - risk level
    - evidence
    - forecast
    - recommended action
    - explanation
    - upstream analytical findings

It only creates and records human disposition.

Actual ADIS governance mapping
------------------------------

HIGH_RISK
    -> PENDING_APPROVAL

ELEVATED_RISK
    -> PENDING_REVIEW

WATCH
    -> PENDING_REVIEW

STABLE
    -> MONITORING_REVIEW

UNKNOWN / NO ASSIGNED RISK LEVEL
    -> MONITORING_REVIEW

Unknown risk levels are NOT converted into a risk category.
They remain unchanged and are routed conservatively to monitoring.
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib

import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DECISION_FILE = (
    BASE_DIR
    / "reports"
    / "decision_intelligence"
    / "seller_decisions_v1_2.csv"
)

EXPLANATION_FILE = (
    BASE_DIR
    / "reports"
    / "explanation"
    / "seller_explanations_v1.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "approval"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

QUEUE_FILE = (
    OUTPUT_DIR
    / "approval_queue_v1_1.csv"
)

DECISIONS_FILE = (
    OUTPUT_DIR
    / "approval_decisions_v1_1.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "approval_summary_v1_1.csv"
)

REPORT_FILE = (
    OUTPUT_DIR
    / "approval_report_v1_1.json"
)


# ============================================================
# VERSION
# ============================================================

VERSION = "V1.1"


# ============================================================
# ADIS RISK → WORKFLOW MAPPING
# ============================================================

RISK_TO_WORKFLOW = {
    "HIGH_RISK": "PENDING_APPROVAL",
    "ELEVATED_RISK": "PENDING_REVIEW",
    "WATCH": "PENDING_REVIEW",
    "STABLE": "MONITORING_REVIEW",
}


VALID_WORKFLOW_STATES = {
    "PENDING_APPROVAL",
    "PENDING_REVIEW",
    "MONITORING_REVIEW",
}


VALID_HUMAN_DISPOSITIONS = {
    "APPROVED",
    "REJECTED",
    "INVESTIGATION_REQUIRED",
    "MONITORING_ACCEPTED",
}


# ============================================================
# HELPERS
# ============================================================

def normalize_columns(df):

    df = df.copy()

    df.columns = [
        str(c)
        .strip()
        .lower()
        .replace(" ", "_")
        for c in df.columns
    ]

    return df


def find_column(
    df,
    candidates,
    required=True
):

    columns = list(df.columns)

    # Exact match
    for candidate in candidates:

        candidate = candidate.lower().strip()

        if candidate in columns:
            return candidate

    # Partial match
    for candidate in candidates:

        candidate = candidate.lower().strip()

        matches = [
            c
            for c in columns
            if candidate in c
        ]

        if matches:
            return matches[0]

    if required:

        raise KeyError(
            f"Required column not found.\n"
            f"Tried: {candidates}\n"
            f"Available columns: {columns}"
        )

    return None


def utc_timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


def stable_case_id(seller_id):

    raw = f"ADIS-HUMAN-{seller_id}"

    digest = hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()[:12]

    return f"CASE-{digest.upper()}"


# ============================================================
# LOAD INPUTS
# ============================================================

def load_inputs():

    if not DECISION_FILE.exists():

        raise FileNotFoundError(
            f"Decision Intelligence file not found:\n"
            f"{DECISION_FILE}"
        )

    if not EXPLANATION_FILE.exists():

        raise FileNotFoundError(
            f"Explanation file not found:\n"
            f"{EXPLANATION_FILE}"
        )

    decisions = pd.read_csv(
        DECISION_FILE
    )

    explanations = pd.read_csv(
        EXPLANATION_FILE
    )

    decisions = normalize_columns(
        decisions
    )

    explanations = normalize_columns(
        explanations
    )

    print(
        f"Decision rows       : "
        f"{len(decisions):,}"
    )

    print(
        f"Explanation rows    : "
        f"{len(explanations):,}"
    )

    return decisions, explanations


# ============================================================
# IDENTIFY COLUMNS
# ============================================================

def identify_columns(
    decisions,
    explanations
):

    seller_col = find_column(
        decisions,
        [
            "seller_id",
            "seller"
        ]
    )

    risk_level_col = find_column(
        decisions,
        [
            "risk_level",
            "risk"
        ]
    )

    risk_score_col = find_column(
        decisions,
        [
            "risk_score",
            "score"
        ]
    )

    action_col = find_column(
        decisions,
        [
            "recommended_action",
            "action"
        ]
    )

    evidence_col = find_column(
        decisions,
        [
            "evidence_count",
            "evidence"
        ],
        required=False
    )

    governance_col = find_column(
        decisions,
        [
            "governance",
            "governance_status"
        ],
        required=False
    )

    explanation_seller_col = find_column(
        explanations,
        [
            "seller_id",
            "seller"
        ]
    )

    explanation_col = find_column(
        explanations,
        [
            "risk_explanation",
            "explanation",
            "llm_explanation",
            "human_explanation"
        ],
        required=False
    )

    return {
        "seller": seller_col,
        "risk_level": risk_level_col,
        "risk_score": risk_score_col,
        "action": action_col,
        "evidence": evidence_col,
        "governance": governance_col,
        "explanation_seller": explanation_seller_col,
        "explanation": explanation_col,
    }


# ============================================================
# WORKFLOW MAPPING
# ============================================================

def map_workflow_status(risk_level):

    normalized = (
        str(risk_level)
        .strip()
        .upper()
    )

    # Explicit ADIS risk levels
    if normalized in RISK_TO_WORKFLOW:

        return RISK_TO_WORKFLOW[
            normalized
        ]

    # UNKNOWN / unassigned risk level.
    #
    # IMPORTANT:
    # We do not invent a risk category.
    # We route these cases conservatively to monitoring.

    return "MONITORING_REVIEW"


# ============================================================
# BUILD APPROVAL QUEUE
# ============================================================

def build_queue(
    decisions,
    explanations,
    cols
):

    seller_col = cols["seller"]

    # --------------------------------------------------------
    # Attach LLM explanation
    # --------------------------------------------------------

    explanation_seller = (
        cols["explanation_seller"]
    )

    explanation_columns = [
        explanation_seller
    ]

    if cols["explanation"]:

        explanation_columns.append(
            cols["explanation"]
        )

    explanation_subset = (
        explanations[
            explanation_columns
        ]
        .drop_duplicates(
            subset=[
                explanation_seller
            ]
        )
    )

    explanation_subset = (
        explanation_subset.rename(
            columns={
                explanation_seller:
                    seller_col
            }
        )
    )

    if cols["explanation"]:

        explanation_subset = (
            explanation_subset.rename(
                columns={
                    cols["explanation"]:
                        "llm_explanation"
                }
            )
        )

    queue = decisions.merge(
        explanation_subset,
        on=seller_col,
        how="left"
    )

    # --------------------------------------------------------
    # Stable governance case ID
    # --------------------------------------------------------

    queue["case_id"] = (
        queue[seller_col]
        .apply(stable_case_id)
    )

    # --------------------------------------------------------
    # Actual ADIS workflow mapping
    # --------------------------------------------------------

    queue[
        "workflow_status"
    ] = (
        queue[
            cols["risk_level"]
        ]
        .apply(map_workflow_status)
    )

    # --------------------------------------------------------
    # Human fields
    # --------------------------------------------------------

    queue[
        "human_disposition"
    ] = "PENDING"

    queue[
        "human_reviewer"
    ] = ""

    queue[
        "human_reason"
    ] = ""

    queue[
        "review_timestamp_utc"
    ] = ""

    queue[
        "review_notes"
    ] = ""

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    queue[
        "workflow_version"
    ] = VERSION

    queue[
        "created_timestamp_utc"
    ] = utc_timestamp()

    return queue


# ============================================================
# VALIDATION
# ============================================================

def validate_queue(
    queue,
    decisions,
    cols
):

    checks = {}

    # --------------------------------------------------------
    # 1. Population
    # --------------------------------------------------------

    checks[
        "population_preserved"
    ] = (
        len(queue)
        == len(decisions)
    )

    # --------------------------------------------------------
    # 2. Case IDs
    # --------------------------------------------------------

    checks[
        "case_ids_unique"
    ] = (
        queue[
            "case_id"
        ].nunique()
        == len(queue)
    )

    # --------------------------------------------------------
    # 3. Seller population
    # --------------------------------------------------------

    checks[
        "seller_population_unique"
    ] = (
        queue[
            cols["seller"]
        ].nunique()
        == len(queue)
    )

    # --------------------------------------------------------
    # 4. Workflow states
    # --------------------------------------------------------

    checks[
        "workflow_states_valid"
    ] = (
        queue[
            "workflow_status"
        ]
        .isin(
            VALID_WORKFLOW_STATES
        )
        .all()
    )

    # --------------------------------------------------------
    # 5. Human disposition pending
    # --------------------------------------------------------

    checks[
        "human_disposition_pending"
    ] = (
        queue[
            "human_disposition"
        ]
        .eq("PENDING")
        .all()
    )

    # --------------------------------------------------------
    # 6. Risk → workflow mapping
    # --------------------------------------------------------

    expected_workflow = (
        decisions[
            cols["risk_level"]
        ]
        .apply(
            map_workflow_status
        )
        .reset_index(
            drop=True
        )
    )

    actual_workflow = (
        queue[
            "workflow_status"
        ]
        .reset_index(
            drop=True
        )
    )

    checks[
        "risk_to_workflow_mapping_correct"
    ] = (
        expected_workflow.equals(
            actual_workflow
        )
    )

    # --------------------------------------------------------
    # 7. Risk level preserved
    # --------------------------------------------------------

    original_risk = (
        decisions[
            cols["risk_level"]
        ]
        .astype(str)
        .reset_index(
            drop=True
        )
    )

    queue_risk = (
        queue[
            cols["risk_level"]
        ]
        .astype(str)
        .reset_index(
            drop=True
        )
    )

    checks[
        "risk_level_preserved"
    ] = (
        original_risk.equals(
            queue_risk
        )
    )

    # --------------------------------------------------------
    # 8. Risk score preserved
    # --------------------------------------------------------

    original_score = pd.to_numeric(
        decisions[
            cols["risk_score"]
        ],
        errors="coerce"
    ).reset_index(
        drop=True
    )

    queue_score = pd.to_numeric(
        queue[
            cols["risk_score"]
        ],
        errors="coerce"
    ).reset_index(
        drop=True
    )

    checks[
        "risk_score_preserved"
    ] = (
        original_score.equals(
            queue_score
        )
    )

    # --------------------------------------------------------
    # 9. Recommended action preserved
    # --------------------------------------------------------

    original_action = (
        decisions[
            cols["action"]
        ]
        .astype(str)
        .reset_index(
            drop=True
        )
    )

    queue_action = (
        queue[
            cols["action"]
        ]
        .astype(str)
        .reset_index(
            drop=True
        )
    )

    checks[
        "recommended_action_preserved"
    ] = (
        original_action.equals(
            queue_action
        )
    )

    # --------------------------------------------------------
    # 10. Explanation coverage
    # --------------------------------------------------------

    if (
        "llm_explanation"
        in queue.columns
    ):

        coverage = (
            queue[
                "llm_explanation"
            ]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
            .mean()
        )

        checks[
            "explanation_coverage"
        ] = (
            coverage >= 0.99
        )

    else:

        checks[
            "explanation_coverage"
        ] = False

    # --------------------------------------------------------
    # 11. Human fields unassigned
    # --------------------------------------------------------

    checks[
        "human_fields_unassigned"
    ] = (
        queue[
            "human_reviewer"
        ]
        .eq("")
        .all()
        and
        queue[
            "human_reason"
        ]
        .eq("")
        .all()
        and
        queue[
            "review_timestamp_utc"
        ]
        .eq("")
        .all()
    )

    # --------------------------------------------------------
    # 12. Unknown risk handling
    # --------------------------------------------------------

    normalized_risks = (
        queue[
            cols["risk_level"]
        ]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    known_risks = set(
        RISK_TO_WORKFLOW.keys()
    )

    unknown_mask = (
        ~normalized_risks.isin(
            known_risks
        )
    )

    checks[
        "unknown_risk_routed_to_monitoring"
    ] = (
        queue.loc[
            unknown_mask,
            "workflow_status"
        ]
        .eq(
            "MONITORING_REVIEW"
        )
        .all()
    )

    return checks


# ============================================================
# DISTRIBUTION
# ============================================================

def calculate_distribution(
    queue,
    cols
):

    risk_distribution = (
        queue[
            cols["risk_level"]
        ]
        .astype(str)
        .str.strip()
        .str.upper()
        .value_counts()
        .to_dict()
    )

    workflow_distribution = (
        queue[
            "workflow_status"
        ]
        .value_counts()
        .to_dict()
    )

    return (
        risk_distribution,
        workflow_distribution
    )


# ============================================================
# DECISION HISTORY
# ============================================================

def create_decision_history():

    return pd.DataFrame(
        columns=[
            "case_id",
            "seller_id",
            "previous_workflow_status",
            "human_disposition",
            "human_reviewer",
            "human_reason",
            "review_notes",
            "review_timestamp_utc",
            "workflow_version",
        ]
    )


# ============================================================
# SUMMARY
# ============================================================
def create_summary(
    queue,
    validation,
    cols
):

    total = len(queue)

    # --------------------------------------------------------
    # Workflow counts
    # --------------------------------------------------------

    pending_approval = int(
        (
            queue["workflow_status"]
            == "PENDING_APPROVAL"
        ).sum()
    )

    pending_review = int(
        (
            queue["workflow_status"]
            == "PENDING_REVIEW"
        ).sum()
    )

    monitoring_review = int(
        (
            queue["workflow_status"]
            == "MONITORING_REVIEW"
        ).sum()
    )

    # --------------------------------------------------------
    # Risk-level counts
    # --------------------------------------------------------

    risk_series = (
        queue[cols["risk_level"]]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    high_risk = int(
        (
            risk_series
            == "HIGH_RISK"
        ).sum()
    )

    elevated_risk = int(
        (
            risk_series
            == "ELEVATED_RISK"
        ).sum()
    )

    watch = int(
        (
            risk_series
            == "WATCH"
        ).sum()
    )

    stable = int(
        (
            risk_series
            == "STABLE"
        ).sum()
    )

    # --------------------------------------------------------
    # UNKNOWN / UNASSIGNED RISK LEVEL
    #
    # IMPORTANT:
    # Do NOT convert UNKNOWN into STABLE.
    # Count it explicitly.
    # --------------------------------------------------------

    known_risks = set(
        RISK_TO_WORKFLOW.keys()
    )

    unknown = int(
        (
            ~risk_series.isin(
                known_risks
            )
        ).sum()
    )

    # --------------------------------------------------------
    # Summary table
    # --------------------------------------------------------

    summary = pd.DataFrame(
        [
            {
                "metric": "workflow_version",
                "value": VERSION
            },

            {
                "metric": "total_cases",
                "value": total
            },

            {
                "metric": "high_risk_cases",
                "value": high_risk
            },

            {
                "metric": "elevated_risk_cases",
                "value": elevated_risk
            },

            {
                "metric": "watch_cases",
                "value": watch
            },

            {
                "metric": "stable_cases",
                "value": stable
            },

            {
                "metric": "unknown_risk_cases",
                "value": unknown
            },

            {
                "metric": "pending_approval",
                "value": pending_approval
            },

            {
                "metric": "pending_review",
                "value": pending_review
            },

            {
                "metric": "monitoring_review",
                "value": monitoring_review
            },

            {
                "metric": "human_decisions_recorded",
                "value": 0
            },

            {
                "metric": "validation_checks",
                "value": sum(
                    validation.values()
                )
            },

            {
                "metric": "validation_total",
                "value": len(validation)
            },

            {
                "metric": "validation_verdict",
                "value": (
                    "PRODUCTION_READY"
                    if all(
                        validation.values()
                    )
                    else "REVIEW"
                )
            },
        ]
    )

    return summary

# ============================================================
# REPORT
# ============================================================

def create_report(
    queue,
    history,
    validation,
    cols
):

    (
        risk_distribution,
        workflow_distribution
    ) = calculate_distribution(
        queue,
        cols
    )

    report = {

        "engine":
            "ADIS Human Approval Workflow",

        "version":
            VERSION,

        "generated_at_utc":
            utc_timestamp(),

        "purpose":
            (
                "Auditable human governance layer "
                "for AI-generated seller decisions."
            ),

        "governance_rule":
            (
                "Human workflow records disposition only. "
                "It does not modify upstream analytical evidence."
            ),

        "risk_to_workflow_mapping":
            RISK_TO_WORKFLOW,

        "unknown_risk_policy":
            (
                "Unknown or unassigned risk levels are "
                "preserved and routed to MONITORING_REVIEW."
            ),

        "population":
            {
                "total_cases":
                    int(len(queue)),

                "pending_approval":
                    int(
                        (
                            queue[
                                "workflow_status"
                            ]
                            == "PENDING_APPROVAL"
                        ).sum()
                    ),

                "pending_review":
                    int(
                        (
                            queue[
                                "workflow_status"
                            ]
                            == "PENDING_REVIEW"
                        ).sum()
                    ),

                "monitoring_review":
                    int(
                        (
                            queue[
                                "workflow_status"
                            ]
                            == "MONITORING_REVIEW"
                        ).sum()
                    ),

                "human_decisions_recorded":
                    int(len(history)),
            },

        "risk_distribution":
            risk_distribution,

        "workflow_distribution":
            workflow_distribution,

        "workflow_states":
            sorted(
                VALID_WORKFLOW_STATES
            ),

        "human_dispositions":
            sorted(
                VALID_HUMAN_DISPOSITIONS
            ),

        "validation":
            validation,

        "validation_passed":
            bool(
                all(
                    validation.values()
                )
            ),

        "verdict":
            (
                "PRODUCTION_READY"
                if all(
                    validation.values()
                )
                else
                "REVIEW"
            ),

        "limitations":
            [
                (
                    "No human decisions are automatically "
                    "generated by this engine."
                ),
                (
                    "Approval, rejection, investigation "
                    "and monitoring are human dispositions."
                ),
                (
                    "Workflow status is not equivalent "
                    "to analytical truth."
                ),
                (
                    "Upstream risk scores and evidence "
                    "remain unchanged."
                ),
                (
                    "Unknown risk levels are not converted "
                    "into an artificial risk category."
                ),
            ],
    }

    return report


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "ADIS HUMAN APPROVAL WORKFLOW ENGINE V1.1"
    )

    print(
        "Corrected ADIS Governance Mapping"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    decisions, explanations = (
        load_inputs()
    )

    # --------------------------------------------------------
    # IDENTIFY COLUMNS
    # --------------------------------------------------------

    cols = identify_columns(
        decisions,
        explanations
    )

    print(
        "\nIDENTIFIED COLUMNS"
    )

    for key, value in cols.items():

        print(
            f"{key:25s}: {value}"
        )

    # --------------------------------------------------------
    # BUILD QUEUE
    # --------------------------------------------------------

    queue = build_queue(
        decisions,
        explanations,
        cols
    )

    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    validation = validate_queue(
        queue,
        decisions,
        cols
    )

    print(
        "\nGOVERNANCE VALIDATION"
    )

    for check, passed in (
        validation.items()
    ):

        print(
            f"{'PASS' if passed else 'FAIL'} "
            f"{check}"
        )

    # --------------------------------------------------------
    # DISTRIBUTION
    # --------------------------------------------------------

    (
        risk_distribution,
        workflow_distribution
    ) = calculate_distribution(
        queue,
        cols
    )

    print(
        "\nRISK DISTRIBUTION"
    )

    for risk, count in sorted(
        risk_distribution.items()
    ):

        print(
            f"{risk:20s}: {count:,}"
        )

    print(
        "\nHUMAN WORKFLOW DISTRIBUTION"
    )

    for workflow, count in sorted(
        workflow_distribution.items()
    ):

        print(
            f"{workflow:25s}: {count:,}"
        )

    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    history = (
        create_decision_history()
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = create_summary(
        queue,
        validation,
        cols
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    report = create_report(
        queue,
        history,
        validation,
        cols
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    queue.to_csv(
        QUEUE_FILE,
        index=False
    )

    history.to_csv(
        DECISIONS_FILE,
        index=False
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
            default=str
        )

    # --------------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------------

    passed = sum(
        validation.values()
    )

    total = len(
        validation
    )

    print(
        "\nOUTPUTS"
    )

    print(
        f"Queue                : "
        f"{QUEUE_FILE}"
    )

    print(
        f"Decision history     : "
        f"{DECISIONS_FILE}"
    )

    print(
        f"Summary              : "
        f"{SUMMARY_FILE}"
    )

    print(
        f"Report               : "
        f"{REPORT_FILE}"
    )

    print(
        "\nFINAL VALIDATION"
    )

    print(
        f"Validation           : "
        f"{passed}/{total}"
    )

    print(
        f"VERDICT              : "
        f"{report['verdict']}"
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "HUMAN APPROVAL WORKFLOW V1.1 COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()