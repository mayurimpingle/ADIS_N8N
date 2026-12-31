import json
import os
import re
from datetime import datetime

import pandas as pd


# ============================================================
# ADIS AI CRITIC / SELF-CHALLENGE ENGINE
# VERSION 2.1
# ============================================================

BASE_DIR = r"C:\Users\jyoti\OneDrive\Desktop\ADIS"

HYPOTHESIS_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "hypothesis",
    "hypothesis_report.json"
)

ANOMALY_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "anomalies",
    "anomaly_report_v3.json"
)

ROOT_CAUSE_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "root_cause",
    "root_cause_report_v2.json"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "reports",
    "critic"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# GENERAL HELPERS
# ============================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_float(value):
    if value is None:
        return None

    try:
        if isinstance(value, str):

            text = value.strip().replace(",", "")

            if text.lower() in {
                "",
                "none",
                "null",
                "nan"
            }:
                return None

            # Handles strings such as:
            # "<1e-300"
            # "< 1e-300"
            text = text.replace("<", "").replace(">", "").strip()

            return float(text)

        return float(value)

    except (ValueError, TypeError):
        return None


def normalize_text(value):
    if value is None:
        return ""

    return str(value).strip()


def recursive_find(obj, target_keys):
    """
    Search recursively through a JSON object.
    Returns the first matching value.
    """

    if isinstance(obj, dict):

        for key, value in obj.items():

            if key.lower() in target_keys:
                return value

            result = recursive_find(value, target_keys)

            if result is not None:
                return result

    elif isinstance(obj, list):

        for item in obj:

            result = recursive_find(item, target_keys)

            if result is not None:
                return result

    return None


def recursive_find_all(obj, target_keys):
    """
    Search recursively and return every matching value.
    """

    results = []

    if isinstance(obj, dict):

        for key, value in obj.items():

            if key.lower() in target_keys:
                results.append(value)

            results.extend(
                recursive_find_all(value, target_keys)
            )

    elif isinstance(obj, list):

        for item in obj:

            results.extend(
                recursive_find_all(item, target_keys)
            )

    return results


def first_value(obj, keys):
    """
    Try multiple possible field names.
    """

    normalized = {
        key.lower()
        for key in keys
    }

    return recursive_find(obj, normalized)


def find_list(obj, keys):
    value = first_value(obj, keys)

    if isinstance(value, list):
        return value

    return []


def effect_interpretation(effect):
    if effect is None:
        return "UNKNOWN"

    magnitude = abs(effect)

    if magnitude < 0.10:
        return "NEGLIGIBLE"

    if magnitude < 0.30:
        return "SMALL"

    if magnitude < 0.50:
        return "MODERATE"

    if magnitude < 0.75:
        return "LARGE"

    return "VERY_LARGE"


def significance_label(q_value, p_value):
    """
    Determine statistical support.

    FDR q-value is preferred over raw p-value.
    """

    if q_value is not None:

        if q_value < 0.05:
            return "FDR_SUPPORTED"

        return "NOT_FDR_SUPPORTED"

    if p_value is not None:

        if p_value < 0.05:
            return "RAW_SIGNIFICANT_ONLY"

        return "NOT_SIGNIFICANT"

    return "UNKNOWN"


def verdict_from_evidence(
    fdr_supported,
    effect,
    leakage_risk=False,
    causal_risk=False
):
    """
    Final finding-level verdict.
    """

    if leakage_risk:
        return "REVIEW"

    if not fdr_supported:
        return "REVIEW"

    if effect is None:
        return "REVIEW"

    magnitude = abs(effect)

    if magnitude < 0.10:
        return "REVIEW"

    if causal_risk:
        return "REVIEW"

    return "TRUST"


# ============================================================
# HYPOTHESIS CRITIC
# ============================================================

def critique_hypothesis(hypothesis, index):

    title = first_value(
        hypothesis,
        [
            "hypothesis",
            "title",
            "name",
            "description"
        ]
    )

    if title is None:
        title = f"H{index}"

    title = normalize_text(title)

    test_name = first_value(
        hypothesis,
        [
            "test",
            "test_name",
            "method",
            "statistical_test"
        ]
    )

    statistic = safe_float(
        first_value(
            hypothesis,
            [
                "statistic",
                "test_statistic",
                "u_statistic",
                "rho"
            ]
        )
    )

    p_value = safe_float(
        first_value(
            hypothesis,
            [
                "p_value",
                "raw_p_value",
                "raw_pvalue",
                "p"
            ]
        )
    )

    q_value = safe_float(
        first_value(
            hypothesis,
            [
                "q_value",
                "fdr_q_value",
                "fdr_qvalue",
                "adjusted_p_value",
                "adjusted_p"
            ]
        )
    )

    effect = safe_float(
        first_value(
            hypothesis,
            [
                "effect_size",
                "effect",
                "epsilon_squared",
                "rank_biserial",
                "spearman_rho"
            ]
        )
    )

    fdr_supported_value = first_value(
        hypothesis,
        [
            "fdr_supported",
            "fdr_support",
            "fdr_supported_factor"
        ]
    )

    fdr_supported = False

    if isinstance(fdr_supported_value, bool):
        fdr_supported = fdr_supported_value

    elif isinstance(fdr_supported_value, str):
        fdr_supported = (
            fdr_supported_value.lower()
            in {
                "true",
                "yes",
                "supported",
                "significant"
            }
        )

    elif q_value is not None:
        fdr_supported = q_value < 0.05

    interpretation = normalize_text(
        first_value(
            hypothesis,
            [
                "interpretation",
                "conclusion",
                "result",
                "finding"
            ]
        )
    )

    effect_text = normalize_text(
        first_value(
            hypothesis,
            [
                "effect_interpretation",
                "effect_interpretation_text"
            ]
        )
    )

    sample_size = safe_float(
        first_value(
            hypothesis,
            [
                "sample_size",
                "n",
                "total_n",
                "observations"
            ]
        )
    )

    strengths = []
    weaknesses = []
    challenges = []

    # --------------------------------------------------------
    # 1. Statistical significance
    # --------------------------------------------------------

    significance = significance_label(
        q_value,
        p_value
    )

    if significance == "FDR_SUPPORTED":

        strengths.append(
            "The finding survives Benjamini-Hochberg FDR correction."
        )

    elif significance == "RAW_SIGNIFICANT_ONLY":

        weaknesses.append(
            "The raw p-value is significant, but FDR support "
            "was not established."
        )

        challenges.append(
            "Check whether the result remains supported after "
            "multiple-testing correction."
        )

    elif significance == "NOT_FDR_SUPPORTED":

        weaknesses.append(
            "The finding does not survive FDR correction."
        )

        challenges.append(
            "Do not treat this finding as statistically supported "
            "without additional evidence."
        )

    else:

        weaknesses.append(
            "Statistical significance could not be fully established "
            "from the report."
        )

    # --------------------------------------------------------
    # 2. Practical significance
    # --------------------------------------------------------

    effect_class = effect_interpretation(effect)

    if effect_class == "NEGLIGIBLE":

        weaknesses.append(
            "Effect size is negligible."
        )

        challenges.append(
            "Separate statistical significance from practical importance."
        )

    elif effect_class == "SMALL":

        weaknesses.append(
            "Effect size is small."
        )

        challenges.append(
            "Assess whether the observed difference is materially "
            "important for the business."
        )

    elif effect_class == "MODERATE":

        strengths.append(
            "Effect size indicates a moderate relationship or group effect."
        )

    elif effect_class in {"LARGE", "VERY_LARGE"}:

        strengths.append(
            "Effect size indicates a substantial relationship or group effect."
        )

    # --------------------------------------------------------
    # 3. Sample size
    # --------------------------------------------------------

    if sample_size is not None:

        if sample_size < 30:

            weaknesses.append(
                "Sample size is small."
            )

        elif sample_size >= 1000:

            strengths.append(
                "Large sample size provides strong statistical power."
            )

    else:

        challenges.append(
            "Verify sample sizes for the groups underlying the test."
        )

    # --------------------------------------------------------
    # 4. Causal language
    # --------------------------------------------------------

    causal_terms = [
        "causes",
        "caused",
        "causal",
        "drives",
        "drive",
        "leads to",
        "results in",
        "impact of"
    ]

    causal_risk = any(
        term in interpretation.lower()
        for term in causal_terms
    )

    if causal_risk:

        weaknesses.append(
            "Interpretation contains causal language."
        )

        challenges.append(
            "Rewrite the conclusion as an association unless "
            "a causal research design supports causality."
        )

    # --------------------------------------------------------
    # 5. Known derived-variable risk
    # --------------------------------------------------------

    derived_pairs = [
        (
            "freight",
            "freight percentage"
        ),
        (
            "price",
            "transaction value"
        ),
        (
            "price",
            "freight"
        )
    ]

    interpretation_lower = interpretation.lower()
    title_lower = title.lower()

    derived_risk = False

    if (
        "freight burden" in title_lower
        and "price segment" in title_lower
    ):
        derived_risk = True

    if (
        "freight percentage" in title_lower
        and "high-value" in title_lower
    ):
        derived_risk = True

    if derived_risk:

        challenges.append(
            "Check whether the hypothesis variables are mathematically "
            "related or derived from each other."
        )

    # --------------------------------------------------------
    # 6. Effect interpretation consistency
    # --------------------------------------------------------

    if effect_text:

        if effect_class == "NEGLIGIBLE":
            if "large" in effect_text.lower():
                weaknesses.append(
                    "Reported effect interpretation appears inconsistent "
                    "with the numerical effect size."
                )

        if effect_class == "MODERATE":
            if "negligible" in effect_text.lower():
                weaknesses.append(
                    "Reported effect interpretation appears inconsistent "
                    "with the numerical effect size."
                )

    # --------------------------------------------------------
    # 7. Final verdict
    # --------------------------------------------------------

    verdict = verdict_from_evidence(
        fdr_supported=fdr_supported,
        effect=effect,
        leakage_risk=False,
        causal_risk=causal_risk
    )

    # A negligible effect remains REVIEW even when highly significant.
    if effect is not None and abs(effect) < 0.10:
        verdict = "REVIEW"

    return {
        "id": f"H{index}",
        "title": title,
        "test": test_name,
        "statistic": statistic,
        "p_value": p_value,
        "q_value": q_value,
        "effect_size": effect,
        "effect_class": effect_class,
        "effect_interpretation_reported": effect_text,
        "fdr_supported": fdr_supported,
        "statistical_support": significance,
        "causal_language_risk": causal_risk,
        "derived_variable_risk": derived_risk,
        "verdict": verdict,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "recommended_challenges": challenges
    }


# ============================================================
# ANOMALY CRITIC
# ============================================================

def critique_anomaly(report):

    strengths = []
    weaknesses = []
    challenges = []

    total_records = safe_float(
        first_value(
            report,
            [
                "total_records",
                "total_rows",
                "records"
            ]
        )
    )

    confirmed = safe_float(
        first_value(
            report,
            [
                "confirmed_anomalies",
                "confirmed_anomaly_count",
                "confirmed_count"
            ]
        )
    )

    anomaly_rate = safe_float(
        first_value(
            report,
            [
                "confirmed_anomaly_rate",
                "anomaly_rate"
            ]
        )
    )

    family_counts = first_value(
        report,
        [
            "independent_signal_family_counts",
            "signal_family_counts",
            "family_counts"
        ]
    )

    evidence_distribution = first_value(
        report,
        [
            "evidence_distribution",
            "evidence_distribution_among_confirmed_anomalies",
            "evidence_distribution_confirmed"
        ]
    )

    severity_distribution = first_value(
        report,
        [
            "severity_distribution",
            "severity_counts"
        ]
    )

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    if total_records and confirmed is not None:

        calculated_rate = (
            confirmed / total_records
        ) * 100

        strengths.append(
            f"Confirmed anomaly rate can be independently calculated "
            f"as {calculated_rate:.2f}%."
        )

        if anomaly_rate is not None:

            if abs(calculated_rate - anomaly_rate) < 0.1:

                strengths.append(
                    "Reported anomaly rate is consistent with "
                    "the confirmed-anomaly count."
                )

            else:

                weaknesses.append(
                    "Reported anomaly rate does not match the "
                    "confirmed-anomaly count."
                )

    # --------------------------------------------------------
    # Independent families
    # --------------------------------------------------------

    positive_family_count = 0

    if isinstance(family_counts, dict):

        for value in family_counts.values():

            numeric = safe_float(value)

            if numeric is not None and numeric > 0:
                positive_family_count += 1

    if positive_family_count >= 2:

        strengths.append(
            "Multiple independent signal families contribute evidence."
        )

    else:

        weaknesses.append(
            "The report does not demonstrate enough independent "
            "signal families."
        )

    # --------------------------------------------------------
    # Evidence requirement
    # --------------------------------------------------------

    evidence_2_plus = 0

    if isinstance(evidence_distribution, dict):

        for key, value in evidence_distribution.items():

            numbers = re.findall(
                r"\d+",
                str(key)
            )

            if not numbers:
                continue

            level = int(numbers[0])

            numeric = safe_float(value) or 0

            if level >= 2:
                evidence_2_plus += numeric

    if evidence_2_plus > 0:

        strengths.append(
            "Confirmed anomalies require evidence from at least "
            "two independent signal families."
        )

    else:

        weaknesses.append(
            "Multi-family confirmation could not be verified "
            "from the report structure."
        )

    # --------------------------------------------------------
    # Severity sanity check
    # --------------------------------------------------------

    if isinstance(severity_distribution, dict):

        total_severity = sum(
            safe_float(v) or 0
            for v in severity_distribution.values()
        )

        if total_severity > 0:

            extreme = 0

            for key, value in severity_distribution.items():

                if str(key).upper() == "EXTREME":

                    extreme = safe_float(value) or 0

            extreme_rate = (
                extreme / total_severity
            ) * 100

            if extreme_rate > 50:

                weaknesses.append(
                    "A high share of confirmed anomalies is classified "
                    "as EXTREME; severity calibration should be reviewed."
                )

                challenges.append(
                    "Validate whether severity thresholds are calibrated "
                    "against business outcomes."
                )

    # --------------------------------------------------------
    # Business interpretation
    # --------------------------------------------------------

    weaknesses.append(
        "An anomaly indicates unusual behavior; it does not establish "
        "fraud, error, or intentional misconduct."
    )

    challenges.append(
        "Investigate whether confirmed anomalies correspond to "
        "real operational events or legitimate edge cases."
    )

    # --------------------------------------------------------
    # Verdict
    # --------------------------------------------------------

    if (
        positive_family_count >= 2
        and evidence_2_plus > 0
        and total_records is not None
        and confirmed is not None
    ):

        verdict = "TRUST"

    else:

        verdict = "REVIEW"

    return {
        "component": "Anomaly Detection V3",
        "verdict": verdict,
        "total_records": total_records,
        "confirmed_anomalies": confirmed,
        "anomaly_rate": anomaly_rate,
        "independent_signal_families": positive_family_count,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "recommended_challenges": challenges
    }


# ============================================================
# ROOT CAUSE CRITIC
# ============================================================

def critique_root_cause(report):
    """
    Critique Root Cause V2 with explicit support for the V2 report schema.

    V2.1 fixes the V2 parser bug where:
      - testing.meaningful_factors is numeric but was searched globally
      - testing.fdr_supported is numeric but could be shadowed by
        meaningful-factor fdr_supported fields
      - meaningful_independent_factors is a list but was not treated
        as the authoritative factor list

    The critic does not treat association as causation.
    """

    strengths = []
    weaknesses = []
    challenges = []

    # --------------------------------------------------------
    # 1. Read the authoritative V2 testing block
    # --------------------------------------------------------

    testing = report.get("testing", {}) if isinstance(report, dict) else {}
    if not isinstance(testing, dict):
        testing = {}

    meaningful_count = safe_float(
        testing.get("meaningful_factors")
    )

    fdr_count = safe_float(
        testing.get("fdr_supported")
    )

    factors = report.get(
        "meaningful_independent_factors",
        []
    )

    if not isinstance(factors, list):
        factors = []

    # Defensive fallback for older/alternate report schemas.
    if meaningful_count is None:
        meaningful_count = safe_float(
            first_value(
                report,
                [
                    "meaningful_factor_count",
                    "meaningful_count"
                ]
            )
        )

    if fdr_count is None:
        fdr_count = safe_float(
            first_value(
                report,
                [
                    "fdr_supported_factors",
                    "fdr_supported_count"
                ]
            )
        )

    if meaningful_count is None:
        meaningful_count = float(len(factors))

    # --------------------------------------------------------
    # 2. Validate meaningful factors themselves
    # --------------------------------------------------------

    valid_meaningful_factors = []

    for factor in factors:
        if not isinstance(factor, dict):
            continue

        feature = normalize_text(
            factor.get("feature")
        )

        effect = safe_float(
            factor.get("effect_size")
        )

        q_value = safe_float(
            factor.get("q_value")
        )

        fdr_value = factor.get("fdr_supported")

        if isinstance(fdr_value, bool):
            factor_fdr = fdr_value
        elif isinstance(fdr_value, str):
            factor_fdr = (
                fdr_value.strip().lower()
                in {"true", "yes", "supported", "significant"}
            )
        elif q_value is not None:
            factor_fdr = q_value < 0.05
        else:
            factor_fdr = False

        if (
            feature
            and effect is not None
            and abs(effect) >= 0.10
            and factor_fdr
        ):
            valid_meaningful_factors.append(factor)

    # If the explicit count says one meaningful factor exists but
    # the factor list is malformed, the critic must not silently
    # upgrade the result.
    if valid_meaningful_factors:
        strengths.append(
            f"{len(valid_meaningful_factors)} meaningful independent "
            "factor(s) are explicitly reported with FDR support and "
            "non-negligible effect size."
        )
    elif meaningful_count == 0:
        weaknesses.append(
            "No meaningful independent root-cause factor was identified."
        )
    else:
        weaknesses.append(
            "The report claims meaningful independent factors, but "
            "their detailed evidence could not be validated."
        )
        challenges.append(
            "Verify the detailed meaningful_independent_factors records."
        )

    # --------------------------------------------------------
    # 3. Leakage-control verification
    # --------------------------------------------------------

    excluded_variables = [
        "price",
        "freight_value",
        "total_item_value",
        "freight_percentage",
        "freight_to_price_ratio",
        "price_segment",
        "freight_segment"
    ]

    methodology = (
        report.get("methodology", {})
        if isinstance(report, dict)
        else {}
    )

    leakage_control = (
        methodology.get("leakage_control", {})
        if isinstance(methodology, dict)
        else {}
    )

    documented_exclusions = leakage_control.get(
        "excluded_variables",
        []
    )

    if not isinstance(documented_exclusions, list):
        documented_exclusions = []

    documented_exclusions = {
        str(x).strip()
        for x in documented_exclusions
    }

    excluded_set = set(excluded_variables)

    if excluded_set.issubset(documented_exclusions):
        strengths.append(
            "Leakage control explicitly documents all anomaly-detection "
            "variables excluded from root-cause analysis."
        )
        leakage_verified = True
    else:
        missing = sorted(
            excluded_set - documented_exclusions
        )
        leakage_verified = False
        weaknesses.append(
            "Leakage-control documentation is incomplete."
        )
        challenges.append(
            "Verify exclusion of: " + ", ".join(missing)
        )

    # --------------------------------------------------------
    # 4. FDR verification
    # --------------------------------------------------------

    if fdr_count is not None and fdr_count > 0:
        strengths.append(
            f"Benjamini-Hochberg FDR correction supports "
            f"{int(fdr_count)} tested factor(s)."
        )
    else:
        challenges.append(
            "Verify that all tested factors were evaluated using "
            "the stated FDR procedure."
        )

    # --------------------------------------------------------
    # 5. Independent-factor evidence quality
    # --------------------------------------------------------

    if valid_meaningful_factors:
        for factor in valid_meaningful_factors:
            feature = normalize_text(factor.get("feature"))
            effect = safe_float(factor.get("effect_size"))
            interpretation = normalize_text(
                factor.get("interpretation")
            ).lower()

            effect_class = effect_interpretation(effect)

            if effect_class in {"MODERATE", "LARGE", "VERY_LARGE"}:
                strengths.append(
                    f"{feature} has a {effect_class.lower()} observed "
                    "association with anomaly status."
                )

            if "caus" in interpretation:
                # The source explicitly says this is not causal, so
                # mentioning causality here is not a causal claim.
                if "not evidence of causation" in interpretation:
                    strengths.append(
                        f"{feature} is explicitly framed as association, "
                        "not causation."
                    )
                else:
                    weaknesses.append(
                        f"{feature} interpretation contains causal language."
                    )
                    challenges.append(
                        f"Rewrite {feature} as an association unless a "
                        "causal research design supports causality."
                    )

    # --------------------------------------------------------
    # 6. Association vs causation
    # --------------------------------------------------------

    weaknesses.append(
        "Independent-factor analysis identifies association, "
        "not proven causation."
    )

    challenges.append(
        "Investigate the mechanism linking the independent factor "
        "to anomaly occurrence before making causal claims."
    )

    # --------------------------------------------------------
    # 7. Seller concentration
    # --------------------------------------------------------

    seller_data = report.get("seller_analysis")

    if isinstance(seller_data, dict):
        eligible = safe_float(
            seller_data.get("eligible_sellers")
        )
        above_10 = safe_float(
            seller_data.get("sellers_above_10pct_anomaly_rate")
        )
        above_2x = safe_float(
            seller_data.get("sellers_above_2x_global_rate")
        )

        strengths.append(
            "Seller-level concentration analysis provides "
            "additional investigation context."
        )

        if (
            eligible is not None
            and above_10 is not None
        ):
            challenges.append(
                f"{int(above_10)} of {int(eligible)} eligible sellers "
                "exceed the 10% anomaly-rate threshold; investigate "
                "whether these concentrations reflect legitimate "
                "business patterns or operational/data-quality issues."
            )

        if above_2x is not None:
            strengths.append(
                f"{int(above_2x)} eligible sellers exceed twice the "
                "global anomaly rate."
            )

    # --------------------------------------------------------
    # 8. Time concentration
    # --------------------------------------------------------

    time_data = report.get("time_analysis")

    if isinstance(time_data, dict):
        highest_month = normalize_text(
            time_data.get("highest_eligible_month")
        )
        highest_rate = safe_float(
            time_data.get("highest_eligible_month_rate")
        )

        strengths.append(
            "Time-level concentration analysis provides "
            "additional investigation context."
        )

        if highest_month and highest_rate is not None:
            challenges.append(
                f"The highest eligible monthly anomaly rate occurs in "
                f"{highest_month} ({highest_rate:.2%}); investigate "
                "whether this reflects a real operational period effect."
            )

    # --------------------------------------------------------
    # 9. Final verdict
    # --------------------------------------------------------

    if (
        valid_meaningful_factors
        and leakage_verified
        and fdr_count is not None
        and fdr_count > 0
    ):
        verdict = "TRUST_WITH_LIMITATIONS"
    else:
        verdict = "REVIEW"

    return {
        "component": "Root Cause V2",
        "verdict": verdict,
        "meaningful_factor_count": int(meaningful_count)
            if meaningful_count is not None
            else 0,
        "validated_meaningful_factor_count": len(
            valid_meaningful_factors
        ),
        "fdr_supported_count": int(fdr_count)
            if fdr_count is not None
            else 0,
        "leakage_control_verified": leakage_verified,
        "validated_factors": [
            {
                "feature": factor.get("feature"),
                "effect_size": safe_float(
                    factor.get("effect_size")
                ),
                "effect_class": effect_interpretation(
                    safe_float(factor.get("effect_size"))
                ),
                "q_value": safe_float(
                    factor.get("q_value")
                ),
                "fdr_supported": True
            }
            for factor in valid_meaningful_factors
        ],
        "strengths": strengths,
        "weaknesses": weaknesses,
        "recommended_challenges": challenges
    }


# ============================================================
# CROSS-FINDING CHALLENGE
# ============================================================

def cross_validate(
    hypothesis_results,
    anomaly_result,
    root_result
):

    challenges = []
    contradictions = []
    strengths = []

    # --------------------------------------------------------
    # Hypothesis evidence
    # --------------------------------------------------------

    supported = [
        x for x in hypothesis_results
        if x["fdr_supported"]
    ]

    weak_supported = [
        x for x in supported
        if (
            x["effect_size"] is not None
            and abs(x["effect_size"]) < 0.10
        )
    ]

    if supported:

        strengths.append(
            f"{len(supported)} hypotheses have FDR-supported evidence."
        )

    if weak_supported:

        challenges.append(
            f"{len(weak_supported)} FDR-supported findings have "
            f"negligible effect sizes and should not be treated as "
            f"major practical drivers."
        )

    # --------------------------------------------------------
    # Anomaly vs root cause
    # --------------------------------------------------------

    if anomaly_result["verdict"] == "TRUST":

        strengths.append(
            "Anomaly detection provides a structured evidence base "
            "for downstream root-cause analysis."
        )

    if root_result["verdict"] == "TRUST":

        strengths.append(
            "Root-cause analysis uses independent variables rather "
            "than simply recycling anomaly-detection variables."
        )

    # --------------------------------------------------------
    # Causal challenge
    # --------------------------------------------------------

    challenges.append(
        "No statistical association in the current pipeline should "
        "automatically be interpreted as a causal relationship."
    )

    # --------------------------------------------------------
    # Multiple-testing challenge
    # --------------------------------------------------------

    challenges.append(
        "Multiple hypotheses and factors require correction and "
        "careful interpretation of practical significance."
    )

    # --------------------------------------------------------
    # Contradiction detection
    # --------------------------------------------------------

    for result in hypothesis_results:

        if (
            result["fdr_supported"]
            and result["effect_size"] is not None
            and abs(result["effect_size"]) < 0.10
        ):

            contradictions.append({
                "finding": result["title"],
                "issue": (
                    "Statistically supported but practically negligible."
                )
            })

    return {
        "strengths": strengths,
        "challenges": challenges,
        "potential_contradictions": contradictions
    }


# ============================================================
# FINAL ADIS VERDICT
# ============================================================

def final_verdict(
    hypothesis_results,
    anomaly_result,
    root_result
):

    trusted_hypotheses = sum(
        x["verdict"] == "TRUST"
        for x in hypothesis_results
    )

    review_hypotheses = sum(
        x["verdict"] == "REVIEW"
        for x in hypothesis_results
    )

    meaningful_hypotheses = sum(
        x["fdr_supported"]
        and x["effect_size"] is not None
        and abs(x["effect_size"]) >= 0.10
        for x in hypothesis_results
    )

    # --------------------------------------------------------
    # Overall evidence state
    # --------------------------------------------------------

    if (
        anomaly_result["verdict"] == "TRUST"
        and root_result["verdict"] == "TRUST"
        and meaningful_hypotheses >= 1
    ):

        overall = "TRUST_WITH_LIMITATIONS"

    elif (
        trusted_hypotheses >= 2
        or anomaly_result["verdict"] == "TRUST"
        or root_result["verdict"] == "TRUST"
    ):

        overall = "TRUST_WITH_LIMITATIONS"

    else:

        overall = "REVIEW"

    return {
        "overall_verdict": overall,
        "trusted_hypotheses": trusted_hypotheses,
        "review_hypotheses": review_hypotheses,
        "meaningful_fdr_supported_hypotheses": meaningful_hypotheses,
        "interpretation": (
            "Evidence can be used for analytical intelligence, "
            "but findings should retain their stated statistical "
            "and causal limitations."
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "              ADIS AI CRITIC / SELF-CHALLENGE ENGINE"
    )
    print(
        "                               VERSION 2.0"
    )
    print("=" * 100)

    # --------------------------------------------------------
    # Load reports
    # --------------------------------------------------------

    print("\nLoading Hypothesis Engine V2...")
    hypothesis_report = load_json(HYPOTHESIS_PATH)

    print("Loading Anomaly Detection V3...")
    anomaly_report = load_json(ANOMALY_PATH)

    print("Loading Root Cause V2...")
    root_cause_report = load_json(ROOT_CAUSE_PATH)

    print("\nAll analytical reports loaded successfully.")

    # --------------------------------------------------------
    # Find hypotheses
    # --------------------------------------------------------

    hypotheses = find_list(
        hypothesis_report,
        [
            "hypotheses",
            "results",
            "tests",
            "hypothesis_results"
        ]
    )

    print(
        f"\nHypotheses discovered: {len(hypotheses)}"
    )

    # --------------------------------------------------------
    # Critique hypotheses
    # --------------------------------------------------------

    print("\nRunning evidence-strength challenge...")

    hypothesis_results = []

    for index, hypothesis in enumerate(
        hypotheses,
        start=1
    ):

        result = critique_hypothesis(
            hypothesis,
            index
        )

        hypothesis_results.append(result)

        print(
            f"  {result['id']}: "
            f"{result['title']} "
            f"| {result['verdict']} "
            f"| Effect={result['effect_size']} "
            f"| FDR={result['fdr_supported']}"
        )

    # --------------------------------------------------------
    # Critique anomaly engine
    # --------------------------------------------------------

    print(
        "\nRunning anomaly evidence challenge..."
    )

    anomaly_result = critique_anomaly(
        anomaly_report
    )

    print(
        f"  Anomaly V3: "
        f"{anomaly_result['verdict']}"
    )

    # --------------------------------------------------------
    # Critique root cause
    # --------------------------------------------------------

    print(
        "\nRunning root-cause independence challenge..."
    )

    root_result = critique_root_cause(
        root_cause_report
    )

    print(
        f"  Root Cause V2: "
        f"{root_result['verdict']}"
    )

    # --------------------------------------------------------
    # Cross validation
    # --------------------------------------------------------

    print(
        "\nRunning cross-finding self-challenge..."
    )

    cross_result = cross_validate(
        hypothesis_results,
        anomaly_result,
        root_result
    )

    # --------------------------------------------------------
    # Final verdict
    # --------------------------------------------------------

    overall_result = final_verdict(
        hypothesis_results,
        anomaly_result,
        root_result
    )

    # --------------------------------------------------------
    # Complete report
    # --------------------------------------------------------

    report = {

        "engine": (
            "ADIS AI Critic / Self-Challenge Engine"
        ),

        "version": "2.1",

        "generated_at": datetime.now().isoformat(),

        "purpose": (
            "Challenge analytical findings before they are "
            "accepted as final intelligence."
        ),

        "design_principles": {

            "statistical_significance_is_not_practical_significance":
                True,

            "association_is_not_causation":
                True,

            "multiple_testing_requires_correction":
                True,

            "anomaly_is_not_automatically_error_or_fraud":
                True,

            "root_cause_requires_independent_evidence":
                True

        },

        "hypothesis_critique":
            hypothesis_results,

        "anomaly_critique":
            anomaly_result,

        "root_cause_critique":
            root_result,

        "cross_finding_challenge":
            cross_result,

        "overall_verdict":
            overall_result
    }

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    json_path = os.path.join(
        OUTPUT_DIR,
        "critic_report_v2_1.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
            default=str
        )

    # --------------------------------------------------------
    # Summary CSV
    # --------------------------------------------------------

    summary_rows = []

    for result in hypothesis_results:

        summary_rows.append({

            "type": "hypothesis",

            "id": result["id"],

            "name": result["title"],

            "verdict": result["verdict"],

            "statistical_support":
                result["statistical_support"],

            "fdr_supported":
                result["fdr_supported"],

            "effect_size":
                result["effect_size"],

            "effect_class":
                result["effect_class"],

            "causal_language_risk":
                result["causal_language_risk"],

            "derived_variable_risk":
                result["derived_variable_risk"],

            "strengths":
                " | ".join(result["strengths"]),

            "weaknesses":
                " | ".join(result["weaknesses"]),

            "recommended_challenges":
                " | ".join(result["recommended_challenges"])
        })

    summary_rows.append({

        "type": "anomaly",

        "id": "A3",

        "name": "Anomaly Detection V3",

        "verdict":
            anomaly_result["verdict"],

        "statistical_support":
            None,

        "fdr_supported":
            None,

        "effect_size":
            None,

        "effect_class":
            None,

        "causal_language_risk":
            False,

        "derived_variable_risk":
            False,

        "strengths":
            " | ".join(
                anomaly_result["strengths"]
            ),

        "weaknesses":
            " | ".join(
                anomaly_result["weaknesses"]
            ),

        "recommended_challenges":
            " | ".join(
                anomaly_result["recommended_challenges"]
            )
    })

    summary_rows.append({

        "type": "root_cause",

        "id": "RC2",

        "name": "Root Cause V2",

        "verdict":
            root_result["verdict"],

        "statistical_support":
            None,

        "fdr_supported":
            None,

        "effect_size":
            None,

        "effect_class":
            None,

        "causal_language_risk":
            False,

        "derived_variable_risk":
            False,

        "strengths":
            " | ".join(
                root_result["strengths"]
            ),

        "weaknesses":
            " | ".join(
                root_result["weaknesses"]
            ),

        "recommended_challenges":
            " | ".join(
                root_result["recommended_challenges"]
            )
    })

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_path = os.path.join(
        OUTPUT_DIR,
        "critic_summary_v2_1.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # --------------------------------------------------------
    # Findings CSV
    # --------------------------------------------------------

    finding_rows = []

    for result in hypothesis_results:

        for item in result["strengths"]:

            finding_rows.append({

                "type": "hypothesis",

                "id": result["id"],

                "name": result["title"],

                "category": "STRENGTH",

                "finding": item,

                "verdict": result["verdict"]
            })

        for item in result["weaknesses"]:

            finding_rows.append({

                "type": "hypothesis",

                "id": result["id"],

                "name": result["title"],

                "category": "WEAKNESS",

                "finding": item,

                "verdict": result["verdict"]
            })

        for item in result["recommended_challenges"]:

            finding_rows.append({

                "type": "hypothesis",

                "id": result["id"],

                "name": result["title"],

                "category": "CHALLENGE",

                "finding": item,

                "verdict": result["verdict"]
            })

    for item in anomaly_result["strengths"]:

        finding_rows.append({

            "type": "anomaly",

            "id": "A3",

            "name": "Anomaly Detection V3",

            "category": "STRENGTH",

            "finding": item,

            "verdict":
                anomaly_result["verdict"]
        })

    for item in anomaly_result["weaknesses"]:

        finding_rows.append({

            "type": "anomaly",

            "id": "A3",

            "name": "Anomaly Detection V3",

            "category": "WEAKNESS",

            "finding": item,

            "verdict":
                anomaly_result["verdict"]
        })

    for item in anomaly_result["recommended_challenges"]:

        finding_rows.append({

            "type": "anomaly",

            "id": "A3",

            "name": "Anomaly Detection V3",

            "category": "CHALLENGE",

            "finding": item,

            "verdict":
                anomaly_result["verdict"]
        })

    for item in root_result["strengths"]:

        finding_rows.append({

            "type": "root_cause",

            "id": "RC2",

            "name": "Root Cause V2",

            "category": "STRENGTH",

            "finding": item,

            "verdict":
                root_result["verdict"]
        })

    for item in root_result["weaknesses"]:

        finding_rows.append({

            "type": "root_cause",

            "id": "RC2",

            "name": "Root Cause V2",

            "category": "WEAKNESS",

            "finding": item,

            "verdict":
                root_result["verdict"]
        })

    for item in root_result["recommended_challenges"]:

        finding_rows.append({

            "type": "root_cause",

            "id": "RC2",

            "name": "Root Cause V2",

            "category": "CHALLENGE",

            "finding": item,

            "verdict":
                root_result["verdict"]
        })

    for item in cross_result["challenges"]:

        finding_rows.append({

            "type": "cross_validation",

            "id": "CROSS",

            "name": "Cross-Finding Challenge",

            "category": "CHALLENGE",

            "finding": item,

            "verdict":
                overall_result["overall_verdict"]
        })

    for item in cross_result["potential_contradictions"]:

        finding_rows.append({

            "type": "cross_validation",

            "id": "CROSS",

            "name":
                item["finding"],

            "category": "CONTRADICTION",

            "finding":
                item["issue"],

            "verdict":
                overall_result["overall_verdict"]
        })

    findings_df = pd.DataFrame(
        finding_rows
    )

    findings_path = os.path.join(
        OUTPUT_DIR,
        "critic_findings_v2_1.csv"
    )

    findings_df.to_csv(
        findings_path,
        index=False
    )

    # --------------------------------------------------------
    # Console output
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print(
        "                       V2 CRITIC RESULTS"
    )
    print("=" * 100)

    trusted = sum(
        x["verdict"] == "TRUST"
        for x in hypothesis_results
    )

    review = sum(
        x["verdict"] == "REVIEW"
        for x in hypothesis_results
    )

    print(
        f"\nHypotheses reviewed: {len(hypothesis_results)}"
    )

    print(
        f"Hypotheses TRUST: {trusted}"
    )

    print(
        f"Hypotheses REVIEW: {review}"
    )

    print(
        "\nHypothesis evidence:"
    )

    for result in hypothesis_results:

        print(
            f"  {result['id']} | "
            f"{result['verdict']} | "
            f"FDR={result['fdr_supported']} | "
            f"Effect={result['effect_size']} | "
            f"Class={result['effect_class']}"
        )

    print(
        f"\nAnomaly V3 verdict: "
        f"{anomaly_result['verdict']}"
    )

    print(
        f"Root Cause V2 verdict: "
        f"{root_result['verdict']}"
    )

    print(
        f"\nOVERALL ADIS CRITIC VERDICT: "
        f"{overall_result['overall_verdict']}"
    )

    print(
        "\nCross-finding challenges:"
    )

    for challenge in cross_result["challenges"]:

        print(
            f"  - {challenge}"
        )

    print(
        "\nPotential contradictions:"
    )

    if cross_result["potential_contradictions"]:

        for item in cross_result[
            "potential_contradictions"
        ]:

            print(
                f"  - {item['finding']}: "
                f"{item['issue']}"
            )

    else:

        print(
            "  None detected."
        )

    # --------------------------------------------------------
    # Output files
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print(
        "                         OUTPUT FILES"
    )
    print("=" * 100)

    print(
        "\nCritic V2.1 JSON:"
    )

    print(json_path)

    print(
        "\nCritic V2.1 summary:"
    )

    print(summary_path)

    print(
        "\nCritic V2.1 findings:"
    )

    print(findings_path)

    print("\n" + "=" * 100)
    print(
        "              ADIS AI CRITIC ENGINE V2.1: READY"
    )
    print("=" * 100)


if __name__ == "__main__":
    main()