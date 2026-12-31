from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# ============================================================
# ADIS LEVEL 2
# INDEPENDENT-EVIDENCE ANOMALY DETECTION ENGINE
# VERSION 3.0
# ============================================================

BASE_DIR = Path(
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
)

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "featured_dataset.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "anomalies"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

JSON_PATH = OUTPUT_DIR / "anomaly_report_v3.json"
SUMMARY_PATH = OUTPUT_DIR / "anomaly_summary_v3.csv"
RECORDS_PATH = OUTPUT_DIR / "anomaly_records_v3.csv"
FLAGS_PATH = OUTPUT_DIR / "statistical_flags_v3.csv"
SELLER_PATH = OUTPUT_DIR / "seller_anomaly_summary_v3.csv"
ORDER_PATH = OUTPUT_DIR / "order_anomaly_summary_v3.csv"


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

ROBUST_Z_THRESHOLD = 4.0
EXTREME_Z_THRESHOLD = 6.0

ISOLATION_CONTAMINATION = 0.01

# Confirmed anomaly requires evidence from at least
# TWO DIFFERENT signal families.
MIN_INDEPENDENT_FAMILIES = 2


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def robust_z_scores(series):

    values = pd.to_numeric(
        series,
        errors="coerce"
    )

    median = values.median()

    clean_values = values.dropna()

    if len(clean_values) == 0:
        return pd.Series(
            0.0,
            index=series.index
        )

    mad = np.median(
        np.abs(
            clean_values - median
        )
    )

    if mad == 0 or pd.isna(mad):

        return pd.Series(
            0.0,
            index=series.index
        )

    return (
        0.6745
        * (values - median)
        / mad
    )


def append_reason(
    current,
    reason
):

    if not current:
        return reason

    existing = str(current).split(";")

    if reason in existing:
        return current

    return current + ";" + reason


def severity_from_evidence(
    family_count,
    extreme_family_count,
    isolation_flag,
    business_flag,
    max_robust_z
):

    if (
        family_count >= 4
        or extreme_family_count >= 2
        or (
            family_count >= 3
            and max_robust_z >= 8
        )
    ):
        return "EXTREME"

    if (
        family_count >= 3
        or (
            family_count >= 2
            and (
                isolation_flag
                or business_flag
                or max_robust_z >= 6
            )
        )
    ):
        return "HIGH"

    if family_count >= 2:
        return "MODERATE"

    return "LOW"


# ============================================================
# HEADER
# ============================================================

print("=" * 100)
print(
    "        ADIS INDEPENDENT-EVIDENCE ANOMALY DETECTION ENGINE"
)
print(
    "                              VERSION 3.0"
)
print("=" * 100)

print()
print("Loading featured dataset...")

df = pd.read_csv(
    DATA_PATH
)

print(
    f"Dataset loaded: "
    f"{len(df):,} rows x "
    f"{len(df.columns)} columns"
)

print()


# ============================================================
# SIGNAL FAMILY ARCHITECTURE
# ============================================================

print("Signal-family architecture:")
print()
print("  FAMILY 1 -> VALUE")
print("      price")
print("      total_item_value")
print()
print("  FAMILY 2 -> FREIGHT")
print("      freight_value")
print("      freight_percentage")
print("      freight_to_price_ratio")
print()
print("  FAMILY 3 -> MULTIVARIATE")
print("      Isolation Forest")
print()
print("  FAMILY 4 -> BUSINESS RULES")
print("      freight burden")
print("      freight > price")
print("      extreme transaction value")
print()


# ============================================================
# INITIALIZE SIGNAL TABLE
# ============================================================

signals = pd.DataFrame(
    index=df.index
)

signals["value_flag"] = False
signals["value_extreme"] = False

signals["freight_flag"] = False
signals["freight_extreme"] = False

signals["isolation_flag"] = False

signals["business_flag"] = False

signals["business_rule_count"] = 0

signals["independent_family_count"] = 0

signals["extreme_family_count"] = 0

signals["max_robust_z"] = 0.0

signals["anomaly_reasons"] = ""


# ============================================================
# VARIABLE RESULTS
# ============================================================

variable_results = []


# ============================================================
# FAMILY 1 — VALUE ANOMALIES
# ============================================================

print(
    "Running FAMILY 1: VALUE signals..."
)

value_variables = [
    variable
    for variable in [
        "price",
        "total_item_value",
    ]
    if variable in df.columns
]


value_masks = []


for variable in value_variables:

    values = pd.to_numeric(
        df[variable],
        errors="coerce"
    )

    z_scores = robust_z_scores(
        values
    )

    robust_mask = (
        z_scores.abs()
        >= ROBUST_Z_THRESHOLD
    )

    extreme_mask = (
        z_scores.abs()
        >= EXTREME_Z_THRESHOLD
    )

    value_masks.append(
        robust_mask
    )

    signals.loc[
        robust_mask,
        "value_flag"
    ] = True

    signals.loc[
        extreme_mask,
        "value_extreme"
    ] = True

    signals.loc[
        robust_mask,
        "max_robust_z"
    ] = np.maximum(
        signals.loc[
            robust_mask,
            "max_robust_z"
        ],
        z_scores.loc[
            robust_mask
        ].abs()
    )

    for index in z_scores.index[
        robust_mask
    ]:

        if abs(
            z_scores.loc[index]
        ) >= EXTREME_Z_THRESHOLD:

            reason = (
                f"{variable}_extreme"
            )

        else:

            reason = (
                f"{variable}_robust"
            )

        signals.loc[
            index,
            "anomaly_reasons"
        ] = append_reason(
            signals.loc[
                index,
                "anomaly_reasons"
            ],
            reason
        )

    valid_count = int(
        values.notna().sum()
    )

    flagged_count = int(
        robust_mask.sum()
    )

    extreme_count = int(
        extreme_mask.sum()
    )

    variable_results.append(
        {
            "signal_family": "VALUE",
            "variable": variable,
            "method": "Robust Z-score",
            "flagged_records": flagged_count,
            "extreme_records": extreme_count,
            "flag_rate_percentage": round(
                flagged_count
                / valid_count
                * 100,
                4
            )
            if valid_count > 0
            else 0,
        }
    )


# ============================================================
# FAMILY 2 — FREIGHT ANOMALIES
# ============================================================

print(
    "Running FAMILY 2: FREIGHT signals..."
)

freight_variables = [
    variable
    for variable in [
        "freight_value",
        "freight_percentage",
        "freight_to_price_ratio",
    ]
    if variable in df.columns
]


for variable in freight_variables:

    values = pd.to_numeric(
        df[variable],
        errors="coerce"
    )

    z_scores = robust_z_scores(
        values
    )

    robust_mask = (
        z_scores.abs()
        >= ROBUST_Z_THRESHOLD
    )

    extreme_mask = (
        z_scores.abs()
        >= EXTREME_Z_THRESHOLD
    )

    signals.loc[
        robust_mask,
        "freight_flag"
    ] = True

    signals.loc[
        extreme_mask,
        "freight_extreme"
    ] = True

    signals.loc[
        robust_mask,
        "max_robust_z"
    ] = np.maximum(
        signals.loc[
            robust_mask,
            "max_robust_z"
        ],
        z_scores.loc[
            robust_mask
        ].abs()
    )

    for index in z_scores.index[
        robust_mask
    ]:

        if abs(
            z_scores.loc[index]
        ) >= EXTREME_Z_THRESHOLD:

            reason = (
                f"{variable}_extreme"
            )

        else:

            reason = (
                f"{variable}_robust"
            )

        signals.loc[
            index,
            "anomaly_reasons"
        ] = append_reason(
            signals.loc[
                index,
                "anomaly_reasons"
            ],
            reason
        )

    valid_count = int(
        values.notna().sum()
    )

    flagged_count = int(
        robust_mask.sum()
    )

    extreme_count = int(
        extreme_mask.sum()
    )

    variable_results.append(
        {
            "signal_family": "FREIGHT",
            "variable": variable,
            "method": "Robust Z-score",
            "flagged_records": flagged_count,
            "extreme_records": extreme_count,
            "flag_rate_percentage": round(
                flagged_count
                / valid_count
                * 100,
                4
            )
            if valid_count > 0
            else 0,
        }
    )


# ============================================================
# FAMILY 3 — MULTIVARIATE ISOLATION FOREST
# ============================================================

print(
    "Running FAMILY 3: Isolation Forest..."
)

model_variables = [
    variable
    for variable in [
        "price",
        "freight_value",
    ]
    if variable in df.columns
]


if len(model_variables) >= 2:

    model_data = df[
        model_variables
    ].apply(
        pd.to_numeric,
        errors="coerce"
    )

    model_data = model_data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    model_data = model_data.fillna(
        model_data.median()
    )

    # Log transformation reduces the influence
    # of highly skewed transaction values.
    model_data_log = np.log1p(
        model_data.clip(
            lower=0
        )
    )

    isolation_model = IsolationForest(
        n_estimators=250,
        contamination=ISOLATION_CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    predictions = isolation_model.fit_predict(
        model_data_log
    )

    isolation_scores = (
        -isolation_model.score_samples(
            model_data_log
        )
    )

    isolation_mask = (
        predictions == -1
    )

    isolation_count = int(
        isolation_mask.sum()
    )

    print(
        f"Isolation Forest candidates: "
        f"{isolation_count:,}"
    )

    signals.loc[
        isolation_mask,
        "isolation_flag"
    ] = True

    for index in df.index[
        isolation_mask
    ]:

        signals.loc[
            index,
            "anomaly_reasons"
        ] = append_reason(
            signals.loc[
                index,
                "anomaly_reasons"
            ],
            "multivariate_isolation_forest"
        )

else:

    isolation_count = 0

    print(
        "Isolation Forest skipped: "
        "insufficient model variables."
    )


# ============================================================
# FAMILY 4 — BUSINESS RULES
# ============================================================

print(
    "Running FAMILY 4: BUSINESS RULES..."
)


# ------------------------------------------------------------
# Rule 1 — Freight burden > 75%
# ------------------------------------------------------------

if "freight_percentage" in df.columns:

    mask = (
        pd.to_numeric(
            df["freight_percentage"],
            errors="coerce"
        )
        > 75
    )

    signals.loc[
        mask,
        "business_flag"
    ] = True

    signals.loc[
        mask,
        "business_rule_count"
    ] += 1

    for index in df.index[
        mask
    ]:

        signals.loc[
            index,
            "anomaly_reasons"
        ] = append_reason(
            signals.loc[
                index,
                "anomaly_reasons"
            ],
            "extreme_freight_burden"
        )


# ------------------------------------------------------------
# Rule 2 — Freight > 2x price
# ------------------------------------------------------------

if "freight_to_price_ratio" in df.columns:

    mask = (
        pd.to_numeric(
            df[
                "freight_to_price_ratio"
            ],
            errors="coerce"
        )
        > 2
    )

    signals.loc[
        mask,
        "business_flag"
    ] = True

    signals.loc[
        mask,
        "business_rule_count"
    ] += 1

    for index in df.index[
        mask
    ]:

        signals.loc[
            index,
            "anomaly_reasons"
        ] = append_reason(
            signals.loc[
                index,
                "anomaly_reasons"
            ],
            "freight_exceeds_price"
        )


# ------------------------------------------------------------
# Rule 3 — Top 0.5% transaction value
# ------------------------------------------------------------

if "total_item_value" in df.columns:

    threshold = df[
        "total_item_value"
    ].quantile(
        0.995
    )

    mask = (
        pd.to_numeric(
            df[
                "total_item_value"
            ],
            errors="coerce"
        )
        > threshold
    )

    signals.loc[
        mask,
        "business_flag"
    ] = True

    signals.loc[
        mask,
        "business_rule_count"
    ] += 1

    for index in df.index[
        mask
    ]:

        signals.loc[
            index,
            "anomaly_reasons"
        ] = append_reason(
            signals.loc[
                index,
                "anomaly_reasons"
            ],
            "extreme_transaction_value"
        )


# ============================================================
# INDEPENDENT EVIDENCE AGGREGATION
# ============================================================

print(
    "Aggregating independent evidence..."
)


for index in df.index:

    family_count = 0

    extreme_family_count = 0

    # --------------------------------------------------------
    # VALUE FAMILY
    # --------------------------------------------------------

    if signals.loc[
        index,
        "value_flag"
    ]:

        family_count += 1

    if signals.loc[
        index,
        "value_extreme"
    ]:

        extreme_family_count += 1

    # --------------------------------------------------------
    # FREIGHT FAMILY
    # --------------------------------------------------------

    if signals.loc[
        index,
        "freight_flag"
    ]:

        family_count += 1

    if signals.loc[
        index,
        "freight_extreme"
    ]:

        extreme_family_count += 1

    # --------------------------------------------------------
    # ISOLATION FAMILY
    # --------------------------------------------------------

    if signals.loc[
        index,
        "isolation_flag"
    ]:

        family_count += 1

    # --------------------------------------------------------
    # BUSINESS FAMILY
    # --------------------------------------------------------

    if signals.loc[
        index,
        "business_flag"
    ]:

        family_count += 1

    signals.loc[
        index,
        "independent_family_count"
    ] = family_count

    signals.loc[
        index,
        "extreme_family_count"
    ] = extreme_family_count


# ============================================================
# CONFIRMED ANOMALY
# ============================================================

signals["confirmed_anomaly"] = (
    signals[
        "independent_family_count"
    ]
    >= MIN_INDEPENDENT_FAMILIES
)


# ============================================================
# SEVERITY
# ============================================================

signals["severity"] = "NONE"


for index in signals.index:

    if not signals.loc[
        index,
        "confirmed_anomaly"
    ]:

        continue

    signals.loc[
        index,
        "severity"
    ] = severity_from_evidence(

        family_count=int(
            signals.loc[
                index,
                "independent_family_count"
            ]
        ),

        extreme_family_count=int(
            signals.loc[
                index,
                "extreme_family_count"
            ]
        ),

        isolation_flag=bool(
            signals.loc[
                index,
                "isolation_flag"
            ]
        ),

        business_flag=bool(
            signals.loc[
                index,
                "business_flag"
            ]
        ),

        max_robust_z=float(
            signals.loc[
                index,
                "max_robust_z"
            ]
        ),
    )


# ============================================================
# STATISTICAL FLAG OUTPUT
# ============================================================

flag_columns = [
    column
    for column in [
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "price",
        "freight_value",
        "freight_percentage",
        "total_item_value",
        "freight_to_price_ratio",
    ]
    if column in df.columns
]


statistical_flags = df[
    flag_columns
].copy()


statistical_flags[
    "value_flag"
] = signals[
    "value_flag"
]

statistical_flags[
    "freight_flag"
] = signals[
    "freight_flag"
]

statistical_flags[
    "isolation_flag"
] = signals[
    "isolation_flag"
]

statistical_flags[
    "business_flag"
] = signals[
    "business_flag"
]

statistical_flags[
    "business_rule_count"
] = signals[
    "business_rule_count"
]

statistical_flags[
    "independent_family_count"
] = signals[
    "independent_family_count"
]

statistical_flags[
    "extreme_family_count"
] = signals[
    "extreme_family_count"
]

statistical_flags[
    "max_robust_z"
] = signals[
    "max_robust_z"
]

statistical_flags[
    "confirmed_anomaly"
] = signals[
    "confirmed_anomaly"
]

statistical_flags[
    "severity"
] = signals[
    "severity"
]

statistical_flags[
    "anomaly_reasons"
] = signals[
    "anomaly_reasons"
]


# ============================================================
# CONFIRMED TRANSACTION ANOMALIES
# ============================================================

confirmed_mask = (
    signals[
        "confirmed_anomaly"
    ]
)

anomaly_records = (
    statistical_flags.loc[
        confirmed_mask
    ]
    .copy()
)


anomaly_records = (
    anomaly_records
    .sort_values(
        [
            "independent_family_count",
            "extreme_family_count",
            "max_robust_z",
        ],
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# ORDER-LEVEL ANALYSIS
# ============================================================

print(
    "Running order-level anomaly analysis..."
)


order_anomaly_summary = pd.DataFrame()


if "order_id" in df.columns:

    order_group = df.groupby(
        "order_id"
    )

    order_summary = order_group.agg(
        item_count=(
            "order_item_id",
            "count"
        ),
        total_order_value=(
            "total_item_value",
            "sum"
        ),
        total_freight=(
            "freight_value",
            "sum"
        ),
        average_price=(
            "price",
            "mean"
        ),
    ).reset_index()

    order_value_z = robust_z_scores(
        order_summary[
            "total_order_value"
        ]
    )

    order_count_z = robust_z_scores(
        order_summary[
            "item_count"
        ]
    )

    order_summary[
        "value_robust_z"
    ] = order_value_z

    order_summary[
        "item_count_robust_z"
    ] = order_count_z

    order_summary[
        "unusual_order"
    ] = (
        order_value_z.abs()
        >= EXTREME_Z_THRESHOLD
    ) | (
        order_count_z.abs()
        >= EXTREME_Z_THRESHOLD
    )

    order_anomaly_summary = (
        order_summary[
            order_summary[
                "unusual_order"
            ]
        ]
        .sort_values(
            "total_order_value",
            ascending=False
        )
    )

    order_summary.to_csv(
        ORDER_PATH,
        index=False,
        encoding="utf-8"
    )


# ============================================================
# SELLER-LEVEL ANALYSIS
# ============================================================

print(
    "Running seller-level anomaly analysis..."
)


seller_anomaly_summary = pd.DataFrame()


if "seller_id" in df.columns:

    seller_group = df.groupby(
        "seller_id"
    )

    seller_summary = seller_group.agg(
        transaction_count=(
            "order_item_id",
            "count"
        ),
        total_value=(
            "total_item_value",
            "sum"
        ),
        average_price=(
            "price",
            "mean"
        ),
        average_freight=(
            "freight_value",
            "mean"
        ),
    ).reset_index()

    seller_volume_z = robust_z_scores(
        seller_summary[
            "transaction_count"
        ]
    )

    seller_value_z = robust_z_scores(
        seller_summary[
            "total_value"
        ]
    )

    seller_summary[
        "volume_robust_z"
    ] = seller_volume_z

    seller_summary[
        "value_robust_z"
    ] = seller_value_z

    seller_summary[
        "unusual_seller"
    ] = (
        seller_volume_z.abs()
        >= EXTREME_Z_THRESHOLD
    ) | (
        seller_value_z.abs()
        >= EXTREME_Z_THRESHOLD
    )

    seller_anomaly_summary = (
        seller_summary[
            seller_summary[
                "unusual_seller"
            ]
        ]
        .sort_values(
            "total_value",
            ascending=False
        )
    )

    seller_summary.to_csv(
        SELLER_PATH,
        index=False,
        encoding="utf-8"
    )


# ============================================================
# OVERALL SUMMARY
# ============================================================

total_rows = len(df)

statistical_flag_count = int(
    (
        signals[
            "value_flag"
        ]
        |
        signals[
            "freight_flag"
        ]
        |
        signals[
            "isolation_flag"
        ]
        |
        signals[
            "business_flag"
        ]
    ).sum()
)

confirmed_anomaly_count = int(
    confirmed_mask.sum()
)

anomaly_rate = (
    confirmed_anomaly_count
    / total_rows
    * 100
    if total_rows > 0
    else 0
)


severity_distribution = (
    anomaly_records[
        "severity"
    ]
    .value_counts()
    .to_dict()
    if not anomaly_records.empty
    else {}
)


# ============================================================
# FAMILY COUNTS
# ============================================================

family_counts = {

    "value_family": int(
        signals[
            "value_flag"
        ].sum()
    ),

    "freight_family": int(
        signals[
            "freight_flag"
        ].sum()
    ),

    "isolation_family": int(
        signals[
            "isolation_flag"
        ].sum()
    ),

    "business_family": int(
        signals[
            "business_flag"
        ].sum()
    ),

}


# ============================================================
# REASON COUNTS
# ============================================================

reason_counts = {}


for reasons in signals[
    "anomaly_reasons"
]:

    if not reasons:
        continue

    for reason in str(
        reasons
    ).split(";"):

        if reason:

            reason_counts[
                reason
            ] = (
                reason_counts.get(
                    reason,
                    0
                )
                + 1
            )


# ============================================================
# EVIDENCE DISTRIBUTION
# ============================================================

evidence_distribution = (
    signals[
        signals[
            "confirmed_anomaly"
        ]
    ][
        "independent_family_count"
    ]
    .value_counts()
    .sort_index()
    .to_dict()
)


# ============================================================
# SELLER SUMMARY
# ============================================================

seller_total = (
    len(seller_summary)
    if "seller_summary" in locals()
    else 0
)

unusual_seller_count = (
    int(
        seller_summary[
            "unusual_seller"
        ].sum()
    )
    if "seller_summary" in locals()
    else 0
)

unusual_seller_rate = (
    unusual_seller_count
    / seller_total
    * 100
    if seller_total > 0
    else 0
)


# ============================================================
# ORDER SUMMARY
# ============================================================

order_total = (
    len(order_summary)
    if "order_summary" in locals()
    else 0
)

unusual_order_count = (
    int(
        order_summary[
            "unusual_order"
        ].sum()
    )
    if "order_summary" in locals()
    else 0
)

unusual_order_rate = (
    unusual_order_count
    / order_total
    * 100
    if order_total > 0
    else 0
)


# ============================================================
# SAVE STATISTICAL FLAGS
# ============================================================

statistical_flags.to_csv(
    FLAGS_PATH,
    index=False,
    encoding="utf-8"
)


# ============================================================
# SAVE CONFIRMED ANOMALIES
# ============================================================

anomaly_records.to_csv(
    RECORDS_PATH,
    index=False,
    encoding="utf-8"
)


# ============================================================
# SUMMARY CSV
# ============================================================

summary_rows = []


for result in variable_results:

    summary_rows.append(
        {
            "signal_family":
                result[
                    "signal_family"
                ],

            "variable":
                result[
                    "variable"
                ],

            "method":
                result[
                    "method"
                ],

            "flagged_records":
                result[
                    "flagged_records"
                ],

            "extreme_records":
                result[
                    "extreme_records"
                ],

            "flag_rate_percentage":
                result[
                    "flag_rate_percentage"
                ],
        }
    )


summary_rows.extend(

    [

        {
            "signal_family":
                "MULTIVARIATE",

            "variable":
                "Isolation Forest",

            "method":
                "Isolation Forest",

            "flagged_records":
                isolation_count,

            "extreme_records":
                None,

            "flag_rate_percentage":
                round(
                    isolation_count
                    / total_rows
                    * 100,
                    4
                ),
        },

        {
            "signal_family":
                "OVERALL",

            "variable":
                "Confirmed anomalies",

            "method":
                "Independent evidence",

            "flagged_records":
                confirmed_anomaly_count,

            "extreme_records":
                severity_distribution.get(
                    "EXTREME",
                    0
                ),

            "flag_rate_percentage":
                round(
                    anomaly_rate,
                    4
                ),
        },

    ]

)


pd.DataFrame(
    summary_rows
).to_csv(
    SUMMARY_PATH,
    index=False,
    encoding="utf-8"
)


# ============================================================
# BUSINESS FINDINGS
# ============================================================

business_findings = []


if confirmed_anomaly_count > 0:

    business_findings.append(
        {
            "finding":
                "Transactions supported by multiple "
                "independent anomaly families were "
                "identified for investigation.",

            "confirmed_anomalies":
                confirmed_anomaly_count,

            "anomaly_rate_percentage":
                round(
                    anomaly_rate,
                    4
                ),

            "interpretation":
                "A confirmed anomaly is an observation "
                "with evidence from at least two "
                "independent signal families. "
                "It is not automatically an error."
        }
    )


if unusual_seller_count > 0:

    business_findings.append(
        {
            "finding":
                "Seller-level analysis identified "
                "unusual seller activity patterns.",

            "unusual_sellers":
                unusual_seller_count,

            "seller_rate_percentage":
                round(
                    unusual_seller_rate,
                    4
                ),

            "interpretation":
                "Seller-level anomalies are analyzed "
                "separately and are not counted as "
                "transaction anomalies."
        }
    )


if unusual_order_count > 0:

    business_findings.append(
        {
            "finding":
                "Order-level analysis identified "
                "unusual order patterns.",

            "unusual_orders":
                unusual_order_count,

            "order_rate_percentage":
                round(
                    unusual_order_rate,
                    4
                ),

            "interpretation":
                "Order-level signals are evaluated "
                "independently from transaction-level "
                "anomalies."
        }
    )


# ============================================================
# TOP ANOMALIES
# ============================================================

top_anomalies = (
    anomaly_records
    .head(25)
    .replace(
        {
            np.nan: None
        }
    )
    .to_dict(
        orient="records"
    )
)


# ============================================================
# JSON REPORT
# ============================================================

report = {

    "engine":
        "ADIS Independent-Evidence "
        "Anomaly Detection Engine",

    "version":
        "3.0",

    "dataset":
        str(DATA_PATH),

    "dataset_rows":
        int(total_rows),

    "architecture":
        {
            "value_family":
                [
                    "price",
                    "total_item_value",
                ],

            "freight_family":
                [
                    "freight_value",
                    "freight_percentage",
                    "freight_to_price_ratio",
                ],

            "multivariate_family":
                [
                    "Isolation Forest"
                ],

            "business_family":
                [
                    "extreme_freight_burden",
                    "freight_exceeds_price",
                    "extreme_transaction_value",
                ],
        },

    "configuration":
        {
            "robust_z_threshold":
                ROBUST_Z_THRESHOLD,

            "extreme_z_threshold":
                EXTREME_Z_THRESHOLD,

            "isolation_contamination":
                ISOLATION_CONTAMINATION,

            "minimum_independent_families":
                MIN_INDEPENDENT_FAMILIES,

            "random_state":
                RANDOM_STATE,
        },

    "summary":
        {
            "total_records":
                int(total_rows),

            "statistical_flag_records":
                statistical_flag_count,

            "confirmed_anomaly_records":
                confirmed_anomaly_count,

            "confirmed_anomaly_rate_percentage":
                round(
                    anomaly_rate,
                    4
                ),

            "severity_distribution":
                severity_distribution,

            "evidence_distribution":
                {
                    str(k): int(v)
                    for k, v
                    in evidence_distribution.items()
                },

            "signal_family_counts":
                family_counts,

            "reason_counts":
                reason_counts,
        },

    "seller_analysis":
        {
            "total_sellers":
                seller_total,

            "unusual_sellers":
                unusual_seller_count,

            "unusual_seller_rate_percentage":
                round(
                    unusual_seller_rate,
                    4
                ),
        },

    "order_analysis":
        {
            "total_orders":
                order_total,

            "unusual_orders":
                unusual_order_count,

            "unusual_order_rate_percentage":
                round(
                    unusual_order_rate,
                    4
                ),
        },

    "variable_analysis":
        variable_results,

    "business_findings":
        business_findings,

    "top_anomalies":
        top_anomalies,

}


# ============================================================
# SAVE JSON
# ============================================================

with open(
    JSON_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# FINAL CONSOLE OUTPUT
# ============================================================

print()
print("=" * 100)
print(
    "                    V3 ANOMALY RESULTS"
)
print("=" * 100)

print()

print(
    f"Total records: "
    f"{total_rows:,}"
)

print(
    f"Statistical flag records: "
    f"{statistical_flag_count:,}"
)

print(
    f"Confirmed anomalies: "
    f"{confirmed_anomaly_count:,}"
)

print(
    f"Confirmed anomaly rate: "
    f"{anomaly_rate:.2f}%"
)

print()

print(
    "Independent signal-family counts:"
)

print(
    f"  VALUE: "
    f"{family_counts['value_family']:,}"
)

print(
    f"  FREIGHT: "
    f"{family_counts['freight_family']:,}"
)

print(
    f"  ISOLATION FOREST: "
    f"{family_counts['isolation_family']:,}"
)

print(
    f"  BUSINESS RULES: "
    f"{family_counts['business_family']:,}"
)

print()

print(
    "Evidence distribution among confirmed anomalies:"
)

for evidence_count in sorted(
    evidence_distribution
):

    print(
        f"  {evidence_count} independent families: "
        f"{evidence_distribution[evidence_count]:,}"
    )

print()

print(
    "Severity distribution:"
)

for severity in [
    "EXTREME",
    "HIGH",
    "MODERATE",
    "LOW",
]:

    print(
        f"  {severity}: "
        f"{severity_distribution.get(severity, 0):,}"
    )

print()

print(
    "Seller-level analysis:"
)

print(
    f"  Total sellers: "
    f"{seller_total:,}"
)

print(
    f"  Unusual sellers: "
    f"{unusual_seller_count:,}"
)

print(
    f"  Unusual seller rate: "
    f"{unusual_seller_rate:.2f}%"
)

print()

print(
    "Order-level analysis:"
)

print(
    f"  Total orders: "
    f"{order_total:,}"
)

print(
    f"  Unusual orders: "
    f"{unusual_order_count:,}"
)

print(
    f"  Unusual order rate: "
    f"{unusual_order_rate:.2f}%"
)

print()

print(
    "Top anomaly signals:"
)

for reason, count in sorted(
    reason_counts.items(),
    key=lambda x: x[1],
    reverse=True
)[:15]:

    print(
        f"  {reason}: "
        f"{count:,}"
    )

print()

print(
    "V3 JSON report:"
)

print(JSON_PATH)

print()

print(
    "V3 summary:"
)

print(SUMMARY_PATH)

print()

print(
    "V3 confirmed anomalies:"
)

print(RECORDS_PATH)

print()

print(
    "V3 statistical flags:"
)

print(FLAGS_PATH)

print()

print(
    "V3 seller analysis:"
)

print(SELLER_PATH)

print()

print(
    "V3 order analysis:"
)

print(ORDER_PATH)

print()

print("=" * 100)
print(
    "       ADIS V3 INDEPENDENT-EVIDENCE ENGINE: READY"
)
print("=" * 100)