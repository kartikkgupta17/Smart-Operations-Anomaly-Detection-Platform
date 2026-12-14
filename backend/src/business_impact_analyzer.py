from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

TRANSACTIONS_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "transactions_cleaned.csv"
)

ANOMALIES_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "transactions_anomalies.csv"
)


INCIDENTS_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "incidents.csv"
)

SUMMARY_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "business_impact_summary.csv"
)

GATEWAY_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "business_impact_by_gateway.csv"
)

# Load and validate datasets
def load_data():

    for file in [
        TRANSACTIONS_FILE,
        ANOMALIES_FILE,
        INCIDENTS_FILE,
    ]:
        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    transactions = pd.read_csv(TRANSACTIONS_FILE)
    anomalies = pd.read_csv(ANOMALIES_FILE)
    incidents = pd.read_csv(INCIDENTS_FILE)

    required_transaction_columns = [
        "transaction_id",
        "amount",
        "status",
        "gateway",
        "refund_amount",
    ]

    required_anomaly_columns = [
        "transaction_id",
        "amount",
        "is_anomaly",
        "gateway",
    ]

    required_incident_columns = [
        "incident_id",
        "transaction_id",
        "amount",
        "gateway",
        "severity",
    ]

    for column in required_transaction_columns:
        if column not in transactions.columns:
            raise ValueError(
                f"Missing transaction column: {column}"
            )

    for column in required_anomaly_columns:
        if column not in anomalies.columns:
            raise ValueError(
                f"Missing anomaly column: {column}"
            )

    for column in required_incident_columns:
        if column not in incidents.columns:
            raise ValueError(
                f"Missing incident column: {column}"
            )

    return transactions, anomalies, incidents


# Prepare and normalize data
def prepare_data(transactions, anomalies, incidents):

    transactions = transactions.copy()
    anomalies = anomalies.copy()
    incidents = incidents.copy()

    for df in [transactions, anomalies, incidents]:

        df["amount"] = pd.to_numeric(
            df["amount"], errors="coerce"
        )

        df["gateway"] = (
            df["gateway"]
            .astype("string")
            .str.strip()
        )

    transactions["status"] = (
        transactions["status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    transactions["refund_amount"] = pd.to_numeric(
        transactions["refund_amount"],
        errors="coerce"
    ).fillna(0)

    anomalies["is_anomaly"] = (
        anomalies["is_anomaly"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("true")
    )

    incidents["severity"] = (
        incidents["severity"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    return transactions, anomalies, incidents


# Calculate overall business impact
def calculate_business_impact(
    transactions,
    anomalies,
    incidents
):

    failed_transactions = transactions[
        transactions["status"] == "failed"
    ]

    total_transactions = len(transactions)

    failed_count = len(failed_transactions)

    total_transaction_value = transactions["amount"].sum()

    failed_transaction_value = (
        failed_transactions["amount"].sum()
    )

    total_refund_amount = (
        transactions["refund_amount"].sum()
    )

    anomaly_records = anomalies[
        anomalies["is_anomaly"]
    ]

    total_anomalies = len(anomaly_records)

    anomaly_transaction_value = (
        anomaly_records["amount"].sum()
    )

    total_incidents = len(incidents)

    severity_counts = (
        incidents["severity"].value_counts()
    )

    summary = pd.DataFrame([
        {
            "metric": "Total Transactions",
            "value": total_transactions,
        },
        {
            "metric": "Failed Transactions",
            "value": failed_count,
        },
        {
            "metric": "Failure Rate Percent",
            "value": (
                failed_count / total_transactions * 100
                if total_transactions else 0
            ),
        },
        {
            "metric": "Total Transaction Value",
            "value": total_transaction_value,
        },
        {
            "metric": "Failed Transaction Value",
            "value": failed_transaction_value,
        },
        {
            "metric": "Total Refund Amount",
            "value": total_refund_amount,
        },
        {
            "metric": "Total Anomalies",
            "value": total_anomalies,
        },
        {
            "metric": "Anomaly Transaction Value",
            "value": anomaly_transaction_value,
        },
        {
            "metric": "Total Incidents",
            "value": total_incidents,
        },
        {
            "metric": "High Severity Incidents",
            "value": severity_counts.get("High", 0),
        },
        {
            "metric": "Medium Severity Incidents",
            "value": severity_counts.get("Medium", 0),
        },
        {
            "metric": "Low Severity Incidents",
            "value": severity_counts.get("Low", 0),
        },
    ])

    return summary


# Calculate gateway-wise business impact
def calculate_gateway_impact(
    transactions,
    anomalies,
    incidents
):

    gateway_stats = (
        transactions.groupby("gateway")
        .agg(
            total_transactions=("transaction_id", "count"),

            failed_transactions=(
                "status",
                lambda values: values.eq("failed").sum()
            ),

            transaction_value=("amount", "sum"),

            failed_transaction_value=(
                "amount",
                lambda values: values[
                    transactions.loc[
                        values.index, "status"
                    ].eq("failed")
                ].sum()
            ),

            refund_amount=("refund_amount", "sum"),
        )
        .reset_index()
    )

    gateway_stats["failure_rate_percent"] = (
        gateway_stats["failed_transactions"]
        / gateway_stats["total_transactions"]
        * 100
    )

    anomaly_counts = (
        anomalies[anomalies["is_anomaly"]]
        .groupby("gateway")
        .agg(
            anomaly_count=("transaction_id", "count"),
            anomaly_transaction_value=("amount", "sum"),
        )
        .reset_index()
    )

    incident_counts = (
        incidents.groupby("gateway")
        .agg(
            incident_count=("incident_id", "count"),
            incident_amount=("amount", "sum"),
        )
        .reset_index()
    )

    result = gateway_stats.merge(
        anomaly_counts,
        on="gateway",
        how="left"
    )

    result = result.merge(
        incident_counts,
        on="gateway",
        how="left"
    )

    count_columns = [
        "anomaly_count",
        "incident_count",
    ]

    amount_columns = [
        "anomaly_transaction_value",
        "incident_amount",
    ]

    result[count_columns + amount_columns] = (
        result[count_columns + amount_columns].fillna(0)
    )

    return result.round(2)


# Save business impact reports
def save_results(summary, gateway_impact):

    SUMMARY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    gateway_impact.to_csv(
        GATEWAY_FILE,
        index=False
    )

    print("\nBusiness Impact Reports Saved!")

    print("Summary:", SUMMARY_FILE)
    print("Gateway Report:", GATEWAY_FILE)


# Main execution
def main():

    transactions, anomalies, incidents = load_data()

    transactions, anomalies, incidents = prepare_data(
        transactions,
        anomalies,
        incidents
    )

    summary = calculate_business_impact(
        transactions,
        anomalies,
        incidents
    )

    gateway_impact = calculate_gateway_impact(
        transactions,
        anomalies,
        incidents
    )

    print("\n--- Business Impact Summary ---")

    print(
        summary.to_string(index=False)
    )

    print("\n--- Gateway-wise Business Impact ---")

    print(
        gateway_impact.to_string(index=False)
    )

    save_results(summary, gateway_impact)


if __name__ == "__main__":
    main()
