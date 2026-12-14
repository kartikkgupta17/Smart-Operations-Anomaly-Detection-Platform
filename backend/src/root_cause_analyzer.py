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

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "root_cause_analysis.csv"
)

def load_data():

    if not TRANSACTIONS_FILE.exists():
        raise FileNotFoundError(
            "Cleaned transactions not found. "
            "Run data_processor.py first."
        )
        
    if not ANOMALIES_FILE.exists():
        raise FileNotFoundError(
            "Anomaly results not found. "
            "Run anomaly_detector.py first."
        )

    transactions = pd.read_csv(TRANSACTIONS_FILE)
    anomalies = pd.read_csv(ANOMALIES_FILE)

    required_columns = [
        "transaction_id",
        "status",
        "gateway",
        "region",
        "payment_method",
    ]

    for column in required_columns:
        if column not in transactions.columns:
            raise ValueError(
                f"Missing column in transactions: {column}"
            )

        if column not in anomalies.columns:
            raise ValueError(
                f"Missing column in anomalies: {column}"
            )

    if "is_anomaly" not in anomalies.columns:
        raise ValueError(
            "Missing is_anomaly column in anomalies dataset."
        )

    return transactions, anomalies


def analyze_dimension(transactions, anomalies, dimension):

    overall_failure_rate = (
        transactions["status"].eq("failed").mean() * 100
    )

    # Calculate total and failed transactions
    group_stats = (
        transactions.groupby(dimension)
        .agg(
            total_transactions=("transaction_id", "count"),
            failed_transactions=(
                "status",
                lambda values: values.eq("failed").sum()
            ),
        )
        .reset_index()
    )

    # Calculate failure rate for each group
    group_stats["failure_rate_percent"] = (
        group_stats["failed_transactions"]
        / group_stats["total_transactions"]
        * 100
    )

    # Count anomalies in each group
    anomaly_counts = (
        anomalies.groupby(dimension)
        .size()
        .reset_index(name="anomaly_count")
    )

    # Combine group statistics with anomaly counts
    result = group_stats.merge(
        anomaly_counts,
        on=dimension,
        how="inner"
    )

    result["overall_failure_rate_percent"] = (
        overall_failure_rate
    )

    result["failure_rate_difference"] = (
        result["failure_rate_percent"]
        - overall_failure_rate
    )

    # Identify probable contributing factors
    result["finding"] = result.apply(
        lambda row: (
            "Higher failure rate - investigate this group"
            if (
                row["total_transactions"] >= 5
                and row["failure_rate_difference"] >= 5
            )
            else "No strong failure-rate evidence"
        ),
        axis=1
    )

    result.insert(0, "dimension", dimension)

    return result


def perform_root_cause_analysis(transactions, anomalies):

    transactions = transactions.copy()
    anomalies = anomalies.copy()

    for df in [transactions, anomalies]:
        df["status"] = (
            df["status"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        for column in ["gateway", "region", "payment_method"]:
            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
            )

    anomaly_mask = (
        anomalies["is_anomaly"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("true")
    )

    anomalies = anomalies.loc[anomaly_mask].copy()

    dimensions = [
        "gateway",
        "region",
        "payment_method",
    ]

    reports = []

    for dimension in dimensions:

        valid_transactions = transactions.dropna(
            subset=[dimension]
        )

        valid_anomalies = anomalies.dropna(
            subset=[dimension]
        )

        if valid_anomalies.empty:
            continue

        report = analyze_dimension(
            valid_transactions,
            valid_anomalies,
            dimension
        )

        reports.append(report)

    if not reports:
        return pd.DataFrame()

    final_report = pd.concat(
        reports,
        ignore_index=True
    )

    final_report = final_report.sort_values(
        by="failure_rate_difference",
        ascending=False
    )

    return final_report.round(2)


def save_results(df):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nRoot Cause Analysis saved!")
    print("Output path:", OUTPUT_FILE)


def main():

    transactions, anomalies = load_data()

    print("\n--- Root Cause Analysis ---")

    report = perform_root_cause_analysis(
        transactions,
        anomalies
    )

    if report.empty:
        print("No anomalies available for analysis.")
    else:
        print("\n--- RCA Results ---")
        print(report.to_string(index=False))

        save_results(report)


if __name__ == "__main__":
    main()
