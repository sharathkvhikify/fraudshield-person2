from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd


# Keep both CSV files directly inside the mini-project folder.
INPUT_FILE = Path("transactions.csv")
OUTPUT_FILE = Path("transactions_with_person2_features.csv")


REQUIRED_COLUMNS = {"step", "type", "amount", "nameOrig", "nameDest"}


def add_mad_features(df):
    """Compare each amount with earlier amounts of the same transaction type."""
    df["mad_score"] = 0.0
    df["amount_mad_flag"] = 0

    # Keep the latest 500 previous amounts for each transaction type.
    amount_history = defaultdict(lambda: deque(maxlen=500))

    for i, row in df.iterrows():
        amount = float(row["amount"])
        previous_amounts = amount_history[row["type"]]

        # Wait for at least 10 earlier transactions before calculating MAD.
        if len(previous_amounts) >= 10:
            values = np.asarray(previous_amounts, dtype=float)
            median = np.median(values)
            mad = np.median(np.abs(values - median))

            if mad > 0:
                score = 0.6745 * abs(amount - median) / mad
                df.at[i, "mad_score"] = min(float(score), 10000.0)
                df.at[i, "amount_mad_flag"] = int(score >= 3.5)
            elif amount != median:
                df.at[i, "mad_score"] = 10000.0
                df.at[i, "amount_mad_flag"] = 1

        # Add the current amount after scoring it.
        previous_amounts.append(amount)

    return df


def add_graph_features(df):
    """Calculate account-network features from earlier transactions only."""
    df["receiver_in_degree"] = 0
    df["receiver_unique_senders"] = 0
    df["pair_repeat_count"] = 0

    receiver_transaction_count = defaultdict(int)
    receiver_senders = defaultdict(set)
    sender_receiver_count = defaultdict(int)

    for i, row in df.iterrows():
        sender = row["nameOrig"]
        receiver = row["nameDest"]
        pair = (sender, receiver)

        # Record historical features before adding this transaction.
        df.at[i, "receiver_in_degree"] = receiver_transaction_count[receiver]
        df.at[i, "receiver_unique_senders"] = len(receiver_senders[receiver])
        df.at[i, "pair_repeat_count"] = sender_receiver_count[pair]

        # Update history for use by later transactions.
        receiver_transaction_count[receiver] += 1
        receiver_senders[receiver].add(sender)
        sender_receiver_count[pair] += 1

    return df


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {INPUT_FILE}. Put transactions.csv next to this script."
        )

    print("Reading transactions.csv...")
    df = pd.read_csv(INPUT_FILE)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"CSV is missing required columns: {sorted(missing_columns)}"
        )

    # Keep transactions chronological; retain original order for equal steps.
    df["_original_order"] = np.arange(len(df))
    df = df.sort_values(
        ["step", "_original_order"], kind="stable"
    ).reset_index(drop=True)

    print(f"Processing {len(df):,} transactions...")
    df = add_mad_features(df)
    df = add_graph_features(df)

    df.drop(columns=["_original_order"], inplace=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Done. Output saved as: {OUTPUT_FILE}")
    print(
        "Added: mad_score, amount_mad_flag, receiver_in_degree, "
        "receiver_unique_senders, pair_repeat_count"
    )


if __name__ == "__main__":
    main()