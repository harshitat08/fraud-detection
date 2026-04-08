import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


def generate_synthetic_fraud_data(n_samples=284807, fraud_ratio=0.00173, random_state=42):
    rng = np.random.default_rng(random_state)
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    legit = pd.DataFrame(rng.standard_normal((n_legit, 28)), columns=[f"V{i}" for i in range(1, 29)])
    legit["Time"] = np.sort(rng.uniform(0, 172792, n_legit))
    legit["Amount"] = np.abs(rng.lognormal(mean=3.0, sigma=1.5, size=n_legit))
    legit["Class"] = 0

    fraud = pd.DataFrame(rng.standard_normal((n_fraud, 28)), columns=[f"V{i}" for i in range(1, 29)])
    fraud["V1"] += -4.0
    fraud["V2"] += 3.5
    fraud["V3"] += -5.0
    fraud["V4"] += 4.0
    fraud["V10"] += -4.5
    fraud["V11"] += 3.0
    fraud["V14"] += -6.0
    fraud["V17"] += -5.5
    fraud["Time"] = rng.uniform(0, 172792, n_fraud)
    fraud["Amount"] = np.abs(rng.lognormal(mean=1.5, sigma=1.2, size=n_fraud))
    fraud["Class"] = 1

    df = pd.concat([legit, fraud], ignore_index=True)
    df = df.sort_values("Time").reset_index(drop=True)
    return df


def load_dataset(filepath=None):
    search_paths = [filepath, "data/creditcard.csv", "creditcard.csv"]
    for path in search_paths:
        if path and os.path.exists(path):
            print(f"[INFO] Loading real dataset from: {path}")
            df = pd.read_csv(path)
            print(f"[INFO] Loaded {len(df):,} rows.")
            return df

    print("[INFO] Real dataset not found — generating synthetic data.")
    print("[INFO] To use real data: download creditcard.csv from Kaggle")
    print("[INFO] and place it at data/creditcard.csv\n")
    df = generate_synthetic_fraud_data()
    print(f"[INFO] Synthetic dataset created: {len(df):,} rows.")
    return df


def perform_eda(df, plots_dir="plots"):
    os.makedirs(plots_dir, exist_ok=True)
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)

    class_counts = df["Class"].value_counts()
    fraud_pct = class_counts[1] / len(df) * 100

    print(f"\n[Dataset Shape]   {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"[Missing Values]  {df.isnull().sum().sum()}")
    print(f"\n[Class Distribution]")
    print(f"  Legitimate: {class_counts[0]:>7,}  ({100 - fraud_pct:.4f}%)")
    print(f"  Fraud:      {class_counts[1]:>7,}  ({fraud_pct:.4f}%)")
    print(f"\n  Imbalance ratio: 1 fraud per {int(class_counts[0]/class_counts[1]):,} legitimate transactions")
    print(f"  A dummy model predicting all-legitimate gets {100-fraud_pct:.2f}% accuracy — useless!")
    print(f"\n[Amount by Class]\n{df.groupby('Class')['Amount'].describe().round(2)}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Credit Card Fraud — Class Distribution", fontsize=14, fontweight="bold")
    colors = ["#2ecc71", "#e74c3c"]
    axes[0].bar(["Legitimate", "Fraud"], class_counts.values, color=colors, edgecolor="black", linewidth=0.8)
    axes[0].set_title("Absolute Count")
    axes[0].set_ylabel("Number of Transactions")
    for i, v in enumerate(class_counts.values):
        axes[0].text(i, v + 500, f"{v:,}", ha="center", fontweight="bold")
    axes[1].pie(class_counts.values, labels=["Legitimate", "Fraud"], colors=colors,
                autopct="%1.3f%%", startangle=90, wedgeprops=dict(edgecolor="black", linewidth=0.8))
    axes[1].set_title("Proportion")
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/01_class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[Plot saved] {plots_dir}/01_class_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle("Transaction Amount Distribution by Class", fontsize=14, fontweight="bold")
    for ax, scale, title in zip(axes, [False, True], ["Raw Amount", "Log-Scaled Amount"]):
        for cls, label, color in [(0, "Legitimate", "#2ecc71"), (1, "Fraud", "#e74c3c")]:
            subset = df[df["Class"] == cls]["Amount"]
            data = np.log1p(subset) if scale else subset
            ax.hist(data, bins=60, alpha=0.6, label=label, color=color, edgecolor="none")
        ax.set_title(title)
        ax.set_xlabel("log(1+Amount)" if scale else "Amount ($)")
        ax.set_ylabel("Count")
        ax.legend()
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/02_amount_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot saved] {plots_dir}/02_amount_distribution.png")

    legit_mean = df[df["Class"] == 0].drop(columns=["Time", "Class"]).mean()
    fraud_mean = df[df["Class"] == 1].drop(columns=["Time", "Class"]).mean()
    delta = (fraud_mean - legit_mean).sort_values()
    fig, ax = plt.subplots(figsize=(12, 5))
    colors_bar = ["#e74c3c" if v < 0 else "#3498db" for v in delta.values]
    ax.barh(delta.index, delta.values, color=colors_bar, edgecolor="none")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Feature Mean Difference: Fraud vs Legitimate\n(Larger magnitude = stronger fraud signal)", fontweight="bold")
    ax.set_xlabel("Mean Difference")
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/03_feature_mean_diff.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot saved] {plots_dir}/03_feature_mean_diff.png")

    fig, ax = plt.subplots(figsize=(12, 4))
    for cls, label, color in [(0, "Legitimate", "#2ecc71"), (1, "Fraud", "#e74c3c")]:
        ax.hist(df[df["Class"] == cls]["Time"] / 3600, bins=48,
                alpha=0.6, label=label, color=color, edgecolor="none", density=True)
    ax.set_title("Transaction Time Distribution", fontweight="bold")
    ax.set_xlabel("Hours Since First Transaction")
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/04_time_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot saved] {plots_dir}/04_time_distribution.png")


def preprocess(df, test_size=0.2, time_aware=True, random_state=42):
    print("\n" + "="*60)
    print("PREPROCESSING")
    print("="*60)

    before = len(df)
    df = df.drop_duplicates()
    print(f"\n[Dedup] Removed {before - len(df)} duplicate rows.")

    missing = df.isnull().sum().sum()
    if missing > 0:
        df = df.fillna(df.median(numeric_only=True))
        print(f"[Missing] Filled {missing} missing values with column median.")
    else:
        print("[Missing] No missing values found.")

    df["log_amount"] = np.log1p(df["Amount"])
    df["time_sin"] = np.sin(2 * np.pi * df["Time"] / df["Time"].max())
    df["time_cos"] = np.cos(2 * np.pi * df["Time"] / df["Time"].max())

    feature_cols = [c for c in df.columns if c not in ["Class", "Time", "Amount"]]
    X = df[feature_cols].values
    y = df["Class"].values

    if time_aware:
        split_idx = int(len(df) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        print(f"\n[Split] Time-aware split at index {split_idx:,}")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y)
        print(f"\n[Split] Stratified random split")

    print(f"  Train: {X_train.shape[0]:>7,} rows | Fraud: {y_train.sum():,}")
    print(f"  Test:  {X_test.shape[0]:>7,} rows | Fraud: {y_test.sum():,}")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    print(f"\n[Scaler] StandardScaler fitted on training set only (no data leakage).")

    return X_train, X_test, y_train, y_test, scaler, feature_cols
