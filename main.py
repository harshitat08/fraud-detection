import argparse
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from data import load_dataset, perform_eda, preprocess
from model import train_all_models
from evaluation import run_full_evaluation


def parse_args():
    parser = argparse.ArgumentParser(description="Fraud Detection ML Pipeline")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to creditcard.csv (uses synthetic data if omitted)")
    parser.add_argument("--tune", action="store_true",
                        help="Run GridSearchCV hyperparameter tuning")
    parser.add_argument("--api", action="store_true",
                        help="Launch FastAPI server after training")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-eda", action="store_true",
                        help="Skip EDA plots")
    return parser.parse_args()


def main():
    args = parse_args()
    t_start = time.time()

    print("\n" + "="*60)
    print("  FRAUD DETECTION ML PIPELINE")
    print("  Techniques: SMOTE, class_weight, RF, GradientBoosting")
    print("  Metrics: PR-AUC, Recall, F1  (NOT accuracy)")
    print("="*60)

    print("\n[STAGE 1] Loading data...")
    df = load_dataset(filepath=args.data)

    if not args.no_eda:
        print("\n[STAGE 2] Exploratory Data Analysis...")
        perform_eda(df, plots_dir="plots")
    else:
        print("\n[STAGE 2] EDA skipped.")

    print("\n[STAGE 3] Preprocessing...")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)

    print("\n[STAGE 4] Training models...")
    trained_models = train_all_models(X_train, y_train, tune=args.tune, models_dir="models")

    print("\n[STAGE 5] Evaluating models...")
    run_full_evaluation(trained_models, X_test, y_test,
                        feature_names=feature_names, plots_dir="plots")

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE in {elapsed:.1f}s")
    print(f"  Models saved to: ./models/")
    print(f"  Plots saved to:  ./plots/")
    print(f"{'='*60}")

    if args.api:
        print(f"\nLaunching API on port {args.port}...")
        import subprocess
        subprocess.run([sys.executable, "-m", "uvicorn", "src.api:app",
                        "--host", "0.0.0.0", "--port", str(args.port), "--reload"])


if __name__ == "__main__":
    main()