import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import (
    confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    f1_score, precision_score, recall_score,
)


def evaluate_model(model, X_test, y_test, model_name="Model", threshold=0.5):
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "model_name": model_name,
        "threshold": threshold,
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "pr_auc": average_precision_score(y_test, y_proba),
        "y_proba": y_proba,
        "y_pred": y_pred,
    }

    print(f"\n{'─'*55}")
    print(f"  {model_name.upper()} (threshold={threshold:.3f})")
    print(f"{'─'*55}")
    print(f"  Precision:   {metrics['precision']:.4f}")
    print(f"  Recall:      {metrics['recall']:.4f}  <- catch as much fraud as possible")
    print(f"  F1-Score:    {metrics['f1']:.4f}")
    print(f"  ROC-AUC:     {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:      {metrics['pr_auc']:.4f}  <- primary metric for imbalanced data")

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    total_fraud = y_test.sum()
    print(f"\n  Confusion Matrix:")
    print(f"    True Negatives  (correct legit):    {tn:>6,}")
    print(f"    False Positives (wrong fraud flag):  {fp:>6,}  <- customer friction")
    print(f"    False Negatives (missed fraud):      {fn:>6,}  <- financial loss")
    print(f"    True Positives  (caught fraud):      {tp:>6,}")
    print(f"\n  Business Impact:")
    print(f"    Caught: {tp}/{total_fraud} fraud cases ({tp/total_fraud*100:.1f}%)")
    print(f"    Missed: {fn} cases  |  False alarms: {fp} customers blocked")

    return metrics


def find_optimal_threshold(y_test, y_proba, beta=2.0):
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
    beta_sq = beta ** 2
    f_beta = ((1 + beta_sq) * precisions[:-1] * recalls[:-1]) / \
             (beta_sq * precisions[:-1] + recalls[:-1] + 1e-9)
    best_idx = np.argmax(f_beta)
    best_threshold = float(thresholds[best_idx])
    print(f"\n[Threshold] F{beta}-optimal: {best_threshold:.3f}  "
          f"(Precision={precisions[best_idx]:.3f}, Recall={recalls[best_idx]:.3f})")
    return best_threshold


def plot_confusion_matrix(y_test, y_pred, model_name, plots_dir="plots"):
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fig, ax = plt.subplots(figsize=(7, 5))
    labels = np.array([
        [f"TN\n{tn:,}\nCorrect: Legit", f"FP\n{fp:,}\nFalse Alarm"],
        [f"FN\n{fn:,}\nMissed Fraud", f"TP\n{tp:,}\nCaught Fraud"]
    ])
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", ax=ax,
                linewidths=0.5, linecolor="gray",
                xticklabels=["Predicted: Legit", "Predicted: Fraud"],
                yticklabels=["Actual: Legit", "Actual: Fraud"],
                annot_kws={"size": 11})
    ax.set_title(f"Confusion Matrix — {model_name}", fontweight="bold")
    plt.tight_layout()
    fname = f"{plots_dir}/cm_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot saved] {fname}")


def plot_roc_curves(all_metrics, y_test, plots_dir="plots"):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]
    for (name, metrics), color in zip(all_metrics.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, metrics["y_proba"])
        ax.plot(fpr, tpr, lw=2, color=color, label=f"{name} (AUC={metrics['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves\nNote: ROC-AUC can be optimistic on imbalanced data", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot saved] {plots_dir}/roc_curves.png")


def plot_precision_recall_curves(all_metrics, y_test, plots_dir="plots"):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]
    fraud_rate = y_test.mean()
    ax.axhline(y=fraud_rate, color="gray", linestyle="--", lw=1,
               label=f"Random baseline ({fraud_rate:.4f})")
    for (name, metrics), color in zip(all_metrics.items(), colors):
        prec, rec, _ = precision_recall_curve(y_test, metrics["y_proba"])
        ax.plot(rec, prec, lw=2, color=color, label=f"{name} (PR-AUC={metrics['pr_auc']:.4f})")
    ax.set_xlabel("Recall (Fraud Detection Rate)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Primary Metric for Fraud Detection", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot saved] {plots_dir}/pr_curves.png")


def plot_feature_importance(model, feature_names, model_name, top_n=20, plots_dir="plots"):
    if not hasattr(model, "feature_importances_"):
        print(f"[Skip] {model_name} has no feature_importances_.")
        return
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, top_n))
    ax.barh(range(top_n), importances[indices][::-1], color=colors[::-1], edgecolor="none")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices[::-1]], fontsize=9)
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fname = f"{plots_dir}/feature_importance_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot saved] {fname}")
    print(f"\n[Feature Importance] Top 10 for {model_name}:")
    for i, idx in enumerate(indices[:10]):
        print(f"  {i+1:2}. {feature_names[idx]:<20} {importances[idx]:.5f}")


def plot_model_comparison(all_metrics, plots_dir="plots"):
    metric_keys = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    model_names = list(all_metrics.keys())
    fig, axes = plt.subplots(1, len(metric_keys), figsize=(18, 5))
    fig.suptitle("Model Comparison — Key Metrics (PR-AUC and Recall matter most)",
                 fontsize=13, fontweight="bold")
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]
    for ax, metric in zip(axes, metric_keys):
        values = [all_metrics[m][metric] for m in model_names]
        bars = ax.bar(range(len(model_names)), values, color=colors[:len(model_names)],
                      edgecolor="black" if metric in {"pr_auc", "recall"} else "none",
                      linewidth=1.5 if metric in {"pr_auc", "recall"} else 0)
        ax.set_title(f"{'* ' if metric in {'pr_auc','recall'} else ''}{metric.upper()}",
                     fontweight="bold" if metric in {"pr_auc", "recall"} else "normal")
        ax.set_xticks(range(len(model_names)))
        ax.set_xticklabels([m.replace("_", "\n") for m in model_names], fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{val:.3f}", ha="center", fontsize=8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot saved] {plots_dir}/model_comparison.png")


def business_impact_analysis(y_test, y_proba, model_name, plots_dir="plots"):
    import pandas as pd
    avg_fraud_amount = 120.0
    customer_clv = 500.0
    churn_prob = 0.05
    thresholds = np.linspace(0.01, 0.99, 200)
    results = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        if cm.shape != (2, 2):
            continue
        tn, fp, fn, tp = cm.ravel()
        cost_fn = fn * avg_fraud_amount
        cost_fp = fp * churn_prob * customer_clv
        recall_val = tp / (tp + fn + 1e-9)
        prec_val = tp / (tp + fp + 1e-9)
        results.append({"threshold": t, "cost_fn": cost_fn, "cost_fp": cost_fp,
                        "total_cost": cost_fn + cost_fp, "recall": recall_val,
                        "precision": prec_val, "fp": fp, "fn": fn})
    df = pd.DataFrame(results)
    if df.empty:
        return
    optimal = df.loc[df["total_cost"].idxmin()]
    print(f"\n[Business Impact] {model_name}")
    print(f"  Optimal threshold: {optimal['threshold']:.3f}")
    print(f"  Total cost minimized: ${optimal['total_cost']:,.0f}")
    print(f"  Recall: {optimal['recall']:.3f} | Precision: {optimal['precision']:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Business Impact vs Threshold — {model_name}", fontweight="bold")
    ax = axes[0]
    ax.plot(df["threshold"], df["cost_fn"], color="#e74c3c", lw=2, label="Cost: Missed Fraud (FN)")
    ax.plot(df["threshold"], df["cost_fp"], color="#3498db", lw=2, label="Cost: False Alarms (FP)")
    ax.plot(df["threshold"], df["total_cost"], color="#2c3e50", lw=2.5, ls="--", label="Total Cost")
    ax.axvline(optimal["threshold"], color="green", ls=":", lw=2, label=f"Optimal ({optimal['threshold']:.2f})")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Business Cost ($)")
    ax.set_title("Cost Analysis")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(df["threshold"], df["recall"], color="#e74c3c", lw=2, label="Recall")
    ax.plot(df["threshold"], df["precision"], color="#3498db", lw=2, label="Precision")
    ax.axvline(optimal["threshold"], color="green", ls=":", lw=2, label=f"Optimal")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Precision vs Recall Trade-off")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fname = f"{plots_dir}/business_impact_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot saved] {fname}")


def run_full_evaluation(trained_models, X_test, y_test, feature_names, plots_dir="plots"):
    os.makedirs(plots_dir, exist_ok=True)
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)

    all_metrics = {}
    for name, model in trained_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        opt_threshold = find_optimal_threshold(y_test, y_proba, beta=2.0)
        metrics = evaluate_model(model, X_test, y_test, model_name=name, threshold=opt_threshold)
        all_metrics[name] = metrics
        plot_confusion_matrix(y_test, metrics["y_pred"], name, plots_dir)
        plot_feature_importance(model, feature_names, name, plots_dir=plots_dir)
        business_impact_analysis(y_test, y_proba, name, plots_dir=plots_dir)

    plot_roc_curves(all_metrics, y_test, plots_dir)
    plot_precision_recall_curves(all_metrics, y_test, plots_dir)
    plot_model_comparison(all_metrics, plots_dir)

    print("\n" + "="*60)
    print("FINAL COMPARISON")
    print("="*60)
    print(f"\n{'Model':<28} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>9} {'PR-AUC':>8}")
    print("─" * 70)
    for name, m in all_metrics.items():
        print(f"  {name:<26} {m['precision']:>10.4f} {m['recall']:>8.4f} "
              f"{m['f1']:>8.4f} {m['roc_auc']:>9.4f} {m['pr_auc']:>8.4f}")
    best = max(all_metrics, key=lambda k: all_metrics[k]["pr_auc"])
    print(f"\n  Best model by PR-AUC: {best} ({all_metrics[best]['pr_auc']:.4f})")

    return all_metrics