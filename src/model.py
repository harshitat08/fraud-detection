import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import resample
import warnings
warnings.filterwarnings("ignore")


def apply_smote(X_train, y_train, k_neighbors=5, random_state=42):
    rng = np.random.default_rng(random_state)
    X_fraud = X_train[y_train == 1]
    X_legit = X_train[y_train == 0]
    n_fraud = len(X_fraud)
    n_legit = len(X_legit)
    n_synthetic = n_legit - n_fraud

    print(f"\n[SMOTE] Applying Synthetic Minority Oversampling...")
    print(f"  Before: {n_legit:,} legitimate | {n_fraud:,} fraud")
    print(f"  Generating {n_synthetic:,} synthetic fraud samples...")

    k = min(k_neighbors + 1, n_fraud)
    knn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    knn.fit(X_fraud)
    _, indices = knn.kneighbors(X_fraud)

    synthetic = []
    per_sample = max(1, int(np.ceil(n_synthetic / n_fraud)))

    for i in range(n_fraud):
        neighbors = indices[i, 1:]
        if len(neighbors) == 0:
            continue
        chosen = rng.choice(neighbors, size=per_sample, replace=True)
        for nb in chosen:
            lam = rng.uniform(0.0, 1.0)
            pt = X_fraud[i] + lam * (X_fraud[nb] - X_fraud[i])
            synthetic.append(pt)
            if len(synthetic) >= n_synthetic:
                break
        if len(synthetic) >= n_synthetic:
            break

    X_syn = np.array(synthetic[:n_synthetic])
    y_syn = np.ones(len(X_syn), dtype=int)
    X_res = np.vstack([X_train, X_syn])
    y_res = np.concatenate([y_train, y_syn])
    perm = rng.permutation(len(X_res))
    X_res, y_res = X_res[perm], y_res[perm]

    print(f"  After:  {(y_res==0).sum():,} legitimate | {y_res.sum():,} fraud")
    return X_res, y_res


def apply_undersampling(X_train, y_train, sampling_ratio=0.1, random_state=42):
    print(f"\n[Undersample] Random Undersampling (ratio={sampling_ratio})...")
    X_fraud = X_train[y_train == 1]
    X_legit = X_train[y_train == 0]
    n_keep = min(int(len(X_fraud) / sampling_ratio), len(X_legit))
    X_down = resample(X_legit, n_samples=n_keep, replace=False, random_state=random_state)
    X_res = np.vstack([X_down, X_fraud])
    y_res = np.concatenate([np.zeros(len(X_down), dtype=int), np.ones(len(X_fraud), dtype=int)])
    perm = np.random.RandomState(random_state).permutation(len(X_res))
    X_res, y_res = X_res[perm], y_res[perm]
    print(f"  After: {(y_res==0).sum():,} legitimate | {y_res.sum():,} fraud")
    return X_res, y_res


def build_logistic_regression():
    return LogisticRegression(
        class_weight="balanced",
        solver="saga",
        penalty="l1",
        C=0.01,
        max_iter=1000,
        random_state=42,
        n_jobs=-1,
    )


def build_random_forest():
    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        max_depth=None,
        min_samples_leaf=5,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )


def build_gradient_boosting():
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        class_weight="balanced",
        l2_regularization=0.1,
        min_samples_leaf=20,
        random_state=42,
    )


def tune_gradient_boosting(X_train, y_train, cv=3):
    print("\n[Tuning] GridSearchCV for GradientBoosting (scoring=PR-AUC)...")
    param_grid = {
        "max_iter": [200, 300],
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.1],
        "l2_regularization": [0.0, 0.1],
    }
    gs = GridSearchCV(
        estimator=build_gradient_boosting(),
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=42),
        scoring="average_precision",
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    gs.fit(X_train, y_train)
    print(f"[Tuning] Best params:  {gs.best_params_}")
    print(f"[Tuning] Best PR-AUC:  {gs.best_score_:.4f}")
    return gs.best_estimator_


def train_all_models(X_train, y_train, tune=False, models_dir="models"):
    os.makedirs(models_dir, exist_ok=True)

    print("\n" + "="*60)
    print("MODEL TRAINING")
    print("="*60)
    print(f"\n  Training: {X_train.shape[0]:,} samples | {y_train.sum():,} fraud ({y_train.mean()*100:.3f}%)")

    trained = {}

    print("\n[1/4] Logistic Regression (class_weight='balanced')...")
    lr = build_logistic_regression()
    lr.fit(X_train, y_train)
    trained["logistic_regression"] = lr
    joblib.dump(lr, f"{models_dir}/logistic_regression.pkl")
    print("  Saved to models/logistic_regression.pkl")

    X_smote, y_smote = apply_smote(X_train, y_train)

    print("\n[2/4] Random Forest (SMOTE + balanced_subsample)...")
    rf = build_random_forest()
    rf.fit(X_smote, y_smote)
    trained["random_forest"] = rf
    joblib.dump(rf, f"{models_dir}/random_forest.pkl")
    print("  Saved to models/random_forest.pkl")

    print("\n[3/4] HistGradientBoosting (class_weight='balanced')...")
    gb = build_gradient_boosting()
    gb.fit(X_train, y_train)
    trained["gradient_boosting"] = gb
    joblib.dump(gb, f"{models_dir}/gradient_boosting.pkl")
    print("  Saved to models/gradient_boosting.pkl")

    if tune:
        print("\n[4/4] Hyperparameter Tuning...")
        gb_t = tune_gradient_boosting(X_train, y_train)
        trained["gradient_boosting_tuned"] = gb_t
        joblib.dump(gb_t, f"{models_dir}/gradient_boosting_tuned.pkl")
        print("  Saved to models/gradient_boosting_tuned.pkl")
    else:
        print("\n[4/4] Tuning skipped — pass --tune to enable GridSearchCV")

    print(f"\n[Done] {len(trained)} models saved to {models_dir}/")
    return trained