"""
Disease Prediction with Random Forest Classifier
=================================================
Generic binary-classification pipeline for medical diagnosis.
Supports the built-in breast-cancer demo OR any custom CSV dataset.

HOW TO USE YOUR OWN DATASET
────────────────────────────
1. Put your CSV file anywhere, e.g.:  ~/my_data/diabetes.csv
2. Edit the CONFIG block below (the only section you need to touch):

    DATA_SOURCE   = "csv"                      # "builtin" | "csv"
    CSV_PATH      = "Hipertension_Arterial_Mexico.csv"   # path to your file
    TARGET_COLUMN = "riesgo_hipertension"                  # column that has 0/1 labels
    POSITIVE_LABEL = 1                         # which value means "has disease"
    CLASS_NAMES   = ("No hipertenso", "hipertenso")  # friendly names for 0 and 1
    DROP_COLUMNS  = ["FOLIO_I"]      # non-feature columns to ignore

   For categorical features (e.g. "Sex": "M"/"F") — the pipeline encodes
   them automatically. You don't need to pre-process anything.

3. Run:  python3 disease_prediction.py

Author  : Data Science Portfolio Project
Python  : 3.9+
Libraries: scikit-learn, pandas, numpy, matplotlib, seaborn
"""

# ─────────────────────────────────────────────────────────────────────────────
# ██  CONFIG — EDIT THIS BLOCK TO USE YOUR OWN DATASET  ██
# ─────────────────────────────────────────────────────────────────────────────

DATA_SOURCE    = "csv"              # "builtin" → breast cancer demo
                                    # "csv"     → load your own file

CSV_PATH       = "Hipertension_Arterial_Mexico.csv"   # path to your CSV (relative or absolute)
TARGET_COLUMN  = "riesgo_hipertension"           # name of the 0/1 label column in your CSV
POSITIVE_LABEL = 1                  # value in TARGET_COLUMN that means "sick"
CLASS_NAMES    = ("No hipertenso", "hipertenso")   # (negative_class, positive_class)
DROP_COLUMNS   = ["FOLIO_I"]                 # extra columns to drop before training
                                    # e.g. ["PatientID", "Name", "Date"]

# ─────────────────────────────────────────────────────────────────────────────

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")               # non-interactive backend (safe everywhere)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report,
    ConfusionMatrixDisplay
)
from sklearn.inspection import permutation_importance

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)


# ─────────────────────────────────────────────
# 1. DATA LOADING  (builtin OR custom CSV)
# ─────────────────────────────────────────────

def load_builtin() -> pd.DataFrame:
    """Load the Breast Cancer Wisconsin demo dataset."""
    raw = load_breast_cancer()
    df  = pd.DataFrame(raw.data, columns=raw.feature_names)
    df["target"] = (raw.target == 0).astype(int)   # 1 = Malignant
    return df


def load_csv(path: str, target_col: str, positive_label,
             drop_cols: list) -> pd.DataFrame:
    """
    Load a user-supplied CSV and normalise it to the same shape the
    rest of the pipeline expects:
        • column 'target'  → 1 = has disease, 0 = healthy
        • all other columns are features

    Handles:
        • Missing values  → numeric: median, categorical: mode
        • Categorical features → integer encoding (LabelEncoder)
        • Extra ID/date columns → dropped via drop_cols
    """
    expanded = os.path.expanduser(path)
    if not os.path.exists(expanded):
        raise FileNotFoundError(
            f"\n[ERROR] CSV not found: {expanded}\n"
            f"        Set CSV_PATH correctly in the CONFIG block."
        )

    df = pd.read_csv(expanded)
    print(f"[CSV] Loaded '{expanded}'  →  {df.shape[0]} rows × {df.shape[1]} cols")

    # Drop irrelevant columns (IDs, names, dates…)
    existing_drops = [c for c in drop_cols if c in df.columns]
    if existing_drops:
        df.drop(columns=existing_drops, inplace=True)
        print(f"[CSV] Dropped columns: {existing_drops}")

    # Validate target column
    if target_col not in df.columns:
        raise ValueError(
            f"\n[ERROR] Column '{target_col}' not found in the CSV.\n"
            f"        Available columns: {list(df.columns)}\n"
            f"        Set TARGET_COLUMN correctly in the CONFIG block."
        )

    # Normalise target to binary 0/1
    df["target"] = (df[target_col] == positive_label).astype(int)
    if target_col != "target":
        df.drop(columns=[target_col], inplace=True)

    # ── Missing value imputation ──────────────────────
    for col in df.columns:
        if df[col].isnull().any():
            if df[col].dtype == object:
                df[col].fillna(df[col].mode()[0], inplace=True)
            else:
                df[col].fillna(df[col].median(), inplace=True)

    # ── Encode categorical features ───────────────────
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    if "target" in cat_cols:
        cat_cols.remove("target")
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))
    if cat_cols:
        print(f"[CSV] Encoded categorical columns: {cat_cols}")

    return df


def load_data() -> tuple:
    """
    Entry point for data loading.
    Returns (df, feature_names) regardless of the source.
    """
    if DATA_SOURCE == "builtin":
        df = load_builtin()
    elif DATA_SOURCE == "csv":
        df = load_csv(CSV_PATH, TARGET_COLUMN, POSITIVE_LABEL, DROP_COLUMNS)
    else:
        raise ValueError(f"DATA_SOURCE must be 'builtin' or 'csv', got '{DATA_SOURCE}'")

    feature_names = [c for c in df.columns if c != "target"]
    return df, feature_names


# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────

def exploratory_data_analysis(df: pd.DataFrame) -> None:
    neg_name, pos_name = CLASS_NAMES
    palette = {neg_name: "#2ecc71", pos_name: "#e74c3c"}

    print("=" * 60)
    print("  EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    print(f"\n[Dataset Shape]  {df.shape[0]} rows × {df.shape[1]} columns")

    print("\n[Data Types]")
    print(df.dtypes.value_counts().to_string())

    null_counts = df.isnull().sum()
    print(f"\n[Null Values]  Total missing: {null_counts.sum()}")
    if null_counts.sum() > 0:
        print(null_counts[null_counts > 0])
    else:
        print("  No missing values detected.")

    print("\n[Descriptive Statistics — first 5 features]")
    feature_cols = [c for c in df.columns if c != "target"]
    print(df[feature_cols[:5]].describe().round(3).to_string())

    counts = df["target"].value_counts().sort_index()
    pct    = df["target"].value_counts(normalize=True).sort_index() * 100
    print("\n[Target Distribution]")
    c0 = counts.get(0, 0); p0 = pct.get(0, 0)
    c1 = counts.get(1, 0); p1 = pct.get(1, 0)
    print(f"  {neg_name} (0): {c0:>5}  ({p0:.1f}%)")
    print(f"  {pos_name} (1): {c1:>5}  ({p1:.1f}%)")

    # ── Add label column for plots ────────────────
    df["_label"] = df["target"].map({0: neg_name, 1: pos_name})

    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(2, 3, figure=fig)
    fig.suptitle(f"EDA — {pos_name} vs {neg_name}", fontsize=16, fontweight="bold")

    # Plot 1: Count
    ax0 = fig.add_subplot(gs[0, 0])
    order = [neg_name, pos_name]
    sns.countplot(data=df, x="_label", order=order, palette=palette,
                  ax=ax0, edgecolor="white")
    ax0.set_title("Target Distribution")
    ax0.set_xlabel("Class")
    for bar in ax0.patches:
        ax0.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=11)

    # Plot 2: Pie
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.pie([c0, c1], labels=[neg_name, pos_name], autopct="%1.1f%%",
            colors=[palette[neg_name], palette[pos_name]],
            startangle=90, wedgeprops={"edgecolor": "white"})
    ax1.set_title("Class Balance")

    # Plot 3: First numeric feature histogram
    ax2 = fig.add_subplot(gs[0, 2])
    first_feat = feature_cols[0]
    for label, color in palette.items():
        subset = df[df["_label"] == label][first_feat]
        ax2.hist(subset, bins=25, alpha=0.7, label=label, color=color, edgecolor="white")
    ax2.set_title(f"'{first_feat}' Distribution")
    ax2.set_xlabel(first_feat)
    ax2.set_ylabel("Frequency")
    ax2.legend()

    # Plot 4: Correlation heatmap (top 10 features vs target)
    ax3 = fig.add_subplot(gs[1, :])
    numeric_df  = df.drop(columns=["_label"])
    top_corr    = numeric_df.corr()["target"].abs().sort_values(ascending=False)
    top_feats   = [f for f in top_corr.index if f != "target"][:min(10, len(feature_cols))]
    sns.heatmap(numeric_df[top_feats].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", linewidths=0.5, ax=ax3, cbar_kws={"shrink": 0.8})
    ax3.set_title("Correlation Matrix — Top 10 Features (by |corr| with target)")

    df.drop(columns=["_label"], inplace=True)   # clean up helper column

    plt.tight_layout()
    plt.savefig("eda_report.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\n[Saved] eda_report.png")


# ─────────────────────────────────────────────
# 3. DATA PREPARATION
# ─────────────────────────────────────────────

def prepare_data(df: pd.DataFrame, feature_names: list):
    """Extract X and y arrays. Missing value imputation already done in load_csv."""
    X = df[feature_names].values
    y = df["target"].values
    print(f"\n[Preparation] X shape: {X.shape} | y shape: {y.shape}")
    return X, y


# ─────────────────────────────────────────────
# 4. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────

def split_data(X, y):
    """
    80% train / 20% test, stratified.

    stratify=y  →  preserves the original class ratio in both splits.
                   Critical when data is imbalanced (e.g. 90% healthy).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    neg, pos = CLASS_NAMES
    print(f"\n[Train/Test Split]")
    print(f"  Train: {len(X_train)} samples  "
          f"({pos}: {y_train.sum()}, {neg}: {(y_train==0).sum()})")
    print(f"  Test : {len(X_test)} samples  "
          f"({pos}: {y_test.sum()}, {neg}: {(y_test==0).sum()})")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# 5. MODEL TRAINING
# ─────────────────────────────────────────────

def train_model(X_train, y_train) -> RandomForestClassifier:
    """
    RandomForestClassifier with sensible defaults for medical data.

    n_estimators=200     → 200 trees; good bias-variance tradeoff
    max_depth=10         → prevents memorising training noise
    max_features='sqrt'  → √n_features per split; de-correlates trees
    class_weight=        → auto-compensates for imbalanced classes
      'balanced'
    """
    model = RandomForestClassifier(
        n_estimators      = 200,
        max_depth         = 10,
        min_samples_split = 5,
        min_samples_leaf  = 2,
        max_features      = "sqrt",
        class_weight      = "balanced",
        n_jobs            = -1,
        random_state      = RANDOM_STATE
    )
    model.fit(X_train, y_train)
    print("\n[Model] RandomForestClassifier trained successfully.")
    return model


# ─────────────────────────────────────────────
# 6. EVALUATION
# ─────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, feature_names) -> dict:
    neg_name, pos_name = CLASS_NAMES
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy" : accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall"   : recall_score(y_test, y_pred),
        "F1-Score" : f1_score(y_test, y_pred),
        "ROC-AUC"  : roc_auc_score(y_test, y_proba),
    }

    print("\n" + "=" * 60)
    print("  MODEL EVALUATION METRICS")
    print("=" * 60)
    for name, value in metrics.items():
        bar = "█" * int(value * 30)
        print(f"  {name:<12} {value:.4f}  {bar}")

    print("\n[Classification Report]")
    print(classification_report(y_test, y_pred, target_names=[neg_name, pos_name]))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Model Evaluation", fontsize=15, fontweight="bold")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=[neg_name, pos_name]).plot(
        ax=axes[0], colorbar=False, cmap="Blues")
    axes[0].set_title("Confusion Matrix")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    axes[1].plot(fpr, tpr, color="#3498db", lw=2,
                 label=f"AUC = {metrics['ROC-AUC']:.4f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    axes[1].fill_between(fpr, tpr, alpha=0.1, color="#3498db")
    axes[1].set_title("ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")

    # Metrics bar
    colors = ["#2ecc71" if v >= 0.90 else "#f39c12" if v >= 0.80 else "#e74c3c"
              for v in metrics.values()]
    bars = axes[2].barh(list(metrics.keys()), list(metrics.values()),
                        color=colors, edgecolor="white")
    axes[2].set_xlim(0, 1.05)
    axes[2].set_title("Performance Summary")
    for bar, val in zip(bars, metrics.values()):
        axes[2].text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                     f"{val:.4f}", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig("model_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[Saved] model_evaluation.png")
    return metrics


# ─────────────────────────────────────────────
# 7. FEATURE IMPORTANCE
# ─────────────────────────────────────────────

def plot_feature_importance(model, feature_names, X_test, y_test) -> None:
    mdi = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
    perm_res = permutation_importance(model, X_test, y_test,
                                      n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    perm = pd.Series(perm_res.importances_mean, index=feature_names).sort_values(ascending=False)

    n = min(15, len(feature_names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, max(5, n * 0.45)))
    fig.suptitle("Feature Importance Analysis", fontsize=15, fontweight="bold")

    sns.barplot(x=mdi.head(n).values,  y=mdi.head(n).index,  palette="viridis", ax=ax1)
    ax1.set_title(f"MDI Importance (Top {n})")
    ax1.set_xlabel("Mean Decrease in Impurity")

    sns.barplot(x=perm.head(n).values, y=perm.head(n).index, palette="magma",   ax=ax2)
    ax2.set_title(f"Permutation Importance (Top {n})")
    ax2.set_xlabel("Mean Accuracy Decrease")

    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[Saved] feature_importance.png")

    print("\n[Top 5 Features — MDI]")
    print(mdi.head(5).to_string())
    print("\n[Top 5 Features — Permutation]")
    print(perm.head(5).to_string())


# ─────────────────────────────────────────────
# 8. CROSS-VALIDATION
# ─────────────────────────────────────────────

def cross_validation_demo(X, y) -> None:
    print("\n" + "=" * 60)
    print("  CROSS-VALIDATION (10-Fold Stratified)")
    print("=" * 60)
    cv_model = RandomForestClassifier(
        n_estimators=200, max_depth=10,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    )
    skf    = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(cv_model, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
    print(f"\n  ROC-AUC per fold : {[f'{s:.4f}' for s in scores]}")
    print(f"  Mean  : {scores.mean():.4f}")
    print(f"  Std   : {scores.std():.4f}")
    print(f"  95% CI: [{scores.mean() - 2*scores.std():.4f}, "
          f"{scores.mean() + 2*scores.std():.4f}]")


# ─────────────────────────────────────────────
# 9. GRID SEARCH
# ─────────────────────────────────────────────

def grid_search_demo(X_train, y_train) -> RandomForestClassifier:
    print("\n" + "=" * 60)
    print("  GRID SEARCH — HYPERPARAMETER TUNING")
    print("=" * 60)
    param_grid = {
        "n_estimators"     : [100, 200],
        "max_depth"        : [8, 10, None],
        "min_samples_split": [2, 5],
    }
    gs = GridSearchCV(
        estimator  = RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        param_grid = param_grid,
        cv         = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring    = "roc_auc",
        n_jobs     = -1,
        verbose    = 1
    )
    gs.fit(X_train, y_train)
    print(f"\n  Best parameters : {gs.best_params_}")
    print(f"  Best CV ROC-AUC : {gs.best_score_:.4f}")
    return gs.best_estimator_


# ─────────────────────────────────────────────
# 10. SKLEARN PIPELINE
# ─────────────────────────────────────────────

def pipeline_demo(X_train, y_train, X_test, y_test) -> None:
    print("\n" + "=" * 60)
    print("  SKLEARN PIPELINE DEMO")
    print("=" * 60)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=10,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ))
    ])
    pipe.fit(X_train, y_train)
    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    print(f"  Pipeline ROC-AUC : {roc_auc_score(y_test, y_proba):.4f}")
    print(f"  Pipeline Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("  Tip: serialise with joblib.dump(pipe, 'model.pkl') for deployment.")


# ─────────────────────────────────────────────
# 11. SMOTE
# ─────────────────────────────────────────────

def smote_demo(X_train, y_train) -> None:
    if not IMBLEARN_AVAILABLE:
        print("\n[SMOTE] Skipped — run: pip install imbalanced-learn")
        return
    print("\n" + "=" * 60)
    print("  SMOTE — OVERSAMPLING DEMO")
    print("=" * 60)
    before = dict(zip(*np.unique(y_train, return_counts=True)))
    print(f"\n  Before SMOTE: {before}")
    X_res, y_res = SMOTE(random_state=RANDOM_STATE, k_neighbors=5).fit_resample(X_train, y_train)
    after = dict(zip(*np.unique(y_res, return_counts=True)))
    print(f"  After  SMOTE: {after}")
    print("  SMOTE synthetically generates minority-class samples via k-NN interpolation.")
    print("  Always apply ONLY inside training folds — never on test data.")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    source_label = f"CSV: {CSV_PATH}" if DATA_SOURCE == "csv" else "Built-in: Breast Cancer Wisconsin"
    print("\n" + "█" * 60)
    print("  DISEASE PREDICTION — Random Forest Classifier")
    print(f"  {source_label}")
    print("█" * 60)

    df, feature_names = load_data()
    exploratory_data_analysis(df)
    X, y = prepare_data(df, feature_names)
    X_train, X_test, y_train, y_test = split_data(X, y)
    model   = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test, feature_names)
    plot_feature_importance(model, feature_names, X_test, y_test)
    cross_validation_demo(X, y)
    grid_search_demo(X_train, y_train)
    pipeline_demo(X_train, y_train, X_test, y_test)
    smote_demo(X_train, y_train)

    print("\n" + "█" * 60)
    print("  Done. Output files:")
    print("  • eda_report.png")
    print("  • model_evaluation.png")
    print("  • feature_importance.png")
    print("█" * 60 + "\n")


if __name__ == "__main__":
    main()
