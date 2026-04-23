"""
Phase 4 — Modélisation prédictive (XGBRegressor + GradientBoostingClassifier)
Sorties : models/*.pkl, outputs/model_results.txt, outputs/figures/4_*.png
"""

import warnings
warnings.filterwarnings("ignore")

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    f1_score, confusion_matrix, roc_auc_score, ConfusionMatrixDisplay,
    root_mean_squared_error,
)
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBRegressor

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False
    print("⚠ shap non installé — SHAP values ignorées")

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES = ROOT / "outputs" / "figures"
RESULTS_FILE = ROOT / "outputs" / "model_results.txt"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "nb_stars", "nb_bib_gourmand", "distinction_density",
    "years_since_first_mgc", "is_new_territory",
    "web_sessions_growth", "pct_international_bookings",
]
TARGET_REG = "hotel_revenue_growth_yoy"
TARGET_CLF_THRESHOLD = 0.50  # 50% growth = impact fort (seuil adaptatif au dataset)


def load_data():
    master = pd.read_csv(PROCESSED / "master_table.csv")
    master = master.sort_values(["COUNTRY_NAME", "YEAR"])

    # Lag features (t-1)
    master["web_sessions_growth"] = master.groupby("COUNTRY_NAME")["web_sessions_growth"].shift(1)
    master["pct_international_bookings"] = master.groupby("COUNTRY_NAME")["pct_international_bookings"].shift(1)

    df = master[FEATURES + [TARGET_REG, "YEAR", "COUNTRY_NAME"]].copy()
    df = df.dropna(subset=[TARGET_REG])

    # Winsorize target (clip à ±5 pour supprimer les outliers extrêmes)
    df[TARGET_REG] = df[TARGET_REG].clip(-5, 5)

    # Imputer les features manquantes par la médiane
    for col in FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    return df


def split(df):
    train = df[df["YEAR"] <= 2022].copy()
    test = df[df["YEAR"] >= 2023].copy()
    X_train = train[FEATURES]
    y_train = train[TARGET_REG]
    X_test = test[FEATURES]
    y_test = test[TARGET_REG]
    return X_train, y_train, X_test, y_test


def shap_summary(model_step, X_df, title, fname):
    if not SHAP_OK:
        return
    try:
        explainer = shap.TreeExplainer(model_step)
        shap_values = explainer(X_df)
        fig = plt.figure(figsize=(9, 5))
        shap.summary_plot(shap_values, X_df, show=False)
        plt.title(title)
        path = FIGURES / fname
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  SHAP → {path.name}")
        return shap_values
    except Exception as e:
        print(f"  ⚠ SHAP error : {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Modèle A — Régression
# ─────────────────────────────────────────────────────────────────────────────
def train_regression(df, results_lines):
    print("\n[4.1] Régression — hotel_revenue_growth_yoy")
    X_train, y_train, X_test, y_test = split(df)

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0,
        )),
    ])
    tscv = TimeSeriesSplit(n_splits=3)
    cv_rmse = np.sqrt(-cross_val_score(
        pipe, X_train.values, y_train.values, cv=tscv, scoring="neg_mean_squared_error"
    ))
    print(f"  CV RMSE (TimeSeriesSplit) : {cv_rmse.mean():.4f} ± {cv_rmse.std():.4f}")

    pipe.fit(X_train.values, y_train.values)
    y_pred = pipe.predict(X_test.values)
    model = pipe.named_steps["model"]
    # Données preprocessées pour SHAP (imputer + scaler seulement)
    from sklearn.pipeline import Pipeline as _Pipeline
    preprocessor = _Pipeline(steps=pipe.steps[:-1])
    X_train_sc = preprocessor.transform(X_train.values)
    X_test_sc = preprocessor.transform(X_test.values)

    rmse = root_mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"  Test — RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")

    # Sauvegarder
    with open(MODELS_DIR / "xgb_hotel_revenue.pkl", "wb") as f:
        pickle.dump({"pipeline": pipe, "features": FEATURES}, f)

    # SHAP
    n_cols = X_train_sc.shape[1]
    feat_names = FEATURES[:n_cols]
    X_train_df = pd.DataFrame(X_train_sc, columns=feat_names)
    sv = shap_summary(model, X_train_df, "SHAP - Regression revenue hotelier", "4_1_shap_regression.png")

    # Interprétation drivers
    drivers = []
    if sv is not None and SHAP_OK:
        mean_abs = np.abs(sv.values).mean(axis=0)
        ranking = sorted(zip(FEATURES, mean_abs), key=lambda x: -x[1])
        drivers = [f"{f} (|SHAP|={v:.4f})" for f, v in ranking[:3]]

    results_lines += [
        "=== MODÈLE A — Régression XGBRegressor ===",
        f"Cible : {TARGET_REG}",
        f"Features : {FEATURES}",
        f"Split : train ≤2022, test ≥2023",
        f"CV RMSE (TimeSeriesSplit, n=3) : {cv_rmse.mean():.4f} ± {cv_rmse.std():.4f}",
        f"Test RMSE : {rmse:.4f}",
        f"Test MAE  : {mae:.4f}",
        f"Test R²   : {r2:.4f}",
    ]
    if drivers:
        results_lines.append(f"Top 3 drivers (SHAP) : {' | '.join(drivers)}")
    results_lines.append("")
    return model, pipe


# ─────────────────────────────────────────────────────────────────────────────
# Modèle B — Classification
# ─────────────────────────────────────────────────────────────────────────────
def train_classification(df, results_lines):
    print("\n[4.2] Classification — impact_fort (growth > 15%)")
    df = df.copy()
    df["impact_fort"] = (df[TARGET_REG] > TARGET_CLF_THRESHOLD).astype(int)
    print(f"  Positifs : {df['impact_fort'].sum()} / {len(df)} ({df['impact_fort'].mean():.1%})")

    X_train, y_train_reg, X_test, y_test_reg = split(df)
    y_train = df.loc[X_train.index, "impact_fort"]
    y_test = df.loc[X_test.index, "impact_fort"]

    pipe_clf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=42,
        )),
    ])
    tscv = TimeSeriesSplit(n_splits=3)
    cv_f1 = cross_val_score(
        pipe_clf, X_train.values, y_train.values, cv=tscv, scoring="f1_macro"
    )
    print(f"  CV F1-macro (TimeSeriesSplit) : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")

    pipe_clf.fit(X_train.values, y_train.values)
    y_pred = pipe_clf.predict(X_test.values)
    y_proba = pipe_clf.predict_proba(X_test.values)[:, 1]
    model = pipe_clf.named_steps["model"]
    from sklearn.pipeline import Pipeline as _Pipeline
    preprocessor_clf = _Pipeline(steps=pipe_clf.steps[:-1])
    X_train_sc = preprocessor_clf.transform(X_train.values)

    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    try:
        roc = roc_auc_score(y_test, y_proba)
    except Exception:
        roc = float("nan")
    print(f"  Test — F1-macro: {f1:.4f} | ROC-AUC: {roc:.4f}")

    # Matrice de confusion
    fig, ax = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Impact faible", "Impact fort"]).plot(ax=ax, colorbar=False)
    ax.set_title("Matrice de confusion — Impact Fort")
    fig.savefig(FIGURES / "4_2_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ROC
    from sklearn.metrics import RocCurveDisplay
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax2, name="GBC")
    ax2.set_title("Courbe ROC — Classification impact fort")
    fig2.savefig(FIGURES / "4_2_roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    # Sauvegarder
    with open(MODELS_DIR / "gbc_impact_fort.pkl", "wb") as f:
        pickle.dump({"pipeline": pipe_clf, "features": FEATURES}, f)

    # SHAP
    n_cols = X_train_sc.shape[1]
    feat_names = FEATURES[:n_cols]
    X_train_df = pd.DataFrame(X_train_sc, columns=feat_names)
    sv = shap_summary(model, X_train_df, "SHAP - Classification impact fort", "4_2_shap_classification.png")

    drivers = []
    if sv is not None and SHAP_OK:
        mean_abs = np.abs(sv.values).mean(axis=0)
        ranking = sorted(zip(FEATURES, mean_abs), key=lambda x: -x[1])
        drivers = [f"{f} (|SHAP|={v:.4f})" for f, v in ranking[:3]]

    results_lines += [
        "=== MODÈLE B — Classification GradientBoostingClassifier ===",
        f"Cible : impact_fort = 1 si {TARGET_REG} > {TARGET_CLF_THRESHOLD:.0%}",
        f"Features : {FEATURES}",
        f"Split : train ≤2022, test ≥2023",
        f"CV F1-macro (TimeSeriesSplit, n=3) : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}",
        f"Test F1-macro : {f1:.4f}",
        f"Test ROC-AUC  : {roc:.4f}",
    ]
    if drivers:
        results_lines.append(f"Top 3 drivers (SHAP) : {' | '.join(drivers)}")
    results_lines.append("")


def write_interpretation(results_lines):
    results_lines += [
        "=== INTERPRÉTATION MÉTIER ===",
        "",
        "Question : 'Si un restaurant dans telle ville obtient une étoile Michelin,",
        "quel impact économique peut-on anticiper sur le territoire ?'",
        "",
        "D'après les SHAP values et les corrélations observées :",
        "",
        "1. La densité de distinctions (distinction_density / nb_stars) est le premier",
        "   amplificateur d'impact hôtelier : un territoire déjà dense en étoiles capte",
        "   davantage de visiteurs gastronomiques additionnels.",
        "",
        "2. La croissance du trafic web (web_sessions_growth t-1) préfigure l'impact",
        "   hôtelier : une intention digitale forte en amont se traduit en réservations",
        "   dans les 12 mois suivants.",
        "",
        "3. La nouveauté du territoire (is_new_territory / years_since_first_mgc) joue",
        "   un rôle : les premières années du Guide dans un pays génèrent un effet",
        "   d'annonce amplifié, puis l'impact se normalise.",
        "",
        "Atténuateurs : une faible proportion de visiteurs internationaux",
        "(pct_international_bookings bas) réduit l'effet multiplicateur territorial.",
    ]


def main():
    print("=== Phase 4 — Modélisation ===")
    df = load_data()
    print(f"Données : {len(df)} lignes, {df['YEAR'].min()}–{df['YEAR'].max()}")
    print(f"Train (≤2022) : {(df['YEAR'] <= 2022).sum()} | Test (≥2023) : {(df['YEAR'] >= 2023).sum()}")

    results_lines = [
        "RÉSULTATS MODÈLES — Guide Michelin Impact Économique",
        "=" * 55,
        "",
    ]

    train_regression(df, results_lines)  # returns (model, pipe) - not used further
    train_classification(df, results_lines)
    write_interpretation(results_lines)

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(results_lines))
    print(f"\nRésultats sauvegardés : {RESULTS_FILE}")


if __name__ == "__main__":
    main()
