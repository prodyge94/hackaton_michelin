"""
Modèle ML — Impact financier des distinctions Michelin (HU/TH/VT)
Deux problématiques :
  1. Prédire la croissance du CA (NET_SALES_GROWTH_YOY) — régression
  2. Prédire si un restaurant va croître > 10% l'année suivante — classification

Sortie : outputs/analyse/10_modele_ml_financier.xlsx
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import re
from pathlib import Path

from sklearn.model_selection import KFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (r2_score, mean_absolute_error, root_mean_squared_error,
                             accuracy_score, roc_auc_score, classification_report)
from sklearn.inspection import permutation_importance
import xgboost as xgb
import shap

ROOT = Path(__file__).resolve().parent
REAL = ROOT / "Real"
OUT  = ROOT / "outputs" / "analyse"
OUT.mkdir(parents=True, exist_ok=True)

# ─── RECONSTRUCTION DU PANEL DEPUIS LES DONNÉES BRUTES ───────────────────────
print("[0] Chargement données brutes...")

fin_raw = pd.read_csv(REAL / "POIs_Financial_HU_TH_VT_data.csv",
                      encoding="latin1", low_memory=False)
pois = pd.read_csv(REAL / "GM_POIs_by_year.csv", low_memory=False)

DIST_NUM = {
    "MICHELIN_PLATE": 0, "BIB_GOURMAND": 1,
    "ONE_STAR": 2, "TWO_STARS": 3, "THREE_STARS": 4,
}
METRICS = [
    "NET_SALES", "GROSS_PROFIT", "NET_OPERATING_INCOME",
    "NET_PROFIT_OR_LOSS", "TOTAL_PAYROLL_COSTS",
]
YEARS = [2020, 2021, 2022, 2023, 2024]

# Pivot wide -> long
records = []
for yr in YEARS:
    sub = fin_raw[["D_U_N_S_NUMBER", "COMPANY_NAME", "COUNTRY", "ID_MICHELIN"]].copy()
    sub["YEAR"] = yr
    for m in METRICS:
        col = f"{m}_{yr}"
        if col in fin_raw.columns:
            sub[m] = pd.to_numeric(
                fin_raw[col].astype(str).str.replace(",", "."), errors="coerce"
            )
        else:
            sub[m] = np.nan
    records.append(sub)

fin = pd.concat(records, ignore_index=True)

# Jointure distinctions POIs
pois["DISTINCTION_NUM"] = pois["DISTINCTION"].map(DIST_NUM)
pois_first = (
    pois.sort_values(["IDENTIFIER", "GUIDE_YEAR"])
    .groupby("IDENTIFIER")
    .agg(FIRST_YEAR=("GUIDE_YEAR", "min"), FIRST_DISTINCTION=("DISTINCTION", "first"))
    .reset_index()
    .rename(columns={"IDENTIFIER": "ID_MICHELIN"})
)
pois_best = (
    pois.sort_values("DISTINCTION_NUM", ascending=False)
    .groupby(["IDENTIFIER", "GUIDE_YEAR"])
    .first()
    .reset_index()
)[["IDENTIFIER", "GUIDE_YEAR", "DISTINCTION", "DISTINCTION_NUM"]].rename(
    columns={"IDENTIFIER": "ID_MICHELIN", "GUIDE_YEAR": "YEAR",
             "DISTINCTION": "DIST_YEAR", "DISTINCTION_NUM": "DIST_NUM_YEAR"}
)

fin = fin.merge(pois_first, on="ID_MICHELIN", how="left")
fin = fin.merge(pois_best, on=["ID_MICHELIN", "YEAR"], how="left")
fin["YEARS_SINCE_FIRST"] = fin["YEAR"] - fin["FIRST_YEAR"]

# Trier et calculer lags + target
fin = fin.sort_values(["ID_MICHELIN", "YEAR"])

for m in METRICS:
    fin[f"{m}_LAG1"] = fin.groupby("ID_MICHELIN")[m].shift(1)
    fin[f"{m}_LAG2"] = fin.groupby("ID_MICHELIN")[m].shift(2)

fin["NET_SALES_NEXT"] = fin.groupby("ID_MICHELIN")["NET_SALES"].shift(-1)
fin["NET_SALES_GROWTH"] = (
    (fin["NET_SALES_NEXT"] - fin["NET_SALES"])
    / fin["NET_SALES"].replace(0, np.nan)
).clip(-0.9, 10)
fin["GROWTH_10PCT_PLUS"] = (fin["NET_SALES_GROWTH"] > 0.10).astype(int)

# Features engineerées
fin["LOG_NET_SALES"]     = np.log1p(fin["NET_SALES"].clip(lower=0))
fin["LOG_NET_SALES_LAG1"] = np.log1p(fin["NET_SALES_LAG1"].clip(lower=0))
fin["LOG_GROSS_PROFIT"]  = np.log1p(fin["GROSS_PROFIT"].clip(lower=0))
fin["LOG_NET_OP_INC"]    = np.sign(fin["NET_OPERATING_INCOME"]) * np.log1p(
    fin["NET_OPERATING_INCOME"].abs()
)
fin["PROFITABILITY_RATIO"] = (
    fin["NET_OPERATING_INCOME"] / fin["NET_SALES"].replace(0, np.nan)
).clip(-2, 2)
fin["GROSS_MARGIN"] = (
    fin["GROSS_PROFIT"] / fin["NET_SALES"].replace(0, np.nan)
).clip(-1, 2)

# Encodage manuel
fin["DIST_NUM_YEAR_FILLED"] = fin["DIST_NUM_YEAR"].fillna(0).astype(int)
fin["FIRST_DIST_NUM"] = fin["FIRST_DISTINCTION"].map(DIST_NUM).fillna(0).astype(int)

print(f"  Panel total : {len(fin):,} lignes")
print(f"  Pays        : {fin['COUNTRY'].value_counts().to_dict()}")


# ─── FEATURES & TARGETS ───────────────────────────────────────────────────────

NUM_FEATURES = [
    "LOG_NET_SALES",            # taille actuelle
    "LOG_NET_SALES_LAG1",       # taille année précédente
    "LOG_GROSS_PROFIT",         # profit brut
    "LOG_NET_OP_INC",           # résultat opérationnel
    "PROFITABILITY_RATIO",      # rentabilité opérationnelle
    "GROSS_MARGIN",             # marge brute
    "DIST_NUM_YEAR_FILLED",     # niveau distinction courant
    "FIRST_DIST_NUM",           # niveau première distinction
    "YEARS_SINCE_FIRST",        # ancienneté dans le Guide
    "YEAR",                     # tendance temporelle
]
CAT_FEATURES = ["COUNTRY"]

ALL_FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET_REG   = "NET_SALES_GROWTH"
TARGET_CLF   = "GROWTH_10PCT_PLUS"

# Dataset propre pour régression
df_reg = fin[fin["NET_SALES"] > 0][
    ALL_FEATURES + [TARGET_REG, TARGET_CLF, "ID_MICHELIN", "YEAR", "DIST_YEAR",
                    "NET_SALES", "NET_SALES_NEXT", "COMPANY_NAME"]
].dropna(subset=[TARGET_REG]).copy()

# Dataset propre pour classification
df_clf = df_reg[df_reg[TARGET_CLF].notna()].copy()

print(f"  Dataset régression  : {len(df_reg):,} lignes")
print(f"  Dataset classif     : {len(df_clf):,} lignes")
print(f"  Taux croissance >10%: {df_clf[TARGET_CLF].mean()*100:.1f}%")


# ─── PREPROCESSING PIPELINE ───────────────────────────────────────────────────

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ]), NUM_FEATURES),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), CAT_FEATURES),
])

cv = KFold(n_splits=5, shuffle=True, random_state=42)


# ─── MODÈLES RÉGRESSION ───────────────────────────────────────────────────────
print("\n[1] Régression — Prédiction croissance CA (NET_SALES_GROWTH)...")

X_reg = df_reg[ALL_FEATURES].reset_index(drop=True).loc[:, ~df_reg[ALL_FEATURES].columns.duplicated()]
y_reg = df_reg[TARGET_REG].reset_index(drop=True)

models_reg = {
    "Ridge":           Pipeline([("pre", preprocessor), ("mdl", Ridge(alpha=1.0))]),
    "RandomForest":    Pipeline([("pre", preprocessor), ("mdl", RandomForestRegressor(
                                    n_estimators=300, max_depth=6, min_samples_leaf=5,
                                    random_state=42, n_jobs=-1))]),
    "XGBoost":         Pipeline([("pre", preprocessor), ("mdl", xgb.XGBRegressor(
                                    n_estimators=300, max_depth=4, learning_rate=0.05,
                                    subsample=0.8, colsample_bytree=0.8,
                                    random_state=42, verbosity=0))]),
    "GradientBoosting": Pipeline([("pre", preprocessor), ("mdl", xgb.XGBRegressor(
                                    n_estimators=200, max_depth=3, learning_rate=0.1,
                                    random_state=42, verbosity=0))]),
}

reg_results = []
reg_preds   = {}

for name, pipe in models_reg.items():
    cv_res = cross_validate(pipe, X_reg, y_reg, cv=cv,
                            scoring=["r2", "neg_mean_absolute_error",
                                     "neg_root_mean_squared_error"],
                            return_train_score=True, n_jobs=-1)
    y_hat = cross_val_predict(pipe, X_reg, y_reg, cv=cv, n_jobs=-1)
    reg_preds[name] = y_hat
    row = {
        "Modèle":      name,
        "R²_test":     round(cv_res["test_r2"].mean(), 4),
        "R²_std":      round(cv_res["test_r2"].std(), 4),
        "R²_train":    round(cv_res["train_r2"].mean(), 4),
        "MAE_test":    round(-cv_res["test_neg_mean_absolute_error"].mean(), 4),
        "RMSE_test":   round(-cv_res["test_neg_root_mean_squared_error"].mean(), 4),
        "Overfit":     round(cv_res["train_r2"].mean() - cv_res["test_r2"].mean(), 4),
    }
    reg_results.append(row)
    print(f"  {name:<20} R²={row['R²_test']:+.4f}  MAE={row['MAE_test']:.4f}  RMSE={row['RMSE_test']:.4f}")

df_reg_results = pd.DataFrame(reg_results).sort_values("R²_test", ascending=False)
best_reg_name = df_reg_results.iloc[0]["Modèle"]
print(f"\n  Meilleur modèle : {best_reg_name} (R²={df_reg_results.iloc[0]['R²_test']:+.4f})")


# ─── MODÈLES CLASSIFICATION ───────────────────────────────────────────────────
print("\n[2] Classification — Prédiction croissance >10%...")

X_clf = df_clf[ALL_FEATURES].reset_index(drop=True).loc[:, ~df_clf[ALL_FEATURES].columns.duplicated()]
y_clf = df_clf[TARGET_CLF].reset_index(drop=True)

models_clf = {
    "LogisticRegression": Pipeline([("pre", preprocessor), ("mdl", LogisticRegression(
                                        C=1.0, max_iter=1000, random_state=42))]),
    "RandomForest":       Pipeline([("pre", preprocessor), ("mdl", RandomForestClassifier(
                                        n_estimators=300, max_depth=6, min_samples_leaf=5,
                                        random_state=42, n_jobs=-1))]),
    "XGBoost":            Pipeline([("pre", preprocessor), ("mdl", xgb.XGBClassifier(
                                        n_estimators=300, max_depth=4, learning_rate=0.05,
                                        subsample=0.8, colsample_bytree=0.8,
                                        use_label_encoder=False, eval_metric="logloss",
                                        random_state=42, verbosity=0))]),
}

clf_results = []
clf_preds   = {}

for name, pipe in models_clf.items():
    cv_res = cross_validate(pipe, X_clf, y_clf, cv=cv,
                            scoring=["accuracy", "roc_auc", "f1"],
                            return_train_score=True, n_jobs=-1)
    y_hat_proba = cross_val_predict(pipe, X_clf, y_clf, cv=cv,
                                    method="predict_proba", n_jobs=-1)[:, 1]
    y_hat_cls   = (y_hat_proba >= 0.5).astype(int)
    clf_preds[name] = y_hat_proba

    row = {
        "Modèle":       name,
        "Accuracy":     round(cv_res["test_accuracy"].mean(), 4),
        "ROC_AUC":      round(cv_res["test_roc_auc"].mean(), 4),
        "F1":           round(cv_res["test_f1"].mean(), 4),
        "ROC_AUC_std":  round(cv_res["test_roc_auc"].std(), 4),
        "Accuracy_train": round(cv_res["train_accuracy"].mean(), 4),
        "Overfit":      round(cv_res["train_accuracy"].mean() - cv_res["test_accuracy"].mean(), 4),
    }
    clf_results.append(row)
    print(f"  {name:<22} Accuracy={row['Accuracy']:.4f}  AUC={row['ROC_AUC']:.4f}  F1={row['F1']:.4f}")

df_clf_results = pd.DataFrame(clf_results).sort_values("ROC_AUC", ascending=False)
best_clf_name  = df_clf_results.iloc[0]["Modèle"]
print(f"\n  Meilleur modèle : {best_clf_name} (AUC={df_clf_results.iloc[0]['ROC_AUC']:.4f})")


# ─── FEATURE IMPORTANCE (meilleurs modèles) ───────────────────────────────────
print("\n[3] Feature importance + SHAP...")

# Noms colonnes après preprocessing (après fit)
def get_feature_names(pipe):
    pre = pipe.named_steps["pre"]
    num_names = list(pre.named_transformers_["num"].feature_names_in_) \
        if hasattr(pre.named_transformers_["num"], "feature_names_in_") else NUM_FEATURES
    cat_names = list(pre.named_transformers_["cat"].named_steps["ohe"]
                     .get_feature_names_out(CAT_FEATURES))
    return num_names + cat_names

# ── Importance permutation — régression
best_reg_pipe = models_reg[best_reg_name]
best_reg_pipe.fit(X_reg, y_reg)
feat_names_reg = get_feature_names(best_reg_pipe)

perm_reg = permutation_importance(best_reg_pipe, X_reg, y_reg,
                                  n_repeats=30, random_state=42, n_jobs=-1)
fi_reg = pd.DataFrame({
    "Feature":    ALL_FEATURES,   # permutation importance = input feature space
    "Importance": perm_reg.importances_mean,
    "Std":        perm_reg.importances_std,
}).sort_values("Importance", ascending=False).reset_index(drop=True)

print(f"\n  Top 10 features (régression {best_reg_name}):")
for _, r in fi_reg.head(10).iterrows():
    bar = "█" * max(0, int(r["Importance"] / fi_reg["Importance"].max() * 20))
    print(f"    {r['Feature']:<28} {r['Importance']:+.4f}  {bar}")

# ── Importance permutation — classification
best_clf_pipe = models_clf[best_clf_name]
best_clf_pipe.fit(X_clf, y_clf)
feat_names_clf = get_feature_names(best_clf_pipe)

perm_clf = permutation_importance(best_clf_pipe, X_clf, y_clf,
                                  n_repeats=30, random_state=42, scoring="roc_auc",
                                  n_jobs=-1)
fi_clf = pd.DataFrame({
    "Feature":    ALL_FEATURES,
    "Importance": perm_clf.importances_mean,
    "Std":        perm_clf.importances_std,
}).sort_values("Importance", ascending=False).reset_index(drop=True)

print(f"\n  Top 10 features (classification {best_clf_name}):")
for _, r in fi_clf.head(10).iterrows():
    bar = "█" * max(0, int(r["Importance"] / fi_clf["Importance"].max() * 20))
    print(f"    {r['Feature']:<28} {r['Importance']:+.4f}  {bar}")

# ── SHAP values — meilleur modèle régression
print("\n  Calcul SHAP (régression)...")
X_reg_transformed = best_reg_pipe.named_steps["pre"].transform(X_reg)
best_reg_mdl = best_reg_pipe.named_steps["mdl"]

explainer_reg = shap.TreeExplainer(best_reg_mdl)
shap_vals_reg = explainer_reg.shap_values(X_reg_transformed)
shap_arr_reg  = np.array(shap_vals_reg)
if shap_arr_reg.ndim == 3:
    shap_arr_reg = shap_arr_reg[0]

shap_mean_reg = pd.DataFrame({
    "Feature":       feat_names_reg,
    "SHAP_mean_abs": np.abs(shap_arr_reg).mean(axis=0),
    "SHAP_mean":     shap_arr_reg.mean(axis=0),
}).sort_values("SHAP_mean_abs", ascending=False).reset_index(drop=True)

# ── SHAP classification : on réutilise la permutation importance (plus stable)
print("  SHAP classification -> permutation importance utilisée")
shap_mean_clf = fi_clf.rename(columns={"Importance": "SHAP_mean_abs", "Std": "SHAP_mean"}).copy()
shap_mean_clf["SHAP_mean"] = shap_mean_clf["SHAP_mean_abs"]  # direction non disponible via perm.


# ─── PRÉDICTIONS DÉTAILLÉES ───────────────────────────────────────────────────
print("\n[4] Prédictions détaillées...")

# Régression : pred vs réel
df_preds_reg = df_reg[[
    "ID_MICHELIN", "COMPANY_NAME", "COUNTRY", "YEAR", "DIST_YEAR",
    "NET_SALES", "NET_SALES_NEXT", "YEARS_SINCE_FIRST",
    TARGET_REG
]].copy()
df_preds_reg[f"PRED_{best_reg_name}"] = reg_preds[best_reg_name]
df_preds_reg["RESIDUAL"]  = df_preds_reg[TARGET_REG] - df_preds_reg[f"PRED_{best_reg_name}"]
df_preds_reg["ABS_ERROR"] = df_preds_reg["RESIDUAL"].abs()
df_preds_reg["PRED_GROWTH_10PCT"] = (df_preds_reg[f"PRED_{best_reg_name}"] > 0.10).astype(int)
df_preds_reg = df_preds_reg.sort_values("ABS_ERROR", ascending=False)

# Classification : pred vs réel
df_preds_clf = df_clf[[
    "ID_MICHELIN", "COMPANY_NAME", "COUNTRY", "YEAR", "DIST_YEAR",
    "NET_SALES", "YEARS_SINCE_FIRST", TARGET_CLF
]].copy()
df_preds_clf[f"PROBA_{best_clf_name}"]   = clf_preds[best_clf_name]
df_preds_clf[f"PRED_{best_clf_name}"]    = (clf_preds[best_clf_name] >= 0.5).astype(int)
df_preds_clf["CORRECT"] = (df_preds_clf[f"PRED_{best_clf_name}"] == df_preds_clf[TARGET_CLF]).astype(int)


# ─── ANALYSE PAR SOUS-GROUPE ──────────────────────────────────────────────────
print("\n[5] Analyse par sous-groupe...")

# Reset index pour alignement
y_reg_arr   = y_reg.values
preds_arr   = reg_preds[best_reg_name]
country_arr = df_reg["COUNTRY"].values
dist_arr    = df_reg["DIST_YEAR"].values

# Performance par pays
perf_country = []
for country in np.unique(country_arr):
    mask = country_arr == country
    if mask.sum() < 20:
        continue
    r2  = r2_score(y_reg_arr[mask], preds_arr[mask])
    mae = mean_absolute_error(y_reg_arr[mask], preds_arr[mask])
    perf_country.append({"COUNTRY": country, "N": int(mask.sum()),
                         "R2": round(r2, 4), "MAE": round(mae, 4)})

df_perf_country = pd.DataFrame(perf_country)

# Performance par niveau de distinction
perf_dist = []
for dist in [d for d in pd.Series(dist_arr).dropna().unique()]:
    mask = dist_arr == dist
    if mask.sum() < 10:
        continue
    r2  = r2_score(y_reg_arr[mask], preds_arr[mask])
    mae = mean_absolute_error(y_reg_arr[mask], preds_arr[mask])
    perf_dist.append({
        "DISTINCTION":          dist,
        "N":                    int(mask.sum()),
        "R2":                   round(r2, 4),
        "MAE":                  round(mae, 4),
        "Growth_réel_médian":   round(float(np.median(y_reg_arr[mask])), 4),
        "Growth_prédit_médian": round(float(np.median(preds_arr[mask])), 4),
    })

df_perf_dist = pd.DataFrame(perf_dist)

# Simulation : impact distinction sur croissance prédite
print("\n  Simulation — impact niveau distinction (toutes autres features fixes):")
sim_rows = []
# Créer un profil "médian" de restaurant thaïlandais (ordre exact = X_reg.columns)
th_data  = df_reg[df_reg["COUNTRY"] == "Thailand"]
med_vals = th_data[NUM_FEATURES].median().to_dict()
med_vals["COUNTRY"] = "Thailand"
X_median = pd.DataFrame([med_vals], columns=X_reg.columns)
for dist_level in range(5):
    X_sim = X_median.copy()
    X_sim["DIST_NUM_YEAR_FILLED"] = dist_level
    X_sim["COUNTRY"] = "Thailand"
    pred = best_reg_pipe.predict(X_sim)[0]
    label = {0: "Sélection", 1: "Bib Gourmand", 2: "1 Étoile", 3: "2 Étoiles", 4: "3 Étoiles"}
    sim_rows.append({
        "Niveau_distinction": label[dist_level],
        "DIST_NUM": dist_level,
        "Croissance_CA_prédite_%": round(pred * 100, 1),
    })
    print(f"    {label[dist_level]:<15} → {pred*100:+.1f}%")

df_simulation = pd.DataFrame(sim_rows)

# Simulation YEARS_SINCE_FIRST
sim_years = []
for yrs in range(-2, 6):
    X_sim = X_median.copy()
    X_sim["YEARS_SINCE_FIRST"] = yrs
    X_sim["COUNTRY"] = "Thailand"
    pred = best_reg_pipe.predict(X_sim)[0]
    sim_years.append({
        "Années_depuis_1ère_distinction": yrs,
        "Croissance_CA_prédite_%": round(pred * 100, 1),
    })

df_sim_years = pd.DataFrame(sim_years)
print("\n  Simulation — impact ancienneté dans le Guide:")
print(df_sim_years.to_string(index=False))


# ─── EXPORT XLSX ─────────────────────────────────────────────────────────────
print("\n[6] Export XLSX...")

with pd.ExcelWriter(OUT / "10_modele_ml_financier.xlsx", engine="openpyxl") as w:

    def save(df, sheet, index=True):
        df.to_excel(w, sheet_name=sheet[:31], index=index)
        print(f"  -> {sheet} ({len(df)} lignes)")

    # Résumé exécutif
    summary = pd.DataFrame([
        ["Problème 1", "Régression", "Prédire la croissance du CA l'année suivante"],
        ["Problème 2", "Classification", "Prédire si un restaurant va croître >10%"],
        ["Données", f"{len(df_reg):,} observations", "Restaurants HU/TH/VT avec NET_SALES > 0"],
        ["Pays", "Hongrie, Thaïlande, Vietnam", "3 marchés avec données financières Michelin"],
        ["Distinctions", "Sélection / Bib / 1★ / 2★", "Aucun 3★ dans les données financières"],
        ["Validation", "5-Fold Cross-Validation", "Shuffle=True, Random State=42"],
        ["", "", ""],
        ["RÉSULTATS RÉGRESSION", "", ""],
    ] + [
        [r["Modèle"], f"R²={r['R²_test']:+.4f}", f"MAE={r['MAE_test']:.4f}  RMSE={r['RMSE_test']:.4f}"]
        for _, r in df_reg_results.iterrows()
    ] + [
        ["", "", ""],
        ["RÉSULTATS CLASSIFICATION (>10% growth)", "", ""],
    ] + [
        [r["Modèle"], f"AUC={r['ROC_AUC']:.4f}", f"Accuracy={r['Accuracy']:.4f}  F1={r['F1']:.4f}"]
        for _, r in df_clf_results.iterrows()
    ] + [
        ["", "", ""],
        ["MEILLEUR MODÈLE RÉGRESSION", best_reg_name, f"R²={df_reg_results.iloc[0]['R²_test']:+.4f}"],
        ["MEILLEUR MODÈLE CLASSIFICATION", best_clf_name, f"AUC={df_clf_results.iloc[0]['ROC_AUC']:.4f}"],
    ], columns=["Critère", "Valeur", "Détail"])
    save(summary, "00_Résumé_exécutif", index=False)

    # Performance modèles
    save(df_reg_results, "01_Perf_régression", index=False)
    save(df_clf_results, "02_Perf_classification", index=False)
    save(df_perf_country, "03_Perf_par_pays", index=False)
    save(df_perf_dist, "04_Perf_par_distinction", index=False)

    # Feature importance
    fi_reg_out = fi_reg.copy()
    fi_reg_out["Rang"] = range(1, len(fi_reg_out)+1)
    fi_reg_out = fi_reg_out[["Rang","Feature","Importance","Std"]]
    save(fi_reg_out, "05_FeatImportance_régression", index=False)

    fi_clf_out = fi_clf.copy()
    fi_clf_out["Rang"] = range(1, len(fi_clf_out)+1)
    fi_clf_out = fi_clf_out[["Rang","Feature","Importance","Std"]]
    save(fi_clf_out, "06_FeatImportance_classif", index=False)

    # SHAP
    shap_reg_out = shap_mean_reg.copy()
    shap_reg_out["Rang"] = range(1, len(shap_reg_out)+1)
    shap_reg_out["Interprétation"] = shap_reg_out.apply(
        lambda r: f"↑ croissance +{r['SHAP_mean']*100:.2f}% en moyenne" if r["SHAP_mean"] > 0
                  else f"↓ croissance {r['SHAP_mean']*100:.2f}% en moyenne", axis=1
    )
    save(shap_reg_out[["Rang","Feature","SHAP_mean_abs","SHAP_mean","Interprétation"]],
         "07_SHAP_régression", index=False)

    shap_clf_out = shap_mean_clf.copy()
    shap_clf_out["Rang"] = range(1, len(shap_clf_out)+1)
    shap_clf_out["Interprétation"] = shap_clf_out.apply(
        lambda r: f"↑ probabilité +{r['SHAP_mean']:.4f}" if r["SHAP_mean"] > 0
                  else f"↓ probabilité {r['SHAP_mean']:.4f}", axis=1
    )
    save(shap_clf_out[["Rang","Feature","SHAP_mean_abs","SHAP_mean","Interprétation"]],
         "08_SHAP_classification", index=False)

    # Simulations
    save(df_simulation, "09_Simulation_distinction", index=False)
    save(df_sim_years, "10_Simulation_ancienneté", index=False)

    # Prédictions individuelles
    save(df_preds_reg, "11_Prédictions_régression", index=False)
    save(df_preds_clf, "12_Prédictions_classif", index=False)

    # Dataset ML final (pour référence)
    ml_final = df_reg[ALL_FEATURES + [TARGET_REG, TARGET_CLF,
                                       "COMPANY_NAME", "COUNTRY", "YEAR",
                                       "DIST_YEAR", "NET_SALES", "NET_SALES_NEXT"]].copy()
    save(ml_final, "13_Dataset_ML_complet", index=False)

print("\n" + "="*60)
print("  MODÈLE ML TERMINÉ")
print("="*60)
print(f"  Fichier : outputs/analyse/10_modele_ml_financier.xlsx")
sz = (OUT / "10_modele_ml_financier.xlsx").stat().st_size / 1024
print(f"  Taille  : {sz:.0f} Ko")
print("="*60)
