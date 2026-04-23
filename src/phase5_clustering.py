"""
Phase 5 — Clustering des territoires (KMeans)
Sortie : data/processed/country_clusters.csv, outputs/figures/5_*.png
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
OUTPUT = PROCESSED / "country_clusters.csv"
FIGURES.mkdir(parents=True, exist_ok=True)

CLUSTER_FEATURES = [
    "hotel_revenue_growth_yoy",
    "web_sessions_growth",
    "distinction_density",
    "pct_international_bookings",
    "years_since_first_mgc",
]

CLUSTER_LABELS = {
    0: "Marché émergent",
    1: "Marché établi dynamique",
    2: "Marché mature stable",
    3: "Marché de niche",
}


def main():
    print("=== Phase 5 — Clustering territoires ===")
    master = pd.read_csv(PROCESSED / "master_table.csv")

    # Agréger par pays (moyenne sur toutes les années)
    country_df = master.groupby("COUNTRY_NAME")[CLUSTER_FEATURES].mean().reset_index()
    before = len(country_df)
    country_df = country_df.dropna(subset=CLUSTER_FEATURES)
    print(f"Pays avec données complètes : {len(country_df)} / {before}")

    if len(country_df) < 4:
        print("WARN : Pas assez de pays pour clusterer (min 4). Verifier les jointures des phases precedentes.")
        return

    X = country_df[CLUSTER_FEATURES].values
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    # ── Méthode du coude ──────────────────────────────────────────────────────
    k_range = range(2, min(9, len(country_df)))
    inertias = []
    silhouettes = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_sc)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_sc, km.labels_))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(list(k_range), inertias, "o-", color="#2980b9")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertie")
    axes[0].set_title("Méthode du coude")
    axes[1].plot(list(k_range), silhouettes, "s-", color="#27ae60")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette score")
    axes[1].set_title("Silhouette score")
    fig.tight_layout()
    fig.savefig(FIGURES / "5_elbow_silhouette.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Silhouettes par k : {dict(zip(k_range, [round(s, 3) for s in silhouettes]))}")

    # k optimal = meilleur silhouette
    k_opt = list(k_range)[int(np.argmax(silhouettes))]
    print(f"  k optimal (silhouette) : {k_opt}")

    # ── KMeans final ──────────────────────────────────────────────────────────
    km_final = KMeans(n_clusters=k_opt, random_state=42, n_init=10)
    country_df["cluster"] = km_final.fit_predict(X_sc)

    # ── PCA 2D ────────────────────────────────────────────────────────────────
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_sc)
    country_df["pc1"] = coords[:, 0]
    country_df["pc2"] = coords[:, 1]

    var_exp = pca.explained_variance_ratio_
    palette = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=(12, 8))
    for c in range(k_opt):
        mask = country_df["cluster"] == c
        label = CLUSTER_LABELS.get(c, f"Cluster {c}")
        ax.scatter(
            country_df.loc[mask, "pc1"],
            country_df.loc[mask, "pc2"],
            label=label,
            color=palette[c % len(palette)],
            s=80, alpha=0.85,
        )
    for _, row in country_df.iterrows():
        ax.annotate(
            row["COUNTRY_NAME"][:15],
            (row["pc1"], row["pc2"]),
            fontsize=7, alpha=0.7,
            xytext=(3, 3), textcoords="offset points",
        )
    ax.set_xlabel(f"PC1 ({var_exp[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({var_exp[1]:.1%} variance)")
    ax.set_title(f"Clustering territoires Michelin (k={k_opt}, PCA 2D)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "5_clusters_pca.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Description des clusters ──────────────────────────────────────────────
    print("\n--- Description des clusters ---")
    desc = country_df.groupby("cluster")[CLUSTER_FEATURES].mean().round(3)
    print(desc.to_string())

    # ── Sauvegarder ──────────────────────────────────────────────────────────
    cols_out = ["COUNTRY_NAME", "cluster"] + CLUSTER_FEATURES + ["pc1", "pc2"]
    country_df[cols_out].to_csv(OUTPUT, index=False)
    print(f"\nSauvegardé : {OUTPUT}")

    # Liste pays par cluster
    for c in range(k_opt):
        pays = country_df[country_df["cluster"] == c]["COUNTRY_NAME"].tolist()
        label = CLUSTER_LABELS.get(c, f"Cluster {c}")
        print(f"\n  Cluster {c} — {label} : {pays}")


if __name__ == "__main__":
    main()
