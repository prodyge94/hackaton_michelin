"""
Phase 3 — Analyse Exploratoire (EDA)
Sorties : outputs/figures/*.png
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
PALETTE_DIST = {1: "#f0c040", 2: "#e07020", 3: "#c00000"}


def save(fig, name):
    path = FIGURES / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.1  Impact financier avant/après distinction (HU/TH/VT)
# ─────────────────────────────────────────────────────────────────────────────
def plot_financial_impact():
    print("\n[3.1] Impact financier avant/après distinction")
    fin = pd.read_csv(PROCESSED / "financial_long.csv")
    fin = fin[fin["DISTINCTION_NUM"].isin([2, 3, 4])].copy()
    fin = fin[fin["YEARS_SINCE_FIRST_DISTINCTION"].between(-3, 3)]

    star_labels = {2: "1★", 3: "2★", 4: "3★"}
    colors = {2: "#f0c040", 3: "#e07020", 4: "#c00000"}

    for metric, ylabel in [
        ("NET_SALES", "Net Sales (€)"),
        ("EBITDA_MARGIN", "EBITDA Margin"),
        ("EMPLOYEE_GROWTH", "Employee Growth (%)"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for dist in [2, 3, 4]:
            sub = fin[fin["DISTINCTION_NUM"] == dist]
            if sub.empty:
                continue
            grp = sub.groupby("YEARS_SINCE_FIRST_DISTINCTION")[metric].mean()
            ax.plot(grp.index, grp.values, marker="o", label=star_labels[dist], color=colors[dist])
        ax.axvline(0, color="navy", linestyle="--", alpha=0.5, label="Distinction obtenue")
        ax.set_xlabel("Années depuis 1ère distinction")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} — fenêtre ±3 ans autour de la distinction")
        ax.legend()
        save(fig, f"3_1_{metric.lower()}_before_after.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3.2  Corrélation distinctions ↔ trafic hôtelier
# ─────────────────────────────────────────────────────────────────────────────
def plot_hotel_correlation():
    print("\n[3.2] Corrélation distinctions ↔ hôtels")
    master = pd.read_csv(PROCESSED / "master_table.csv")

    # Scatter nb_stars vs hotel_revenue_usd
    sub = master[master["hotel_revenue_usd"].notna() & master["nb_stars"].notna()].copy()
    fig, ax = plt.subplots(figsize=(9, 5))
    sc = ax.scatter(
        sub["nb_stars"],
        sub["hotel_revenue_usd"] / 1e6,
        c=sub["YEAR"],
        cmap="viridis",
        alpha=0.6,
        s=40,
    )
    plt.colorbar(sc, ax=ax, label="Année")
    ax.set_xlabel("Nb d'étoiles dans le pays")
    ax.set_ylabel("Revenue hôtelier (M USD)")
    ax.set_title("Étoiles Michelin vs Revenue hôtelier par pays/an")
    save(fig, "3_2_scatter_stars_hotel_revenue.png")

    # Heatmap corrélations
    num_cols = [
        "nb_distinctions_total", "nb_stars", "nb_bib_gourmand",
        "hotel_revenue_usd", "hotel_nb_bookings", "pct_international_bookings",
        "web_sessions", "web_sessions_growth", "years_since_first_mgc",
    ]
    num_cols = [c for c in num_cols if c in master.columns]
    corr = master[num_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        linewidths=0.5, ax=ax, vmin=-1, vmax=1,
    )
    ax.set_title("Matrice de corrélation — master_table")
    save(fig, "3_2_correlation_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3.3  Impact de l'arrivée du Guide (nouveau pays)
# ─────────────────────────────────────────────────────────────────────────────
def plot_new_country_impact():
    print("\n[3.3] Impact arrivée Guide dans nouveaux pays")
    master = pd.read_csv(PROCESSED / "master_table.csv")
    master = master[master["years_since_first_mgc"].between(-2, 3)]

    # Web sessions autour de l'arrivée
    ws = master.groupby("years_since_first_mgc")["web_sessions"].mean()
    hb = master.groupby("years_since_first_mgc")["hotel_nb_bookings"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(ws.index, ws.values, color="#2980b9")
    axes[0].axvline(0, color="red", linestyle="--", label="1ère édition Guide")
    axes[0].set_xlabel("Années depuis 1ère édition")
    axes[0].set_ylabel("Sessions web (moyenne pays)")
    axes[0].set_title("Trafic web autour de l'entrée dans le Guide")
    axes[0].legend()

    axes[1].bar(hb.index, hb.values, color="#27ae60")
    axes[1].axvline(0, color="red", linestyle="--", label="1ère édition Guide")
    axes[1].set_xlabel("Années depuis 1ère édition")
    axes[1].set_ylabel("Nb réservations hôtels (moyenne pays)")
    axes[1].set_title("Réservations hôtels autour de l'entrée dans le Guide")
    axes[1].legend()

    fig.tight_layout()
    save(fig, "3_3_new_country_impact.png")

    # Top pays avec le plus fort effet
    after = master[master["years_since_first_mgc"] >= 0]
    before = master[master["years_since_first_mgc"] < 0]
    if not before.empty and not after.empty:
        delta = (
            after.groupby("COUNTRY_NAME")["web_sessions"].mean()
            - before.groupby("COUNTRY_NAME")["web_sessions"].mean()
        ).dropna().sort_values(ascending=False).head(10)
        if not delta.empty:
            fig2, ax2 = plt.subplots(figsize=(10, 5))
            delta.plot(kind="bar", ax=ax2, color="#8e44ad")
            ax2.set_title("Top 10 pays - gain de sessions web apres entree Guide")
            ax2.set_ylabel("Delta sessions web (moy apres - moy avant)")
            ax2.tick_params(axis="x", rotation=45)
            save(fig2, "3_3_top_countries_web_gain.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3.4  Réservations TheFork par niveau de distinction
# ─────────────────────────────────────────────────────────────────────────────
def plot_fork_by_distinction():
    print("\n[3.4] TheFork bookings par distinction")
    fork = pd.read_csv(PROCESSED / "fork_agg.csv")
    pois = pd.read_csv(PROCESSED / "pois_clean.csv")

    # Mapper ID_RESTAURANT → DISTINCTION_NUM via pois (best match par identifier)
    pois_ref = (
        pois.sort_values("GUIDE_YEAR", ascending=False)
        .drop_duplicates("IDENTIFIER")[["IDENTIFIER", "DISTINCTION_NUM", "DISTINCTION"]]
    )
    fork["ID_RESTAURANT"] = pd.to_numeric(fork["ID_RESTAURANT"], errors="coerce")
    fork = fork.merge(pois_ref, left_on="ID_RESTAURANT", right_on="IDENTIFIER", how="left")
    fork = fork[fork["DISTINCTION_NUM"].notna()]

    labels = {0: "Selected", 1: "Bib Gourmand", 2: "1★", 3: "2★", 4: "3★"}
    fork["distinction_label"] = fork["DISTINCTION_NUM"].map(labels)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, source in zip(axes, ["TheFork", "MichelinGuide"]):
        sub = fork[fork["SOURCE"] == source]
        if sub.empty:
            ax.set_title(f"{source} — pas de données")
            continue
        order = [labels[k] for k in sorted(labels) if labels[k] in sub["distinction_label"].values]
        sns.boxplot(
            data=sub, x="distinction_label", y="nb_covers_total",
            order=order, ax=ax, palette="Set2",
        )
        ax.set_title(f"Couverts/mois — source : {source}")
        ax.set_xlabel("Niveau de distinction")
        ax.set_ylabel("Nb couverts par mois")
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Distribution des couverts selon la distinction Michelin")
    fig.tight_layout()
    save(fig, "3_4_fork_covers_by_distinction.png")


def main():
    print("=== Phase 3 — EDA ===")
    plot_financial_impact()
    plot_hotel_correlation()
    plot_new_country_impact()
    plot_fork_by_distinction()
    print(f"\nTous les graphiques dans : {FIGURES}")


if __name__ == "__main__":
    main()
