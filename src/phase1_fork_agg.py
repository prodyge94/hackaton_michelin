"""
Phase 1.4 — Agrégation GM_The_Fork_Bookings.csv par restaurant/mois
Sortie : data/processed/fork_agg.csv
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "Real" / "GM_The_Fork_Bookings.csv"
OUTPUT = ROOT / "data" / "processed" / "fork_agg.csv"

VALID_STATUSES = {"RECORDED"}


def main():
    print("=== Phase 1.4 — TheFork aggregation ===")
    df = pd.read_csv(INPUT, low_memory=False)
    print(f"Lignes brutes : {len(df)}")

    # SOURCE
    df["SOURCE"] = df["CAMPAIGN_NAME"].apply(
        lambda x: "TheFork" if str(x).strip() == "TheFork Network" else "MichelinGuide"
    )

    # Parse date
    df["BOOKING_DATE"] = pd.to_datetime(df["BOOKING_DATE"], errors="coerce")
    df = df[df["BOOKING_DATE"].notna()]
    df["YEAR"] = df["BOOKING_DATE"].dt.year
    df["MONTH"] = df["BOOKING_DATE"].dt.month

    # Revenue : TF_REVENUE pour TheFork, MICHELIN_REVENUE_EXCL_VAT pour MichelinGuide
    df["TF_REVENUE"] = pd.to_numeric(df["TF_REVENUE"], errors="coerce").fillna(0)
    df["MICHELIN_REVENUE_EXCL_VAT"] = pd.to_numeric(df["MICHELIN_REVENUE_EXCL_VAT"], errors="coerce").fillna(0)
    df["revenue"] = df.apply(
        lambda r: r["TF_REVENUE"] if r["SOURCE"] == "TheFork" else r["MICHELIN_REVENUE_EXCL_VAT"],
        axis=1,
    )

    # Comptage volumétrique (tous statuts RECORDED)
    df_all = df[df["BOOKING_STATUS"] == "RECORDED"].copy()

    vol_agg = df_all.groupby(["ID_RESTAURANT", "SOURCE", "YEAR", "MONTH"]).agg(
        nb_covers_total=("RESERVATION_ID", "nunique"),
        avg_party_size=("PARTY_SIZE", "mean"),
    ).reset_index()

    # Agrégation économique (revenue > 0 seulement)
    df_rev = df_all[df_all["revenue"] > 0].copy()
    eco_agg = df_rev.groupby(["ID_RESTAURANT", "SOURCE", "YEAR", "MONTH"]).agg(
        nb_covers=("RESERVATION_ID", "nunique"),
        total_revenue=("revenue", "sum"),
    ).reset_index()

    # Fusion
    agg = vol_agg.merge(eco_agg, on=["ID_RESTAURANT", "SOURCE", "YEAR", "MONTH"], how="left")
    agg["nb_covers"] = agg["nb_covers"].fillna(0).astype(int)
    agg["total_revenue"] = agg["total_revenue"].fillna(0)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(OUTPUT, index=False)
    print(f"Sauvegardé : {OUTPUT}")

    print("\n--- QA ---")
    print(f"Restaurants distincts : {agg['ID_RESTAURANT'].nunique()}")
    print(f"\nVolume par source :")
    print(agg.groupby("SOURCE")[["nb_covers_total", "total_revenue"]].sum().to_string())


if __name__ == "__main__":
    main()
