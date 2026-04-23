"""
Phase 1.3 — Agrégation GM_hotel_Bookings.csv par pays/mois
Sortie : data/processed/hotel_agg.csv
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "Real" / "GM_hotel_Bookings.csv"
OUTPUT = ROOT / "data" / "processed" / "hotel_agg.csv"

CANCELLED_STATUSES = {"cancelled", "cancelwh", "failed", "noshow"}


def main():
    print("=== Phase 1.3 — Hotel aggregation ===")
    df = pd.read_csv(INPUT, low_memory=False)
    print(f"Lignes brutes : {len(df)}")

    # Filtre annulations
    df["BOOKING_STATUS"] = df["BOOKING_STATUS"].astype(str).str.lower().str.strip()
    before = len(df)
    df = df[~df["BOOKING_STATUS"].isin(CANCELLED_STATUSES)]
    print(f"Après filtre annulations : {len(df)} (retirés : {before - len(df)})")

    # Parse date
    df["ARRIVAL_DATE"] = pd.to_datetime(df["ARRIVAL_DATE"], errors="coerce")
    df = df[df["ARRIVAL_DATE"].notna()]
    df["YEAR"] = df["ARRIVAL_DATE"].dt.year
    df["MONTH"] = df["ARRIVAL_DATE"].dt.month

    # QA dates
    bad_dates = df[(df["YEAR"] < 2018) | (df["YEAR"] > 2025)]
    if len(bad_dates):
        print(f"WARN : Dates aberrantes (hors 2018-2025) : {len(bad_dates)} lignes supprimees")
        df = df[(df["YEAR"] >= 2018) & (df["YEAR"] <= 2025)]

    # LOCAL → bool
    df["LOCAL"] = df["LOCAL"].astype(str).str.lower().isin(["true", "1", "yes"])

    # REVENUE_IN_USD_APPROX numérique
    df["REVENUE_IN_USD_APPROX"] = pd.to_numeric(df["REVENUE_IN_USD_APPROX"], errors="coerce")
    df["DURATION_STAY"] = pd.to_numeric(df["DURATION_STAY"], errors="coerce")
    df["AVG_ROOM_PRICE"] = pd.to_numeric(df["AVG_ROOM_PRICE"], errors="coerce")

    # Agrégation
    agg = df.groupby(["DESTINATION_COUNTRY", "YEAR", "MONTH"]).agg(
        nb_bookings=("BOOKING_ID", "count"),
        total_revenue_usd=("REVENUE_IN_USD_APPROX", "sum"),
        avg_stay_duration=("DURATION_STAY", "mean"),
        avg_room_price=("AVG_ROOM_PRICE", "mean"),
        nb_international=("LOCAL", lambda x: (~x).sum()),
    ).reset_index()

    agg["pct_international"] = agg["nb_international"] / agg["nb_bookings"]
    agg["YEAR_MONTH"] = agg["YEAR"].astype(str) + "-" + agg["MONTH"].astype(str).str.zfill(2)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(OUTPUT, index=False)
    print(f"Sauvegardé : {OUTPUT}")

    # QA
    print("\n--- QA ---")
    by_country = agg.groupby("DESTINATION_COUNTRY")["nb_bookings"].sum().sort_values(ascending=False)
    print("Top 15 pays par volume :")
    print(by_country.head(15).to_string())
    print(f"\nPériodes : {agg['YEAR'].min()}–{agg['YEAR'].max()}")


if __name__ == "__main__":
    main()
