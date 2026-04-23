"""
Phase 1.1 — Nettoyage GM_POIs_by_year.csv
Sortie : data/processed/pois_clean.csv
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "Real" / "GM_POIs_by_year.csv"
OUTPUT = ROOT / "data" / "processed" / "pois_clean.csv"

DISTINCTION_MAP = {
    "MICHELIN_PLATE": 0,
    "BIB_GOURMAND": 1,
    "ONE_STAR": 2,
    "TWO_STARS": 3,
    "THREE_STARS": 4,
}

def normalize_distinction(val: str) -> str:
    """Corrige les valeurs corrompues par un matching partiel."""
    if pd.isna(val):
        return None
    for key in DISTINCTION_MAP:
        if key in str(val).upper().replace(" ", "_"):
            return key
    for key, fragment in [
        ("THREE_STARS", "THREE"),
        ("TWO_STARS", "TWO"),
        ("ONE_STAR", "ONE"),
        ("BIB_GOURMAND", "BIB"),
        ("MICHELIN_PLATE", "PLATE"),
    ]:
        if fragment in str(val).upper():
            return key
    return None


def main():
    print("=== Phase 1.1 — POIs clean ===")
    df = pd.read_csv(INPUT, encoding="latin1")
    print(f"Lignes brutes : {len(df)}")

    # Filtre années valides
    df = df[df["GUIDE_YEAR"].between(2017, 2025)]
    print(f"Après filtre année : {len(df)}")

    # Normaliser DISTINCTION
    df["DISTINCTION"] = df["DISTINCTION"].astype(str).apply(normalize_distinction)
    df = df[df["DISTINCTION"].notna()]
    print(f"Après filtre distinction valide : {len(df)}")

    # Dédoublonnage (IDENTIFIER, GUIDE_YEAR) — garder niveau le plus élevé
    df["DISTINCTION_NUM"] = df["DISTINCTION"].map(DISTINCTION_MAP)
    df = df.sort_values("DISTINCTION_NUM", ascending=False)
    df = df.drop_duplicates(subset=["IDENTIFIER", "GUIDE_YEAR"], keep="first")
    print(f"Après dédup (IDENTIFIER, GUIDE_YEAR) : {len(df)}")

    # FIRST_DISTINCTION_YEAR
    first_year = df.groupby("IDENTIFIER")["GUIDE_YEAR"].min().rename("FIRST_DISTINCTION_YEAR")
    df = df.merge(first_year, on="IDENTIFIER", how="left")

    # DISTINCTION_UPGRADED — comparaison avec année précédente
    df = df.sort_values(["IDENTIFIER", "GUIDE_YEAR"])
    df["_prev_num"] = df.groupby("IDENTIFIER")["DISTINCTION_NUM"].shift(1)
    df["DISTINCTION_UPGRADED"] = df["DISTINCTION_NUM"] > df["_prev_num"]
    df["DISTINCTION_UPGRADED"] = df["DISTINCTION_UPGRADED"].fillna(False)
    df = df.drop(columns=["_prev_num"])

    # GREEN_STAR doit être int
    df["GREEN_STAR"] = pd.to_numeric(df["GREEN_STAR"], errors="coerce").fillna(0).astype(int)

    cols_out = [
        "IDENTIFIER", "NAME", "CITY_NAME", "REGION_NAME", "COUNTRY_NAME",
        "DISTINCTION", "DISTINCTION_NUM", "GUIDE_YEAR",
        "FIRST_DISTINCTION_YEAR", "DISTINCTION_UPGRADED", "GREEN_STAR",
    ]
    df = df[cols_out]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"Sauvegardé : {OUTPUT}")

    # QA
    print("\n--- QA ---")
    print(f"Restaurants distincts : {df['IDENTIFIER'].nunique()}")
    print("\nNb distincts par pays et niveau :")
    qa = df.groupby(["COUNTRY_NAME", "DISTINCTION"])["IDENTIFIER"].nunique().reset_index()
    qa.columns = ["COUNTRY_NAME", "DISTINCTION", "nb_restaurants"]
    print(qa.to_string(index=False))

    dups = df.groupby(["IDENTIFIER", "GUIDE_YEAR"]).size()
    assert dups.max() == 1, "ERREUR : doublons (IDENTIFIER, GUIDE_YEAR) détectés !"
    print("\nOK : Pas de doublon (IDENTIFIER, GUIDE_YEAR)")


if __name__ == "__main__":
    main()
