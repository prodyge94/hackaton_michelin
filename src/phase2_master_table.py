"""
Phase 2 — Construction de la table analytique maitre (pays x annee)
Sortie : data/processed/master_table.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
INPUT_MGC = ROOT / "Real" / "all_year_first_MGC.csv"
OUTPUT = PROCESSED / "master_table.csv"

# ISO3 hotel -> COUNTRY_NAME dans pois_clean
ISO3_TO_POIS = {
    "ARE": "United Arab Emirates",
    "ARG": "Argentina",
    "AUT": "Austria",
    "BEL": "Belgium",
    "BRA": "Brazil",
    "CAN": "Canada",
    "CHE": "Switzerland",
    "CHN": "China Mainland",
    "HKG": "Hong Kong",
    "TWN": "Taiwan",
    "HRV": "Croatia",
    "CZE": "Czech Republic",
    "DNK": "Denmark",
    "EST": "Estonia",
    "FIN": "Finland",
    "FRA": "France",
    "DEU": "Germany",
    "GBR": "United Kingdom",
    "GRC": "Greece",
    "HUN": "Hungary",
    "IRL": "Republic of Ireland",
    "ISL": "Iceland",
    "ITA": "Italy",
    "JPN": "Japan",
    "KOR": "South Korea",
    "LTU": "Lithuania",
    "LUX": "Luxembourg",
    "LVA": "Latvia",
    "MAC": "Macau",
    "MLT": "Malta",
    "MEX": "Mexico",
    "MYS": "Malaysia",
    "NLD": "Netherlands",
    "NOR": "Norway",
    "PHL": "Philippines",
    "POL": "Poland",
    "PRT": "Portugal",
    "QAT": "Qatar",
    "SRB": "Serbia",
    "SAU": "Saudi Arabia",
    "SWE": "Sweden",
    "SGP": "Singapore",
    "SVN": "Slovenia",
    "ESP": "Spain",
    "THA": "Thailand",
    "TUR": "Turkey",
    "USA": "United States",
    "VNM": "Vietnam",
    "MCO": "Monaco",
    "AND": "Andorra",
    "RUS": "Russia",
    "SMR": "San Marino",
}

# MGC country name -> pois COUNTRY_NAME (normalisation)
MGC_TO_POIS = {
    "Deutschland": "Germany",
    "Italia": "Italy",
    "Great Britain": "United Kingdom",
    "Hong-Kong": "Hong Kong",
    "USA": "United States",
    "San Marin": "San Marino",
    "Republic of Ireland": "Republic of Ireland",
}


def normalize_country(name: str) -> str:
    return MGC_TO_POIS.get(name, name)


def main():
    print("=== Phase 2 - Master table ===")

    pois = pd.read_csv(PROCESSED / "pois_clean.csv")
    hotel = pd.read_csv(PROCESSED / "hotel_agg.csv")
    web = pd.read_csv(PROCESSED / "web_traffic_clean.csv")
    mgc = pd.read_csv(INPUT_MGC, sep=";")
    mgc.columns = mgc.columns.str.strip().str.lstrip("\ufeff")
    mgc["FIRST_MILLESIME"] = pd.to_numeric(mgc["FIRST_MILLESIME"], errors="coerce")
    mgc["COUNTRY_POIS"] = mgc["COUNTRY"].str.strip().apply(normalize_country)

    # -- 1. Agregation POIs par (COUNTRY_NAME, GUIDE_YEAR) -------------------
    pois["is_star"] = pois["DISTINCTION"].isin(["ONE_STAR", "TWO_STARS", "THREE_STARS"]).astype(int)
    pois["is_bib"] = (pois["DISTINCTION"] == "BIB_GOURMAND").astype(int)
    pois["is_1star"] = (pois["DISTINCTION"] == "ONE_STAR").astype(int)
    pois["is_2stars"] = (pois["DISTINCTION"] == "TWO_STARS").astype(int)
    pois["is_3stars"] = (pois["DISTINCTION"] == "THREE_STARS").astype(int)

    pois_agg = pois.groupby(["COUNTRY_NAME", "GUIDE_YEAR"]).agg(
        nb_distinctions_total=("IDENTIFIER", "count"),
        nb_stars_1=("is_1star", "sum"),
        nb_stars_2=("is_2stars", "sum"),
        nb_stars_3=("is_3stars", "sum"),
        nb_bib_gourmand=("is_bib", "sum"),
        nb_stars=("is_star", "sum"),
    ).reset_index()
    pois_agg["distinction_density"] = pois_agg["nb_distinctions_total"]
    pois_agg = pois_agg.rename(columns={"GUIDE_YEAR": "YEAR"})

    # -- 2. Hotel annuel (ISO3 -> COUNTRY_NAME) ------------------------------
    hotel["COUNTRY_NAME"] = hotel["DESTINATION_COUNTRY"].map(ISO3_TO_POIS)
    hotel_annual = hotel.groupby(["COUNTRY_NAME", "YEAR"]).agg(
        hotel_revenue_usd=("total_revenue_usd", "sum"),
        hotel_nb_bookings=("nb_bookings", "sum"),
        pct_international_bookings=("pct_international", "mean"),
    ).reset_index()
    hotel_annual = hotel_annual[hotel_annual["COUNTRY_NAME"].notna()]

    # -- 3. Web annuel -------------------------------------------------------
    web_annual = web.groupby(["COUNTRY_NAME", "YEAR"]).agg(
        web_sessions=("NB_SESS", "sum"),
        web_users=("NB_USERS", "sum"),
        first_millesime=("FIRST_MILLESIME", "first"),
    ).reset_index()
    web_annual = web_annual[web_annual["COUNTRY_NAME"].notna()]
    web_annual = web_annual.sort_values(["COUNTRY_NAME", "YEAR"])
    web_annual["web_sessions_growth"] = web_annual.groupby("COUNTRY_NAME")["web_sessions"].pct_change()

    # -- 4. Merge ------------------------------------------------------------
    master = pois_agg.merge(hotel_annual, on=["COUNTRY_NAME", "YEAR"], how="left")
    master = master.merge(web_annual, on=["COUNTRY_NAME", "YEAR"], how="left")

    # -- 5. YEARS_SINCE_FIRST_MGC --------------------------------------------
    mgc_map = dict(zip(mgc["COUNTRY_POIS"], mgc["FIRST_MILLESIME"]))
    master["FIRST_MILLESIME"] = master["COUNTRY_NAME"].map(mgc_map).combine_first(
        master.get("first_millesime", pd.Series(dtype=float))
    )
    master["years_since_first_mgc"] = master["YEAR"] - master["FIRST_MILLESIME"]
    master["is_new_territory"] = (master["years_since_first_mgc"].between(0, 1)).astype(int)

    # -- 6. Revenue growth YoY (cible modele) --------------------------------
    master = master.sort_values(["COUNTRY_NAME", "YEAR"])
    master["hotel_revenue_growth_yoy"] = master.groupby("COUNTRY_NAME")["hotel_revenue_usd"].pct_change()

    # -- 7. Colonnes finales -------------------------------------------------
    cols_out = [
        "COUNTRY_NAME", "YEAR",
        "nb_distinctions_total", "nb_stars", "nb_stars_1", "nb_stars_2", "nb_stars_3",
        "nb_bib_gourmand", "distinction_density",
        "hotel_revenue_usd", "hotel_nb_bookings", "pct_international_bookings",
        "hotel_revenue_growth_yoy",
        "web_sessions", "web_users", "web_sessions_growth",
        "years_since_first_mgc", "FIRST_MILLESIME", "is_new_territory",
    ]
    cols_out = [c for c in cols_out if c in master.columns]
    master = master[cols_out]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(OUTPUT, index=False)
    print(f"Sauvegarde : {OUTPUT}")
    print(f"Shape : {master.shape}")
    print(f"Pays : {master['COUNTRY_NAME'].nunique()}, Annees : {sorted(master['YEAR'].unique())}")

    hotel_match = master["hotel_revenue_usd"].notna().sum()
    web_match = master["web_sessions"].notna().sum()
    print(f"Lignes avec hotel : {hotel_match}/{len(master)} = {hotel_match/len(master):.1%}")
    print(f"Lignes avec web   : {web_match}/{len(master)} = {web_match/len(master):.1%}")
    print("\nApercu :")
    print(master.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
