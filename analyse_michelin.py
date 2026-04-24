"""
Analyse Michelin — Axe 1 (Impact économique) + Axe 2 (Impact touristique)
Produit 9 fichiers XLSX dans outputs/analyse/
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path
import re

ROOT     = Path(__file__).resolve().parent
REAL     = ROOT / "Real"
OUT      = ROOT / "outputs" / "analyse"
OUT.mkdir(parents=True, exist_ok=True)

DISTINCTIONS_ORDER = [
    "MICHELIN_PLATE", "BIB_GOURMAND", "ONE_STAR", "TWO_STARS", "THREE_STARS"
]
DISTINCTION_LABEL = {
    "MICHELIN_PLATE": "Sélection",
    "BIB_GOURMAND":   "Bib Gourmand",
    "ONE_STAR":       "1 Étoile",
    "TWO_STARS":      "2 Étoiles",
    "THREE_STARS":    "3 Étoiles",
}
DISTINCTION_NUM = {
    "MICHELIN_PLATE": 0,
    "BIB_GOURMAND":   1,
    "ONE_STAR":       2,
    "TWO_STARS":      3,
    "THREE_STARS":    4,
}


def save(writer, df, sheet, index=True):
    df.to_excel(writer, sheet_name=sheet[:31], index=index)
    print(f"  -> {sheet} ({len(df):,} lignes)")


# ─────────────────────────────────────────────────────────────────────────────
# CHARGEMENT DES DONNÉES BRUTES
# ─────────────────────────────────────────────────────────────────────────────
print("\n[0] Chargement des données...")

pois = pd.read_csv(REAL / "GM_POIs_by_year.csv", low_memory=False)
fork = pd.read_csv(REAL / "GM_The_Fork_Bookings.csv", low_memory=False)
hotel = pd.read_csv(REAL / "GM_hotel_Bookings.csv", low_memory=False)
customers = pd.read_csv(REAL / "customers_information.csv", low_memory=False)
financial_raw = pd.read_csv(REAL / "POIs_Financial_HU_TH_VT_data.csv",
                            encoding="latin1", low_memory=False)
geo_country = pd.read_csv(REAL / "geo_info_per_country_guide_per_month.csv",
                          low_memory=False)
web = pd.read_csv(REAL / "user_and_sess_per_country_guide_per_month.csv",
                  low_memory=False)
media_w  = pd.read_csv(REAL / "export_Weekly_top_100_countries_in_volume_of_Articles_mentions_w_michelin.csv",
                       low_memory=False)
media_wo = pd.read_csv(REAL / "export_Weekly_top_100_countries_in_volume_of_Articles_mentions_without_michelin.csv",
                       low_memory=False)

# Parse MGC (séparateur ;)
mgc_raw = open(REAL / "all_year_first_MGC.csv", encoding="utf-8-sig").read()
mgc_rows = [l.strip().split(";") for l in mgc_raw.strip().split("\n")[1:] if ";" in l]
mgc = pd.DataFrame(mgc_rows, columns=["FIRST_MILLESIME", "COUNTRY"])
mgc["FIRST_MILLESIME"] = pd.to_numeric(mgc["FIRST_MILLESIME"], errors="coerce")
mgc["COUNTRY"] = mgc["COUNTRY"].str.strip()
print(f"  pois={len(pois):,}  fork={len(fork):,}  hotel={len(hotel):,}  "
      f"financial={len(financial_raw):,}  geo={len(geo_country):,}  "
      f"web={len(web):,}  mgc={len(mgc)}")


# ─────────────────────────────────────────────────────────────────────────────
# PRÉ-TRAITEMENT COMMUN
# ─────────────────────────────────────────────────────────────────────────────

# POIs : première distinction par restaurant
pois["DISTINCTION_NUM"] = pois["DISTINCTION"].map(DISTINCTION_NUM)
pois_first = (
    pois.sort_values(["IDENTIFIER", "GUIDE_YEAR"])
    .groupby("IDENTIFIER")
    .agg(
        FIRST_YEAR=("GUIDE_YEAR", "min"),
        FIRST_DISTINCTION=("DISTINCTION", "first"),
        COUNTRY_NAME=("COUNTRY_NAME", "first"),
        CITY_NAME=("CITY_NAME", "first"),
        REGION_NAME=("REGION_NAME", "first"),
    )
    .reset_index()
)
pois_first["FIRST_DISTINCTION_NUM"] = pois_first["FIRST_DISTINCTION"].map(DISTINCTION_NUM)

# Meilleur niveau par restaurant par année
pois_best = (
    pois.sort_values("DISTINCTION_NUM", ascending=False)
    .groupby(["IDENTIFIER", "GUIDE_YEAR"])
    .first()
    .reset_index()
)[["IDENTIFIER", "GUIDE_YEAR", "DISTINCTION", "DISTINCTION_NUM", "GREEN_STAR",
   "COUNTRY_NAME", "CITY_NAME"]]

# Fork : parse dates
fork["BOOKING_DATE"] = pd.to_datetime(fork["BOOKING_DATE"], errors="coerce")
fork["MEAL_DATE"]    = pd.to_datetime(fork["MEAL_DATE"],    errors="coerce")
fork["YEAR"]  = fork["MEAL_DATE"].dt.year
fork["MONTH"] = fork["MEAL_DATE"].dt.month
fork = fork[fork["BOOKING_STATUS"] == "RECORDED"]

# Hotel : parse dates
hotel["BOOKING_DATE"]  = pd.to_datetime(hotel["BOOKING_DATE"],  errors="coerce")
hotel["ARRIVAL_DATE"]  = pd.to_datetime(hotel["ARRIVAL_DATE"],  errors="coerce")
hotel["BOOKING_YEAR"]  = hotel["BOOKING_DATE"].dt.year
hotel["BOOKING_MONTH"] = hotel["BOOKING_DATE"].dt.month
hotel = hotel[hotel["BOOL_IS_INTERNAL_TEST"] != True]
hotel["REVENUE"] = hotel["REVENUE_IN_USD_APPROX"].fillna(hotel["REVENUE_IN_USD"])

# Web : parse date
web["PERIOD"] = pd.to_datetime(web["EVENT_DATE_MONTH"], errors="coerce")
web["YEAR"]   = web["PERIOD"].dt.year
web["MONTH"]  = web["PERIOD"].dt.month
web["COUNTRY_GUIDE"] = web["COUNTRY_GUIDE"].str.lower().str.strip()

# Geo : parse date
geo_country["PERIOD"] = pd.to_datetime(geo_country["EVENT_DATE_MONTH"], errors="coerce")
geo_country["YEAR"]   = geo_country["PERIOD"].dt.year
geo_country["MONTH"]  = geo_country["PERIOD"].dt.month

# Media : parse date
media_w["PERIOD"]   = pd.to_datetime(media_w["Period"], errors="coerce")
media_wo["PERIOD"]  = pd.to_datetime(media_wo["Period"], errors="coerce")


# ─────────────────────────────────────────────────────────────────────────────
# 1. AUDIT DES DONNÉES
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Audit des données...")

audit_rows = []
for name, df in [
    ("GM_POIs_by_year",        pois),
    ("GM_The_Fork_Bookings",   fork),
    ("GM_hotel_Bookings",      hotel),
    ("customers_information",  customers),
    ("Financial_HU_TH_VT",    financial_raw),
    ("geo_country_guide",      geo_country),
    ("web_sessions",           web),
    ("media_with_michelin",    media_w),
    ("media_without_michelin", media_wo),
    ("MGC_first_millesime",    mgc),
]:
    row = {
        "Dataset": name,
        "Lignes": len(df),
        "Colonnes": df.shape[1],
        "Valeurs_nulles_%": round(df.isnull().mean().mean() * 100, 1),
        "Doublons": df.duplicated().sum(),
    }
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]) or "DATE" in col.upper() or "PERIOD" in col.upper() or "YEAR" in col.upper():
            try:
                vals = pd.to_datetime(df[col], errors="coerce").dropna()
                if len(vals):
                    row["Date_min"] = str(vals.min().date()) if hasattr(vals.min(), "date") else str(vals.min())
                    row["Date_max"] = str(vals.max().date()) if hasattr(vals.max(), "date") else str(vals.max())
                    break
            except:
                pass
    audit_rows.append(row)

audit = pd.DataFrame(audit_rows)

with pd.ExcelWriter(OUT / "01_audit_donnees.xlsx", engine="openpyxl") as w:
    save(w, audit, "Vue d'ensemble", index=False)

    # Couverture POIs par pays et année
    coverage = pois.groupby(["COUNTRY_NAME", "GUIDE_YEAR"]).agg(
        nb_resos=("IDENTIFIER", "nunique"),
        nb_1star=("DISTINCTION", lambda x: (x == "ONE_STAR").sum()),
        nb_2stars=("DISTINCTION", lambda x: (x == "TWO_STARS").sum()),
        nb_3stars=("DISTINCTION", lambda x: (x == "THREE_STARS").sum()),
        nb_bib=("DISTINCTION", lambda x: (x == "BIB_GOURMAND").sum()),
        nb_green=("GREEN_STAR", "sum"),
    ).reset_index()
    save(w, coverage, "POIs par pays et année", index=False)

    # Couverture fork par pays
    fork_cov = fork.groupby("RESTAURANT_COUNTRY").agg(
        nb_reservations=("RESERVATION_ID", "count"),
        nb_restaurants=("ID_RESTAURANT", "nunique"),
        annee_min=("YEAR", "min"),
        annee_max=("YEAR", "max"),
        revenue_tf_total=("TF_REVENUE", "sum"),
        revenue_michelin_total=("MICHELIN_REVENUE_EXCL_VAT", "sum"),
    ).reset_index().sort_values("nb_reservations", ascending=False)
    save(w, fork_cov, "Fork par pays", index=False)

    # Couverture hôtel par pays destination
    hotel_cov = hotel.groupby("DESTINATION_COUNTRY").agg(
        nb_reservations=("BOOKING_ID", "count"),
        nb_hotels=("PROPERTY_ID", "nunique"),
        revenue_total_usd=("REVENUE", "sum"),
        annee_min=("BOOKING_YEAR", "min"),
        annee_max=("BOOKING_YEAR", "max"),
    ).reset_index().sort_values("nb_reservations", ascending=False)
    save(w, hotel_cov, "Hôtel par pays", index=False)

print("  -> 01_audit_donnees.xlsx")


# ─────────────────────────────────────────────────────────────────────────────
# 2. FINANCIAL EVENT STUDY (HU / TH / VT)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Event study financier...")

METRICS = ["NET_SALES", "EBITDA", "EBITDA_MARGIN", "GROSS_PROFIT",
           "NET_PROFIT_OR_LOSS", "TOTAL_PAYROLL_COSTS", "NET_OPERATING_INCOME",
           "GROSS_PROFIT_MARGIN", "NET_PROFIT_MARGIN", "OPERATING_PROFIT_MARGIN"]
YEARS_FIN = [2020, 2021, 2022, 2023, 2024]

# Pivot financial wide -> long
records = []
for yr in YEARS_FIN:
    sub = financial_raw[["D_U_N_S_NUMBER", "COMPANY_NAME", "COUNTRY",
                          "SEGMENT_MICHELIN", "ID_MICHELIN"]].copy()
    sub["YEAR"] = yr
    for m in METRICS:
        col = f"{m}_{yr}"
        sub[m] = pd.to_numeric(
            financial_raw[col].astype(str).str.replace(",", "."), errors="coerce"
        ) if col in financial_raw.columns else np.nan
    records.append(sub)

fin = pd.concat(records, ignore_index=True)

# Jointure avec POIs pour obtenir la première distinction
pois_key = pois_first[["IDENTIFIER", "FIRST_YEAR", "FIRST_DISTINCTION",
                         "FIRST_DISTINCTION_NUM"]].rename(
    columns={"IDENTIFIER": "ID_MICHELIN"}
)
fin = fin.merge(pois_key, on="ID_MICHELIN", how="left")

# Meilleure distinction par restaurant par année
pois_yr = pois_best[["IDENTIFIER", "GUIDE_YEAR", "DISTINCTION", "DISTINCTION_NUM"]].rename(
    columns={"IDENTIFIER": "ID_MICHELIN", "GUIDE_YEAR": "YEAR",
             "DISTINCTION": "DISTINCTION_YEAR", "DISTINCTION_NUM": "DISTINCTION_NUM_YEAR"}
)
fin = fin.merge(pois_yr, on=["ID_MICHELIN", "YEAR"], how="left")

# Années relatives depuis première distinction
fin["YEARS_SINCE_FIRST"] = fin["YEAR"] - fin["FIRST_YEAR"]

# Calcul growth year-over-year
fin = fin.sort_values(["ID_MICHELIN", "YEAR"])
fin["NET_SALES_GROWTH_YOY"] = fin.groupby("ID_MICHELIN")["NET_SALES"].pct_change()
fin["EMPLOYEES_GROWTH_YOY"] = fin.groupby("ID_MICHELIN")["TOTAL_PAYROLL_COSTS"].pct_change()

# Filtre outliers (croissance > 10x ou < -90%)
fin["NET_SALES_GROWTH_YOY"] = fin["NET_SALES_GROWTH_YOY"].clip(-0.9, 10)

# Résumé par année relative + distinction
event_fin = fin.groupby(["YEARS_SINCE_FIRST", "FIRST_DISTINCTION"]).agg(
    n_restaurants=("ID_MICHELIN", "nunique"),
    net_sales_median=("NET_SALES", "median"),
    net_sales_mean=("NET_SALES", "mean"),
    growth_yoy_median=("NET_SALES_GROWTH_YOY", "median"),
    growth_yoy_mean=("NET_SALES_GROWTH_YOY", "mean"),
    ebitda_median=("EBITDA", "median"),
    ebitda_margin_median=("EBITDA_MARGIN", "median"),
    gross_margin_median=("GROSS_PROFIT_MARGIN", "median"),
    net_margin_median=("NET_PROFIT_MARGIN", "median"),
    op_margin_median=("OPERATING_PROFIT_MARGIN", "median"),
).reset_index()
event_fin = event_fin[event_fin["YEARS_SINCE_FIRST"].between(-3, 5)]

# Résumé global par pays
fin_country = fin.groupby(["COUNTRY", "YEAR"]).agg(
    n_restaurants=("ID_MICHELIN", "nunique"),
    net_sales_total=("NET_SALES", "sum"),
    net_sales_median=("NET_SALES", "median"),
    ebitda_median=("EBITDA", "median"),
    growth_yoy_median=("NET_SALES_GROWTH_YOY", "median"),
    payroll_total=("TOTAL_PAYROLL_COSTS", "sum"),
).reset_index()

# Résumé par niveau de distinction
fin_dist = fin.groupby(["DISTINCTION_YEAR", "YEAR"]).agg(
    n_restaurants=("ID_MICHELIN", "nunique"),
    net_sales_median=("NET_SALES", "median"),
    growth_yoy_median=("NET_SALES_GROWTH_YOY", "median"),
    ebitda_median=("EBITDA", "median"),
    op_margin_median=("OPERATING_PROFIT_MARGIN", "median"),
).reset_index()

# Dataset complet par restaurant x année (pour ML)
fin_full = fin[["ID_MICHELIN", "COMPANY_NAME", "COUNTRY", "YEAR",
                "FIRST_YEAR", "FIRST_DISTINCTION", "YEARS_SINCE_FIRST",
                "DISTINCTION_YEAR", "DISTINCTION_NUM_YEAR",
                ] + METRICS + ["NET_SALES_GROWTH_YOY"]]

with pd.ExcelWriter(OUT / "02_financial_event_study.xlsx", engine="openpyxl") as w:
    save(w, event_fin, "Event_study_par_annee_rel", index=False)
    save(w, fin_country, "Par_pays_et_annee", index=False)
    save(w, fin_dist, "Par_distinction_et_annee", index=False)
    save(w, fin_full, "Dataset_complet", index=False)

print("  -> 02_financial_event_study.xlsx")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FORK — RÉSERVATIONS RESTAURANTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Réservations TheFork...")

# Jointure avec POIs par restaurant x année guide
fork["GUIDE_YEAR"] = fork["YEAR"]
fork_pois = fork.merge(
    pois_best[["IDENTIFIER", "GUIDE_YEAR", "DISTINCTION", "DISTINCTION_NUM"]].rename(
        columns={"IDENTIFIER": "ID_RESTAURANT"}
    ),
    on=["ID_RESTAURANT", "GUIDE_YEAR"], how="left"
)

# Summary mensuel par distinction
fork_monthly = fork_pois.groupby(
    ["YEAR", "MONTH", "DISTINCTION"]
).agg(
    nb_reservations=("RESERVATION_ID", "count"),
    nb_restaurants=("ID_RESTAURANT", "nunique"),
    party_size_mean=("PARTY_SIZE", "mean"),
    party_size_median=("PARTY_SIZE", "median"),
    tf_revenue_total=("TF_REVENUE", "sum"),
    michelin_revenue_total=("MICHELIN_REVENUE_EXCL_VAT", "sum"),
    tf_revenue_per_booking=("TF_REVENUE", "mean"),
).reset_index()

# Summary par pays x distinction x année
fork_country = fork_pois.groupby(
    ["RESTAURANT_COUNTRY", "YEAR", "DISTINCTION"]
).agg(
    nb_reservations=("RESERVATION_ID", "count"),
    nb_restaurants=("ID_RESTAURANT", "nunique"),
    party_size_mean=("PARTY_SIZE", "mean"),
    tf_revenue_total=("TF_REVENUE", "sum"),
    michelin_revenue_total=("MICHELIN_REVENUE_EXCL_VAT", "sum"),
).reset_index().sort_values(["RESTAURANT_COUNTRY", "YEAR", "DISTINCTION"])

# Revenue moyen par réservation par niveau de distinction
fork_rev_dist = fork_pois.groupby("DISTINCTION").agg(
    nb_reservations=("RESERVATION_ID", "count"),
    party_size_mean=("PARTY_SIZE", "mean"),
    party_size_median=("PARTY_SIZE", "median"),
    tf_revenue_mean=("TF_REVENUE", "mean"),
    tf_revenue_median=("TF_REVENUE", "median"),
    michelin_revenue_mean=("MICHELIN_REVENUE_EXCL_VAT", "mean"),
    michelin_revenue_total=("MICHELIN_REVENUE_EXCL_VAT", "sum"),
).reset_index()

# Top restaurants par réservations
fork_top_resto = fork_pois.groupby(
    ["ID_RESTAURANT", "RESTAURANT_NAME", "RESTAURANT_COUNTRY", "RESTAURANT_CITY",
     "RESTAURANT_AWARD_STAR"]
).agg(
    nb_reservations=("RESERVATION_ID", "count"),
    tf_revenue_total=("TF_REVENUE", "sum"),
    michelin_revenue_total=("MICHELIN_REVENUE_EXCL_VAT", "sum"),
    party_size_mean=("PARTY_SIZE", "mean"),
    first_booking_date=("BOOKING_DATE", "min"),
    last_booking_date=("BOOKING_DATE", "max"),
).reset_index().sort_values("nb_reservations", ascending=False)

# KPIs plateforme : TheFork Network vs Michelin Guide widget
fork_platform = fork_pois.groupby("CAMPAIGN_NAME").agg(
    nb_reservations=("RESERVATION_ID", "count"),
    nb_restaurants=("ID_RESTAURANT", "nunique"),
    party_size_mean=("PARTY_SIZE", "mean"),
    tf_revenue_total=("TF_REVENUE", "sum"),
    michelin_revenue_total=("MICHELIN_REVENUE_EXCL_VAT", "sum"),
).reset_index()

with pd.ExcelWriter(OUT / "03_fork_reservations.xlsx", engine="openpyxl") as w:
    save(w, fork_monthly, "Monthly_par_distinction", index=False)
    save(w, fork_country, "Par_pays_distinction_annee", index=False)
    save(w, fork_rev_dist, "Revenue_par_distinction", index=False)
    save(w, fork_top_resto, "Top_restaurants", index=False)
    save(w, fork_platform, "TheFork_vs_Michelin_widget", index=False)

print("  -> 03_fork_reservations.xlsx")


# ─────────────────────────────────────────────────────────────────────────────
# 4. HOTEL — RÉSERVATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4] Réservations hôtels...")

# KPIs globaux par pays destination x année
hotel_dest = hotel.groupby(
    ["DESTINATION_COUNTRY", "BOOKING_YEAR"]
).agg(
    nb_reservations=("BOOKING_ID", "count"),
    nb_hotels=("PROPERTY_ID", "nunique"),
    revenue_total_usd=("REVENUE", "sum"),
    revenue_mean_usd=("REVENUE", "mean"),
    duration_stay_mean=("DURATION_STAY", "mean"),
    duration_stay_median=("DURATION_STAY", "median"),
    pct_local=("LOCAL", lambda x: x.astype(str).str.lower().eq("true").mean()),
    pct_international=("LOCAL", lambda x: x.astype(str).str.lower().eq("false").mean()),
    pct_rebooking=("REBOOKING", lambda x: x.astype(str).str.lower().eq("true").mean()),
    pct_plus_user=("USER_PLUS_WHEN_BOOKING", lambda x: (x == "active").mean()),
    nb_adults_mean=("NUM_ADULTS", "mean"),
    nb_children_mean=("NUM_CHILDREN", "mean"),
    avg_room_price_mean=("AVG_ROOM_PRICE", "mean"),
    booking_to_stay_mean=("BOOKING_TO_STAY", "mean"),
).reset_index()

# Cross-border : analyse flux origine -> destination
hotel_xb = hotel[hotel["LOCAL"].astype(str).str.lower() == "false"].copy()
hotel_xb_flows = hotel_xb.groupby(
    ["BOOKING_ORIGIN_COUNTRY", "DESTINATION_COUNTRY"]
).agg(
    nb_reservations=("BOOKING_ID", "count"),
    revenue_total_usd=("REVENUE", "sum"),
    distance_mean=("DISTANCE", "mean"),
    duration_stay_mean=("DURATION_STAY", "mean"),
).reset_index().sort_values("nb_reservations", ascending=False)

# Segments clients : PLUS vs non-PLUS
hotel_plus = hotel.groupby(["USER_PLUS_WHEN_BOOKING", "BOOKING_YEAR"]).agg(
    nb_reservations=("BOOKING_ID", "count"),
    revenue_total_usd=("REVENUE", "sum"),
    revenue_mean_usd=("REVENUE", "mean"),
    duration_stay_mean=("DURATION_STAY", "mean"),
    avg_room_price_mean=("AVG_ROOM_PRICE", "mean"),
    pct_international=("LOCAL", lambda x: x.astype(str).str.lower().eq("false").mean()),
    pct_rebooking=("REBOOKING", lambda x: x.astype(str).str.lower().eq("true").mean()),
).reset_index()

# Cluster comportemental (déjà calculé dans les données)
hotel_cluster = hotel.groupby("CLUSTER").agg(
    nb_reservations=("BOOKING_ID", "count"),
    revenue_mean_usd=("REVENUE", "mean"),
    duration_stay_mean=("DURATION_STAY", "mean"),
    distance_mean=("DISTANCE", "mean"),
    pct_international=("LOCAL", lambda x: x.astype(str).str.lower().eq("false").mean()),
    pct_plus=("USER_PLUS_WHEN_BOOKING", lambda x: (x == "active").mean()),
    avg_room_price_mean=("AVG_ROOM_PRICE", "mean"),
).reset_index().sort_values("nb_reservations", ascending=False)

# Saisonnalité
hotel_season = hotel.groupby(["ARRIVAL_PERIOD", "BOOKING_YEAR"]).agg(
    nb_reservations=("BOOKING_ID", "count"),
    revenue_mean_usd=("REVENUE", "mean"),
    duration_stay_mean=("DURATION_STAY", "mean"),
).reset_index()

# Site Michelin Guide vs Tablet
hotel_site = hotel.groupby(["SITE_TYPE", "BOOKING_YEAR"]).agg(
    nb_reservations=("BOOKING_ID", "count"),
    revenue_total_usd=("REVENUE", "sum"),
    revenue_mean_usd=("REVENUE", "mean"),
    pct_plus=("USER_PLUS_WHEN_BOOKING", lambda x: (x == "active").mean()),
    pct_international=("LOCAL", lambda x: x.astype(str).str.lower().eq("false").mean()),
    duration_stay_mean=("DURATION_STAY", "mean"),
).reset_index()

with pd.ExcelWriter(OUT / "04_hotel_reservations.xlsx", engine="openpyxl") as w:
    save(w, hotel_dest, "Par_pays_destination_annee", index=False)
    save(w, hotel_xb_flows.head(200), "Flux_crossborder_top200", index=False)
    save(w, hotel_plus, "PLUS_vs_non_PLUS", index=False)
    save(w, hotel_cluster, "Clusters_comportementaux", index=False)
    save(w, hotel_season, "Saisonnalite", index=False)
    save(w, hotel_site, "Michelin_vs_Tablet", index=False)

print("  -> 04_hotel_reservations.xlsx")


# ─────────────────────────────────────────────────────────────────────────────
# 5. GÉO — CROSS-BORDER & ATTRACTIVITÉ
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5] Analyse géographique cross-border...")

# Standardiser country_guide pour join avec MGC
# MGC country -> code 2 lettres mapping depuis POIs
country_to_code = {
    "France": "fr", "Italy": "it", "Germany": "de", "Japan": "ja",
    "United States": "us", "Spain": "es", "Great Britain": "gb",
    "China": "zh", "Hong-Kong": "hk", "Singapore": "sg", "Thailand": "th",
    "Brazil": "br", "South Korea": "kr", "Belgium": "be", "Netherlands": "nl",
    "Switzerland": "ch", "Portugal": "pt", "Greece": "el", "Croatia": "hr",
    "Hungary": "hu", "Denmark": "da", "Norway": "no", "Finland": "fi",
    "Sweden": "sv", "Australia": "en-au", "Malaysia": "ms", "Macau": "zh-mo",
    "Taiwan": "zh-tw",
}
mgc["COUNTRY_GUIDE_CODE"] = mgc["COUNTRY"].map(country_to_code)

# Trafic total par country_guide x mois
geo_total = geo_country.groupby(
    ["COUNTRY_GUIDE", "PERIOD"]
).agg(
    total_sessions=("NB_SESS", "sum"),
    total_users=("NB_USERS", "sum"),
    nb_source_countries=("GEO_COUNTRY", "nunique"),
).reset_index()

# Cross-border : sessions dont GEO_COUNTRY != pays destination du guide
# On approxime avec le code guide (eg "fr" → France)
guide_country_map = {
    "fr": "France", "it": "Italy", "de": "Germany", "ja": "Japan",
    "us": "United States", "es": "Spain", "gb": "United Kingdom",
    "zh": "China", "hk": "Hong Kong", "sg": "Singapore", "th": "Thailand",
    "br": "Brazil", "kr": "South Korea", "be": "Belgium", "nl": "Netherlands",
    "ch": "Switzerland", "pt": "Portugal", "el": "Greece", "hr": "Croatia",
    "hu": "Hungary", "da": "Denmark", "no": "Norway", "fi": "Finland",
    "sv": "Sweden", "ms": "Malaysia", "tw": "Taiwan", "mx": "Mexico",
    "ar": "Argentina", "pl": "Poland",
}
geo_country["GUIDE_COUNTRY_NAME"] = geo_country["COUNTRY_GUIDE"].str.lower().map(guide_country_map)
geo_country["IS_CROSS_BORDER"] = (
    geo_country["GEO_COUNTRY"] != geo_country["GUIDE_COUNTRY_NAME"]
)

geo_xb = geo_country.groupby(["COUNTRY_GUIDE", "PERIOD"]).agg(
    total_sessions=("NB_SESS", "sum"),
    xb_sessions=("NB_SESS", lambda x: x[geo_country.loc[x.index, "IS_CROSS_BORDER"]].sum()),
    nb_source_countries=("GEO_COUNTRY", "nunique"),
).reset_index()
geo_xb["pct_cross_border"] = geo_xb["xb_sessions"] / geo_xb["total_sessions"].replace(0, np.nan)

# Top pays d'origine par guide
geo_origin = geo_country.groupby(
    ["COUNTRY_GUIDE", "GEO_COUNTRY"]
).agg(
    total_sessions=("NB_SESS", "sum"),
    total_users=("NB_USERS", "sum"),
).reset_index().sort_values(["COUNTRY_GUIDE", "total_sessions"], ascending=[True, False])
geo_origin_top = geo_origin.groupby("COUNTRY_GUIDE").head(10).reset_index(drop=True)

# KPIs par country_guide (agrégé sur toute la période)
geo_kpi = geo_xb.groupby("COUNTRY_GUIDE").agg(
    total_sessions_all=("total_sessions", "sum"),
    xb_sessions_all=("xb_sessions", "sum"),
    pct_xb_mean=("pct_cross_border", "mean"),
    pct_xb_median=("pct_cross_border", "median"),
    nb_src_countries_mean=("nb_source_countries", "mean"),
    nb_months=("PERIOD", "count"),
).reset_index()
geo_kpi["pct_xb_global"] = geo_kpi["xb_sessions_all"] / geo_kpi["total_sessions_all"].replace(0, np.nan)

# Jointure avec nb étoiles par pays
stars_country = pois.groupby("COUNTRY_NAME").agg(
    nb_resos_total=("IDENTIFIER", "nunique"),
    nb_stars_1=("DISTINCTION", lambda x: (x == "ONE_STAR").sum()),
    nb_stars_2=("DISTINCTION", lambda x: (x == "TWO_STARS").sum()),
    nb_stars_3=("DISTINCTION", lambda x: (x == "THREE_STARS").sum()),
    nb_bib=("DISTINCTION", lambda x: (x == "BIB_GOURMAND").sum()),
).reset_index()
stars_country["nb_stars_total"] = (
    stars_country["nb_stars_1"] + stars_country["nb_stars_2"] + stars_country["nb_stars_3"]
)

# Corrélations étoiles / cross-border (par pays)
# Mapping COUNTRY_NAME -> COUNTRY_GUIDE
geo_kpi_named = geo_kpi.copy()
geo_kpi_named["COUNTRY_NAME"] = geo_kpi_named["COUNTRY_GUIDE"].map(guide_country_map)
# Pour UK on normalise
geo_kpi_named["COUNTRY_NAME"] = geo_kpi_named["COUNTRY_NAME"].replace(
    {"United Kingdom": "Great Britain"}
)
geo_merged = geo_kpi_named.merge(
    stars_country, on="COUNTRY_NAME", how="inner"
)

# Table corrélations
corr_vars = ["total_sessions_all", "xb_sessions_all", "pct_xb_global",
             "nb_src_countries_mean", "nb_resos_total", "nb_stars_1",
             "nb_stars_2", "nb_stars_3", "nb_stars_total", "nb_bib"]
corr_table = geo_merged[[v for v in corr_vars if v in geo_merged.columns]].corr().round(3)

with pd.ExcelWriter(OUT / "05_geo_cross_border.xlsx", engine="openpyxl") as w:
    save(w, geo_xb, "Sessions_XB_par_guide_mois")
    save(w, geo_kpi, "KPI_par_country_guide")
    save(w, geo_merged, "Stars_vs_XB_par_pays", index=False)
    save(w, corr_table, "Correlation_stars_vs_XB")
    save(w, geo_origin_top, "Top_pays_origine_par_guide", index=False)

print("  -> 05_geo_cross_border.xlsx")


# ─────────────────────────────────────────────────────────────────────────────
# 6. WEB TRAFFIC — EFFET LANCEMENT MGC
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] Trafic web — effet lancement...")

# Jointure web sessions avec date premier MGC
# MGC country -> COUNTRY_GUIDE
mgc_join = mgc.copy()
mgc_join["COUNTRY_GUIDE"] = mgc_join["COUNTRY"].str.lower().str.strip()
mgc_code_map = {
    "france": "fr", "italy": "it", "germany": "de", "japan": "ja",
    "united states": "us", "spain": "es", "great britain": "gb",
    "china": "zh", "hong-kong": "hk", "singapore": "sg", "thailand": "th",
    "brazil": "br", "south korea": "kr", "belgium": "be", "netherlands": "nl",
    "switzerland": "ch", "portugal": "pt", "greece": "el", "croatia": "hr",
    "hungary": "hu", "deutschland": "de", "denmark": "da", "norway": "no",
    "finland": "fi", "austria": "at", "malaysia": "ms", "macau": "zh-mo",
    "taiwan": "zh-tw", "mexico": "mx", "argentina": "ar", "poland": "pl",
    "liechtenstein": "de-li", "luxembourg": "lb", "monaco": "fr-mc",
    "czech republic": "cs", "latvia": "lv", "lithuania": "lt", "estonia": "et",
    "malta": "mt", "qatar": "ar-qa", "philippines": "tl",
}
mgc_join["COUNTRY_GUIDE_CODE"] = mgc_join["COUNTRY"].str.lower().str.strip().map(mgc_code_map)

web_mgc = web.merge(
    mgc_join[["COUNTRY_GUIDE_CODE", "FIRST_MILLESIME", "COUNTRY"]].rename(
        columns={"COUNTRY_GUIDE_CODE": "COUNTRY_GUIDE", "COUNTRY": "COUNTRY_NAME_MGC"}
    ),
    on="COUNTRY_GUIDE", how="left"
)
web_mgc["YEARS_SINCE_MGC"] = web_mgc["YEAR"] - web_mgc["FIRST_MILLESIME"]

# Sessions par pays guide x mois : avec indicateur pré/post lancement
web_sessions = web_mgc[[
    "COUNTRY_GUIDE", "COUNTRY_NAME_MGC", "PERIOD", "YEAR", "MONTH",
    "FIRST_MILLESIME", "YEARS_SINCE_MGC", "NB_SESS", "NB_USERS"
]].sort_values(["COUNTRY_GUIDE", "PERIOD"])

# Growth MoM
web_sessions = web_sessions.sort_values(["COUNTRY_GUIDE", "PERIOD"])
web_sessions["NB_SESS_LAG1"] = web_sessions.groupby("COUNTRY_GUIDE")["NB_SESS"].shift(1)
web_sessions["SESS_GROWTH_MOM"] = (
    (web_sessions["NB_SESS"] - web_sessions["NB_SESS_LAG1"])
    / web_sessions["NB_SESS_LAG1"].replace(0, np.nan)
)
web_sessions["SESS_GROWTH_MOM"] = web_sessions["SESS_GROWTH_MOM"].clip(-1, 5)

# Résumé avant/après MGC
def prepost(df, col="NB_SESS"):
    pre  = df[df["YEARS_SINCE_MGC"] < 0][col]
    post = df[df["YEARS_SINCE_MGC"] >= 0][col]
    return {
        "pre_mean": pre.mean(), "pre_median": pre.median(),
        "post_mean": post.mean(), "post_median": post.median(),
        "uplift_mean": (post.mean() - pre.mean()) / pre.mean() if pre.mean() else np.nan,
        "uplift_median": (post.median() - pre.median()) / pre.median() if pre.median() else np.nan,
    }

# Par pays ayant des données pre ET post
web_prepost_rows = []
for cg, grp in web_sessions.groupby("COUNTRY_GUIDE"):
    if grp["YEARS_SINCE_MGC"].isna().all():
        continue
    has_pre  = (grp["YEARS_SINCE_MGC"] < 0).any()
    has_post = (grp["YEARS_SINCE_MGC"] >= 0).any()
    row = {"COUNTRY_GUIDE": cg,
           "COUNTRY_NAME": grp["COUNTRY_NAME_MGC"].iloc[0],
           "FIRST_MILLESIME": grp["FIRST_MILLESIME"].iloc[0],
           "HAS_PRE_DATA": has_pre,
           "HAS_POST_DATA": has_post,
           "N_MONTHS_PRE": (grp["YEARS_SINCE_MGC"] < 0).sum(),
           "N_MONTHS_POST": (grp["YEARS_SINCE_MGC"] >= 0).sum(),
           "SESS_TOTAL": grp["NB_SESS"].sum(),
           }
    if has_pre and has_post:
        pp = prepost(grp)
        row.update({k: round(v, 4) if pd.notna(v) else np.nan for k, v in pp.items()})
    web_prepost_rows.append(row)

web_prepost = pd.DataFrame(web_prepost_rows).sort_values("FIRST_MILLESIME")

# Aggregate par YEARS_SINCE_MGC
web_yrs = web_sessions.groupby("YEARS_SINCE_MGC").agg(
    nb_guides=("COUNTRY_GUIDE", "nunique"),
    sessions_mean=("NB_SESS", "mean"),
    sessions_median=("NB_SESS", "median"),
    sessions_total=("NB_SESS", "sum"),
    growth_mom_median=("SESS_GROWTH_MOM", "median"),
).reset_index()
web_yrs = web_yrs[web_yrs["YEARS_SINCE_MGC"].between(-3, 5)]

with pd.ExcelWriter(OUT / "06_web_traffic_lancement.xlsx", engine="openpyxl") as w:
    save(w, web_sessions, "Sessions_par_guide_mois")
    save(w, web_prepost, "Pre_Post_lancement_MGC", index=False)
    save(w, web_yrs, "Agregat_par_annee_relative", index=False)

print("  -> 06_web_traffic_lancement.xlsx")


# ─────────────────────────────────────────────────────────────────────────────
# 7. MEDIA — MENTIONS PRESSE
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7] Mentions media...")

media_w["TYPE"]  = "AVEC_MICHELIN"
media_wo["TYPE"] = "SANS_MICHELIN"
media_w  = media_w.rename(columns={"Volume (total)": "VOLUME", "Countries": "COUNTRY",
                                    "Period": "PERIOD_STR"})
media_wo = media_wo.rename(columns={"Volume (total)": "VOLUME", "Countries": "COUNTRY",
                                    "Period": "PERIOD_STR"})
media_w["PERIOD"]  = pd.to_datetime(media_w["PERIOD_STR"], errors="coerce")
media_wo["PERIOD"] = pd.to_datetime(media_wo["PERIOD_STR"], errors="coerce")

media_all = pd.concat([
    media_w[["TYPE", "PERIOD", "COUNTRY", "VOLUME"]],
    media_wo[["TYPE", "PERIOD", "COUNTRY", "VOLUME"]],
], ignore_index=True)
media_all["YEAR"]  = media_all["PERIOD"].dt.year
media_all["MONTH"] = media_all["PERIOD"].dt.month

# Pivot: avec vs sans Michelin
media_pivot = media_all.pivot_table(
    index=["COUNTRY", "YEAR", "MONTH"],
    columns="TYPE",
    values="VOLUME",
    aggfunc="sum",
).reset_index().fillna(0)
media_pivot.columns.name = None
media_pivot = media_pivot.rename(columns={
    "AVEC_MICHELIN":  "VOL_AVEC_MICHELIN",
    "SANS_MICHELIN":  "VOL_SANS_MICHELIN",
})
if "VOL_AVEC_MICHELIN" in media_pivot.columns and "VOL_SANS_MICHELIN" in media_pivot.columns:
    media_pivot["TOTAL_VOLUME"] = media_pivot["VOL_AVEC_MICHELIN"] + media_pivot["VOL_SANS_MICHELIN"]
    media_pivot["PCT_MICHELIN"] = (
        media_pivot["VOL_AVEC_MICHELIN"] / media_pivot["TOTAL_VOLUME"].replace(0, np.nan)
    ).round(4)

# KPIs par pays (agrégé)
media_country = media_pivot.groupby("COUNTRY").agg(
    vol_avec_michelin=("VOL_AVEC_MICHELIN", "sum"),
    vol_sans_michelin=("VOL_SANS_MICHELIN", "sum"),
    total_volume=("TOTAL_VOLUME", "sum"),
    pct_michelin_mean=("PCT_MICHELIN", "mean"),
    nb_semaines=("YEAR", "count"),
).reset_index().sort_values("vol_avec_michelin", ascending=False)

# Evolution mensuelle globale
media_monthly = media_pivot.groupby(["YEAR", "MONTH"]).agg(
    vol_avec_michelin=("VOL_AVEC_MICHELIN", "sum"),
    vol_sans_michelin=("VOL_SANS_MICHELIN", "sum"),
    total_volume=("TOTAL_VOLUME", "sum"),
    nb_pays=("COUNTRY", "count"),
).reset_index()
media_monthly["PCT_MICHELIN"] = (
    media_monthly["vol_avec_michelin"] / media_monthly["total_volume"].replace(0, np.nan)
).round(4)

# Jointure avec étoiles Michelin par pays
media_stars = media_country.merge(
    stars_country.rename(columns={"COUNTRY_NAME": "COUNTRY"}),
    on="COUNTRY", how="left"
)
media_stars_corr = media_stars[
    ["vol_avec_michelin", "vol_sans_michelin", "pct_michelin_mean",
     "nb_stars_total", "nb_stars_1", "nb_stars_2", "nb_stars_3",
     "nb_bib", "nb_resos_total"]
].dropna().corr().round(3)

with pd.ExcelWriter(OUT / "07_media_mentions.xlsx", engine="openpyxl") as w:
    save(w, media_pivot, "Hebdo_avec_vs_sans_michelin", index=False)
    save(w, media_country, "KPI_par_pays", index=False)
    save(w, media_monthly, "Evolution_mensuelle_globale", index=False)
    save(w, media_stars, "Stars_vs_Media_par_pays", index=False)
    save(w, media_stars_corr, "Correlation_stars_media")

print("  -> 07_media_mentions.xlsx")


# ─────────────────────────────────────────────────────────────────────────────
# 8. CORRÉLATIONS GLOBALES
# ─────────────────────────────────────────────────────────────────────────────
print("\n[8] Matrice de corrélations globale...")

# Master table pays : agrège toutes les sources
# Base : pays avec étoiles Michelin
stars_all = pois.groupby("COUNTRY_NAME").agg(
    nb_distinctions=("IDENTIFIER", "nunique"),
    nb_stars_1=("DISTINCTION", lambda x: (x == "ONE_STAR").sum()),
    nb_stars_2=("DISTINCTION", lambda x: (x == "TWO_STARS").sum()),
    nb_stars_3=("DISTINCTION", lambda x: (x == "THREE_STARS").sum()),
    nb_bib=("DISTINCTION", lambda x: (x == "BIB_GOURMAND").sum()),
    nb_green_star=("GREEN_STAR", "sum"),
    nb_guide_years=("GUIDE_YEAR", "nunique"),
    last_guide_year=("GUIDE_YEAR", "max"),
).reset_index()
stars_all["nb_stars_total"] = (
    stars_all["nb_stars_1"] + stars_all["nb_stars_2"] + stars_all["nb_stars_3"]
)
stars_all["COUNTRY_NAME_STD"] = stars_all["COUNTRY_NAME"]

# Fork par pays
fork_agg = fork_pois.groupby("RESTAURANT_COUNTRY").agg(
    fork_total_reservations=("RESERVATION_ID", "count"),
    fork_total_tf_revenue=("TF_REVENUE", "sum"),
    fork_total_michelin_revenue=("MICHELIN_REVENUE_EXCL_VAT", "sum"),
    fork_party_size_mean=("PARTY_SIZE", "mean"),
    fork_nb_restaurants=("ID_RESTAURANT", "nunique"),
).reset_index().rename(columns={"RESTAURANT_COUNTRY": "COUNTRY_NAME_STD"})

# Hôtel par pays destination
hotel_agg = hotel.groupby("DESTINATION_COUNTRY").agg(
    hotel_nb_reservations=("BOOKING_ID", "count"),
    hotel_revenue_total=("REVENUE", "sum"),
    hotel_duration_stay_mean=("DURATION_STAY", "mean"),
    hotel_pct_international=("LOCAL", lambda x: x.astype(str).str.lower().eq("false").mean()),
    hotel_pct_plus=("USER_PLUS_WHEN_BOOKING", lambda x: (x == "active").mean()),
    hotel_avg_room_price=("AVG_ROOM_PRICE", "mean"),
).reset_index().rename(columns={"DESTINATION_COUNTRY": "COUNTRY_NAME_STD"})

# Geo XB par pays
geo_kpi2 = geo_merged.rename(columns={"COUNTRY_NAME": "COUNTRY_NAME_STD"})[[
    "COUNTRY_NAME_STD", "total_sessions_all", "xb_sessions_all",
    "pct_xb_global", "nb_src_countries_mean"
]]

# Media par pays
media_agg = media_country.rename(columns={"COUNTRY": "COUNTRY_NAME_STD"})[[
    "COUNTRY_NAME_STD", "vol_avec_michelin", "pct_michelin_mean"
]]

# Merge all
master = stars_all.merge(fork_agg, on="COUNTRY_NAME_STD", how="left")
master = master.merge(hotel_agg, on="COUNTRY_NAME_STD", how="left")
master = master.merge(geo_kpi2, on="COUNTRY_NAME_STD", how="left")
master = master.merge(media_agg, on="COUNTRY_NAME_STD", how="left")
master = master.merge(
    mgc[["COUNTRY", "FIRST_MILLESIME"]].rename(
        columns={"COUNTRY": "COUNTRY_NAME_STD"}
    ),
    on="COUNTRY_NAME_STD", how="left"
)
master["GUIDE_AGE_2025"] = 2025 - master["FIRST_MILLESIME"]

# Matrice corrélations sur variables numériques
num_cols = master.select_dtypes(include=[np.number]).columns.tolist()
corr_global = master[num_cols].corr().round(3)

# Focus corrélations clés
key_vars = [
    "nb_stars_total", "nb_distinctions", "GUIDE_AGE_2025",
    "fork_total_reservations", "fork_total_michelin_revenue",
    "hotel_nb_reservations", "hotel_revenue_total", "hotel_pct_international",
    "total_sessions_all", "xb_sessions_all", "pct_xb_global",
    "vol_avec_michelin", "pct_michelin_mean",
]
key_vars = [v for v in key_vars if v in master.columns]
corr_key = master[key_vars].corr().round(3)

with pd.ExcelWriter(OUT / "08_correlations.xlsx", engine="openpyxl") as w:
    save(w, master, "Master_table_pays", index=False)
    save(w, corr_global, "Correlation_globale")
    save(w, corr_key, "Correlation_variables_cles")

print("  -> 08_correlations.xlsx")


# ─────────────────────────────────────────────────────────────────────────────
# 9. DATASET ML — PRÊT POUR MODÈLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n[9] Dataset ML...")

"""
Problématique ML choisie :
  Prédire le volume de réservations (Fork) d'un restaurant l'année N+1
  en fonction de son niveau de distinction, son ancienneté dans le Guide,
  le trafic web cross-border de son pays, et les mentions media.

Features:
  - DISTINCTION_NUM (niveau 0-4)
  - YEARS_IN_GUIDE (nb années dans le guide)
  - COUNTRY_NB_STARS_TOTAL (densité étoiles pays)
  - COUNTRY_GUIDE_AGE (ancienneté guide pays)
  - WEB_SESSIONS_COUNTRY (trafic web pays N)
  - WEB_PCT_XB_COUNTRY (% cross-border pays N)
  - MEDIA_MICHELIN_COUNTRY (mentions presse pays N)

Target:
  - FORK_RESERVATIONS_NEXT_YEAR (réservations N+1 par restaurant)
  - FORK_REVENUE_NEXT_YEAR (revenue N+1 par restaurant)
"""

# Base : réservations fork par restaurant x année
fork_yearly = fork_pois.groupby(["ID_RESTAURANT", "RESTAURANT_COUNTRY", "YEAR"]).agg(
    nb_reservations=("RESERVATION_ID", "count"),
    tf_revenue=("TF_REVENUE", "sum"),
    michelin_revenue=("MICHELIN_REVENUE_EXCL_VAT", "sum"),
    party_size_mean=("PARTY_SIZE", "mean"),
).reset_index()

# Jointure distinctions par restaurant x année
fork_yearly = fork_yearly.merge(
    pois_best[["IDENTIFIER", "GUIDE_YEAR", "DISTINCTION", "DISTINCTION_NUM",
               "COUNTRY_NAME"]].rename(
        columns={"IDENTIFIER": "ID_RESTAURANT", "GUIDE_YEAR": "YEAR"}
    ),
    on=["ID_RESTAURANT", "YEAR"], how="left"
)

# Jointure première année dans le guide
fork_yearly = fork_yearly.merge(
    pois_first[["IDENTIFIER", "FIRST_YEAR"]].rename(
        columns={"IDENTIFIER": "ID_RESTAURANT"}
    ),
    on="ID_RESTAURANT", how="left"
)
fork_yearly["YEARS_IN_GUIDE"] = fork_yearly["YEAR"] - fork_yearly["FIRST_YEAR"]

# Features pays : web sessions
web_country_yr = web_sessions.groupby(
    ["COUNTRY_GUIDE", "YEAR"]
).agg(
    web_sessions_total=("NB_SESS", "sum"),
    web_users_total=("NB_USERS", "sum"),
).reset_index()

# Enrichir avec étoiles pays
stars_per_year = pois.groupby(["COUNTRY_NAME", "GUIDE_YEAR"]).agg(
    country_nb_distinctions=("IDENTIFIER", "nunique"),
    country_nb_stars=("DISTINCTION_NUM", lambda x: (x >= 2).sum()),
).reset_index().rename(columns={"GUIDE_YEAR": "YEAR"})

fork_yearly = fork_yearly.merge(
    stars_per_year,
    on=["COUNTRY_NAME", "YEAR"], how="left"
)

# Features media (annualisées)
media_annual = media_pivot.groupby(["COUNTRY", "YEAR"]).agg(
    vol_michelin_annual=("VOL_AVEC_MICHELIN", "sum"),
    pct_michelin_annual=("PCT_MICHELIN", "mean"),
).reset_index().rename(columns={"COUNTRY": "RESTAURANT_COUNTRY"})

fork_yearly = fork_yearly.merge(media_annual, on=["RESTAURANT_COUNTRY", "YEAR"], how="left")

# Cible : réservations année suivante (shift)
fork_yearly = fork_yearly.sort_values(["ID_RESTAURANT", "YEAR"])
fork_yearly["TARGET_reservations_N1"] = fork_yearly.groupby("ID_RESTAURANT")["nb_reservations"].shift(-1)
fork_yearly["TARGET_tf_revenue_N1"]   = fork_yearly.groupby("ID_RESTAURANT")["tf_revenue"].shift(-1)
fork_yearly["GROWTH_reservations"]    = (
    fork_yearly["TARGET_reservations_N1"] / fork_yearly["nb_reservations"].replace(0, np.nan) - 1
).clip(-1, 5)

# Dataset final ML
ML_FEATURES = [
    "ID_RESTAURANT", "RESTAURANT_COUNTRY", "YEAR",
    "DISTINCTION", "DISTINCTION_NUM", "YEARS_IN_GUIDE",
    "nb_reservations", "tf_revenue", "party_size_mean",
    "country_nb_distinctions", "country_nb_stars",
    "vol_michelin_annual", "pct_michelin_annual",
    "TARGET_reservations_N1", "TARGET_tf_revenue_N1", "GROWTH_reservations",
]
ml_df = fork_yearly[[c for c in ML_FEATURES if c in fork_yearly.columns]].copy()
ml_df = ml_df[ml_df["YEAR"] < ml_df["YEAR"].max()]  # supprimer dernière année (pas de N+1)

# Stats sur le dataset ML
ml_stats = ml_df.describe().T.reset_index()
ml_stats.columns = ["Variable"] + ml_stats.columns[1:].tolist()

# Corrélations features -> target
ml_corr = ml_df.select_dtypes(include=[np.number]).corr()[
    ["TARGET_reservations_N1", "GROWTH_reservations"]
].sort_values("TARGET_reservations_N1", ascending=False).round(3)

# Profil par distinction (pour interprétation ML)
ml_profil = ml_df.groupby("DISTINCTION").agg(
    n=("ID_RESTAURANT", "count"),
    reservations_mean=("nb_reservations", "mean"),
    reservations_median=("nb_reservations", "median"),
    growth_median=("GROWTH_reservations", "median"),
    target_N1_mean=("TARGET_reservations_N1", "mean"),
    party_size_mean=("party_size_mean", "mean"),
    revenue_mean=("tf_revenue", "mean"),
).reset_index()

with pd.ExcelWriter(OUT / "09_dataset_ml.xlsx", engine="openpyxl") as w:
    save(w, ml_df, "Dataset_ML_complet", index=False)
    save(w, ml_stats, "Stats_descriptives", index=False)
    save(w, ml_corr, "Correlations_features_target")
    save(w, ml_profil, "Profil_par_distinction", index=False)

print("  -> 09_dataset_ml.xlsx")


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHÈSE FINALE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  ANALYSE TERMINÉE")
print("="*60)
files = list(OUT.glob("*.xlsx"))
for f in sorted(files):
    size = f.stat().st_size / 1024
    print(f"  {f.name:<45} {size:>8.0f} Ko")
print(f"\n  Total : {len(files)} fichiers dans {OUT}")
print("="*60)
