"""
Phase 1.5 — Nettoyage trafic web Guide Michelin par pays/mois
Sortie : data/processed/web_traffic_clean.csv
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_WEB = ROOT / "Real" / "user_and_sess_per_country_guide_per_month.csv"
INPUT_MGC = ROOT / "Real" / "all_year_first_MGC.csv"
OUTPUT = ROOT / "data" / "processed" / "web_traffic_clean.csv"

# Mapping code Michelin Guide -> nom pays MGC
GUIDE_CODE_TO_COUNTRY = {
    "ae-az": "United Arab Emirates",
    "ae-du": "United Arab Emirates",
    "ar": "Argentina",
    "at": "Austria",
    "be": "Belgium",
    "br": "Brazil",
    "pt_BR": "Brazil",
    "ca": "Canada",
    "ch": "Switzerland",
    "zh_CN": "China",
    "zh_HK": "Hong-Kong",
    "zh_TW": "Taiwan",
    "hr": "Croatia",
    "cz": "Czech Republic",
    "dk": "Denmark",
    "ee": "Estonia",
    "en": "Great Britain",
    "fi": "Finland",
    "fr": "France",
    "de": "Deutschland",
    "gb": "Great Britain",
    "gr": "Greece",
    "hk": "Hong-Kong",
    "hu": "Hungary",
    "ie": "Republic of Ireland",
    "is": "Iceland",
    "it": "Italia",
    "ja": "Japan",
    "jp": "Japan",
    "ko": "South Korea",
    "kr": "South Korea",
    "lt": "Lithuania",
    "lu": "Luxembourg",
    "lv": "Latvia",
    "mo": "Macau",
    "mt": "Malta",
    "mx": "Mexico",
    "my": "Malaysia",
    "nl": "Netherlands",
    "no": "Norway",
    "ph": "Philippines",
    "pl": "Poland",
    "pt": "Portugal",
    "pt_PT": "Portugal",
    "qa": "Qatar",
    "rs": "Serbia",
    "sa": "Saudi Arabia",
    "se": "Sweden",
    "sg": "Singapore",
    "si": "Slovenia",
    "es": "Spain",
    "th": "Thailand",
    "tr": "Turkey",
    "tw": "Taiwan",
    "us": "USA",
    "vn": "Vietnam",
}


def main():
    print("=== Phase 1.5 - Web traffic clean ===")
    df = pd.read_csv(INPUT_WEB)
    print(f"Lignes brutes : {len(df)}, Colonnes : {df.columns.tolist()}")

    df["EVENT_DATE_MONTH"] = pd.to_datetime(df["EVENT_DATE_MONTH"], errors="coerce")
    df = df[df["EVENT_DATE_MONTH"].notna()]
    df["YEAR"] = df["EVENT_DATE_MONTH"].dt.year
    df["MONTH"] = df["EVENT_DATE_MONTH"].dt.month

    df = df.sort_values(["COUNTRY_GUIDE", "YEAR", "MONTH"])

    # Croissances MoM
    df["SESSIONS_GROWTH_MOM"] = df.groupby("COUNTRY_GUIDE")["NB_SESS"].pct_change()
    df["USERS_GROWTH_MOM"] = df.groupby("COUNTRY_GUIDE")["NB_USERS"].pct_change()

    # Nom pays normalisé
    df["COUNTRY_NAME"] = df["COUNTRY_GUIDE"].map(GUIDE_CODE_TO_COUNTRY)

    # Jointure all_year_first_MGC
    mgc = pd.read_csv(INPUT_MGC, sep=";")
    mgc.columns = mgc.columns.str.strip().str.lstrip("\ufeff")
    mgc["FIRST_MILLESIME"] = pd.to_numeric(mgc["FIRST_MILLESIME"], errors="coerce")
    mgc["COUNTRY"] = mgc["COUNTRY"].str.strip()

    df = df.merge(mgc, left_on="COUNTRY_NAME", right_on="COUNTRY", how="left")
    df = df.drop(columns=["COUNTRY"], errors="ignore")

    # MONTHS_SINCE_FIRST_MGC
    df["MONTHS_SINCE_FIRST_MGC"] = (
        (df["YEAR"] - df["FIRST_MILLESIME"]) * 12 + df["MONTH"]
    )

    cols_out = [
        "COUNTRY_GUIDE", "COUNTRY_NAME", "YEAR", "MONTH", "EVENT_DATE_MONTH",
        "NB_SESS", "NB_USERS",
        "SESSIONS_GROWTH_MOM", "USERS_GROWTH_MOM",
        "FIRST_MILLESIME", "MONTHS_SINCE_FIRST_MGC",
    ]
    cols_out = [c for c in cols_out if c in df.columns]
    df = df[cols_out]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"Sauvegarde : {OUTPUT}")

    print("\n--- QA ---")
    print(f"Pays distincts : {df['COUNTRY_GUIDE'].nunique()}")
    print(f"Periode : {df['YEAR'].min()}-{df['YEAR'].max()}")
    matched = df["FIRST_MILLESIME"].notna().sum()
    print(f"Jointure MGC : {matched}/{len(df)} = {matched/len(df):.1%}")
    unmapped = df[df["COUNTRY_NAME"].isna()]["COUNTRY_GUIDE"].unique()
    if len(unmapped):
        print(f"Codes non mappe : {unmapped}")


if __name__ == "__main__":
    main()
