"""
Phase 1.2 — Pivot POIs_Financial_HU_TH_VT_data.csv en format long
Sortie : data/processed/financial_long.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_FIN = ROOT / "Real" / "POIs_Financial_HU_TH_VT_data.csv"
INPUT_POIS = ROOT / "data" / "processed" / "pois_clean.csv"
OUTPUT = ROOT / "data" / "processed" / "financial_long.csv"

YEARS = [2020, 2021, 2022, 2023, 2024]
METRICS = [
    "NET_SALES", "EBITDA", "STATEMENT_EMPLOYEES",
    "NET_PROFIT_OR_LOSS", "TOTAL_PAYROLL_COSTS",
    "GROSS_PROFIT", "NET_OPERATING_INCOME",
]


def main():
    print("=== Phase 1.2 — Financial long format ===")
    df = pd.read_csv(INPUT_FIN, low_memory=False)
    print(f"Lignes brutes : {len(df)}, Colonnes : {len(df.columns)}")

    id_cols = ["D_U_N_S_NUMBER", "COMPANY_NAME", "COUNTRY", "ID_MICHELIN"]
    existing_id = [c for c in id_cols if c in df.columns]

    rows = []
    for year in YEARS:
        year_cols = {m: f"{m}_{year}" for m in METRICS if f"{m}_{year}" in df.columns}
        if not year_cols:
            continue
        sub = df[existing_id + list(year_cols.values())].copy()
        sub = sub.rename(columns={v: k for k, v in year_cols.items()})
        sub["YEAR"] = year
        rows.append(sub)

    long = pd.concat(rows, ignore_index=True)
    print(f"Lignes long format : {len(long)}")

    # Conversion numérique (certaines valeurs ont des virgules)
    for col in METRICS:
        if col in long.columns:
            long[col] = (
                long[col].astype(str)
                .str.replace(",", ".", regex=False)
                .str.replace(" ", "", regex=False)
            )
            long[col] = pd.to_numeric(long[col], errors="coerce")

    long = long.rename(columns={"STATEMENT_EMPLOYEES": "EMPLOYEES"})

    # EBITDA_MARGIN
    long["EBITDA_MARGIN"] = np.where(
        long["NET_SALES"].notna() & (long["NET_SALES"] != 0),
        long["EBITDA"] / long["NET_SALES"],
        np.nan,
    )

    # NET_SALES_GROWTH YoY
    long = long.sort_values(["ID_MICHELIN", "YEAR"])
    long["NET_SALES_GROWTH"] = long.groupby("ID_MICHELIN")["NET_SALES"].pct_change()

    # EMPLOYEE_GROWTH YoY
    long["EMPLOYEE_GROWTH"] = long.groupby("ID_MICHELIN")["EMPLOYEES"].pct_change()

    # Jointure avec pois_clean
    pois = pd.read_csv(INPUT_POIS)
    pois_ref = (
        pois[["IDENTIFIER", "DISTINCTION_NUM", "FIRST_DISTINCTION_YEAR"]]
        .drop_duplicates(subset="IDENTIFIER")
    )

    long["ID_MICHELIN"] = pd.to_numeric(long["ID_MICHELIN"], errors="coerce")
    merged = long.merge(
        pois_ref,
        left_on="ID_MICHELIN",
        right_on="IDENTIFIER",
        how="left",
    )
    merged = merged.drop(columns=["IDENTIFIER"], errors="ignore")

    matched = merged["DISTINCTION_NUM"].notna().sum()
    total = len(merged)
    print(f"\nTaux de jointure : {matched}/{total} = {matched/total:.1%}".encode("ascii", "replace").decode())

    merged["YEARS_SINCE_FIRST_DISTINCTION"] = merged["YEAR"] - merged["FIRST_DISTINCTION_YEAR"]

    cols_out = [
        "ID_MICHELIN", "COMPANY_NAME", "COUNTRY", "YEAR",
        "NET_SALES", "EBITDA", "EBITDA_MARGIN", "NET_SALES_GROWTH",
        "EMPLOYEES", "EMPLOYEE_GROWTH",
        "NET_PROFIT_OR_LOSS", "GROSS_PROFIT", "NET_OPERATING_INCOME",
        "TOTAL_PAYROLL_COSTS",
        "DISTINCTION_NUM", "FIRST_DISTINCTION_YEAR", "YEARS_SINCE_FIRST_DISTINCTION",
    ]
    cols_out = [c for c in cols_out if c in merged.columns]
    merged = merged[cols_out]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT, index=False)
    print(f"Sauvegardé : {OUTPUT}")

    # QA — outliers
    print("\n--- QA outliers (|z| > 3) ---")
    for col in ["NET_SALES", "EBITDA"]:
        if col not in merged.columns:
            continue
        s = merged[col].dropna()
        if len(s) == 0:
            continue
        mu, sigma = s.mean(), s.std()
        if sigma == 0:
            continue
        outliers = ((s - mu).abs() / sigma > 3).sum()
        print(f"  {col} : {outliers} outliers (>{mu + 3*sigma:.0f} ou <{mu - 3*sigma:.0f})")


if __name__ == "__main__":
    main()
