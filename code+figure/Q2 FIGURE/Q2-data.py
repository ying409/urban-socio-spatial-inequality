# -*- coding: utf-8 -*-
"""
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np


TYPOLOGY_CSV = Path(r"F:\output\_typology\data\city_typology_by_year.csv")
OUT_DIR = Path("F:/Q2/Q2-data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

#
YEARS = [2000, 2005, 2010, 2015, 2020]
TYPE_ORDER = ["HG-Reduce", "HG-Expand", "LG-Reduce", "LG-Expand"]
CONT_ORDER = ["Africa", "Asia", "Europe", "North_America", "South_America", "Oceania"]
CONT_LABELS = ["Africa", "Asia", "Europe", "N. America", "S. America", "Oceania"]
print("Loading data...")
df = pd.read_csv(TYPOLOGY_CSV, encoding="utf-8-sig")
df.columns = df.columns.str.strip()

#
df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
df = df.dropna(subset=["M1", "continent", "lon", "lat"])
df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
df = df.dropna(subset=["lon", "lat"])

df["continent"] = df["continent"]
print(f"Total records: {len(df)}")
print(f"Years: {sorted(df['year'].unique())}")
print(f"Types: {df['M1'].value_counts().to_dict()}")


# ============================================================
#
# ============================================================
def export_donut_data():
    records = []
    for yr in YEARS:
        df_yr = df[df["year"] == yr]
        n_global = len(df_yr)

        for cont in CONT_ORDER:
            df_cont = df_yr[df_yr["continent"] == cont]
            n_cont = len(df_cont)
            pct_of_global = n_cont / n_global * 100 if n_global > 0 else 0

            for typ in TYPE_ORDER:
                n_typ = (df_cont["M1"] == typ).sum()
                pct_within_cont = n_typ / n_cont * 100 if n_cont > 0 else 0
                records.append({
                    "year": yr,
                    "continent": cont,
                    "continent_label": CONT_LABELS[CONT_ORDER.index(cont)],
                    "typology": typ,
                    "count": n_typ,
                    "pct_within_continent": round(pct_within_cont, 2),
                    "continent_total": n_cont,
                    "continent_pct_of_global": round(pct_of_global, 2),
                    "global_total": n_global
                })

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUT_DIR / "data_donut_charts.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ data_donut_charts.csv ({len(df_out)} rows)")


# ============================================================
#
# ============================================================
def export_vbar_data():
    records = []
    for cont in CONT_ORDER:
        df_cont = df[df["continent"] == cont]
        for yr in YEARS:
            df_yr = df_cont[df_cont["year"] == yr]
            total = len(df_yr)
            for typ in TYPE_ORDER:
                cnt = (df_yr["M1"] == typ).sum()
                records.append({
                    "continent": cont,
                    "continent_label": CONT_LABELS[CONT_ORDER.index(cont)],
                    "year": yr,
                    "typology": typ,
                    "count": cnt,
                    "total_cities": total,
                    "pct": round(cnt / total * 100, 2) if total > 0 else 0
                })

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUT_DIR / "data_vbar_stacked.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ data_vbar_stacked.csv ({len(df_out)} rows)")


# ============================================================
# 3.
# ============================================================
def export_map_data():
    for yr in YEARS:
        df_yr = df[df["year"] == yr].copy()
        df_yr = df_yr[["city", "lon", "lat", "M1", "continent"]]
        df_yr = df_yr.rename(columns={"M1": "typology"})
        df_yr.to_csv(OUT_DIR / f"data_map_{yr}.csv", index=False, encoding="utf-8-sig")

    summary = []
    for yr in YEARS:
        df_yr = df[df["year"] == yr]
        for typ in TYPE_ORDER:
            cnt = (df_yr["M1"] == typ).sum()
            summary.append({"year": yr, "typology": typ, "count": cnt})

    pd.DataFrame(summary).to_csv(OUT_DIR / "data_map_summary.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ data_map_*.csv (5 year files) + data_map_summary.csv")



def export_latitude_profile():
    bins = np.arange(-65, 80, 5)
    bin_labels = [f"{int(b)}-{int(b + 5)}°" for b in bins[:-1]]

    records = []
    for yr in YEARS:
        df_yr = df[df["year"] == yr].copy()


        df_yr["lat_bin"] = pd.cut(df_yr["lat"], bins=bins, labels=bin_labels, right=False)

        for i, bin_label in enumerate(bin_labels):
            lat_center = bins[i] + 2.5
            df_bin = df_yr[df_yr["lat_bin"] == bin_label]
            total = len(df_bin)

            for typ in TYPE_ORDER:
                cnt = (df_bin["M1"] == typ).sum()
                records.append({
                    "year": yr,
                    "lat_bin": bin_label,
                    "lat_center": round(lat_center, 1),
                    "typology": typ,
                    "count": cnt,
                    "total_in_bin": total,
                    "pct": round(cnt / total * 100, 2) if total > 0 else 0
                })

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUT_DIR / "data_latitude_profile.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ data_latitude_profile.csv ({len(df_out)} rows)")


def export_continent_pct():
    records = []
    for yr in YEARS:
        df_yr = df[df["year"] == yr]
        for cont in CONT_ORDER:
            df_cont = df_yr[df_yr["continent"] == cont]
            total = len(df_cont)
            cum_pct = 0
            for typ in TYPE_ORDER:
                cnt = (df_cont["M1"] == typ).sum()
                pct = cnt / total * 100 if total > 0 else 0
                records.append({
                    "year": yr,
                    "continent": cont,
                    "continent_label": CONT_LABELS[CONT_ORDER.index(cont)],
                    "typology": typ,
                    "count": cnt,
                    "pct": round(pct, 2),
                    "cumulative_pct": round(cum_pct + pct, 2),
                    "continent_total": total
                })
                cum_pct += pct

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUT_DIR / "data_continent_typology_share.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ data_continent_typology_share.csv ({len(df_out)} rows)")



def export_global_share():

    stacked_records = []
    for yr in YEARS:
        df_yr = df[df["year"] == yr]
        global_total = len(df_yr)
        for cont in CONT_ORDER:
            cnt = len(df_yr[df_yr["continent"] == cont])
            stacked_records.append({
                "year": yr,
                "continent": cont,
                "continent_label": CONT_LABELS[CONT_ORDER.index(cont)],
                "count": cnt,
                "global_total": global_total,
                "pct_of_global": round(cnt / global_total * 100, 2) if global_total > 0 else 0
            })

    df_stacked = pd.DataFrame(stacked_records)
    df_stacked.to_csv(OUT_DIR / "data_global_share_stacked.csv", index=False, encoding="utf-8-sig")


    pivot_data = []
    for yr in YEARS:
        row = {"year": yr}
        df_yr = df[df["year"] == yr]
        total = len(df_yr)
        for cont in CONT_ORDER:
            cnt = len(df_yr[df_yr["continent"] == cont])
            pct = cnt / total * 100 if total > 0 else 0
            row[f"{cont}_pct"] = round(pct, 2)
            row[f"{cont}_count"] = cnt
        row["global_total"] = total
        pivot_data.append(row)

    df_pivot = pd.DataFrame(pivot_data)
    df_pivot.to_csv(OUT_DIR / "data_global_share_line.csv", index=False, encoding="utf-8-sig")

    print(f"  ✓ data_global_share_stacked.csv + data_global_share_line.csv")



def export_summary_stats():
    records = []
    for yr in YEARS:
        df_yr = df[df["year"] == yr]
        global_total = len(df_yr)
        for cont in CONT_ORDER:
            cont_total = len(df_yr[df_yr["continent"] == cont])
            records.append({
                "year": yr,
                "continent": cont,
                "continent_label": CONT_LABELS[CONT_ORDER.index(cont)],
                "cities_count": cont_total,
                "global_total": global_total,
                "pct_of_global": round(cont_total / global_total * 100, 2) if global_total > 0 else 0
            })

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUT_DIR / "data_summary_cities_by_continent.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ data_summary_cities_by_continent.csv ({len(df_out)} rows)")



def export_full_subset():
    df_export = df[["city", "year", "continent", "M1", "lon", "lat"]].copy()
    df_export = df_export.rename(columns={"M1": "typology"})
    df_export.to_csv(OUT_DIR / "data_full_subset.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ data_full_subset.csv ({len(df_export)} rows)")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Exporting Q2 chart data...")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 60 + "\n")

    export_donut_data()
    export_vbar_data()
    export_map_data()
    export_latitude_profile()
    export_continent_pct()
    export_global_share()
    export_summary_stats()
    export_full_subset()

    print("\n" + "=" * 60)
    print(f"All data exported to: {OUT_DIR}")
    print("Files created:")
    for f in sorted(OUT_DIR.glob("*.csv")):
        print(f"  - {f.name}")
    print("=" * 60)