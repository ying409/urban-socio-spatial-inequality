import warnings
warnings.filterwarnings("ignore")

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy import stats

# ══════════════════════════════════════════════════════════════════════════════
#
# ══════════════════════════════════════════════════════════════════════════════
DATA_PATH = Path(r"F:\output\_segregation\gsi_summary.xlsx")
GADM_ZIP = Path(r"F:\全球数据集\全球行政边界\gadm_410-gdb.zip")
GADM_TEMP = Path(r"F:\output\temp\gadm")

OUT_DIR = Path(r"F:\data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "gsi_summary_with_coords.xlsx"

OUT_BOX_FULL = OUT_DIR / "Boxplot_ContinentStats_Full.xlsx"
OUT_BOX_SIMPLE = OUT_DIR / "Boxplot_ContinentStats_Simplified.xlsx"
OUT_DELTA_BUBBLE = OUT_DIR / "DeltaBubble_2000_2020.xlsx"
OUT_PYRAMID = OUT_DIR / "Pyramid_TopBottom_Cities.xlsx"
OUT_COUPLING = OUT_DIR / "Coupling_GII_LII_Yearly.xlsx"

TIME_POINTS = [2000, 2005, 2010, 2015, 2020]
CONTINENT_ORDER = ["Africa", "Asia", "Europe", "North_America", "South_America", "Oceania"]
TOP_N_PYRAMID = 10


# ══════════════════════════════════════════════════════════════════════════════
# GADM
# ══════════════════════════════════════════════════════════════════════════════
def _build_coord_table():
    gdb_path = None
    if GADM_TEMP.exists():
        gdbs = list(GADM_TEMP.rglob("*.gdb"))
        if gdbs:
            gdb_path = gdbs[0]

    if gdb_path is None:
        if not GADM_ZIP.exists():
            print(f"  警告：未找到 GADM 压缩包 {GADM_ZIP}，坐标将为空。")
            return pd.DataFrame(columns=["NAME_2", "lon", "lat"])
        GADM_TEMP.mkdir(parents=True, exist_ok=True)
        print("  解压 GADM 数据 ...")
        with zipfile.ZipFile(str(GADM_ZIP), "r") as z:
            z.extractall(str(GADM_TEMP))
        gdbs = list(GADM_TEMP.rglob("*.gdb"))
        if not gdbs:
            print("  警告：解压后未找到 .gdb 文件，坐标将为空。")
            return pd.DataFrame(columns=["NAME_2", "lon", "lat"])
        gdb_path = gdbs[0]

    print(f"  读取 GADM 图层：{gdb_path}")
    gdf = gpd.read_file(str(gdb_path), layer="gadm",
                         columns=["GID_2", "NAME_2", "geometry"])
    gdf = gdf[gdf["GID_2"].notna() & (gdf["GID_2"] != "")].copy()

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    pts = gdf.geometry.representative_point()
    coord_df = pd.DataFrame({
        "NAME_2": gdf["NAME_2"].str.strip().values,
        "lon": pts.x.values,
        "lat": pts.y.values,
    }).drop_duplicates(subset=["NAME_2"])
    return coord_df


def _attach_coords(df, coord_df):
    if coord_df.empty:
        df["lon"] = np.nan
        df["lat"] = np.nan
        return df

    merged = df.merge(
        coord_df[["NAME_2", "lon", "lat"]],
        left_on="region", right_on="NAME_2",
        how="left",
    ).drop(columns=["NAME_2"])

    missing = merged["lon"].isna()
    if missing.any():
        lm = coord_df.copy()
        lm["key"] = lm["NAME_2"].str.lower().str.strip()
        lm = lm.drop_duplicates("key").set_index("key")
        merged["_k"] = merged["region"].astype(str).str.lower().str.strip()
        merged.loc[missing, "lon"] = merged.loc[missing, "_k"].map(lm["lon"])
        merged.loc[missing, "lat"] = merged.loc[missing, "_k"].map(lm["lat"])
        merged.drop(columns=["_k"], inplace=True)

    return merged


# ══════════════════════════════════════════════════════════════════════════════
# 1
# ══════════════════════════════════════════════════════════════════════════════
def _iqr_whiskers(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return dict(n=0, mean=np.nan, sd=np.nan, vmin=np.nan, q1=np.nan,
                     median=np.nan, q3=np.nan, vmax=np.nan, iqr=np.nan,
                     lower_whisker=np.nan, upper_whisker=np.nan, n_outliers=0)
    q1, median, q3 = np.percentile(vals, [25, 50, 75])
    iqr = q3 - q1
    lo_fence = q1 - 1.5 * iqr
    hi_fence = q3 + 1.5 * iqr
    inside = vals[(vals >= lo_fence) & (vals <= hi_fence)]
    lower_whisker = float(inside.min()) if len(inside) else float(vals.min())
    upper_whisker = float(inside.max()) if len(inside) else float(vals.max())
    n_outliers = int(np.sum((vals < lo_fence) | (vals > hi_fence)))
    return dict(n=n, mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)) if n > 1 else np.nan,
                 vmin=float(vals.min()), q1=float(q1), median=float(median), q3=float(q3),
                 vmax=float(vals.max()), iqr=float(iqr),
                 lower_whisker=lower_whisker, upper_whisker=upper_whisker, n_outliers=n_outliers)


def build_boxplot_stats(df):
    full_rows = []
    simple_rows = {}

    for year in TIME_POINTS:
        for cont in CONTINENT_ORDER:
            sub = df[(df["year"] == year) & (df["continent"] == cont)]
            key = (year, cont)
            simple_rows.setdefault(key, {"Year": year, "Continent": cont})
            for metric in ["GII", "LII"]:
                if metric not in sub.columns:
                    continue
                stats_dict = _iqr_whiskers(sub[metric].values)
                full_rows.append({
                    "Year": year,
                    "Continent": cont,
                    "Metric": metric,
                    "N": stats_dict["n"],
                    "Mean": stats_dict["mean"],
                    "SD": stats_dict["sd"],
                    "Min": stats_dict["vmin"],
                    "Q1 FIGURE": stats_dict["q1"],
                    "Median": stats_dict["median"],
                    "Q3": stats_dict["q3"],
                    "Max": stats_dict["vmax"],
                    "IQR": stats_dict["iqr"],
                    "Lower_Whisker": stats_dict["lower_whisker"],
                    "Upper_Whisker": stats_dict["upper_whisker"],
                    "N_Outliers": stats_dict["n_outliers"],
                })
                if stats_dict["n"] > 0:
                    label = (f"{stats_dict['median']:.3f} "
                             f"({stats_dict['q1']:.3f}\u2013{stats_dict['q3']:.3f})")
                else:
                    label = np.nan
                simple_rows[key][metric] = label

    full_df = pd.DataFrame(full_rows)
    simple_df = pd.DataFrame(list(simple_rows.values()))
    # 保证列顺序、排序
    simple_cols = ["Year", "Continent"] + [c for c in ["GII", "LII"] if c in simple_df.columns]
    simple_df = simple_df[simple_cols].sort_values(["Year", "Continent"]).reset_index(drop=True)
    full_df = full_df.sort_values(["Year", "Continent", "Metric"]).reset_index(drop=True)

    full_df.to_excel(OUT_BOX_FULL, index=False)
    simple_df.to_excel(OUT_BOX_SIMPLE, index=False)
    print(f"  已保存：{OUT_BOX_FULL.name}（{len(full_df)} 行）")
    print(f"  已保存：{OUT_BOX_SIMPLE.name}（{len(simple_df)} 行）")


# ══════════════════════════════════════════════════════════════════════════════
# 2.
# ══════════════════════════════════════════════════════════════════════════════
def build_delta_bubble_table(df):
    agg_cols = {"GII": "mean", "LII": "mean", "lon": "first", "lat": "first",
                "continent": "first"}
    agg_cols = {k: v for k, v in agg_cols.items() if k in df.columns}

    df2000 = df[df["year"] == 2000].groupby("region").agg(agg_cols)
    df2020 = df[df["year"] == 2020].groupby("region").agg(agg_cols)
    common = df2000.index.intersection(df2020.index)

    out = pd.DataFrame({"region": common})
    out["continent"] = df2020.loc[common, "continent"].values
    out["lon"] = df2020.loc[common, "lon"].values
    out["lat"] = df2020.loc[common, "lat"].values
    out["GII_2000"] = df2000.loc[common, "GII"].values
    out["GII_2020"] = df2020.loc[common, "GII"].values
    out["delta_GII"] = out["GII_2020"] - out["GII_2000"]
    out["LII_2000"] = df2000.loc[common, "LII"].values
    out["LII_2020"] = df2020.loc[common, "LII"].values
    out["delta_LII"] = out["LII_2020"] - out["LII_2000"]

    out = out.dropna(subset=["delta_GII", "delta_LII"]).reset_index(drop=True)
    out.to_excel(OUT_DELTA_BUBBLE, index=False)
    print(f"  已保存：{OUT_DELTA_BUBBLE.name}（{len(out)} 行）")


# ══════════════════════════════════════════════════════════════════════════════
# 3.
# ══════════════════════════════════════════════════════════════════════════════
def build_pyramid_table(df, top_n=TOP_N_PYRAMID):
    rows = []
    for year in TIME_POINTS:
        yr = df[df["year"] == year].dropna(subset=["GII", "LII", "region"])
        agg = yr.groupby("region", as_index=False).agg(
            GII=("GII", "mean"), LII=("LII", "mean"),
            continent=("continent", "first"),
            lon=("lon", "first"), lat=("lat", "first"),
        )
        agg["delta"] = agg["GII"] - agg["LII"]

        bottom = (agg[agg["delta"] < 0]
                  .nsmallest(top_n, "delta")
                  .sort_values("delta", ascending=True)
                  .reset_index(drop=True))
        top = (agg[agg["delta"] > 0]
               .nlargest(top_n, "delta")
               .sort_values("delta", ascending=False)
               .reset_index(drop=True))

        for rank, (_, r) in enumerate(bottom.iterrows(), start=1):
            rows.append({"Year": year, "Group": "GII < LII", "Rank": rank,
                          "Region": r["region"], "Continent": r["continent"],
                          "GII": r["GII"], "LII": r["LII"], "Delta": r["delta"],
                          "lon": r["lon"], "lat": r["lat"]})
        for rank, (_, r) in enumerate(top.iterrows(), start=1):
            rows.append({"Year": year, "Group": "GII > LII", "Rank": rank,
                          "Region": r["region"], "Continent": r["continent"],
                          "GII": r["GII"], "LII": r["LII"], "Delta": r["delta"],
                          "lon": r["lon"], "lat": r["lat"]})

    out = pd.DataFrame(rows)
    out.to_excel(OUT_PYRAMID, index=False)
    print(f"  已保存：{OUT_PYRAMID.name}（{len(out)} 行）")


# ══════════════════════════════════════════════════════════════════════════════
# 4.
# ══════════════════════════════════════════════════════════════════════════════
def build_coupling_table(df):
    pair_cols = ["year", "region", "continent", "lon", "lat", "GII", "LII"]
    pair_cols = [c for c in pair_cols if c in df.columns]
    pairs = df.dropna(subset=["GII", "LII"])[pair_cols].reset_index(drop=True)

    stat_rows = []
    for year in TIME_POINTS:
        sub = pairs[pairs["year"] == year]
        x = sub["GII"].values
        y = sub["LII"].values
        mask = np.isfinite(x) & np.isfinite(y)
        n = int(mask.sum())
        if n > 5:
            r, p = stats.pearsonr(x[mask], y[mask])
        else:
            r, p = np.nan, np.nan
        stat_rows.append({"Year": year, "N": n, "Pearson_r": r, "P_value": p})
    stats_df = pd.DataFrame(stat_rows)

    with pd.ExcelWriter(OUT_COUPLING) as writer:
        pairs.to_excel(writer, sheet_name="paired_data", index=False)
        stats_df.to_excel(writer, sheet_name="yearly_correlation", index=False)
    print(f"  已保存：{OUT_COUPLING.name}（paired_data: {len(pairs)} 行 | "
          f"yearly_correlation: {len(stats_df)} 行）")


def main():
    print("=" * 60)
    print("准备 gsi_summary 数据：补充 GADM 坐标 + 重命名 GII/LII")
    print("=" * 60)

    print("\n[1/8] 读取原始数据 ...")
    df = pd.read_excel(DATA_PATH)
    df.columns = df.columns.str.strip()
    if "continent" in df.columns:
        df["continent"] = df["continent"].str.strip().str.replace(" ", "_")
    print(f"  共 {len(df)} 行，{df['region'].nunique() if 'region' in df.columns else '?'} 个城市/区域")

    print("\n[2/8] 构建 / 加载 GADM 坐标表 ...")
    coord_df = _build_coord_table()
    print(f"  坐标表条目数：{len(coord_df)}")

    print("\n[3/8] 匹配经纬度 ...")
    df = _attach_coords(df, coord_df)
    n_ok = df[["lon", "lat"]].notna().all(axis=1).sum()
    print(f"  匹配成功：{n_ok}/{len(df)} 行")
    if n_ok < len(df):
        missing_regions = (
            df.loc[df[["lon", "lat"]].isna().any(axis=1), "region"]
            .dropna().unique()
        )
        print(f"  未匹配到坐标的 region 数：{len(missing_regions)}")
        if len(missing_regions) > 0:
            preview = ", ".join(map(str, missing_regions[:10]))
            print(f"  示例：{preview}{' ...' if len(missing_regions) > 10 else ''}")

    print("\n[4/8] 重命名字段 gini_2d -> GII, gini_3d -> LII ...")
    rename_map = {}
    if "gini_2d" in df.columns:
        rename_map["gini_2d"] = "GII"
    if "gini_3d" in df.columns:
        rename_map["gini_3d"] = "LII"
    df = df.rename(columns=rename_map)
    print(f"  已重命名字段：{rename_map}")

    df.to_excel(OUT_PATH, index=False)
    print(f"\n已保存至：{OUT_PATH}")

    print("\n[5/8] 生成大洲箱线图统计表（完整版 + 精简版）...")
    build_boxplot_stats(df)

    print("\n[6/8] 生成 DeltaBubble 表（2000→2020，含经纬度）...")
    build_delta_bubble_table(df)

    print("\n[7/8] 生成 Pyramid 表（Top/Bottom 城市）...")
    build_pyramid_table(df)

    print("\n[8/8] 生成 Coupling 表（逐年 GII–LII 对照 + 相关性）...")
    build_coupling_table(df)

    print("\n" + "=" * 60)
    print("全部输出已保存至 F:\\data\\：")
    for p in [OUT_PATH, OUT_BOX_FULL, OUT_BOX_SIMPLE, OUT_DELTA_BUBBLE,
              OUT_PYRAMID, OUT_COUPLING]:
        print(f"  - {p.name}")
    print("=" * 60)


if __name__ == "__main__":
    main()