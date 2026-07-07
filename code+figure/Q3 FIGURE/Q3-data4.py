"""
prepare_features_no_fill.py
════════════════════════════════════════════════════════════════
单独重跑特征工程，保留 NaN，不做任何填充。
读取 panel_data_partial.csv，输出 panel_data.csv。

修改说明（相比原 Q3-data3.py 和 step7a_data_extraction.py）：
  - 两个脚本的 prepare_features 里都有同一段中位数填充：
      for col in feature_cols:
          if df[col].isnull().any():
              df[col] = df[col].fillna(df[col].median())
  - 本脚本完全删除该段，所有特征的 NaN 直接保留在最终输出中
  - 其余逻辑完全不变
════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
# 路径配置（与原代码一致）
# ══════════════════════════════════════════════════════════════
OUT_STEP4   = Path(r"F:\output\_segregation\gsi_summary.xlsx")
OUT_STEP6   = Path(r"F:\output\_typology\city_typology_by_year.csv")
OUT_DIR     = Path(r"F:\Q3-output")
PARTIAL_CSV = OUT_DIR / "panel_data_partial.csv"
PANEL_OUT   = OUT_DIR / "panel_data.csv"

TIME_POINTS = [2000, 2005, 2010, 2015, 2020]


def prepare_features():
    print("\n" + "═" * 60)
    print("  特征工程 & 生成 panel_data.csv（保留 NaN，不填充）")
    print("═" * 60)
    t0 = time.time()

    # ── 读取 partial ────────────────────────────────────────
    if not PARTIAL_CSV.exists():
        raise FileNotFoundError(f"未找到 {PARTIAL_CSV}")
    partial = pd.read_csv(PARTIAL_CSV, encoding="utf-8-sig")
    print(f"  读取 panel_data_partial.csv：{len(partial)} 行  "
          f"城市：{partial['city'].nunique()}")

    # ── 读取 gini 数据 ──────────────────────────────────────
    df_gini = pd.read_excel(OUT_STEP4)
    rename_map = {
        "region": "city", "Region": "city",
        "gini2d": "gini_2d", "Gini_2D": "gini_2d",
        "gini3d": "gini_3d", "Gini_3D": "gini_3d",
        "Year": "year",
    }
    df_gini = df_gini.rename(
        columns={k: v for k, v in rename_map.items()
                 if k in df_gini.columns and v not in df_gini.columns})
    df_gini["gini_2d"] = pd.to_numeric(df_gini["gini_2d"], errors="coerce")
    df_gini["gini_3d"] = pd.to_numeric(df_gini["gini_3d"], errors="coerce")
    df_gini["year"]    = pd.to_numeric(df_gini["year"], errors="coerce").astype("Int64")
    df_gini["delta"]   = df_gini["gini_3d"] - df_gini["gini_2d"]
    df_gini = df_gini.dropna(subset=["city", "year", "gini_2d", "gini_3d"])
    df_gini = df_gini.drop_duplicates(subset=["city", "year"], keep="first")

    # ── 合并地理元数据 ───────────────────────────────────────
    if OUT_STEP6.exists():
        meta = pd.read_csv(OUT_STEP6, encoding="utf-8-sig")
        fc = meta.columns[0]
        if fc.startswith("Unnamed") or fc not in ("city", "City"):
            meta = meta.rename(columns={fc: "city"})
        meta = meta.drop_duplicates(subset=["city"], keep="first")
        supp = [c for c in ["city", "continent", "lon", "lat", "country"]
                if c in meta.columns]
        df_gini = df_gini.merge(meta[supp], on="city", how="left",
                                suffixes=("", "_m"))
        for col in ["continent", "lon", "lat", "country"]:
            if f"{col}_m" in df_gini.columns:
                if col not in df_gini.columns:
                    df_gini[col] = df_gini[f"{col}_m"]
                else:
                    df_gini[col] = df_gini[col].fillna(df_gini[f"{col}_m"])
                df_gini.drop(columns=[f"{col}_m"], inplace=True)

    # ── 合并提取的特征 ───────────────────────────────────────
    feat_cols_avail = [c for c in partial.columns if c not in ("city", "year")]
    df = df_gini.merge(
        partial[["city", "year"] + feat_cols_avail],
        on=["city", "year"], how="left"
    ).drop_duplicates(subset=["city", "year"], keep="first")

    # ── 派生特征 ─────────────────────────────────────────────
    df["year_idx"] = (df["year"] - 2000) / 5

    if "continent" in df.columns:
        le = LabelEncoder()
        df["continent_code"] = le.fit_transform(
            df["continent"].fillna("Unknown"))
    else:
        df["continent_code"] = 0

    baseline = (df[df["year"] == 2000]
                .groupby("city")["gini_2d"].first()
                .rename("gini_2d_baseline"))
    df = df.merge(baseline, on="city", how="left")

    # ── 特征选择 ─────────────────────────────────────────────
    candidate_features = [
        "annual_prec", "impervious", "land_cover_shdi",
        "human_footprint", "gdp_pc", "pop_growth", "ntl_gini",
        "gini_2d_baseline", "year_idx", "continent_code",
        "pop_size", "gini_2d",
    ]
    feature_cols = [c for c in candidate_features if c in df.columns]

    # 移除缺失率 > 80% 的特征
    miss_rate  = df[feature_cols].isnull().mean()
    drop_feats = miss_rate[miss_rate > 0.8].index.tolist()
    if drop_feats:
        print(f"  移除缺失率>80%的特征：{drop_feats}")
        feature_cols = [c for c in feature_cols if c not in drop_feats]

    # 保留 delta 非空 且 至少有一个特征非空 的行
    valid_mask = (df["delta"].notna() &
                  df[feature_cols].notna().any(axis=1))
    df = df[valid_mask].copy()

    # ════════════════════════════════════════════════════════
    # ⚠️  此处删除了原代码的中位数填充循环：
    #
    #   for col in feature_cols:
    #       if df[col].isnull().any():
    #           df[col] = df[col].fillna(df[col].median())
    #
    # NaN 直接保留在最终输出中。
    # ════════════════════════════════════════════════════════

    print(f"  最终特征（{len(feature_cols)}）：{feature_cols}")
    print(f"  有效样本：{len(df)}  城市：{df['city'].nunique()}")

    # ── 保存 ────────────────────────────────────────────────
    df.to_csv(PANEL_OUT, index=False, encoding="utf-8-sig")
    (OUT_DIR / "feature_cols.txt").write_text(
        "\n".join(feature_cols), encoding="utf-8")
    print(f"\n  ✅ panel_data.csv → {PANEL_OUT}")

    # ── 缺失率报告（填充前，真实情况）─────────────────────────
    print("\n  最终特征缺失率（真实，未填充）：")
    for col in feature_cols:
        miss = df[col].isnull().mean()
        flag = "✓" if miss == 0 else ("⚠" if miss < 0.1 else "❌")
        print(f"    {flag}  {col:<22s}  {miss*100:.1f}%")

    print(f"\n  特征工程完成，用时 {time.time()-t0:.1f}s")
    return df, feature_cols


if __name__ == "__main__":
    prepare_features()