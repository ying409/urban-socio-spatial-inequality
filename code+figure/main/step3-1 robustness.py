

from __future__ import annotations

import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.stats import spearmanr, pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
# CONFIG（与 step2_rca_gsi.py 保持一致）
# ─────────────────────────────────────────────────────────
OUT         = Path(r"F:\output")
TIME_POINTS = [2000, 2005, 2010, 2015, 2020]
EPS         = 1e-9

INDICATORS_2D = ["sob", "nonconvexity", "bldg_h", "built_s", "pop"]
INDICATORS_3D = ["airspace_h", "sob", "nonconvexity", "built_s", "pop"]
INVERT_COLS   = {"sob", "nonconvexity"}


# ─────────────────────────────────────────────────────────
# 共用工具
# ─────────────────────────────────────────────────────────

def _normalize_minmax(arr: np.ndarray) -> np.ndarray:
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    if hi - lo < EPS:
        return np.where(np.isfinite(arr), 0.5, np.nan)
    return (arr - lo) / (hi - lo)


def _prepare_matrix(miu: gpd.GeoDataFrame,
                    indicators: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """
    返回 (X_norm, valid_mask)
    X_norm: (N, J) 归一化值，NaN 位置保留 NaN
    valid_mask: (N,) bool，行内所有指标都有效的单元
    """
    N, J = len(miu), len(indicators)
    X = np.full((N, J), np.nan)
    for j, col in enumerate(indicators):
        if col in miu.columns:
            X[:, j] = miu[col].values.astype(float)

    # 取反障碍指标
    for j, col in enumerate(indicators):
        if col in INVERT_COLS:
            normed = _normalize_minmax(X[:, j])
            X[:, j] = np.where(np.isfinite(normed), 1.0 - normed, np.nan)

    # 逐列归一化
    X_norm = np.column_stack([_normalize_minmax(X[:, j]) for j in range(J)])

    valid_mask = np.all(np.isfinite(X_norm), axis=1)
    return X_norm, valid_mask


# ─────────────────────────────────────────────────────────
# 三种方法
# ─────────────────────────────────────────────────────────

def equal_weight_score(X_norm: np.ndarray,
                       valid_mask: np.ndarray) -> np.ndarray:
    """等权重加和（对有效行）。"""
    score = np.full(len(X_norm), np.nan)
    score[valid_mask] = X_norm[valid_mask].mean(axis=1)
    return score


def pca_score(X_norm: np.ndarray,
              valid_mask: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    PCA 第一主成分得分（或前两成分加权）。
    返回 (score, explained_ratio)。
    """
    score = np.full(len(X_norm), np.nan)
    if valid_mask.sum() < 3:
        return score, np.nan

    X_valid = X_norm[valid_mask]
    scaler  = StandardScaler()
    X_sc    = scaler.fit_transform(X_valid)

    n_comp = min(2, X_valid.shape[1], X_valid.shape[0] - 1)
    pca    = PCA(n_components=n_comp)
    pca.fit(X_sc)

    ev = pca.explained_variance_ratio_
    # 若第一主成分 < 30%，用前两个主成分加权
    if ev[0] < 0.30 and n_comp >= 2:
        comps  = pca.transform(X_sc)[:, :2]
        weights = ev[:2] / ev[:2].sum()
        s = comps @ weights
    else:
        s = pca.transform(X_sc)[:, 0]

    # 归一化到 [0, 1] 便于与 GSI 比较
    s_norm = _normalize_minmax(s)
    score[valid_mask] = s_norm
    return score, float(ev[0])


def entropy_weight_score(X_norm: np.ndarray,
                         valid_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    熵权法（EWM）。
    返回 (score, weights_J)。
    """
    score = np.full(len(X_norm), np.nan)
    if valid_mask.sum() < 2:
        return score, np.array([])

    X_valid = X_norm[valid_mask].copy()
    N, J    = X_valid.shape

    # 防止 0 值导致 log(0)
    X_valid = np.clip(X_valid, EPS, 1.0)

    # 概率矩阵
    col_sums = X_valid.sum(axis=0, keepdims=True)
    P = X_valid / np.maximum(col_sums, EPS)

    # 熵
    e = -np.sum(P * np.log(P + EPS), axis=0) / np.log(N + EPS)
    e = np.clip(e, 0.0, 1.0)

    # 权重
    d = 1.0 - e
    w = d / np.maximum(d.sum(), EPS)

    s = X_valid @ w
    score[valid_mask] = _normalize_minmax(s)
    return score, w


# ─────────────────────────────────────────────────────────
# 相关性计算
# ─────────────────────────────────────────────────────────

def correlation_with_gsi(gsi: np.ndarray,
                         alt: np.ndarray) -> Tuple[float, float]:
    """
    计算 GSI 与备选方法得分的 Spearman ρ 和 Pearson r。
    忽略任一侧为 NaN 的行。
    """
    valid = np.isfinite(gsi) & np.isfinite(alt)
    if valid.sum() < 5:
        return np.nan, np.nan
    g, a = gsi[valid], alt[valid]
    rho, _ = spearmanr(g, a)
    r,   _ = pearsonr(g, a)
    return float(rho), float(r)


# ─────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────

def process_city_year_robust(
    region: str, year: int, out_root: Path
) -> List[dict]:
    city_dir = out_root / region / str(year)
    gsi_gpkg = city_dir / "miu" / "miu_gsi.gpkg"

    if not gsi_gpkg.exists():
        return []

    miu: gpd.GeoDataFrame = gpd.read_file(gsi_gpkg)
    N = len(miu)
    records = []

    for dim, indicators in [("2d", INDICATORS_2D), ("3d", INDICATORS_3D)]:
        gsi_col = f"GSI_{dim}"
        if gsi_col not in miu.columns:
            continue

        gsi_vals = miu[gsi_col].values.astype(float)
        X_norm, valid_mask = _prepare_matrix(miu, indicators)

        # 三种方法
        ew_score              = equal_weight_score(X_norm, valid_mask)
        pca_s, pca_ev         = pca_score(X_norm, valid_mask)
        ewm_s, ewm_weights    = entropy_weight_score(X_norm, valid_mask)

        rho_ew,  r_ew  = correlation_with_gsi(gsi_vals, ew_score)
        rho_pca, r_pca = correlation_with_gsi(gsi_vals, pca_s)
        rho_ewm, r_ewm = correlation_with_gsi(gsi_vals, ewm_s)

        rec = {
            "region": region, "year": year, "dim": dim, "n_units": N,
            "spearman_ew":  rho_ew,  "pearson_ew":  r_ew,
            "spearman_pca": rho_pca, "pearson_pca": r_pca,
            "spearman_ewm": rho_ewm, "pearson_ewm": r_ewm,
            "pca_var_pc1":  pca_ev,
        }
        if len(ewm_weights) == len(indicators):
            for col, w in zip(indicators, ewm_weights):
                rec[f"ewm_w_{col}"] = w

        records.append(rec)

        print(f"  [{region} {year} {dim.upper()}]  "
              f"EW ρ={rho_ew:.3f}  PCA ρ={rho_pca:.3f}  EWM ρ={rho_ewm:.3f}")

    # 保存扩展后的 MIU（含备选得分）
    miu["score_ew_2d"]  = equal_weight_score(*_prepare_matrix(miu, INDICATORS_2D))
    miu["score_ew_3d"]  = equal_weight_score(*_prepare_matrix(miu, INDICATORS_3D))
    miu.to_file(gsi_gpkg, driver="GPKG")   # 覆写（追加字段）

    return records


def main():
    regions = sorted([
        p.name for p in OUT.iterdir()
        if p.is_dir() and any(
            (p / str(y) / "miu" / "miu_gsi.gpkg").exists()
            for y in TIME_POINTS
        )
    ])

    print("=" * 65)
    print("稳健性检验  step2_robustness.py")
    print("=" * 65)
    print(f"方法：等权重（EW）/ PCA / 熵权法（EWM）vs GSI\n")

    all_records = []
    for region in regions:
        for year in TIME_POINTS:
            all_records.extend(process_city_year_robust(region, year, OUT))

    if not all_records:
        print("无结果，请先运行 step2_rca_gsi.py")
        return

    df = pd.DataFrame(all_records)
    out_csv = OUT / "robustness_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n详细结果 → {out_csv}")

    # 汇总统计
    summary_cols = [
        "spearman_ew", "pearson_ew",
        "spearman_pca", "pearson_pca",
        "spearman_ewm", "pearson_ewm",
    ]
    summary = df.groupby("dim")[summary_cols].agg(["mean", "min"]).round(4)
    out_sum = OUT / "robustness_summary.csv"
    summary.to_csv(out_sum)
    print(f"汇总统计 → {out_sum}\n")

    print("=== 稳健性摘要（Spearman ρ，均值）===")
    for dim in ["2d", "3d"]:
        sub = df[df["dim"] == dim]
        if sub.empty:
            continue
        print(f"  {dim.upper()}  EW={sub['spearman_ew'].mean():.3f}  "
              f"PCA={sub['spearman_pca'].mean():.3f}  "
              f"EWM={sub['spearman_ewm'].mean():.3f}")
    print("\n全部完成")


if __name__ == "__main__":
    main()