from __future__ import annotations


import warnings
from pathlib import Path
from typing import List

import numpy as np
import geopandas as gpd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
OUT         = Path(r"F:\output")
TIME_POINTS = [2000, 2005, 2010, 2015, 2020]
EPS         = 1e-9
MAX_ITER    = 50
TOL         = 1e-4
ALPHA       = 0.5

INDICATORS_2D = ["sob", "nonconvexity", "bldg_h", "built_s", "pop"]
INDICATORS_3D = ["airspace_h", "sob", "nonconvexity", "built_s", "pop"]
INVERT_COLS   = {"sob", "nonconvexity"}


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────

def _normalize_minmax(arr: np.ndarray) -> np.ndarray:
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    if hi - lo < EPS:
        return np.where(np.isfinite(arr), 0.5, np.nan)
    return (arr - lo) / (hi - lo)


def _prepare_matrix(miu: gpd.GeoDataFrame,
                    indicators: List[str]) -> np.ndarray:
    N, J = len(miu), len(indicators)
    X = np.full((N, J), np.nan)
    for j, col in enumerate(indicators):
        if col in miu.columns:
            X[:, j] = miu[col].values.astype(float)

    for j, col in enumerate(indicators):
        if col in INVERT_COLS:
            normed = _normalize_minmax(X[:, j])
            X[:, j] = np.where(np.isfinite(normed), 1.0 - normed, np.nan)

    # 逐列归一化
    X_norm = np.column_stack([_normalize_minmax(X[:, j]) for j in range(J)])
    return X_norm


def _compute_continuous_rca(X: np.ndarray) -> np.ndarray:

    col_sum = np.nansum(X, axis=0, keepdims=True)
    total   = np.nansum(col_sum)
    row_sum = np.nansum(X, axis=1, keepdims=True)
    RCA = (X / np.maximum(col_sum, EPS)) / (row_sum / np.maximum(total, EPS))
    return RCA


def _iterative_gsi(X: np.ndarray,
                   max_iter: int = MAX_ITER,
                   tol: float = TOL,
                   alpha: float = ALPHA) -> np.ndarray:

    N, J  = X.shape
    GSI   = np.ones(N, dtype=float)
    RCA   = _normalize_minmax(_compute_continuous_rca(X))

    GSI_new = np.zeros_like(GSI)
    for _ in range(max_iter):
        for i in range(N):
            valid = np.isfinite(RCA[i])
            if valid.sum() == 0:
                GSI_new[i] = np.nan
                continue
            w = RCA[i, valid]
            w = w / w.sum()
            GSI_new[i] = float(np.nansum(w * X[i, valid]))

        GSI_new = alpha * GSI_new + (1 - alpha) * GSI

        if np.nanmax(np.abs(GSI_new - GSI)) < tol:
            break
        GSI = GSI_new.copy()

    return _normalize_minmax(GSI_new)


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def process_city_year_gsi(region: str, year: int,
                           out_root: Path = OUT) -> bool:
    
    city_dir       = out_root / region / str(year) / "miu"
    src_gpkg       = city_dir / "miu_indicators.gpkg"   # [FIX] 正确输入
    dst_gpkg       = city_dir / "miu_gsi.gpkg"          # 输出（供后续步骤读取）

    # ── 输入文件检查 ──
    if not src_gpkg.exists():
        print(f"  [跳过] {region} {year}: miu_indicators.gpkg 不存在")
        return False

    # ── 若已存在且含 GSI 列则跳过 ──
    if dst_gpkg.exists():
        try:
            existing = gpd.read_file(dst_gpkg)
            if "GSI_2d" in existing.columns and "GSI_3d" in existing.columns:
                print(f"  [已有] {region} {year}: miu_gsi.gpkg 已含 GSI，跳过")
                return True
        except Exception:
            pass  # 文件损坏则重新计算

    miu: gpd.GeoDataFrame = gpd.read_file(src_gpkg)
    N = len(miu)

    if N < 5:
        print(f"  [跳过] {region} {year}: MIU 数量不足 ({N})")
        return False

    for dim, indicators in [("2d", INDICATORS_2D), ("3d", INDICATORS_3D)]:
        X_norm   = _prepare_matrix(miu, indicators)
        gsi_vals = _iterative_gsi(X_norm)
        col_name = f"GSI_{dim}"
        miu[col_name] = gsi_vals

        print(f"  [{region} {year} {dim.upper()}] N={N}  "
              f"GSI: min={np.nanmin(gsi_vals):.4f}  "
              f"max={np.nanmax(gsi_vals):.4f}  "
              f"mean={np.nanmean(gsi_vals):.4f}")

    # [FIX] 写出到独立的 miu_gsi.gpkg，不覆盖 indicators 文件
    miu.to_file(dst_gpkg, driver="GPKG")
    return True


def main():
    # 自动扫描所有城市目录
    EXCLUDE = {"_segregation", "global", "temp", "Global", "Temp"}
    regions = sorted([
        p.name for p in OUT.iterdir()
        if p.is_dir() and p.name not in EXCLUDE and not p.name.startswith("_")
    ])

    if not regions:
        print("未找到任何城市目录，请检查 OUT 路径。")
        return

    print("=" * 65)
    print("连续 RCA GSI 评分  v3.1")
    print(f"城市数：{len(regions)}  年份：{TIME_POINTS}")
    print("=" * 65)

    ok = fail = skip = 0
    for region in regions:
        for year in TIME_POINTS:
            result = process_city_year_gsi(region, year, OUT)
            if result is True:
                ok += 1
            elif result is False:
                skip += 1

    print(f"\n完成：成功={ok}  跳过={skip}")


if __name__ == "__main__":
    main()