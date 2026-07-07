

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

# ── tqdm 进度条（若未安装则 fallback 到简易版）────────────────
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("  [提示] 未安装 tqdm，将使用简易进度显示。"
          "可运行 pip install tqdm 获得更美观的进度条。")

    class tqdm:  # type: ignore[no-redef]
        """tqdm 的极简替代，仅在终端打印 % 进度。"""
        def __init__(self, iterable=None, total=None, desc="", unit="it",
                     ncols=None, leave=True, **kwargs):
            self._iter    = iterable
            self._total   = total if total is not None else (
                len(iterable) if iterable is not None else None)
            self._desc    = desc
            self._unit    = unit
            self._n       = 0
            self._t0      = time.time()
            self._last_pct = -1

        def __iter__(self):
            for item in self._iter:
                yield item
                self.update(1)
            self.close()

        def update(self, n=1):
            self._n += n
            if self._total:
                pct = int(100 * self._n / self._total)
                if pct != self._last_pct and pct % 10 == 0:
                    elapsed = time.time() - self._t0
                    print(f"  {self._desc}: {pct}%  "
                          f"({self._n}/{self._total} {self._unit})  "
                          f"用时 {elapsed:.1f}s", flush=True)
                    self._last_pct = pct

        def set_postfix(self, **kwargs):
            pass

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()


# ── 路径配置（与 pipeline.py 保持一致）──────────────────────────
OUT          = Path(r"F:\output")
SEG_DIR      = OUT / "_segregation"
RESULT_DIR   = OUT / "_spatial_autocorrelation"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_XLS  = SEG_DIR / "gsi_summary.xlsx"
EXCLUDE_DIRS = {"_segregation", "global", "temp", "Global", "Temp",
                "_failed", "_spatial_autocorrelation"}

# 空间权重矩阵参数
KNN_K   = 8
BAND_KM = 1500   # 1500 km，可根据数据密度调整

TIME_POINTS = [2000, 2005, 2010, 2015, 2020]

# ── 分析的两个 Gini 指标 ────────────────────────────────────────
GINI_TYPES = ["gini_2d", "gini_3d"]   # 新增：同时分析 2D 和 3D

warnings.filterwarnings("ignore")


# ════════════════════════════════════════════════════════════════
# 辅助：步骤标题打印
# ════════════════════════════════════════════════════════════════

def _step_header(step: int, title: str, detail: str = "") -> None:
    print(f"\n{'─'*60}")
    print(f"  步骤 {step}  {title}")
    if detail:
        print(f"  {'·'*2} {detail}")
    print(f"{'─'*60}")


def _step_done(t0: float, extra: str = "") -> None:
    elapsed = time.time() - t0
    msg = f"  ✓ 完成  用时 {elapsed:.2f}s"
    if extra:
        msg += f"  |  {extra}"
    print(msg)


# ════════════════════════════════════════════════════════════════
# 1. 读取城市坐标元数据
# ════════════════════════════════════════════════════════════════

def load_city_meta() -> pd.DataFrame:

    _step_header(1, "加载城市坐标元数据",
                 "遍历所有 city.json，提取城市名、国家、大洲、经纬度")

    t0 = time.time()

    all_json_paths = []
    for country_dir in sorted(OUT.iterdir()):
        if not country_dir.is_dir() or country_dir.name in EXCLUDE_DIRS:
            continue
        for city_dir in sorted(country_dir.iterdir()):
            jp = city_dir / "city.json"
            if jp.exists():
                all_json_paths.append(jp)

    print(f"  发现 city.json 文件：{len(all_json_paths)} 个")

    records = []
    failed  = 0
    with tqdm(all_json_paths, desc="读取 city.json", unit="file",
              ncols=80) as pbar:
        for jp in pbar:
            try:
                meta = json.loads(jp.read_text(encoding="utf-8"))
                records.append({
                    "city":      meta.get("name",      jp.parent.name),
                    "country":   meta.get("country",   jp.parent.parent.name),
                    "continent": meta.get("continent", "Unknown"),
                    "iso2":      meta.get("iso2",      ""),
                    "lon":       float(meta["lon"]),
                    "lat":       float(meta["lat"]),
                })
            except Exception:
                failed += 1

    df = pd.DataFrame(records).drop_duplicates(subset=["city"])
    _step_done(t0, f"有效城市 {len(df)} 个，读取失败 {failed} 个")
    if failed:
        print(f"  [警告] {failed} 个 city.json 解析失败（缺少 lon/lat 等字段）")
    return df


# ════════════════════════════════════════════════════════════════
# 2. 读取 GSI Gini 系数（Step 4 输出）
# ════════════════════════════════════════════════════════════════

def load_gini_data() -> pd.DataFrame:

    _step_header(2, "加载 GSI Gini 系数数据（2D + 3D）",
                 f"读取 {SUMMARY_XLS}，同时识别 gini_2d 和 gini_3d 列")

    t0 = time.time()

    if not SUMMARY_XLS.exists():
        raise FileNotFoundError(
            f"未找到 Step4 输出：{SUMMARY_XLS}\n"
            f"请先运行 pipeline.py --steps 4"
        )

    df = pd.read_excel(SUMMARY_XLS)
    print(f"  原始列：{df.columns.tolist()}")
    print(f"  总行数：{len(df)}")

    # ── 自动识别城市名列 ────────────────────────────────────────
    city_col_candidates = ["region", "city", "City", "Region", "name"]
    city_col = next((c for c in city_col_candidates if c in df.columns), None)
    if city_col is None:
        raise ValueError(f"找不到城市名列，现有列：{df.columns.tolist()}")
    df = df.rename(columns={city_col: "city"})
    print(f"  城市名列  → 识别为「{city_col}」")

    # ── 自动识别年份列 ────────────────────────────────────────
    year_col_candidates = ["year", "Year", "time", "Time"]
    year_col = next((c for c in year_col_candidates if c in df.columns), None)
    if year_col:
        df = df.rename(columns={year_col: "year"})
        df["year"] = df["year"].astype(int)
        print(f"  年份列    → 识别为「{year_col}」（长表格式）")
    else:
        print(f"  年份列    → 未找到，尝试宽表 melt")
        # 宽表情况下，数据里的 gini_2d / gini_3d 已经是长表列，year 列缺失
        # 假设为单年截面
        print("  [警告] 未找到年份列，假设数据为单年截面，year=2020")
        df["year"] = 2020

    # ── 识别 gini_2d 列 ─────────────────────────────────────
    gini2d_candidates = ["gini_2d", "gini2d", "Gini_2d", "Gini_2D",
                         "gini_2D", "GINI_2D"]
    gini2d_col = next((c for c in gini2d_candidates if c in df.columns), None)
    if gini2d_col is None:
        # fallback：列名含 "2d" 或 "2D"
        candidates = [c for c in df.columns
                      if "gini" in c.lower() and ("2d" in c.lower())]
        gini2d_col = candidates[0] if candidates else None
    if gini2d_col is None:
        raise ValueError(
            f"找不到 gini_2d 列，现有列：{df.columns.tolist()}"
        )
    df = df.rename(columns={gini2d_col: "gini_2d"})
    print(f"  Gini 2D 列 → 识别为「{gini2d_col}」")

    # ── 识别 gini_3d 列 ─────────────────────────────────────
    gini3d_candidates = ["gini_3d", "gini3d", "Gini_3d", "Gini_3D",
                         "gini_3D", "GINI_3D"]
    gini3d_col = next((c for c in gini3d_candidates if c in df.columns), None)
    if gini3d_col is None:
        candidates = [c for c in df.columns
                      if "gini" in c.lower() and ("3d" in c.lower())]
        gini3d_col = candidates[0] if candidates else None
    if gini3d_col is None:
        raise ValueError(
            f"找不到 gini_3d 列，现有列：{df.columns.tolist()}"
        )
    df = df.rename(columns={gini3d_col: "gini_3d"})
    print(f"  Gini 3D 列 → 识别为「{gini3d_col}」")

    # ── 保留必要列，转数值，去 NaN ──────────────────────────
    df = df[["city", "year", "gini_2d", "gini_3d"]].copy()
    df["gini_2d"] = pd.to_numeric(df["gini_2d"], errors="coerce")
    df["gini_3d"] = pd.to_numeric(df["gini_3d"], errors="coerce")
    # 只要两列中至少有一列有值就保留该行
    df = df.dropna(subset=["gini_2d", "gini_3d"], how="all")

    _step_done(t0,
               f"有效记录 {len(df)} 条，涉及城市 {df['city'].nunique()} 个，"
               f"年份 {sorted(df['year'].unique())}")
    return df


# ════════════════════════════════════════════════════════════════
# 3. 构建城市 × 年份面板 + 合并坐标
# ════════════════════════════════════════════════════════════════

def build_panel(df_gini: pd.DataFrame,
                df_meta: pd.DataFrame) -> pd.DataFrame:

    _step_header(3, "合并 Gini 数据与坐标元数据",
                 "按城市名做 inner join，保留同时有 Gini 值和经纬度的城市")

    t0  = time.time()
    df  = df_gini.merge(df_meta, on="city", how="inner")
    n_before = df_gini["city"].nunique()
    n_after  = df["city"].nunique()
    lost     = n_before - n_after

    if lost > 0:
        print(f"  [警告] {lost} 个城市因无坐标元数据被排除（可能 city.json 缺失）")

    _step_done(t0,
               f"面板：{n_after} 个城市 × {df['year'].nunique()} 个年份 "
               f"= {len(df)} 条记录")
    return df


# ════════════════════════════════════════════════════════════════
# 4. 空间权重矩阵构建
# ════════════════════════════════════════════════════════════════

def _haversine_matrix(lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """返回城市间 haversine 距离矩阵（单位：km）"""
    R     = 6371.0
    lon_r = np.radians(lons)
    lat_r = np.radians(lats)
    dlat  = lat_r[:, None] - lat_r[None, :]
    dlon  = lon_r[:, None] - lon_r[None, :]
    a     = np.sin(dlat / 2)**2 + (
        np.cos(lat_r[:, None]) * np.cos(lat_r[None, :]) * np.sin(dlon / 2)**2
    )
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def build_weight_matrix_band(coords: pd.DataFrame,
                              band_km: float = BAND_KM
                              ) -> np.ndarray:
    """
    距离带宽权重矩阵（行标准化）。
    距离 < band_km → 权重 = 1/n_neighbors，否则 0。
    """
    print(f"  → 计算 {len(coords)}×{len(coords)} Haversine 距离矩阵...")
    t0  = time.time()
    D   = _haversine_matrix(coords["lon"].values, coords["lat"].values)
    print(f"    距离矩阵完成（{time.time()-t0:.1f}s），"
          f"min={D[D>0].min():.0f}km，max={D.max():.0f}km")

    W   = (D < band_km).astype(float)
    np.fill_diagonal(W, 0)

    n_isolated = (W.sum(axis=1) == 0).sum()
    if n_isolated:
        print(f"  [警告] {n_isolated} 个城市在 {band_km}km 内无邻居，"
              f"建议增大 BAND_KM")

    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    avg_neighbors = int((W > 0).sum() / len(W))
    print(f"  带宽权重矩阵：平均邻居数 ≈ {avg_neighbors} 个/城市")
    return W / row_sums


def build_weight_matrix_knn(coords: pd.DataFrame,
                             k: int = KNN_K) -> np.ndarray:
    """KNN 权重矩阵（行标准化）。"""
    print(f"  → 构建 KNN-{k} 权重矩阵...")
    lons = coords["lon"].values
    lats = coords["lat"].values
    D    = _haversine_matrix(lons, lats)
    n    = len(coords)
    W    = np.zeros((n, n))
    for i in range(n):
        idx = np.argsort(D[i])
        W[i, idx[1:k + 1]] = 1.0
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return W / row_sums


# ════════════════════════════════════════════════════════════════
# 5. 全局 Moran's I
# ════════════════════════════════════════════════════════════════

def global_morans_i(y: np.ndarray,
                    W: np.ndarray,
                    permutations: int = 999,
                    seed: int = 42
                    ) -> dict:
    
    rng = np.random.default_rng(seed)
    n   = len(y)
    yc  = y - y.mean()
    S0  = W.sum()

    numerator   = (yc[:, None] * W * yc[None, :]).sum()
    denominator = (yc ** 2).sum()
    I = (n / S0) * (numerator / denominator)

    E_I  = -1.0 / (n - 1)
    S1   = 0.5 * ((W + W.T) ** 2).sum()
    S2   = ((W.sum(axis=1) + W.sum(axis=0)) ** 2).sum()
    n2   = n * n
    k    = (n * ((yc ** 4).sum())) / ((yc ** 2).sum() ** 2)
    A    = n * ((n2 - 3 * n + 3) * S1 - n * S2 + 3 * S0 ** 2)
    B    = k * ((n2 - n) * S1 - 2 * n * S2 + 6 * S0 ** 2)
    C    = (n - 1) * (n - 2) * (n - 3) * S0 ** 2
    Var_I = (A - B) / C - E_I ** 2

    z_score = (I - E_I) / np.sqrt(max(Var_I, 1e-12))
    from scipy.stats import norm
    p_norm = 2 * (1 - norm.cdf(abs(z_score)))

    ref_stats = np.empty(permutations)
    with tqdm(range(permutations), desc="    全局置换检验", unit="perm",
              ncols=72, leave=False) as pbar:
        for p in pbar:
            yp  = rng.permutation(yc)
            num = (yp[:, None] * W * yp[None, :]).sum()
            den = (yp ** 2).sum()
            ref_stats[p] = (n / S0) * (num / den)
            if HAS_TQDM and p % 100 == 0:
                pbar.set_postfix(I_obs=f"{I:.4f}")

    p_perm     = (np.abs(ref_stats) >= abs(I)).sum() / permutations
    p_perm_one = (ref_stats >= I).sum() / permutations

    return {
        "I":            round(I, 6),
        "E_I":          round(E_I, 6),
        "Var_I":        round(Var_I, 8),
        "z_score":      round(z_score, 4),
        "p_norm":       round(p_norm, 6),
        "p_perm_two":   round(p_perm, 6),
        "p_perm_one":   round(p_perm_one, 6),
        "n":            n,
        "permutations": permutations,
    }


# ════════════════════════════════════════════════════════════════
# 6. 局部 Moran's I（LISA）
# ════════════════════════════════════════════════════════════════

def local_morans_i(y: np.ndarray,
                   W: np.ndarray,
                   permutations: int = 999,
                   seed: int = 42,
                   alpha: float = 0.05
                   ) -> pd.DataFrame:

    rng  = np.random.default_rng(seed)
    n    = len(y)
    yc   = y - y.mean()
    s2   = (yc ** 2).sum() / n

    Wz   = W @ yc
    Ii   = (yc / s2) * Wz

    ref = np.zeros((n, permutations))
    with tqdm(range(permutations), desc="    LISA 置换检验", unit="perm",
              ncols=72, leave=False) as pbar:
        for perm in pbar:
            yperm        = rng.permutation(yc)
            ref[:, perm] = (yc / s2) * (W @ yperm)

    p_sim = np.ones(n)
    for i in range(n):
        larger   = (np.abs(ref[i]) >= abs(Ii[i])).sum()
        p_sim[i] = (larger + 1) / (permutations + 1)

    sig  = p_sim < alpha
    zi   = yc / (yc.std() + 1e-12)
    Wzi  = Wz / (yc.std() + 1e-12)

    quadrant = np.where(
        sig,
        np.where(zi > 0,
                 np.where(Wzi > 0, "HH", "HL"),
                 np.where(Wzi > 0, "LH", "LL")),
        "NS"
    )

    return pd.DataFrame({
        "Ii":          Ii,
        "zi":          zi,
        "Wzi":         Wzi,
        "p_sim":       p_sim,
        "significant": sig,
        "quadrant":    quadrant,
    })


# ════════════════════════════════════════════════════════════════
# 7. 大洲差异检验
# ════════════════════════════════════════════════════════════════

def continent_anova(df_panel: pd.DataFrame,
                    year: int = 2020,
                    gini_col: str = "gini_2d") -> pd.DataFrame:
    """
    对指定年份和 gini 列，检验大洲间差异（KW + Mann-Whitney + Bonferroni）。
    """
    from scipy.stats import kruskal, mannwhitneyu
    from itertools import combinations

    df_yr  = df_panel[df_panel["year"] == year].copy()
    groups = {c: g[gini_col].dropna().values
              for c, g in df_yr.groupby("continent")
              if len(g) >= 3}

    if len(groups) < 2:
        print(f"  [跳过] 有效大洲 < 2，无法检验")
        return pd.DataFrame()

    stat, p_kw = kruskal(*groups.values())

    pairs = list(combinations(groups.keys(), 2))
    rows  = []
    with tqdm(pairs, desc=f"  大洲两两比较({gini_col})", unit="pair",
              ncols=72) as pbar:
        for c1, c2 in pbar:
            u, p_mw = mannwhitneyu(groups[c1], groups[c2],
                                   alternative="two-sided")
            rows.append({
                "continent_1":  c1,
                "continent_2":  c2,
                "U_stat":       round(u, 2),
                "p_raw":        round(p_mw, 6),
                "p_bonferroni": round(min(p_mw * len(pairs), 1.0), 6),
                "significant":  p_mw * len(pairs) < 0.05,
            })

    df_dunn = pd.DataFrame(rows).sort_values("p_bonferroni")

    print(f"\n  Kruskal-Wallis（year={year}, {gini_col}）："
          f"H={stat:.4f}，p={p_kw:.6f}")
    print(f"  {'大洲':<22s} {'n':>5s}  {'中位数':>8s}  {'均值':>8s}")
    print(f"  {'-'*48}")
    for c, v in sorted(groups.items(), key=lambda x: -np.median(x[1])):
        print(f"  {c:<22s} {len(v):>5d}  {np.median(v):>8.4f}  {v.mean():>8.4f}")

    return df_dunn


# ════════════════════════════════════════════════════════════════
# 8. 主流程
# ════════════════════════════════════════════════════════════════

def main():
    t_total = time.time()
    print("=" * 60)
    print("  全局/局部空间自相关分析（Gini 2D + 3D）")
    print("  step6_spatial_autocorrelation.py")
    print("=" * 60)
    print(f"  输出目录：{RESULT_DIR}")
    print(f"  带宽参数：{BAND_KM} km  |  KNN-K：{KNN_K}")
    print(f"  分析年份：{TIME_POINTS}")
    print(f"  分析指标：{GINI_TYPES}")

    # ── 1-3. 数据加载 ─────────────────────────────────────────
    df_meta  = load_city_meta()
    df_gini  = load_gini_data()
    df_panel = build_panel(df_gini, df_meta)

    out_geo  = RESULT_DIR / "city_gini_geo.csv"
    df_panel.to_csv(out_geo, index=False, encoding="utf-8-sig")
    print(f"  → 已保存合并面板：{out_geo}")

    # ── 4. 逐年 × 逐指标分析 ──────────────────────────────────
    _step_header(4, "逐年 × 逐指标空间自相关分析",
                 "对每个时间截面 × Gini 类型构建权重矩阵，"
                 "计算全局 Moran's I 和 LISA")

    years_available = sorted(df_panel["year"].unique())
    print(f"  可用年份：{years_available}（共 {len(years_available)} 个）")
    print(f"  分析指标：{GINI_TYPES}\n")

    global_rows = []
    lisa_all    = []

    for year_idx, year in enumerate(years_available, 1):
        df_yr = df_panel[df_panel["year"] == year].dropna(
            subset=["lon", "lat"]
        ).reset_index(drop=True)

        print(f"\n  ══ [{year_idx}/{len(years_available)}] year={year}  "
              f"城市数={len(df_yr)} ══")

        if len(df_yr) < 10:
            print(f"  [跳过] 样本量 {len(df_yr)} < 10，不足以做空间分析")
            continue

        # ── 只需构建一次权重矩阵（坐标相同）────────────────────
        print(f"\n  [A] 构建带宽权重矩阵（{BAND_KM}km）")
        W_band = build_weight_matrix_band(df_yr, band_km=BAND_KM)

        print(f"\n  [B] 构建 KNN-{KNN_K} 权重矩阵")
        W_knn  = build_weight_matrix_knn(df_yr, k=KNN_K)

        # ── 对每种 Gini 指标分别分析 ─────────────────────────
        for gini_type in GINI_TYPES:
            # 只保留该指标非 NaN 的城市
            valid_mask = df_yr[gini_type].notna()
            df_sub     = df_yr[valid_mask].reset_index(drop=True)
            y          = df_sub[gini_type].values

            print(f"\n  ── {gini_type.upper()}  有效城市={len(df_sub)} ──")
            if len(df_sub) < 10:
                print(f"  [跳过] {gini_type} 有效样本 < 10")
                continue

            print(f"  描述统计：min={y.min():.4f}  mean={y.mean():.4f}  "
                  f"max={y.max():.4f}  std={y.std():.4f}")

            # 若有城市被过滤，需重建子集权重矩阵
            if valid_mask.sum() < len(df_yr):
                W_band_sub = build_weight_matrix_band(df_sub, band_km=BAND_KM)
                W_knn_sub  = build_weight_matrix_knn(df_sub, k=KNN_K)
            else:
                W_band_sub = W_band
                W_knn_sub  = W_knn

            # 全局 Moran's I
            print(f"\n  [C] 全局 Moran's I — {gini_type}（两种权重，各 999 次置换）")
            for w_type, W in [("band_1500km", W_band_sub),
                               (f"knn_{KNN_K}", W_knn_sub)]:
                print(f"      权重类型：{w_type}")
                gm = global_morans_i(y, W, permutations=999)
                gm.update({
                    "year":        year,
                    "gini_type":   gini_type,   # ← 新增字段
                    "weight_type": w_type,
                    "n_cities":    len(df_sub),
                })
                global_rows.append(gm)

                sig_flag = ("***" if gm["p_norm"] < 0.001 else
                            "**"  if gm["p_norm"] < 0.01  else
                            "*"   if gm["p_norm"] < 0.05  else "ns（不显著）")
                print(f"      → I={gm['I']:.4f}  z={gm['z_score']:.3f}  "
                      f"p_norm={gm['p_norm']:.4f}  "
                      f"p_perm={gm['p_perm_two']:.4f}  {sig_flag}")
                if gm["I"] > 0 and gm["p_norm"] < 0.05:
                    print(f"        ✦ 正空间自相关显著：高分异城市在地理上倾向于聚集")
                elif gm["I"] < 0 and gm["p_norm"] < 0.05:
                    print(f"        ✦ 负空间自相关显著：高分异城市在地理上倾向于分散")

            # LISA
            print(f"\n  [D] 局部 Moran's I（LISA）— {gini_type}，带宽矩阵，999 次置换")
            df_lisa = local_morans_i(y, W_band_sub, permutations=999)
            df_lisa["city"]      = df_sub["city"].values
            df_lisa["country"]   = df_sub["country"].values
            df_lisa["continent"] = df_sub["continent"].values
            df_lisa["lon"]       = df_sub["lon"].values
            df_lisa["lat"]       = df_sub["lat"].values
            df_lisa["gini_val"]  = y
            df_lisa["gini_type"] = gini_type   # ← 新增字段
            df_lisa["year"]      = year
            lisa_all.append(df_lisa)

            qcount = df_lisa[df_lisa["significant"]]["quadrant"].value_counts()
            n_sig  = df_lisa["significant"].sum()
            print(f"      → 显著城市 {n_sig}/{len(df_sub)} 个  "
                  f"象限分布：{qcount.to_dict()}")
            for q, label in [("HH", "热点-高分异聚集"),
                              ("LL", "冷点-低分异聚集"),
                              ("HL", "局部高异常"),
                              ("LH", "局部低异常")]:
                if q in qcount:
                    sub = df_lisa[df_lisa["quadrant"] == q]
                    top3 = sub.nlargest(3, "Ii")["city"].tolist()
                    print(f"        {q}（{label}）代表城市：{', '.join(top3)}")

    # ── 5. 保存结果 ───────────────────────────────────────────
    _step_header(5, "保存所有分析结果",
                 "将全局/局部 Moran's I 结果写入 CSV 文件")

    df_global = pd.DataFrame(global_rows)
    col_order = ["year", "gini_type", "weight_type", "n_cities",
                 "I", "E_I", "Var_I", "z_score",
                 "p_norm", "p_perm_two", "p_perm_one", "permutations"]
    df_global = df_global[[c for c in col_order if c in df_global.columns]]

    out_global = RESULT_DIR / "morans_global_results.csv"
    df_global.to_csv(out_global, index=False, encoding="utf-8-sig")
    print(f"  ✓ 全局 Moran's I → {out_global}")

    if lisa_all:
        df_lisa_all = pd.concat(lisa_all, ignore_index=True)
        # 列顺序：标识列在前
        lisa_cols = ["year", "gini_type", "city", "country", "continent",
                     "lon", "lat", "gini_val",
                     "Ii", "zi", "Wzi", "p_sim", "significant", "quadrant"]
        df_lisa_all = df_lisa_all[
            [c for c in lisa_cols if c in df_lisa_all.columns]
        ]
        out_lisa = RESULT_DIR / "lisa_results.csv"
        df_lisa_all.to_csv(out_lisa, index=False, encoding="utf-8-sig")
        print(f"  ✓ 全部 LISA      → {out_lisa}  ({len(df_lisa_all)} 行)")

        df_sig  = df_lisa_all[df_lisa_all["significant"]].copy()
        out_sig = RESULT_DIR / "lisa_significant.csv"
        df_sig.to_csv(out_sig, index=False, encoding="utf-8-sig")
        print(f"  ✓ 显著 LISA 城市 → {out_sig}  ({len(df_sig)} 行)")
    else:
        df_lisa_all = pd.DataFrame()

    # ── 6. 大洲差异检验（逐年 × 逐指标）──────────────────────
    _step_header(6, "大洲间 Gini 差异检验（逐年 × 逐指标）",
                 "每个年份 × Gini 类型分别做 KW + Mann-Whitney + Bonferroni")

    dunn_by_year: dict[tuple, pd.DataFrame] = {}   # (year, gini_type) → df

    for year in years_available:
        for gini_type in GINI_TYPES:
            print(f"\n  ── year={year}  {gini_type} ──")
            df_dunn_yr = continent_anova(df_panel, year=year,
                                         gini_col=gini_type)
            if df_dunn_yr.empty:
                continue

            df_dunn_yr["year"]      = year
            df_dunn_yr["gini_type"] = gini_type
            dunn_by_year[(year, gini_type)] = df_dunn_yr

            out_dunn = RESULT_DIR / f"continent_dunn_{year}_{gini_type}.csv"
            df_dunn_yr.to_csv(out_dunn, index=False, encoding="utf-8-sig")
            print(f"  ✓ Dunn 检验结果 → {out_dunn}")

            sig_pairs = df_dunn_yr[df_dunn_yr["significant"]]
            if len(sig_pairs):
                print(f"  显著大洲对（p_bonferroni < 0.05）：")
                for _, row in sig_pairs.iterrows():
                    print(f"    {row['continent_1']} vs {row['continent_2']}  "
                          f"p_adj={row['p_bonferroni']:.4f}")
            else:
                print("  无显著大洲对（p_bonferroni >= 0.05）")

    # 合并所有年份 × 指标的 Dunn 结果
    if dunn_by_year:
        df_dunn_all = pd.concat(dunn_by_year.values(), ignore_index=True)
        col_order_d = ["year", "gini_type", "continent_1", "continent_2",
                       "U_stat", "p_raw", "p_bonferroni", "significant"]
        df_dunn_all = df_dunn_all[
            [c for c in col_order_d if c in df_dunn_all.columns]
        ]
        out_dunn_all = RESULT_DIR / "continent_dunn_all_years.csv"
        df_dunn_all.to_csv(out_dunn_all, index=False, encoding="utf-8-sig")
        print(f"\n  ✓ 逐年汇总 → {out_dunn_all}  ({len(df_dunn_all)} 行)")
    else:
        df_dunn_all = pd.DataFrame()

    # ── 7. 汇总文本 ───────────────────────────────────────────
    _step_header(7, "生成可读性汇总报告",
                 "将关键结果整理为纯文本，方便快速阅读")

    _write_summary(df_global, df_lisa_all, dunn_by_year)

    # ── 完成 ──────────────────────────────────────────────────
    total_elapsed = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"  全部完成！总用时：{total_elapsed:.1f}s")
    print(f"  结果目录：{RESULT_DIR}")
    print(f"{'='*60}")


# ════════════════════════════════════════════════════════════════
# 9. 汇总文本
# ════════════════════════════════════════════════════════════════

def _write_summary(df_global:    pd.DataFrame,
                   df_lisa:      pd.DataFrame,
                   dunn_by_year: dict) -> None:
    """
    dunn_by_year: dict[(year, gini_type), pd.DataFrame]
    """
    lines = [
        "=" * 60,
        "全局/局部空间自相关分析  汇总报告（Gini 2D + 3D）",
        "=" * 60,
        "",
        "■ 全局 Moran's I（逐年，带宽 1500km）",
        "-" * 40,
        "  含义：I > 0 → 高分异城市在地理上倾向聚集",
        "         I ≈ 0 → 空间随机分布",
        "         I < 0 → 高分异城市倾向分散",
        "",
    ]

    # 分别输出 2D 和 3D
    for gini_type in GINI_TYPES:
        lines.append(f"  ── {gini_type.upper()} ──")
        df_band = df_global[
            (df_global["weight_type"] == "band_1500km") &
            (df_global["gini_type"]   == gini_type)
        ].copy()
        for _, row in df_band.iterrows():
            sig = ("***" if row["p_norm"] < 0.001 else
                   "**"  if row["p_norm"] < 0.01  else
                   "*"   if row["p_norm"] < 0.05  else "ns")
            lines.append(
                f"    year={int(row['year'])}  n={int(row['n_cities'])}  "
                f"I={row['I']:.4f}  z={row['z_score']:.3f}  "
                f"p_norm={row['p_norm']:.4f}  p_perm={row['p_perm_two']:.4f}  {sig}"
            )
        lines.append("")

    lines += ["  p 值标注：*** p<0.001  ** p<0.01  * p<0.05  ns 不显著", ""]

    # LISA 显著城市（分 2D / 3D）
    if not df_lisa.empty:
        lines += [
            "■ LISA 显著城市汇总（alpha=0.05，带宽 1500km）",
            "-" * 40,
            "  HH=热点  LL=冷点  HL=局部高异常  LH=局部低异常",
            "",
        ]
        for gini_type in GINI_TYPES:
            lines.append(f"  ── {gini_type.upper()} ──")
            df_sig = df_lisa[
                (df_lisa["significant"]) &
                (df_lisa["gini_type"] == gini_type)
            ]
            for year in sorted(df_sig["year"].unique()):
                sub = df_sig[df_sig["year"] == year]
                lines.append(f"  year={year}：显著城市 {len(sub)} 个")
                for q in ["HH", "LL", "HL", "LH"]:
                    qsub = sub[sub["quadrant"] == q]
                    if len(qsub):
                        top  = qsub.nlargest(10, "Ii")
                        cities_str = ", ".join(top["city"].tolist())
                        lines.append(
                            f"    {q}（{len(qsub)}）: {cities_str}"
                            f"{'...' if len(qsub) > 10 else ''}"
                        )
            lines.append("")

    # 大洲差异检验
    if dunn_by_year:
        lines += [
            "■ 大洲差异检验（逐年 × 指标，KW + Bonferroni）",
            "-" * 40,
        ]
        for gini_type in GINI_TYPES:
            lines.append(f"  ── {gini_type.upper()} ──")
            keys_for_type = [(y, gt) for (y, gt) in sorted(dunn_by_year)
                             if gt == gini_type]
            for key in keys_for_type:
                year = key[0]
                df_d = dunn_by_year[key]
                sig_pairs = df_d[df_d["significant"]]
                lines.append(f"  year={year}  显著大洲对 {len(sig_pairs)} 对：")
                if len(sig_pairs):
                    for _, row in sig_pairs.iterrows():
                        lines.append(
                            f"    {row['continent_1']} vs {row['continent_2']}  "
                            f"p_adj={row['p_bonferroni']:.4f} *"
                        )
                else:
                    lines.append("    （无显著对，p_bonferroni >= 0.05）")
            lines.append("")

    out = RESULT_DIR / "morans_global_summary.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  ✓ 汇总文本 → {out}")
    print()
    print("\n".join(lines))


if __name__ == "__main__":
    main()