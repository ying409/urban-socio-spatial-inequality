

from __future__ import annotations

import time
import warnings
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import seaborn as sns
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

warnings.filterwarnings("ignore")

# ── 全局字体设置（Arial，标题不加粗）──────────────────────────────
matplotlib.rcParams.update({
    "font.family":       "Arial",
    "axes.titleweight":  "normal",
    "axes.titlesize":    10,
    "axes.labelsize":    9,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   8,
})

# ── 路径配置 ──────────────────────────────────────────────────
OUT          = Path(r"F:\output")
SEG_DIR      = OUT / "_segregation"
SPATIAL_DIR  = OUT / "_spatial_autocorrelation"
RESULT_DIR   = OUT / "_typology"
FIG_DIR      = RESULT_DIR / "figures"
DATA_DIR     = FIG_DIR / "data"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_XLS  = SEG_DIR / "gsi_summary.xlsx"
GEO_CSV      = SPATIAL_DIR / "city_gini_geo.csv"

# ── 颜色方案 ──────────────────────────────────────────────────
TYPE_COLORS = {
    "HG-Reduce": "#D62728",
    "HG-Expand": "#FF7F0E",
    "LG-Reduce": "#2CA02C",
    "LG-Expand": "#1F77B4",
}
TYPE_ORDER  = ["HG-Reduce", "HG-Expand", "LG-Reduce", "LG-Expand"]
METHOD_NAMES = {
    "M1": "Global mean",
    "M2": "Global median",
    "M3": "Continent mean",
    "M4": "Continent median",
    "M5": "Ward K4",
    "M6": "K-Means K4",
    "M7": "GMM K4",
}

Y_AXIS_LABEL = "LSI − SSI (Δ)"
X_AXIS_LABEL = "SSI"


# ════════════════════════════════════════════════════════════════
# 工具函数
# ════════════════════════════════════════════════════════════════

def _hdr(step, title):
    print(f"\n{'─'*60}\n  步骤 {step}  {title}\n{'─'*60}")

def _done(t0, note=""):
    s = f"  ✓ 完成  {time.time()-t0:.2f}s"
    print(s + (f"  |  {note}" if note else ""))

def _slope(s: pd.Series) -> float:
    x = s.index.astype(float).values
    y = s.values.astype(float)
    mask = np.isfinite(y)
    if mask.sum() < 2:
        return np.nan
    x, y = x[mask], y[mask]
    return float(np.polyfit(x - x.mean(), y, 1)[0])

def _save_data(df: pd.DataFrame, name: str):
    """保存图表底层数据到 DATA_DIR"""
    out = DATA_DIR / f"{name}.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"    数据 → data/{name}.csv")


# ════════════════════════════════════════════════════════════════
# 阈值计算（独立函数，供绘图使用）
# ════════════════════════════════════════════════════════════════

def get_thresholds(df: pd.DataFrame, x_col: str, y_col: str,
                   method: str, continent_col: str = "continent"):
    """
    返回 (x_thr, y_thr) 用于绘制虚线。
    · M1 → (全局均值_x, 全局均值_y)           — 标量
    · M2 → (全局中位数_x, 全局中位数_y)        — 标量
    · M3 → 每行对应洲均值                      — Series
    · M4 → 每行对应洲中位数                    — Series
    · M5/M6/M7 → (全局均值_x, 全局均值_y)      — 标量（参考线）
    """
    x, y = df[x_col], df[y_col]
    if method == "M1" or method in ("M5", "M6", "M7"):
        return x.mean(), y.mean()
    elif method == "M2":
        return x.median(), y.median()
    elif method == "M3":
        xt = x.groupby(df[continent_col]).transform("mean")
        yt = y.groupby(df[continent_col]).transform("mean")
        return xt, yt
    elif method == "M4":
        xt = x.groupby(df[continent_col]).transform("median")
        yt = y.groupby(df[continent_col]).transform("median")
        return xt, yt
    else:
        return x.mean(), y.mean()


# ════════════════════════════════════════════════════════════════
# 1. 数据加载
# ════════════════════════════════════════════════════════════════

def load_data() -> pd.DataFrame:
    _hdr(1, "加载城市级 Gini 面板数据")
    t0 = time.time()

    if GEO_CSV.exists():
        df = pd.read_csv(GEO_CSV, encoding="utf-8-sig")
        print(f"  从 city_gini_geo.csv 读取：{len(df)} 条记录")
    elif SUMMARY_XLS.exists():
        df = pd.read_excel(SUMMARY_XLS)
        print(f"  从 gsi_summary.xlsx 读取：{len(df)} 条记录")
        for old, new in [("region", "city"), ("Region", "city")]:
            if old in df.columns and new not in df.columns:
                df = df.rename(columns={old: new})
        if "year" not in df.columns:
            df["year"] = 2020
        for col in ["gini_2d", "gini_3d"]:
            candidates = [c for c in df.columns if col.replace("_", "") in c.lower()]
            if col not in df.columns and candidates:
                df = df.rename(columns={candidates[0]: col})
    else:
        raise FileNotFoundError(
            f"未找到数据文件：\n  {GEO_CSV}\n  {SUMMARY_XLS}")

    df["gini_2d"] = pd.to_numeric(df["gini_2d"], errors="coerce")
    df["gini_3d"] = pd.to_numeric(df["gini_3d"], errors="coerce")
    df["year"]    = pd.to_numeric(df["year"],    errors="coerce").astype("Int64")
    df = df.dropna(subset=["city", "year", "gini_2d", "gini_3d"])

    _done(t0, f"有效记录 {len(df)} 条，城市数 {df['city'].nunique()}")
    return df


# ════════════════════════════════════════════════════════════════
# 2. 跨年汇总版数据准备
# ════════════════════════════════════════════════════════════════

def build_city_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for city, grp in df.groupby("city"):
        grp = grp.sort_values("year").set_index("year")
        g2  = grp["gini_2d"].dropna()
        g3  = grp["gini_3d"].dropna()
        rows.append({
            "city":          city,
            "continent":     grp["continent"].iloc[0] if "continent" in grp else "Unknown",
            "lon":           grp["lon"].iloc[0]       if "lon"       in grp else np.nan,
            "lat":           grp["lat"].iloc[0]       if "lat"       in grp else np.nan,
            "gini_2d_mean":  g2.mean(),
            "gini_3d_mean":  g3.mean(),
            "delta_mean":    g3.mean() - g2.mean(),
            "gini_2d_slope": _slope(g2),
            "gini_3d_slope": _slope(g3),
            "delta_slope":   _slope(g3 - g2),
            "n_years":       int(min(len(g2), len(g3))),
        })
    city_df = pd.DataFrame(rows).dropna(subset=["gini_2d_mean", "delta_mean"])
    print(f"  汇总城市数：{len(city_df)}")
    return city_df


# ════════════════════════════════════════════════════════════════
# 3. 逐年版数据准备
# ════════════════════════════════════════════════════════════════

def build_yearly_panel(df: pd.DataFrame) -> pd.DataFrame:
    panel = df.copy()
    panel["delta"] = panel["gini_3d"] - panel["gini_2d"]
    panel = panel.dropna(subset=["gini_2d", "delta"])

    slope_map = {}
    for city, grp in df.groupby("city"):
        grp = grp.sort_values("year").set_index("year")
        slope_map[city] = {
            "gini_2d_slope": _slope(grp["gini_2d"].dropna()),
            "delta_slope":   _slope((grp["gini_3d"] - grp["gini_2d"]).dropna()),
        }
    slope_df = (pd.DataFrame(slope_map).T
                  .reset_index()
                  .rename(columns={"index": "city"}))
    panel = panel.merge(slope_df, on="city", how="left")
    print(f"  逐年面板记录数：{len(panel)}")
    return panel


# ════════════════════════════════════════════════════════════════
# 4. 阈值分类（M1-M4）
# ════════════════════════════════════════════════════════════════

def _label_quadrant(x, y, x_thr, y_thr):
    if isinstance(x_thr, pd.Series):
        cond_hg = x.values >= x_thr.values
        cond_rd = y.values <  y_thr.values
    else:
        cond_hg = x >= x_thr
        cond_rd = y <  y_thr

    labels = np.where(
        cond_hg & cond_rd,   "HG-Reduce",
        np.where(cond_hg & ~cond_rd, "HG-Expand",
        np.where(~cond_hg & cond_rd, "LG-Reduce",
                                      "LG-Expand")))
    return pd.Series(labels, index=x.index)


def classify_threshold(df, x_col, y_col, method, groupby_col="continent"):
    x, y = df[x_col], df[y_col]
    if method == "M1":
        xt, yt = x.mean(), y.mean()
    elif method == "M2":
        xt, yt = x.median(), y.median()
    elif method in ("M3", "M4"):
        func = "mean" if method == "M3" else "median"
        xt = x.groupby(df[groupby_col]).transform(func)
        yt = y.groupby(df[groupby_col]).transform(func)
        return _label_quadrant(x, y, xt, yt)
    else:
        raise ValueError(f"未知方法：{method}")
    return _label_quadrant(x, y, xt, yt)


# ════════════════════════════════════════════════════════════════
# 5. 聚类分类（M5-M7）
# ════════════════════════════════════════════════════════════════

def _align_cluster_to_quadrant(cluster_labels, df, x_col, y_col):
    x_thr = df[x_col].mean()
    y_thr = df[y_col].mean()
    mapping = {}
    for c in np.unique(cluster_labels):
        mask = cluster_labels == c
        mx   = df.loc[mask, x_col].median()
        my   = df.loc[mask, y_col].median()
        hg   = "HG" if mx >= x_thr else "LG"
        rd   = "Reduce" if my < y_thr else "Expand"
        mapping[c] = f"{hg}-{rd}"
    used = {}
    for c in sorted(mapping.keys()):
        lbl = mapping[c]
        if lbl in used:
            alt = [t for t in TYPE_ORDER if t not in used.values()]
            mapping[c] = alt[0] if alt else lbl + "_dup"
        used[c] = mapping[c]
    return pd.Series([mapping[c] for c in cluster_labels], index=df.index)


def classify_cluster(df, x_col, y_col, method, seed=42):
    feat_cols = [x_col, y_col]
    for c in ["gini_2d_slope", "delta_slope"]:
        if c in df.columns:
            feat_cols.append(c)
    features = df[feat_cols].copy().fillna(df[feat_cols].median())
    X = StandardScaler().fit_transform(features)

    if method == "M5":
        Z      = linkage(X, method="ward")
        labels = fcluster(Z, t=4, criterion="maxclust") - 1
    elif method == "M6":
        labels = KMeans(n_clusters=4, random_state=seed, n_init=20).fit_predict(X)
    elif method == "M7":
        labels = GaussianMixture(n_components=4, random_state=seed,
                                  covariance_type="full", n_init=5).fit_predict(X)
    else:
        raise ValueError(f"未知方法：{method}")
    return _align_cluster_to_quadrant(labels, df, x_col, y_col)


# ════════════════════════════════════════════════════════════════
# 6. 一致性评估
# ════════════════════════════════════════════════════════════════

def compute_agreement(results):
    method_cols = [c for c in results.columns if c.startswith("M") and c[1:].isdigit()]
    results = results.copy()
    results["agreement_score"] = results[method_cols].apply(
        lambda row: row.value_counts().iloc[0] / len(method_cols), axis=1)
    results["majority_type"] = results[method_cols].apply(
        lambda row: row.value_counts().idxmax(), axis=1)
    return results


def pairwise_ari(results):
    method_cols = [c for c in results.columns if c.startswith("M") and c[1:].isdigit()]
    rows = []
    for m1, m2 in combinations(method_cols, 2):
        ari = adjusted_rand_score(results[m1], results[m2])
        nmi = normalized_mutual_info_score(results[m1], results[m2])
        rows.append({"method_1": m1, "method_2": m2,
                     "ARI": round(ari, 4), "NMI": round(nmi, 4)})
    return pd.DataFrame(rows).sort_values("ARI", ascending=False)


# ════════════════════════════════════════════════════════════════
# 7. 跨年汇总版分类
# ════════════════════════════════════════════════════════════════

def run_summary_classification(city_df):
    _hdr("2a", "跨年汇总版：7 种分类方法")
    X_COL, Y_COL = "gini_2d_mean", "delta_mean"
    results = city_df[["city", "continent", "lon", "lat",
                        "gini_2d_mean", "gini_3d_mean", "delta_mean",
                        "gini_2d_slope", "gini_3d_slope", "delta_slope",
                        "n_years"]].copy()
    for m in ["M1", "M2", "M3", "M4"]:
        t0 = time.time()
        results[m] = classify_threshold(results, X_COL, Y_COL, m).values
        _done(t0, f"{m} {METHOD_NAMES[m]}  {results[m].value_counts().to_dict()}")
    for m in ["M5", "M6", "M7"]:
        t0 = time.time()
        results[m] = classify_cluster(results, X_COL, Y_COL, m).values
        _done(t0, f"{m} {METHOD_NAMES[m]}  {results[m].value_counts().to_dict()}")
    results = compute_agreement(results)
    return results


# ════════════════════════════════════════════════════════════════
# 8. 逐年版分类
# ════════════════════════════════════════════════════════════════

def run_yearly_classification(panel):
    _hdr("2b", "逐年版：7 种分类方法（逐年独立阈值）")
    X_COL, Y_COL = "gini_2d", "delta"
    all_years = []
    for yr, grp in panel.groupby("year"):
        grp = grp.copy().reset_index(drop=True)
        for m in ["M1", "M2", "M3", "M4"]:
            grp[m] = classify_threshold(grp, X_COL, Y_COL, m).values
        for m in ["M5", "M6", "M7"]:
            grp[m] = classify_cluster(grp, X_COL, Y_COL, m).values
        all_years.append(grp)
    results = pd.concat(all_years).sort_values(["city", "year"]).reset_index(drop=True)
    results = compute_agreement(results)
    print(f"  逐年版总记录：{len(results)}")
    return results


# ════════════════════════════════════════════════════════════════
# 9. Table_method_comparison 生成
# ════════════════════════════════════════════════════════════════

def build_method_comparison_table(summary_res: pd.DataFrame,
                                   ari_df: pd.DataFrame) -> pd.DataFrame:
    method_cols = [c for c in summary_res.columns if c.startswith("M") and c[1:].isdigit()]
    n = len(summary_res)

    ari_vs_m1 = {}
    for m in method_cols:
        if m == "M1":
            ari_vs_m1[m] = 1.0
        else:
            pair = ari_df[
                ((ari_df["method_1"] == "M1") & (ari_df["method_2"] == m)) |
                ((ari_df["method_1"] == m)    & (ari_df["method_2"] == "M1"))
            ]
            ari_vs_m1[m] = pair["ARI"].values[0] if len(pair) else np.nan

    approach_desc = {
        "M1": "Global mean threshold (baseline)",
        "M2": "Global median threshold",
        "M3": "Continent-level mean threshold",
        "M4": "Continent-level median threshold",
        "M5": "Hierarchical clustering (Ward linkage, K=4)",
        "M6": "K-Means clustering (K=4)",
        "M7": "Gaussian Mixture Model (K=4)",
    }

    rows = []
    for m in method_cols:
        dist = summary_res[m].value_counts()
        row = {
            "Method":      m,
            "Description": approach_desc.get(m, ""),
            "ARI_vs_M1":   round(ari_vs_m1.get(m, np.nan), 4),
        }
        for t in TYPE_ORDER:
            cnt = dist.get(t, 0)
            row[f"{t}_n"]   = cnt
            row[f"{t}_pct"] = round(cnt / n * 100, 1)
        row["Total_n"] = n
        rows.append(row)

    return pd.DataFrame(rows)


def plot_method_comparison_table(df_table: pd.DataFrame) -> None:
    methods   = df_table["Method"].tolist()
    n_methods = len(methods)

    col_labels = ["Method", "Description", "ARI vs M1"] + \
                 [f"{t}\n(n / %)" for t in TYPE_ORDER]
    n_cols = len(col_labels)

    cell_text = []
    for _, row in df_table.iterrows():
        r = [row["Method"], row["Description"], f"{row['ARI_vs_M1']:.4f}"]
        for t in TYPE_ORDER:
            r.append(f"{int(row[f'{t}_n'])} / {row[f'{t}_pct']:.1f}%")
        cell_text.append(r)

    col_widths = [0.08, 0.38, 0.10, 0.11, 0.11, 0.11, 0.11]

    fig, ax = plt.subplots(figsize=(16, n_methods * 0.65 + 1.5))
    ax.axis("off")

    tbl = ax.table(cellText=cell_text, colLabels=col_labels,
                   cellLoc="center", loc="center", colWidths=col_widths)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 2.0)

    for j in range(n_cols):
        cell = tbl[0, j]
        cell.set_facecolor("#2C3E50")
        cell.set_text_props(color="white", fontweight="normal",
                            fontfamily="Arial", fontsize=9)

    type_col_idx = {t: 3 + i for i, t in enumerate(TYPE_ORDER)}
    row_bg = ["#F7F9FB", "#FFFFFF"]

    for i in range(n_methods):
        bg = row_bg[i % 2]
        for j in range(n_cols):
            cell = tbl[i + 1, j]
            cell.set_facecolor(bg)
            cell.set_text_props(fontfamily="Arial", fontsize=9)
        for t, j in type_col_idx.items():
            tbl[i + 1, j].set_facecolor(TYPE_COLORS[t] + "33")

    m1_row = df_table[df_table["Method"] == "M1"].index[0] + 1
    for j in range(n_cols):
        tbl[m1_row, j].set_facecolor("#FFF3CD")

    ax.set_title(
        "Table: Method comparison — typology classification under 7 robustness checks",
        fontsize=11, fontweight="normal", fontfamily="Arial", pad=12, loc="left")
    plt.tight_layout()
    out = FIG_DIR / "table_method_comparison.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  图 → {out.name}")


def _scalar_threshold(df, x_col, y_col, method):

    x, y = df[x_col], df[y_col]
    if method == "M1":
        return x.mean(), y.mean(), "Global mean"
    elif method == "M2":
        return x.median(), y.median(), "Global median"
    elif method in ("M5", "M6", "M7"):
        return x.mean(), y.mean(), "Reference: global mean"
    elif method == "M3":
        xt_s = x.groupby(df["continent"]).transform("mean")
        yt_s = y.groupby(df["continent"]).transform("mean")
        # 各洲均值再取均值（每个洲相同权重）
        xt = x.groupby(df["continent"]).mean().mean()
        yt = y.groupby(df["continent"]).mean().mean()
        return xt, yt, "Avg. of continent means"
    elif method == "M4":
        xt = x.groupby(df["continent"]).median().mean()
        yt = y.groupby(df["continent"]).median().mean()
        return xt, yt, "Avg. of continent medians"
    else:
        return x.mean(), y.mean(), ""


def plot_robustness_7methods(summary_res: pd.DataFrame) -> None:
    X_COL, Y_COL = "gini_2d_mean", "delta_mean"
    methods = ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]
    n = len(summary_res)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9),
                              gridspec_kw={"hspace": 0.45, "wspace": 0.30})
    axes_flat = axes.flatten()

    for idx, m in enumerate(methods):
        ax = axes_flat[idx]

        # ── 获取该方法的正确阈值 ──
        xt, yt, thr_note = _scalar_threshold(summary_res, X_COL, Y_COL, m)

        # ── 散点 ──
        for lbl in TYPE_ORDER:
            sub = summary_res[summary_res[m] == lbl]
            ax.scatter(sub[X_COL], sub[Y_COL],
                       c=TYPE_COLORS[lbl],
                       s=12, alpha=0.55,
                       linewidths=0,
                       rasterized=True)

        # ── 阈值虚线（各方法独立） ──
        ax.axvline(xt, color="#555555", lw=0.9, ls="--", alpha=0.85,
                   label=f"x={xt:.4f}")
        ax.axhline(yt, color="#555555", lw=0.9, ls="--", alpha=0.85,
                   label=f"y={yt:.4f}")

        ax.set_xlabel(X_AXIS_LABEL, fontsize=8.5, fontfamily="Arial")
        ax.set_ylabel(Y_AXIS_LABEL, fontsize=8.5, fontfamily="Arial")   # ← 修正
        ax.set_title(
            f"{m}: {METHOD_NAMES[m]}  (n={n})\n[{thr_note}]",
            fontsize=9, fontweight="normal", fontfamily="Arial"
        )
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
        ax.tick_params(labelsize=7.5)

        # ── 导出该方法散点数据 ──
        out_data = summary_res[["city", "continent", X_COL, Y_COL, m]].copy()
        out_data.rename(columns={m: "typology"}, inplace=True)
        out_data["threshold_x"] = xt
        out_data["threshold_y"] = yt
        out_data["threshold_note"] = thr_note
        _save_data(out_data, f"fig_robustness_7methods_{m}")

    # ── 第 8 格：图例 ──
    ax_legend = axes_flat[7]
    ax_legend.axis("off")
    patches = [mpatches.Patch(color=TYPE_COLORS[t], label=t) for t in TYPE_ORDER]
    ax_legend.legend(
        handles=patches, loc="center", fontsize=11, frameon=False,
        handlelength=1.5, handletextpad=0.8,
        prop={"family": "Arial", "size": 11},
    )

    fig.suptitle(
        "Robustness check: typology under 7 classification methods",
        fontsize=12, fontweight="normal", fontfamily="Arial", y=1.01
    )

    out = FIG_DIR / "robustness_check_7methods.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  图 → {out.name}")


# ════════════════════════════════════════════════════════════════
# 11. 其余可视化（Y 轴统一修正，各方法各自阈值，数据导出）
# ════════════════════════════════════════════════════════════════

def plot_scatter(df, x_col, y_col, label_col, title, fname,
                 method=None):
    fig, ax = plt.subplots(figsize=(9, 7))

    if method is not None and "continent" in df.columns:
        xt, yt, _ = _scalar_threshold(df, x_col, y_col, method)
    else:
        xt, yt = df[x_col].mean(), df[y_col].mean()

    for lbl in TYPE_ORDER:
        sub = df[df[label_col] == lbl]
        ax.scatter(sub[x_col], sub[y_col],
                   c=TYPE_COLORS[lbl], label=f"{lbl} (n={len(sub)})",
                   alpha=0.7, s=40, edgecolors="white", linewidths=0.3)

    ax.axvline(xt, color="gray", lw=1.2, ls="--", alpha=0.7)
    ax.axhline(yt, color="gray", lw=1.2, ls="--", alpha=0.7)
    ax.set_xlabel(X_AXIS_LABEL)
    ax.set_ylabel(Y_AXIS_LABEL)                                # ← 修正
    ax.set_title(title)
    ax.legend(loc="lower right", framealpha=0.8)
    plt.tight_layout()

    out = FIG_DIR / f"{fname}.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  图 → {out.name}")

    # 导出数据
    out_data = df[["city"] +
                  (["continent"] if "continent" in df.columns else []) +
                  (["year"] if "year" in df.columns else []) +
                  [x_col, y_col, label_col]].copy()
    out_data.rename(columns={label_col: "typology"}, inplace=True)
    out_data["threshold_x"] = xt
    out_data["threshold_y"] = yt
    _save_data(out_data, fname)


def plot_yearly_trend(yearly):
    years = sorted(yearly["year"].dropna().unique())
    rows  = []
    for yr in years:
        for t in TYPE_ORDER:
            cnt = len(yearly[(yearly["year"] == yr) & (yearly["M1"] == t)])
            rows.append({"year": int(yr), "typology": t, "count": cnt})
    trend_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 5))
    for t in TYPE_ORDER:
        sub = trend_df[trend_df["typology"] == t]
        ax.plot(sub["year"], sub["count"],
                color=TYPE_COLORS[t], marker="o", lw=2, ms=6, label=t)
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Cities")
    ax.set_title("Typology count by year (M1 — annual threshold)")
    ax.legend()
    ax.set_xticks(list(years))
    plt.tight_layout()

    out = FIG_DIR / "yearly_trend_M1.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  图 → {out.name}")

    _save_data(trend_df, "fig_yearly_trend")


def plot_type_transition(yearly):
    years = sorted(yearly["year"].dropna().unique())
    if len(years) < 2:
        return
    fig, axes = plt.subplots(1, len(years) - 1,
                              figsize=(5 * (len(years) - 1), 4.5))
    if len(years) - 1 == 1:
        axes = [axes]

    for i, (y1, y2) in enumerate(zip(years[:-1], years[1:])):
        d1 = yearly[yearly["year"] == y1][["city", "M1"]].rename(columns={"M1": "t1"})
        d2 = yearly[yearly["year"] == y2][["city", "M1"]].rename(columns={"M1": "t2"})
        merged = d1.merge(d2, on="city")
        mat = pd.crosstab(merged["t1"], merged["t2"])
        mat = mat.reindex(index=TYPE_ORDER, columns=TYPE_ORDER, fill_value=0)
        sns.heatmap(mat, annot=True, fmt="d", cmap="YlOrRd",
                    ax=axes[i], linewidths=0.5, cbar=False)
        axes[i].set_title(f"{y1} → {y2}")
        axes[i].set_xlabel("Type at t+1")
        axes[i].set_ylabel("Type at t")
        axes[i].tick_params(labelsize=7)

        # 导出转移矩阵
        mat_out = mat.reset_index().rename(columns={"t1": "from_type"})
        _save_data(mat_out, f"fig_transition_{int(y1)}to{int(y2)}")

    plt.suptitle("Typology transition matrix (M1 annual)",
                  fontsize=12, fontweight="normal", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "yearly_transition_matrix.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  图 → {out.name}")


def plot_robustness_heatmap(results, suffix=""):
    method_cols = [c for c in results.columns if c.startswith("M") and c[1:].isdigit()]
    df_dis = results[results["agreement_score"] < 1.0].copy()
    if df_dis.empty:
        print(f"  [{suffix}] 所有城市完全一致，跳过热力图")
        return
    df_dis = df_dis.sort_values("M1").reset_index(drop=True)
    type_map = {t: i for i, t in enumerate(TYPE_ORDER)}
    mat = df_dis[method_cols].applymap(lambda v: type_map.get(v, -1)).values

    cmap   = mcolors.ListedColormap([TYPE_COLORS[t] for t in TYPE_ORDER])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm   = mcolors.BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(max(8, len(method_cols) * 1.5),
                                     min(20, len(df_dis) * 0.25 + 2)))
    ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_xticks(range(len(method_cols)))
    ax.set_xticklabels([METHOD_NAMES.get(m, m) for m in method_cols],
                        rotation=30, ha="right")
    ax.set_yticks([])
    ax.set_title(f"Robustness heatmap {suffix} — n={len(df_dis)} disagreement cities")
    patches = [mpatches.Patch(color=TYPE_COLORS[t], label=t) for t in TYPE_ORDER]
    ax.legend(handles=patches, loc="upper right", bbox_to_anchor=(1.18, 1))
    plt.tight_layout()

    out = FIG_DIR / f"robustness_heatmap{suffix}.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  图 → {out.name}")

    # 导出数据
    dis_cols = ["city"] + (["year"] if "year" in df_dis.columns else []) + \
               ["agreement_score", "majority_type"] + method_cols
    dis_cols = [c for c in dis_cols if c in df_dis.columns]
    _save_data(df_dis[dis_cols], f"fig_robustness_heatmap{suffix}")


def plot_ari_matrix(ari_df, suffix=""):
    method_cols = sorted(set(ari_df["method_1"].tolist() + ari_df["method_2"].tolist()))
    n   = len(method_cols)
    mat = np.ones((n, n))
    idx = {m: i for i, m in enumerate(method_cols)}
    for _, row in ari_df.iterrows():
        i, j = idx[row["method_1"]], idx[row["method_2"]]
        mat[i, j] = mat[j, i] = row["ARI"]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(mat, annot=True, fmt=".3f", cmap="YlOrRd",
                xticklabels=[METHOD_NAMES.get(m, m) for m in method_cols],
                yticklabels=[METHOD_NAMES.get(m, m) for m in method_cols],
                ax=ax, vmin=0, vmax=1, linewidths=0.5)
    ax.set_title(f"Pairwise ARI {suffix}")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    out = FIG_DIR / f"ari_matrix{suffix}.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  图 → {out.name}")

    # 导出数据
    mat_df = pd.DataFrame(mat,
                           index=[METHOD_NAMES.get(m, m) for m in method_cols],
                           columns=[METHOD_NAMES.get(m, m) for m in method_cols])
    mat_df.index.name = "method"
    _save_data(mat_df.reset_index(), f"fig_ari_matrix{suffix}")
    _save_data(ari_df, f"fig_ari_pairs{suffix}")


# ════════════════════════════════════════════════════════════════
# 12. 汇总文本
# ════════════════════════════════════════════════════════════════

def write_summary(summary_res, yearly_res, ari_sum, ari_yr):
    method_cols = [c for c in summary_res.columns if c.startswith("M") and c[1:].isdigit()]
    lines = [
        "=" * 60,
        "城市三维社会空间分异类型学  汇总报告 (v3)",
        "参考：Li et al. (2024) Nature Communications",
        "=" * 60, "",
        "■ v3 修复说明",
        "-" * 40,
        "  1. 所有图表 Y 轴标注改为 Δ = Gini_3D − Gini_2D",
        "  2. robustness_check_7methods.png 各方法虚线阈值独立：",
        "     M1=全局均值, M2=全局中位数,",
        "     M3=洲均值均值, M4=洲中位数均值,",
        "     M5/M6/M7=全局均值（参考线）",
        "  3. 所有图表底层数据导出至 figures/data/",
        "",
        "■ 双版本说明",
        "-" * 40,
        "  跨年汇总版：每城市1行，基于全期均值，适合结构性分类",
        "  逐年版    ：每城市×年份1行，阈值逐年计算，适合动态分析",
        "",
        "■ 跨年汇总版 — M1 基准结果",
        "-" * 40,
    ]
    m1_dist = summary_res["M1"].value_counts()
    for t in TYPE_ORDER:
        n   = m1_dist.get(t, 0)
        pct = n / len(summary_res) * 100
        lines.append(f"  {t:<12s}  {n:>4d} 城市  ({pct:.1f}%)")

    lines += ["", "■ 跨年汇总版 — 各方法分布", "-" * 40]
    for m in method_cols:
        dist = summary_res[m].value_counts()
        s = "  | ".join([f"{t}:{dist.get(t, 0)}" for t in TYPE_ORDER])
        lines.append(f"  {METHOD_NAMES.get(m, m):<30s}  {s}")

    lines += ["", "■ 跨年汇总版 — 方法间 ARI", "-" * 40]
    for _, row in ari_sum.iterrows():
        lines.append(f"  {row['method_1']} vs {row['method_2']:<4s}  "
                     f"ARI={row['ARI']:.4f}  NMI={row['NMI']:.4f}")

    lines += ["", "■ 逐年版 — M1 年份分布", "-" * 40]
    yr_dist = yearly_res.groupby(["year", "M1"]).size().unstack(fill_value=0)
    for yr in yr_dist.index:
        s = "  ".join([f"{t}:{yr_dist.loc[yr].get(t, 0)}" for t in TYPE_ORDER])
        lines.append(f"  {yr}  {s}")

    ma  = summary_res["agreement_score"].mean()
    fa  = (summary_res["agreement_score"] == 1.0).sum()
    may = yearly_res["agreement_score"].mean()
    fay = (yearly_res["agreement_score"] == 1.0).sum()
    lines += [
        "",
        "■ 一致性统计",
        "-" * 40,
        f"  跨年汇总版  均值={ma:.4f}  完全一致={fa}/{len(summary_res)}",
        f"  逐年版      均值={may:.4f}  完全一致={fay}/{len(yearly_res)}",
        "",
        f"输出目录：{RESULT_DIR}",
    ]

    out = RESULT_DIR / "typology_summary.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  汇总文本 → {out}")
    print("\n".join(lines))


# ════════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════════

def main():
    t_total = time.time()
    print("=" * 60)
    print("  城市三维社会空间分异类型学划分（v3）")
    print("  修复：Y轴标注 | 各方法独立阈值虚线 | 所有图表数据导出")
    print("=" * 60)

    # 1. 加载原始面板
    raw = load_data()

    # 2a. 跨年汇总版
    city_df     = build_city_summary(raw)
    summary_res = run_summary_classification(city_df)

    # 2b. 逐年版
    panel      = build_yearly_panel(raw)
    yearly_res = run_yearly_classification(panel)

    # 3. 一致性评估
    _hdr(3, "计算方法间一致性")
    ari_sum = pairwise_ari(summary_res)
    ari_yr  = pairwise_ari(yearly_res)
    print(f"  跨年汇总版  平均 ARI：{ari_sum['ARI'].mean():.4f}")
    print(f"  逐年版      平均 ARI：{ari_yr['ARI'].mean():.4f}")

    # 4. 保存 CSV
    _hdr(4, "保存结果")
    summary_res.to_csv(RESULT_DIR / "city_typology.csv",
                       index=False, encoding="utf-8-sig")
    yearly_res.to_csv(RESULT_DIR / "city_typology_by_year.csv",
                      index=False, encoding="utf-8-sig")
    ari_sum.to_csv(RESULT_DIR / "typology_ari_summary.csv",
                   index=False, encoding="utf-8-sig")
    ari_yr.to_csv(RESULT_DIR / "typology_ari_yearly.csv",
                  index=False, encoding="utf-8-sig")

    method_cols = [c for c in summary_res.columns if c.startswith("M") and c[1:].isdigit()]
    for res, fname in [(summary_res, "typology_disagreement.csv"),
                        (yearly_res,  "typology_by_year_disagreement.csv")]:
        dis_cols = (["city"] +
                    (["year"] if "year" in res.columns else []) +
                    ["agreement_score", "majority_type"] + method_cols)
        dis_cols = [c for c in dis_cols if c in res.columns]
        dis = res[res["agreement_score"] < 1.0][dis_cols]
        dis.to_csv(RESULT_DIR / fname, index=False, encoding="utf-8-sig")
        print(f"  分歧记录 {fname}: {len(dis)} 条")

    # Table_method_comparison
    _hdr("4b", "生成 Table_method_comparison")
    tbl_df = build_method_comparison_table(summary_res, ari_sum)
    tbl_df.to_csv(RESULT_DIR / "Table_method_comparison.csv",
                  index=False, encoding="utf-8-sig")
    _save_data(tbl_df, "fig_table_method_comparison")
    print(f"  Table_method_comparison.csv → {RESULT_DIR}")

    # 5. 可视化
    _hdr(5, "生成可视化图表（v3 修复版）")

    # 2×4 组图（各方法独立阈值虚线，Y轴已修正）
    plot_robustness_7methods(summary_res)

    # 方法比较表格图
    plot_method_comparison_table(tbl_df)

    # 跨年汇总版各方法散点（各自使用对应阈值，Y轴已修正）
    for m in ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
        plot_scatter(summary_res, "gini_2d_mean", "delta_mean",
                     m, f"Summary {m} — n={len(summary_res)}",
                     f"scatter_summary_{m}", method=m)

    # 逐年版最近年份散点
    last_yr = int(yearly_res["year"].max())
    sub_yr  = yearly_res[yearly_res["year"] == last_yr]
    for m in ["M1", "M2"]:
        plot_scatter(sub_yr, "gini_2d", "delta",
                     m, f"Yearly {m} — {last_yr} n={len(sub_yr)}",
                     f"scatter_yearly_{m}_{last_yr}", method=m)

    plot_yearly_trend(yearly_res)
    plot_type_transition(yearly_res)
    plot_robustness_heatmap(summary_res, "_summary")
    plot_robustness_heatmap(yearly_res,  "_yearly")
    plot_ari_matrix(ari_sum, "_summary")
    plot_ari_matrix(ari_yr,  "_yearly")

    # 6. 汇总文本
    _hdr(6, "生成汇总报告")
    write_summary(summary_res, yearly_res, ari_sum, ari_yr)

    print(f"\n{'='*60}")
    print(f"  全部完成！总用时：{time.time()-t_total:.1f}s")
    print(f"  输出目录：{RESULT_DIR}")
    print(f"  跨年汇总版：city_typology.csv          ({len(summary_res)} 城市)")
    print(f"  逐年版    ：city_typology_by_year.csv  ({len(yearly_res)} 记录)")
    print(f"  方法比较表：Table_method_comparison.csv")
    print(f"  组图      ：figures/robustness_check_7methods.png")
    print(f"  表格图    ：figures/table_method_comparison.png")
    print(f"  图表数据  ：figures/data/*.csv")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()