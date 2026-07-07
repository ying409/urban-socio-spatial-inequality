
from __future__ import annotations
import time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import r2_score
import shap
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
# 路径配置
# ══════════════════════════════════════════════════════════════
OUT_ROOT  = Path(r"C:\Users\matebook\Desktop\output")
PANEL_CSV = Path(r"C:\Users\matebook\Desktop\panel_data.csv")

TARGET_VARS = {
    "gini_2d": "Gini-2D (Ground-level Spatial Inequality)",
    "gini_3d": "Gini-3D (3D Spatial Inequality)",
    "delta":   "Δ = Gini3D − Gini2D (Vertical Contribution)",
}

KEY_YEARS = [2000, 2005, 2010, 2015, 2020]
RF_SHAP_MAX_ROWS = 5000

# ══════════════════════════════════════════════════════════════
# 特征配置
# ══════════════════════════════════════════════════════════════
FEATURES_ALL = [
    "annual_prec",
    "impervious",
    "land_cover_shdi",
    "human_footprint",
    "gdp_pc",
    "pop_total",
]

FEATURE_META = {
    "annual_prec":     {"layer": "physical", "dim": "Climate conditions"},
    "impervious":      {"layer": "physical", "dim": "Built-up intensity"},
    "land_cover_shdi": {"layer": "physical", "dim": "Land-use diversity"},
    "human_footprint": {"layer": "social",   "dim": "Human activity intensity"},
    "gdp_pc":          {"layer": "social",   "dim": "Wealth level"},
    "pop_total":       {"layer": "social",   "dim": "Urbanisation dynamics"},
}
FEAT_LABELS = {
    "annual_prec":     "Annual Precipitation",
    "impervious":      "Impervious Surface Ratio",
    "land_cover_shdi": "Land-cover Diversity (SHDI)",
    "human_footprint": "Human Footprint Index",
    "gdp_pc":          "GDP per Capita",
    "pop_total":       "Population Total",
}


PALETTE_NAME = "nature"

PALETTES = {
    "nature": {
        "physical":     "#E64B35",   # 砖红
        "social":       "#4DBBD5",   # 天蓝
        "models":       ["#4DBBD5", "#E64B35", "#00A087", "#3C5488"],
        "years":        ["#4DBBD5", "#E64B35", "#00A087", "#F39B7F", "#8491B4"],
        "heatmap":      "RdYlBu_r",
        "dependence":   "RdBu_r",
        "bar_single":   "#4DBBD5",
    },

    "science": {
        "physical":     "#C0392B",
        "social":       "#2980B9",
        "models":       ["#2980B9", "#C0392B", "#27AE60", "#8E44AD"],
        "years":        ["#2980B9", "#C0392B", "#27AE60", "#F39C12", "#8E44AD"],
        "heatmap":      "coolwarm",
        "dependence":   "coolwarm",
        "bar_single":   "#2980B9",
    },

    "lancet": {
        "physical":     "#ED0000",
        "social":       "#00468B",
        "models":       ["#00468B", "#ED0000", "#42B540", "#925E9F"],
        "years":        ["#00468B", "#ED0000", "#42B540", "#FDAF91", "#925E9F"],
        "heatmap":      "RdBu_r",
        "dependence":   "PiYG",
        "bar_single":   "#00468B",
    },

    "earth": {
        "physical":     "#8C510A",   # 棕
        "social":       "#01665E",   # 墨绿
        "models":       ["#01665E", "#8C510A", "#4393C3", "#D6604D"],
        "years":        ["#01665E", "#8C510A", "#4393C3", "#D6604D", "#762A83"],
        "heatmap":      "BrBG",
        "dependence":   "PuOr_r",
        "bar_single":   "#01665E",
    },
    
    "monochrome": {
        "physical":     "#333333",
        "social":       "#888888",
        "models":       ["#1a1a1a", "#4d4d4d", "#808080", "#b3b3b3"],
        "years":        ["#1a1a1a", "#404040", "#666666", "#999999", "#cccccc"],
        "heatmap":      "Greys",
        "dependence":   "RdGy",
        "bar_single":   "#333333",
    },
}

def PAL(key):

    return PALETTES[PALETTE_NAME][key]

# 全局字体与风格
plt.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "DejaVu Serif", "serif"],
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.linewidth":   0.8,
    "xtick.major.width":0.8,
    "ytick.major.width":0.8,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
})

LAYER_COLORS = lambda: {"physical": PAL("physical"), "social": PAL("social")}
MODEL_COLORS = lambda: dict(zip(
    ["RandomForest","XGBoost","LightGBM","CatBoost"], PAL("models")))

def _feat_label(f): return FEAT_LABELS.get(f, f)
def _feat_color(f):
    lc = LAYER_COLORS()
    return lc.get(FEATURE_META.get(f, {}).get("layer", "physical"), "#888")

def _hdr(title):
    print(f"\n{'═'*62}\n  {title}\n{'═'*62}")


# ══════════════════════════════════════════════════════════════
# 数据加载
# ══════════════════════════════════════════════════════════════
def load_data() -> pd.DataFrame:
    _hdr("Step 1  Load panel_data.csv")
    df = pd.read_csv(PANEL_CSV, encoding="utf-8-sig")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    print(f"  原始行数: {len(df)}")
    print(f"  年份分布:\n{df['year'].value_counts().sort_index().to_string()}")
    return df


# ══════════════════════════════════════════════════════════════
# 准备数据
# ══════════════════════════════════════════════════════════════
def prepare_xy(df: pd.DataFrame, target: str,
               feature_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    miss = df[feature_cols].isnull().mean()
    drop_feats = miss[miss > 0.7].index.tolist()
    if drop_feats:
        print(f"    剔除缺失率>70%特征: {drop_feats}")
        feature_cols = [c for c in feature_cols if c not in drop_feats]
    before = len(df)
    df = df.dropna(subset=feature_cols + [target]).reset_index(drop=True)
    print(f"    dropna: {before} → {len(df)} 行保留")
    return df, feature_cols


# ══════════════════════════════════════════════════════════════
# 模型构建
# ══════════════════════════════════════════════════════════════
def build_models() -> dict:
    from xgboost  import XGBRegressor
    from lightgbm import LGBMRegressor
    from catboost import CatBoostRegressor
    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_features="sqrt",
            min_samples_leaf=5, n_jobs=-1, random_state=42),
        "XGBoost": XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=42, verbosity=0),
        "LightGBM": LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=42, verbose=-1),
        "CatBoost": CatBoostRegressor(
            iterations=300, learning_rate=0.05,
            depth=6, random_seed=42, verbose=0),
    }


# ══════════════════════════════════════════════════════════════
# 四模型 CV 评估
# ══════════════════════════════════════════════════════════════
def evaluate_models(sub, feature_cols, target, out_dir):
    X  = sub[feature_cols].values
    y  = sub[target].values
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    models  = build_models()
    results = {}
    rows    = []

    for name, model in tqdm(models.items(), desc="  Training", ncols=70):
        t1 = time.time()
        r2_cv   = cross_val_score(model, X, y, cv=cv, scoring="r2", n_jobs=-1)
        rmse_cv = np.sqrt(-cross_val_score(model, X, y, cv=cv,
                          scoring="neg_mean_squared_error", n_jobs=-1))
        model.fit(X, y)
        r2_train = r2_score(y, model.predict(X))
        results[name] = {"model": model, "r2_cv": r2_cv.mean(),
                         "rmse_cv": rmse_cv.mean(), "r2_train": r2_train}
        rows.append({"Model": name,
                     "R²_CV":     round(r2_cv.mean(), 4),
                     "R²_CV_std": round(r2_cv.std(),  4),
                     "RMSE_CV":   round(rmse_cv.mean(), 6),
                     "R²_Train":  round(r2_train, 4)})
        print(f"    {name:<15s} R²={r2_cv.mean():.4f}±{r2_cv.std():.4f}"
              f"  RMSE={rmse_cv.mean():.6f}  ({time.time()-t1:.1f}s)")

    comp_df = pd.DataFrame(rows).sort_values("R²_CV", ascending=False)
    comp_df.to_csv(out_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")
    _plot_model_comparison(comp_df, target, out_dir)
    print(f"  ★ Best: {comp_df.iloc[0]['Model']}  R²={comp_df.iloc[0]['R²_CV']:.4f}")
    return results, comp_df


def _plot_model_comparison(comp_df, target, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    models = comp_df["Model"].tolist()
    mc     = MODEL_COLORS()
    colors = [mc.get(m, "#999") for m in models]

    axes[0].bar(models, comp_df["R²_CV"], yerr=comp_df["R²_CV_std"],
                color=colors, edgecolor="white", capsize=5, width=0.55)
    axes[0].set_title("5-fold CV R²", fontsize=12)
    axes[0].set_ylabel("R²")

    axes[1].bar(models, comp_df["RMSE_CV"], color=colors,
                edgecolor="white", width=0.55)
    axes[1].set_title("5-fold CV RMSE", fontsize=12)
    axes[1].set_ylabel("RMSE")

    for ax in axes:
        ax.set_xticklabels(models, rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png")
    plt.close()


# ══════════════════════════════════════════════════════════════
# SHAP 计算（★ 保存原始矩阵）
# ══════════════════════════════════════════════════════════════
def _compute_shap(model_name, model, X, out_dir: Path):
    """计算并保存 SHAP 矩阵（.npy）和对应样本（.npy）"""
    if model_name == "RandomForest" and len(X) > RF_SHAP_MAX_ROWS:
        idx    = np.random.default_rng(42).choice(len(X), RF_SHAP_MAX_ROWS, replace=False)
        X_shap = X[idx]
        print(f"    RF subsampled {RF_SHAP_MAX_ROWS}/{len(X)}")
    else:
        X_shap = X

    t0    = time.time()
    exp   = shap.TreeExplainer(model)
    batch = max(1, len(X_shap) // 20)
    parts = []
    for s in range(0, len(X_shap), batch):
        parts.append(exp.shap_values(X_shap[s:s+batch]))
    sv = np.vstack(parts)

    # ★ 保存 SHAP 矩阵和对应 X
    np.save(out_dir / f"shap_values_{model_name}.npy",  sv)
    np.save(out_dir / f"shap_X_{model_name}.npy",       X_shap)
    print(f"    SHAP [{model_name}] done  {time.time()-t0:.1f}s  "
          f"→ shap_values_{model_name}.npy")
    return sv, X_shap


# ══════════════════════════════════════════════════════════════
# 绘图：Beeswarm（SHAP value / impact on model output）
# ══════════════════════════════════════════════════════════════
def plot_shap_beeswarm(sv, X_plot, feature_cols, model_name, out_dir):
    labels = [_feat_label(f) for f in feature_cols]
    fig, ax = plt.subplots(figsize=(9, 6))
    plt.sca(ax)
    shap.summary_plot(sv, X_plot, feature_names=labels,
                      show=False, plot_size=None,
                      color_bar_label="Feature value")
    ax.set_xlabel("SHAP value (impact on model output)", fontsize=10)
    ax.set_title("Feature Impact", fontsize=12)
    _add_layer_legend(ax)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_beeswarm_{model_name}.png")
    plt.close()


# ══════════════════════════════════════════════════════════════
# 绘图：Mean |SHAP| 条形图（★ 新增）
# ══════════════════════════════════════════════════════════════
def plot_shap_bar(sv, feature_cols, model_name, out_dir):
    labels   = [_feat_label(f) for f in feature_cols]
    mean_abs = np.abs(sv).mean(axis=0)
    sidx     = np.argsort(mean_abs)          # 从小到大，横向条形图从上到下为从大到小
    colors   = [_feat_color(f) for f in feature_cols]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(range(len(sidx)),
                   mean_abs[sidx],
                   color=[colors[i] for i in sidx],
                   edgecolor="white", linewidth=0.6, height=0.6)

    # 数值标注
    for bar, val in zip(bars, mean_abs[sidx]):
        ax.text(val + mean_abs.max()*0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=8, color="#444")

    ax.set_yticks(range(len(sidx)))
    ax.set_yticklabels([labels[i] for i in sidx], fontsize=9)
    ax.set_xlabel("Mean (|SHAP Value|)", fontsize=10)
    ax.set_title("Feature Importance", fontsize=12)
    ax.set_xlim(0, mean_abs.max() * 1.18)
    _add_layer_legend(ax)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_bar_{model_name}.png")
    plt.close()


# ══════════════════════════════════════════════════════════════
# 绘图：Dependence plot（去掉 rank 标注）
# ══════════════════════════════════════════════════════════════
def plot_shap_dependence(sv, X_plot, feature_cols, model_name, out_dir, top_n=6):
    mean_abs = np.abs(sv).mean(axis=0)
    top_idx  = np.argsort(mean_abs)[::-1][:top_n]
    n_cols   = min(3, len(top_idx))
    n_rows   = (len(top_idx) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
    axes = np.array(axes).flatten()
    cmap = plt.get_cmap(PAL("dependence"))

    for pi, fi in enumerate(top_idx):
        ax = axes[pi]
        xv, yv = X_plot[:, fi], sv[:, fi]
        vmax = np.abs(yv).max()
        sc = ax.scatter(xv, yv, c=yv, cmap=cmap,
                        alpha=0.4, s=12, vmin=-vmax, vmax=vmax,
                        rasterized=True)
        plt.colorbar(sc, ax=ax, shrink=0.7)
        ax.axhline(0, color="gray", lw=1, ls="--", alpha=0.6)
        lbl = _feat_label(feature_cols[fi])
        ax.set_xlabel(lbl, fontsize=9)
        ax.set_ylabel("SHAP value", fontsize=9)
        ax.set_title(lbl, fontsize=10)            # ← 去掉 rank 标注

    for i in range(len(top_idx), len(axes)):
        axes[i].set_visible(False)

    plt.suptitle("SHAP Dependence Plots", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_dependence_{model_name}.png")
    plt.close()


# ══════════════════════════════════════════════════════════════
# 绘图：SHAP Correlation heatmap
# ══════════════════════════════════════════════════════════════
def plot_shap_heatmap(sv, feature_cols, model_name, out_dir):
    labels = [_feat_label(f) for f in feature_cols]
    corr   = pd.DataFrame(sv, columns=labels).corr()
    fig, ax = plt.subplots(figsize=(max(8, len(feature_cols)),
                                    max(7, len(feature_cols)-1)))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap=PAL("heatmap"), center=0, ax=ax,
                linewidths=0.5, annot_kws={"size": 8})
    ax.set_title("SHAP Correlation", fontsize=12)   # ← 去掉 target 标注
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_interaction_{model_name}.png")
    plt.close()


# ══════════════════════════════════════════════════════════════
# 辅助：图例
# ══════════════════════════════════════════════════════════════
def _add_layer_legend(ax):
    lc = LAYER_COLORS()
    handles = [
        mpatches.Patch(color=lc["physical"], label="Physical layer"),
        mpatches.Patch(color=lc["social"],   label="Social layer"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8,
              framealpha=0.85, edgecolor="#ccc")


# ══════════════════════════════════════════════════════════════
# SHAP 全流程
# ══════════════════════════════════════════════════════════════
def run_shap_analysis(results, sub, feature_cols, target, out_dir):
    X = sub[feature_cols].values
    all_shap = {}
    for mname, res in results.items():
        sv, X_plot = _compute_shap(mname, res["model"], X, out_dir)
        all_shap[mname] = (sv, X_plot)
        plot_shap_beeswarm(sv, X_plot, feature_cols, mname, out_dir)
        plot_shap_bar(sv, feature_cols, mname, out_dir)
        plot_shap_dependence(sv, X_plot, feature_cols, mname, out_dir)
        plot_shap_heatmap(sv, feature_cols, mname, out_dir)
    return all_shap


# ══════════════════════════════════════════════════════════════
# 时间截面分析（★ 保存 CSV + npy）
# ══════════════════════════════════════════════════════════════
def temporal_shap(df, target, best_name, best_model, out_dir):
    _hdr(f"Temporal SHAP [{target}]")
    feat_list = [f for f in FEATURES_ALL if f in df.columns]
    labels    = [_feat_label(f) for f in feat_list]
    year_shap = {}

    for yr in KEY_YEARS:
        sub, fc = prepare_xy(df[df["year"] == yr].copy(), target, list(feat_list))
        if len(sub) < 10:
            print(f"  {yr}: 有效样本 {len(sub)} 不足，跳过")
            continue

        X_yr = sub[fc].values
        if best_name == "RandomForest" and len(X_yr) > RF_SHAP_MAX_ROWS:
            idx  = np.random.default_rng(42).choice(len(X_yr), RF_SHAP_MAX_ROWS, replace=False)
            X_yr = X_yr[idx]
            print(f"  {yr}: RF subsampled {RF_SHAP_MAX_ROWS}/{len(sub)}")

        sv = shap.TreeExplainer(best_model).shap_values(X_yr)

        # ★ 保存各年份 SHAP 矩阵
        np.save(out_dir / f"shap_temporal_{yr}_values.npy", sv)
        np.save(out_dir / f"shap_temporal_{yr}_X.npy",      X_yr)

        sv_full = np.zeros((sv.shape[0], len(feat_list)))
        for i, f in enumerate(feat_list):
            if f in fc:
                sv_full[:, i] = sv[:, fc.index(f)]
        year_shap[yr] = np.abs(sv_full).mean(axis=0)
        print(f"  {yr}  n={len(sub)}")

    if len(year_shap) < 2:
        print("  有效截面不足2个，跳过")
        return

    # ★ 保存汇总 CSV
    temporal_df = pd.DataFrame(year_shap, index=labels).T.rename_axis("year")
    temporal_df.to_csv(out_dir / "shap_temporal_values.csv", encoding="utf-8-sig")

    # 绘图
    years_list = sorted(year_shap.keys())
    x      = np.arange(len(feat_list))
    n_yr   = len(years_list)
    width  = 0.8 / n_yr
    colors = PAL("years")

    fig, ax = plt.subplots(figsize=(max(10, len(feat_list)*1.4), 6))
    for i, yr in enumerate(years_list):
        ax.bar(x + i*width, year_shap[yr], width,
               label=str(yr), color=colors[i % len(colors)],
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x + width*(n_yr-1)/2)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Mean (|SHAP Value|)", fontsize=10)
    ax.set_title("Temporal Feature Importance", fontsize=12)   # ← 无 target 标注
    ax.legend(title="Year", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_temporal_{best_name}.png")
    plt.close()
    print(f"  → {out_dir / f'shap_temporal_{best_name}.png'}")


# ══════════════════════════════════════════════════════════════
# 大洲异质性（★ 保存 CSV + npy）
# ══════════════════════════════════════════════════════════════
def continent_shap(df, target, best_name, best_model, feature_cols, out_dir):
    _hdr(f"Continental Heterogeneity [{target}]")
    if "continent" not in df.columns:
        print("  无continent列，跳过")
        return

    labels    = [_feat_label(f) for f in feature_cols]
    conts     = [c for c in df["continent"].dropna().unique()
                 if df[df["continent"] == c].shape[0] >= 10]
    cont_shap = {}

    for cont in tqdm(conts, desc="  Continents", ncols=60):
        sub, fc = prepare_xy(df[df["continent"] == cont].copy(),
                             target, list(feature_cols))
        if len(sub) < 10:
            continue

        X_cont = sub[fc].values
        if best_name == "RandomForest" and len(X_cont) > RF_SHAP_MAX_ROWS:
            idx    = np.random.default_rng(42).choice(len(X_cont), RF_SHAP_MAX_ROWS, replace=False)
            X_cont = X_cont[idx]
            print(f"    {cont}: RF subsampled {RF_SHAP_MAX_ROWS}/{len(sub)}")

        sv = shap.TreeExplainer(best_model).shap_values(X_cont)

        # ★ 保存各大洲 SHAP 矩阵
        cont_safe = cont.replace(" ", "_").replace("/", "-")
        np.save(out_dir / f"shap_continent_{cont_safe}_values.npy", sv)
        np.save(out_dir / f"shap_continent_{cont_safe}_X.npy",      X_cont)

        sv_full = np.zeros((sv.shape[0], len(feature_cols)))
        for i, f in enumerate(feature_cols):
            if f in fc:
                sv_full[:, i] = sv[:, fc.index(f)]
        cont_shap[cont] = np.abs(sv_full).mean(axis=0)
        print(f"    {cont:<20s} n={len(sub)}")

    if not cont_shap:
        print("  样本不足，跳过")
        return

    cont_df   = pd.DataFrame(cont_shap, index=labels).T
    cont_norm = cont_df.div(cont_df.max(axis=1) + 1e-9, axis=0)

    # ★ 保存汇总 CSV
    cont_df.to_csv(out_dir / "shap_continent_values.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(max(10, len(labels)),
                                    max(6, len(cont_df))))
    sns.heatmap(cont_norm, annot=cont_df.round(4), fmt=".4f",
                cmap=PAL("heatmap"), ax=ax, linewidths=0.5,
                annot_kws={"size": 8})
    ax.set_title("Continental Heterogeneity", fontsize=12)   # ← 无 target 标注
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_continent_{best_name}.png")
    plt.close()
    print(f"  → {out_dir / f'shap_continent_{best_name}.png'}")


# ══════════════════════════════════════════════════════════════
# 汇总报告（★ 额外保存 JSON）
# ══════════════════════════════════════════════════════════════
def write_summary(target, sub, feature_cols, comp_df, all_shap, out_dir):
    lines = [
        "="*60,
        f"Target: {target}  —  {TARGET_VARS[target]}",
        "="*60,
        f"Samples: {len(sub)}  Features: {len(feature_cols)}",
        "",
        "Model Performance (5-fold CV)",
        "-"*40,
    ]
    summary_dict = {"target": target, "n_samples": len(sub), "models": []}
    for _, row in comp_df.iterrows():
        lines.append(
            f"  {row['Model']:<15s} R²={row['R²_CV']:.4f}±{row['R²_CV_std']:.4f}"
            f"  RMSE={row['RMSE_CV']:.6f}")
        summary_dict["models"].append(row.to_dict())

    lines += ["", "Top-3 Features per Model (SHAP)", "-"*40]
    summary_dict["shap_top3"] = {}
    for mname, (sv, _) in all_shap.items():
        ma   = np.abs(sv).mean(axis=0)
        top3 = np.argsort(ma)[::-1][:3]
        desc = " > ".join(
            f"{_feat_label(feature_cols[i])}({ma[i]:.4f})" for i in top3)
        lines.append(f"  {mname:<15s} {desc}")
        summary_dict["shap_top3"][mname] = [
            {"feature": _feat_label(feature_cols[i]), "mean_abs_shap": float(ma[i])}
            for i in top3]

    (out_dir / "results_summary.txt").write_text("\n".join(lines), encoding="utf-8")

    import json
    (out_dir / "results_summary.json").write_text(
        json.dumps(summary_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n".join(lines))


# ══════════════════════════════════════════════════════════════
# 单目标变量完整流程
# ══════════════════════════════════════════════════════════════
def run_one_target(df: pd.DataFrame, target: str):
    _hdr(f"TARGET: {target}  —  {TARGET_VARS[target]}")
    out_dir = OUT_ROOT / target
    out_dir.mkdir(parents=True, exist_ok=True)

    feat_list = [f for f in FEATURES_ALL if f in df.columns]
    sub, feature_cols = prepare_xy(df.copy(), target, feat_list)
    print(f"  最终样本: {len(sub)}  "
          f"城市: {sub['city'].nunique() if 'city' in sub.columns else '?'}")
    print(f"  年份分布:\n{sub['year'].value_counts().sort_index().to_string()}")

    # ★ 保存干净的建模数据集
    sub[feature_cols + [target]].to_csv(
        out_dir / "modeling_data.csv", index=False, encoding="utf-8-sig")

    results, comp_df = evaluate_models(sub, feature_cols, target, out_dir)
    best_name  = comp_df.iloc[0]["Model"]
    best_model = results[best_name]["model"]

    all_shap = run_shap_analysis(results, sub, feature_cols, target, out_dir)
    temporal_shap(df, target, best_name, best_model, out_dir)
    continent_shap(df, target, best_name, best_model, feature_cols, out_dir)
    write_summary(target, sub, feature_cols, comp_df, all_shap, out_dir)

    return best_name, comp_df


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════
def main():
    t0 = time.time()
    print("="*62)
    print("  step7b_ml_shap_v7.py  三因变量 × 四模型 × SHAP（顶刊配色）")
    print(f"  当前配色方案: {PALETTE_NAME}")
    print("="*62)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    df = load_data()

    summary_rows = []
    for target in TARGET_VARS:
        best_name, comp_df = run_one_target(df, target)
        summary_rows.append({
            "target":     target,
            "best_model": best_name,
            "R²_CV":      comp_df.iloc[0]["R²_CV"],
            "RMSE_CV":    comp_df.iloc[0]["RMSE_CV"],
        })

    # 三因变量横向对比图
    _hdr("Cross-target Model Performance Comparison")
    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = PAL("models")[:3]
    for i, row in enumerate(summary_rows):
        ax.bar(i, row["R²_CV"], color=colors[i], width=0.5, edgecolor="white")
        ax.text(i, row["R²_CV"] + 0.002,
                f"{row['R²_CV']:.4f}\n({row['best_model']})",
                ha="center", fontsize=9)
    ax.set_xticks(range(len(summary_rows)))
    ax.set_xticklabels([r["target"] for r in summary_rows], fontsize=11)
    ax.set_ylabel("Best Model R² (5-fold CV)", fontsize=10)
    ax.set_title("Three Target Variables — Best Model R² Comparison", fontsize=12)
    ax.set_ylim(0, max(r["R²_CV"] for r in summary_rows) * 1.3)
    plt.tight_layout()
    plt.savefig(OUT_ROOT / "cross_target_comparison.png")
    plt.close()
    print(f"  → {OUT_ROOT / 'cross_target_comparison.png'}")

    pd.DataFrame(summary_rows).to_csv(
        OUT_ROOT / "cross_target_summary.csv", index=False, encoding="utf-8-sig")

    print(f"\n{'='*62}")
    print(f"  全部完成！总耗时 {time.time()-t0:.1f}s")
    print(f"  配色方案: {PALETTE_NAME}")
    print(f"  输出目录: {OUT_ROOT}")
    print(f"{'='*62}")


if __name__ == "__main__":
    main()