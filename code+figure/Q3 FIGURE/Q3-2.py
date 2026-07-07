
from __future__ import annotations
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns

# ═════════════════════════════════════════════════════════════════════
# 路径配置
# ═════════════════════════════════════════════════════════════════════

RESULTS_ROOT = Path(r"C:\Users\matebook\Desktop\output")
OUTPUT_BASE  = Path(r"C:\Users\matebook\Desktop\Q3-fig")

# ═════════════════════════════════════════════════════════════════════
# 配色方案
# ═════════════════════════════════════════════════════════════════════

PALETTES = {
    "nature": {
        "name": "Nature",
        "physical": "#E64B35", "social": "#4DBBD5",
        "models": ["#4DBBD5", "#E64B35", "#00A087", "#3C5488"],
        "years":  ["#4DBBD5", "#E64B35", "#00A087", "#F39B7F", "#8491B4"],
        "heatmap": "RdYlBu_r", "dependence": "RdBu_r", "bar_single": "#4DBBD5",
    },
    "science": {
        "name": "Science",
        "physical": "#C0392B", "social": "#2980B9",
        "models": ["#2980B9", "#C0392B", "#27AE60", "#8E44AD"],
        "years":  ["#2980B9", "#C0392B", "#27AE60", "#F39C12", "#8E44AD"],
        "heatmap": "coolwarm", "dependence": "coolwarm", "bar_single": "#2980B9",
    },
    "lancet": {
        "name": "Lancet",
        "physical": "#ED0000", "social": "#00468B",
        "models": ["#00468B", "#ED0000", "#42B540", "#925E9F"],
        "years":  ["#00468B", "#ED0000", "#42B540", "#FDAF91", "#925E9F"],
        "heatmap": "RdBu_r", "dependence": "PiYG", "bar_single": "#00468B",
    },
    "earth": {
        "name": "Earth",
        "physical": "#8C510A", "social": "#01665E",
        "models": ["#01665E", "#8C510A", "#4393C3", "#D6604D"],
        "years":  ["#01665E", "#8C510A", "#4393C3", "#D6604D", "#762A83"],
        "heatmap": "BrBG", "dependence": "PuOr_r", "bar_single": "#01665E",
    },
    "monochrome": {
        "name": "Monochrome",
        "physical": "#333333", "social": "#888888",
        "models": ["#1a1a1a", "#4d4d4d", "#808080", "#b3b3b3"],
        "years":  ["#1a1a1a", "#404040", "#666666", "#999999", "#cccccc"],
        "heatmap": "Greys", "dependence": "RdGy", "bar_single": "#333333",
    },
}

FEATURE_META = {
    "annual_prec":     {"layer": "physical"},
    "impervious":      {"layer": "physical"},
    "land_cover_shdi": {"layer": "physical"},
    "human_footprint": {"layer": "social"},
    "gdp_pc":          {"layer": "social"},
    "pop_total":       {"layer": "social"},
}

FEAT_LABELS = {
    "annual_prec":     "Annual Precipitation",
    "impervious":      "Impervious Surface Ratio",
    "land_cover_shdi": "Land-cover Diversity (SHDI)",
    "human_footprint": "Human Footprint Index",
    "gdp_pc":          "GDP per Capita",
    "pop_total":       "Population Total",
}

# ═════════════════════════════════════════════════════════════════════
# 全局配置
# ═════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial", "DejaVu Sans", "sans-serif"],
    "font.weight":       "normal",
    "font.size":         13,       # ← 全局基准字号（+3）
    "axes.titlesize":    15,       # 子图标题
    "axes.labelsize":    13,       # 轴标签
    "xtick.labelsize":   12,       # x 刻度
    "ytick.labelsize":   12,       # y 刻度
    "legend.fontsize":   11,       # 图例
    "axes.titleweight":  "normal",
    "axes.labelweight":  "normal",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
})


# ═════════════════════════════════════════════════════════════════════
# 辅助函数
# ═════════════════════════════════════════════════════════════════════

def _feat_label(f: str) -> str:
    return FEAT_LABELS.get(f, f)

def _feat_color(f: str, pal: Dict) -> str:
    lc = {"physical": pal["physical"], "social": pal["social"]}
    return lc.get(FEATURE_META.get(f, {}).get("layer", "physical"), "#888")

def _add_layer_legend(ax, pal: Dict):
    handles = [
        mpatches.Patch(color=pal["physical"], label="Physical layer"),
        mpatches.Patch(color=pal["social"],   label="Social layer"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=11,
              framealpha=0.85, edgecolor="#ccc")

def _hdr(title):
    print(f"\n{'═'*62}\n  {title}\n{'═'*62}")


def plot_shap_ultimate_overlay(sv: np.ndarray, X_plot: np.ndarray,
                               feature_cols: List[str], model_name: str,
                               out_dir: Path, pal: Dict,
                               with_label: bool = True):
    labels     = [_feat_label(f) for f in feature_cols]
    n_features = len(feature_cols)

    # ── 1. 排序 ───────────────────────────────────────────────────────
    mean_shap        = np.abs(sv).mean(axis=0)
    feature_order    = np.argsort(mean_shap)           # 升序 → 图中从下到上递增
    mean_shap_sorted = mean_shap[feature_order]
    sv_sorted        = sv[:, feature_order]
    X_sorted         = X_plot[:, feature_order]
    labels_sorted    = [labels[i] for i in feature_order]
    percent_sorted   = 100 * mean_shap_sorted / (mean_shap_sorted.sum() + 1e-12)

    # ── 2. 创建图表 ───────────────────────────────────────────────────
    fig_h = max(5, n_features * 0.65)
    fig   = plt.figure(figsize=(10, fig_h), dpi=300)
    gs    = GridSpec(1, 2, figure=fig, width_ratios=[1, 0.04], wspace=0.08)

    ax_bar  = fig.add_subplot(gs[0, 0])   # 主轴 = 条形图（x 在顶部）
    cbar_ax = fig.add_subplot(gs[0, 1])   # colorbar 专用轴
    ax_bee  = ax_bar.twiny()              # 次轴 = 蜜蜂图（x 在底部）
    # ★ twiny() 与 ax_bar 共享同一条 y 轴 ★

    ax_bar.set_zorder(1)
    ax_bee.set_zorder(2)
    ax_bee.patch.set_alpha(0)

    y_pos    = np.arange(n_features)
    cmap     = plt.get_cmap(pal["dependence"])
    xlim_bar = mean_shap_sorted.max() * (1.42 if with_label else 1.20)

    # ── 3. 条形图（ax_bar） ───────────────────────────────────────────
    norm_importance = mean_shap_sorted / (mean_shap_sorted.max() + 1e-12)
    bar_colors      = [cmap(v) for v in norm_importance]

    ax_bar.barh(y_pos, mean_shap_sorted, height=0.6,
                color=bar_colors, alpha=0.45, edgecolor="none", zorder=1)
    ax_bar.set_xlim(0, xlim_bar)
    ax_bar.set_xlabel("Mean(|SHAP value|)", fontsize=13)
    ax_bar.xaxis.set_label_position("top")
    ax_bar.xaxis.tick_top()
    ax_bar.tick_params(axis="x", which="both", bottom=False)

    # 横向辅助虚线
    for i in y_pos:
        ax_bar.axhline(y=i, color="#dddddd", linewidth=0.5, zorder=0)

    # ── 4. 蜜蜂图（ax_bee） ───────────────────────────────────────────
    feature_min = X_sorted.min(axis=0)
    feature_max = X_sorted.max(axis=0)

    for idx in range(n_features):
        fv      = X_sorted[:, idx]
        sv_col  = sv_sorted[:, idx]
        rng     = feature_max[idx] - feature_min[idx]
        norm_fv = (fv - feature_min[idx]) / rng if rng > 0 else np.full_like(fv, 0.5)
        y_jitter = np.random.normal(idx, 0.07, size=len(sv_col))
        ax_bee.scatter(sv_col, y_jitter, c=cmap(norm_fv),
                       alpha=0.55, s=18, linewidths=0, rasterized=True, zorder=3)

    shap_range = max(abs(sv_sorted.min()), abs(sv_sorted.max()))
    xlim_bee   = shap_range * 1.12
    ax_bee.set_xlim(-xlim_bee, xlim_bee)
    ax_bee.axvline(0, color="#888888", linestyle="--", linewidth=1.2, alpha=0.7, zorder=2)
    ax_bee.set_xlabel("SHAP value (impact on model output)", fontsize=13)
    ax_bee.xaxis.set_label_position("bottom")
    ax_bee.xaxis.tick_bottom()

    ax_bee.set_yticks([])
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels_sorted, fontsize=12)
    ax_bar.tick_params(axis="y", length=0)

    # 数值 + 百分比标注（条形右端，完全在 axes 内部）
    if with_label:
        label_offset = mean_shap_sorted.max() * 0.02
        for i, (val, pct) in enumerate(zip(mean_shap_sorted, percent_sorted)):
            ax_bar.text(val + label_offset, i,
                        f"{val:.3f} ({pct:.1f}%)",
                        va="center", ha="left", fontsize=11, color="#333333")

    # ── 5. Colorbar ───────────────────────────────────────────────────
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Feature value", fontsize=12)
    cbar.ax.tick_params(labelsize=11)
    cbar.ax.text(0.5,  1.02, "High", ha="center", va="bottom", fontsize=11,
                 transform=cbar.ax.transAxes)
    cbar.ax.text(0.5, -0.02, "Low",  ha="center", va="top",    fontsize=11,
                 transform=cbar.ax.transAxes)

    # ── 6. 整体样式 ───────────────────────────────────────────────────
    for sp in ["left", "bottom", "right"]:
        ax_bar.spines[sp].set_visible(False)
    ax_bee.spines["right"].set_visible(False)

    fig.suptitle(f"SHAP Summary — {model_name}", fontsize=15, y=1.02)
    fig.tight_layout()

    suffix   = "_labeled" if with_label else ""
    out_path = out_dir / f"shap_ultimate_overlay_{model_name}{suffix}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    ✓ ultimate_overlay{suffix}")


# ═════════════════════════════════════════════════════════════════════
# 依赖图（v2）
# ═════════════════════════════════════════════════════════════════════

def plot_shap_dependence(sv, X_plot, feature_cols, model_name, out_dir, pal, top_n=6):
    mean_abs = np.abs(sv).mean(axis=0)
    top_idx  = np.argsort(mean_abs)[::-1][:top_n]
    n_cols   = min(3, len(top_idx))
    n_rows   = (len(top_idx) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(6*n_cols, 4.5*n_rows),
                             constrained_layout=True)
    axes = np.array(axes).flatten()
    cmap = plt.get_cmap(pal["dependence"])
    for pi, fi in enumerate(top_idx):
        ax   = axes[pi]
        xv   = X_plot[:, fi]
        yv   = sv[:, fi]
        vmax = np.abs(yv).max()
        sc = ax.scatter(xv, yv, c=yv, cmap=cmap, alpha=0.45, s=14,
                        vmin=-vmax, vmax=vmax, linewidths=0, rasterized=True)
        plt.colorbar(sc, ax=ax, shrink=0.75, pad=0.02)
        ax.axhline(0, color="#888888", lw=1.2, ls="--", alpha=0.6)
        ax.set_xlabel(_feat_label(feature_cols[fi]), fontsize=13)
        ax.set_ylabel("SHAP value", fontsize=13)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for i in range(len(top_idx), len(axes)):
        axes[i].set_visible(False)
    fig.suptitle("SHAP Dependence Plots", fontsize=15, fontweight="normal")
    plt.savefig(out_dir / f"shap_dependence_{model_name}.png", dpi=300)
    plt.close()
    print(f"    ✓ dependence")


# ═════════════════════════════════════════════════════════════════════
# 其他绘图函数（与 v3 完全一致）
# ═════════════════════════════════════════════════════════════════════

def plot_shap_beeswarm(sv, X_plot, feature_cols, model_name, out_dir, pal):
    labels     = [_feat_label(f) for f in feature_cols]
    n_features = len(feature_cols)
    fig, ax    = plt.subplots(figsize=(11, max(5, n_features * 0.6)))
    order = np.argsort(np.abs(sv).mean(axis=0))
    cmap  = plt.get_cmap(pal["dependence"])
    fmin, fmax = X_plot.min(axis=0), X_plot.max(axis=0)
    for idx, fi in enumerate(order):
        fv  = X_plot[:, fi]
        sv_ = sv[:, fi]
        rng = fmax[fi] - fmin[fi]
        nv  = (fv - fmin[fi]) / rng if rng > 0 else np.full_like(fv, 0.5)
        ax.scatter(sv_, np.random.normal(idx, 0.04, size=len(sv_)),
                   c=cmap(nv), alpha=0.5, s=20, linewidths=0, rasterized=True)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[i] for i in order], fontsize=12)
    ax.set_xlabel("SHAP value (impact on model output)", fontsize=13)
    ax.set_title("Feature Impact", fontsize=15)
    ax.axvline(0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Feature value")
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_beeswarm_{model_name}.png", dpi=300)
    plt.close()
    print(f"    ✓ beeswarm")


def plot_shap_bar(sv, feature_cols, model_name, out_dir, pal):
    labels   = [_feat_label(f) for f in feature_cols]
    mean_abs = np.abs(sv).mean(axis=0)
    sidx     = np.argsort(mean_abs)
    fig, ax  = plt.subplots(figsize=(8, 5))
    bars = ax.barh(range(len(sidx)), mean_abs[sidx],
                   color=[_feat_color(feature_cols[i], pal) for i in sidx],
                   edgecolor="white", linewidth=0.6, height=0.6)
    for bar, val in zip(bars, mean_abs[sidx]):
        ax.text(val + mean_abs.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=11, color="#444")
    ax.set_yticks(range(len(sidx)))
    ax.set_yticklabels([labels[i] for i in sidx], fontsize=12)
    ax.set_xlabel("Mean (|SHAP Value|)", fontsize=13)
    ax.set_title("Feature Importance", fontsize=15)
    ax.set_xlim(0, mean_abs.max() * 1.18)
    _add_layer_legend(ax, pal)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_bar_{model_name}.png")
    plt.close()
    print(f"    ✓ bar")


def plot_shap_heatmap(sv, feature_cols, model_name, out_dir, pal):
    labels = [_feat_label(f) for f in feature_cols]
    corr   = pd.DataFrame(sv, columns=labels).corr()
    fig, ax = plt.subplots(figsize=(max(8, len(feature_cols)), max(7, len(feature_cols)-1)))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap=pal["heatmap"], center=0, ax=ax,
                linewidths=0.5, annot_kws={"size": 8})
    ax.set_title("SHAP Correlation", fontsize=15)
    plt.xticks(rotation=35, ha="right", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_interaction_{model_name}.png")
    plt.close()
    print(f"    ✓ heatmap")


def plot_model_comparison(comp_df, target, out_dir, pal):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    models = comp_df["Model"].tolist()
    mc     = dict(zip(["RandomForest","XGBoost","LightGBM","CatBoost"], pal["models"]))
    colors = [mc.get(m, "#999") for m in models]
    axes[0].bar(models, comp_df["R²_CV"], yerr=comp_df["R²_CV_std"],
                color=colors, edgecolor="white", capsize=5, width=0.55)
    axes[0].set_title("5-fold CV R²", fontsize=15); axes[0].set_ylabel("R²")
    axes[1].bar(models, comp_df["RMSE_CV"], color=colors, edgecolor="white", width=0.55)
    axes[1].set_title("5-fold CV RMSE", fontsize=15); axes[1].set_ylabel("RMSE")
    for ax in axes:
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png"); plt.close()
    print(f"    ✓ model_comparison")


def plot_temporal_shap(temporal_df, model_name, out_dir, pal):
    years_list   = temporal_df.index.tolist()
    feature_cols = temporal_df.columns.tolist()
    labels = [_feat_label(f) for f in feature_cols]
    x = np.arange(len(feature_cols)); n_yr = len(years_list)
    width = 0.8 / n_yr; colors = pal["years"]
    fig, ax = plt.subplots(figsize=(max(10, len(feature_cols)*1.4), 6))
    for i, yr in enumerate(years_list):
        ax.bar(x+i*width, temporal_df.loc[yr].values, width, label=str(yr),
               color=colors[i%len(colors)], edgecolor="white", linewidth=0.5)
    ax.set_xticks(x + width*(n_yr-1)/2)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=12)
    ax.set_ylabel("Mean (|SHAP Value|)", fontsize=13)
    ax.set_title("Temporal Feature Importance", fontsize=15)
    ax.legend(title="Year", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_temporal_{model_name}.png"); plt.close()
    print(f"    ✓ temporal")


def plot_continental_shap(cont_df, feature_cols, model_name, out_dir, pal):
    labels    = [_feat_label(f) for f in feature_cols]
    cont_norm = cont_df.div(cont_df.max(axis=1)+1e-9, axis=0)
    fig, ax   = plt.subplots(figsize=(max(10, len(labels)), max(6, len(cont_df))))
    sns.heatmap(cont_norm, annot=cont_df.round(4), fmt=".4f",
                cmap=pal["heatmap"], ax=ax, linewidths=0.5, annot_kws={"size": 8})
    ax.set_title("Continental Heterogeneity", fontsize=15)
    plt.xticks(rotation=35, ha="right", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_continent_{model_name}.png"); plt.close()
    print(f"    ✓ continent")


def plot_cross_target_comparison(summary_rows, out_dir, pal):
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, row in enumerate(summary_rows):
        ax.bar(i, row["R²_CV"], color=pal["models"][i%len(pal["models"])],
               width=0.5, edgecolor="white")
        ax.text(i, row["R²_CV"]+0.002,
                f"{row['R²_CV']:.4f}\n({row['best_model']})", ha="center", fontsize=12)
    ax.set_xticks(range(len(summary_rows)))
    ax.set_xticklabels([r["target"] for r in summary_rows], fontsize=13)
    ax.set_ylabel("Best Model R² (5-fold CV)", fontsize=13)
    ax.set_title("Three Target Variables — Best Model R² Comparison", fontsize=15)
    ax.set_ylim(0, max(r["R²_CV"] for r in summary_rows)*1.3)
    plt.tight_layout()
    plt.savefig(out_dir / "cross_target_comparison.png"); plt.close()
    print(f"    ✓ cross_target")


# ═════════════════════════════════════════════════════════════════════
# 主流程
# ═════════════════════════════════════════════════════════════════════

def process_all_palettes():
    _hdr("多色系可视化生成（终极完美版 v4）")
    target_dirs = [d for d in RESULTS_ROOT.iterdir()
                   if d.is_dir() and d.name not in [".", ".."]]
    if not target_dirs:
        print(f"❌ 未找到结果目录！检查 RESULTS_ROOT: {RESULTS_ROOT}"); return

    for palette_name, pal in PALETTES.items():
        _hdr(f"生成色系: {pal['name']} ({palette_name})")
        output_root = OUTPUT_BASE / palette_name
        output_root.mkdir(parents=True, exist_ok=True)
        summary_rows = []

        for target_dir in sorted(target_dirs):
            target_name    = target_dir.name
            out_target_dir = output_root / target_name
            out_target_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n  目标变量: {target_name}")

            model_csv = target_dir / "model_comparison.csv"
            if not model_csv.exists():
                print(f"    ⚠️  未找到: {model_csv}"); continue
            comp_df    = pd.read_csv(model_csv)
            plot_model_comparison(comp_df, target_name, out_target_dir, pal)
            best_model = comp_df.iloc[0]["Model"]
            summary_rows.append({
                "target": target_name, "best_model": best_model,
                "R²_CV":  comp_df.iloc[0]["R²_CV"],
                "RMSE_CV":comp_df.iloc[0]["RMSE_CV"],
            })

            for model_name in ["RandomForest", "XGBoost", "LightGBM", "CatBoost"]:
                shap_file = target_dir / f"shap_values_{model_name}.npy"
                x_file    = target_dir / f"shap_X_{model_name}.npy"
                if not shap_file.exists() or not x_file.exists():
                    continue
                print(f"    {model_name}:")
                sv = np.load(shap_file)
                X  = np.load(x_file)
                modeling_csv = target_dir / "modeling_data.csv"
                feature_cols = (
                    [c for c in pd.read_csv(modeling_csv).columns if c != target_name]
                    if modeling_csv.exists() else list(FEAT_LABELS.keys())[:6]
                )
                plot_shap_beeswarm(sv, X, feature_cols, model_name, out_target_dir, pal)
                plot_shap_ultimate_overlay(sv, X, feature_cols, model_name, out_target_dir, pal, with_label=False)
                plot_shap_ultimate_overlay(sv, X, feature_cols, model_name, out_target_dir, pal, with_label=True)
                plot_shap_bar(sv, feature_cols, model_name, out_target_dir, pal)
                plot_shap_dependence(sv, X, feature_cols, model_name, out_target_dir, pal)
                plot_shap_heatmap(sv, feature_cols, model_name, out_target_dir, pal)

            temporal_csv  = target_dir / "shap_temporal_values.csv"
            continent_csv = target_dir / "shap_continent_values.csv"
            if temporal_csv.exists():
                plot_temporal_shap(pd.read_csv(temporal_csv, index_col=0),
                                   best_model, out_target_dir, pal)
            if continent_csv.exists():
                modeling_csv = target_dir / "modeling_data.csv"
                feature_cols = (
                    [c for c in pd.read_csv(modeling_csv).columns if c != target_name]
                    if modeling_csv.exists() else list(FEAT_LABELS.keys())[:6]
                )
                plot_continental_shap(pd.read_csv(continent_csv, index_col=0),
                                      feature_cols, best_model, out_target_dir, pal)

        if summary_rows:
            plot_cross_target_comparison(summary_rows, output_root, pal)
            pd.DataFrame(summary_rows).to_csv(
                output_root / "cross_target_summary.csv", index=False, encoding="utf-8-sig")
            print(f"    ✓ cross_target_summary.csv")
        print(f"\n  ✅ {pal['name']} 色系完成！\n")

    print(f"{'='*62}")
    print(f"  ✅ 全部完成！（v4 终极版）")
    print(f"  ★ 修复：ax_bee.set_yticks([]) 清除共享 y 轴后")
    print(f"          在其之后重新调用 ax_bar.set_yticks/set_yticklabels")
    print(f"{'='*62}\n")


if __name__ == "__main__":
    process_all_palettes()