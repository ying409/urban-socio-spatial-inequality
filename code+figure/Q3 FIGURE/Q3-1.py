
from __future__ import annotations
from pathlib import Path
from typing import Optional, Dict, List

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ═════════════════════════════════════════════════════════════════════
# 路径配置
# ═════════════════════════════════════════════════════════════════════

RESULTS_ROOT = Path(r"C:\Users\matebook\Desktop\output")
OUTPUT_BASE = Path(r"C:\Users\matebook\Desktop\Q3-figure")

# ═════════════════════════════════════════════════════════════════════
# 配色方案
# ═════════════════════════════════════════════════════════════════════

PALETTES = {
    "nature": {
        "name": "Nature",
        "physical": "#E64B35",
        "social": "#4DBBD5",
        "models": ["#4DBBD5", "#E64B35", "#00A087", "#3C5488"],
        "years": ["#4DBBD5", "#E64B35", "#00A087", "#F39B7F", "#8491B4"],
        "heatmap": "RdYlBu_r",
        "dependence": "RdBu_r",
        "bar_color": "#FFB6C6",  # 浅粉红
        "bar_single": "#4DBBD5",
    },
    "science": {
        "name": "Science",
        "physical": "#C0392B",
        "social": "#2980B9",
        "models": ["#2980B9", "#C0392B", "#27AE60", "#8E44AD"],
        "years": ["#2980B9", "#C0392B", "#27AE60", "#F39C12", "#8E44AD"],
        "heatmap": "coolwarm",
        "dependence": "coolwarm",
        "bar_color": "#B0E0E6",  # 浅蓝
        "bar_single": "#2980B9",
    },
    "lancet": {
        "name": "Lancet",
        "physical": "#ED0000",
        "social": "#00468B",
        "models": ["#00468B", "#ED0000", "#42B540", "#925E9F"],
        "years": ["#00468B", "#ED0000", "#42B540", "#FDAF91", "#925E9F"],
        "heatmap": "RdBu_r",
        "dependence": "PiYG",
        "bar_color": "#FFB6C1",  # 浅红
        "bar_single": "#00468B",
    },
    "earth": {
        "name": "Earth",
        "physical": "#8C510A",
        "social": "#01665E",
        "models": ["#01665E", "#8C510A", "#4393C3", "#D6604D"],
        "years": ["#01665E", "#8C510A", "#4393C3", "#D6604D", "#762A83"],
        "heatmap": "BrBG",
        "dependence": "PuOr_r",
        "bar_color": "#C8E6C9",  # 浅绿
        "bar_single": "#01665E",
    },
    "monochrome": {
        "name": "Monochrome",
        "physical": "#333333",
        "social": "#888888",
        "models": ["#1a1a1a", "#4d4d4d", "#808080", "#b3b3b3"],
        "years": ["#1a1a1a", "#404040", "#666666", "#999999", "#cccccc"],
        "heatmap": "Greys",
        "dependence": "RdGy",
        "bar_color": "#D3D3D3",  # 浅灰
        "bar_single": "#333333",
    },
}

FEATURE_META = {
    "annual_prec": {"layer": "physical"},
    "impervious": {"layer": "physical"},
    "land_cover_shdi": {"layer": "physical"},
    "human_footprint": {"layer": "social"},
    "gdp_pc": {"layer": "social"},
    "pop_total": {"layer": "social"},
}

FEAT_LABELS = {
    "annual_prec": "Annual Precipitation",
    "impervious": "Impervious Surface Ratio",
    "land_cover_shdi": "Land-cover Diversity (SHDI)",
    "human_footprint": "Human Footprint Index",
    "gdp_pc": "GDP per Capita",
    "pop_total": "Population Total",
}

# ═════════════════════════════════════════════════════════════════════
# 全局配置
# ═════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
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
    lc = {"physical": pal["physical"], "social": pal["social"]}
    handles = [
        mpatches.Patch(color=lc["physical"], label="Physical layer"),
        mpatches.Patch(color=lc["social"], label="Social layer"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8,
              framealpha=0.85, edgecolor="#ccc")


def _hdr(title):
    print(f"\n{'═' * 62}\n  {title}\n{'═' * 62}")



def plot_shap_ultimate_overlay(sv: np.ndarray, X_plot: np.ndarray, feature_cols: List[str],
                               model_name: str, out_dir: Path, pal: Dict, with_label: bool = True):
    labels = [_feat_label(f) for f in feature_cols]
    n_features = len(feature_cols)

    # ═ 第一步：计算 Mean(|SHAP|) 并排序 ═
    mean_shap = np.abs(sv).mean(axis=0)
    feature_order = np.argsort(mean_shap)[::-1]  # 从大到小

    mean_shap_sorted = mean_shap[feature_order]
    sv_sorted = sv[:, feature_order]
    X_sorted = X_plot[:, feature_order]
    labels_sorted = [labels[i] for i in feature_order]

    # 计算百分比
    percent_sorted = 100 * mean_shap_sorted / mean_shap_sorted.sum()

    # ═ 第二步：创建图表和坐标系 ═
    # 根据是否有标注调整左边距
    left_margin = 0.15 if with_label else 0.12
    bee_left = 0.42 if with_label else 0.38
    bee_width = 0.51 if with_label else 0.55

    fig = plt.figure(figsize=(16, max(6, n_features * 0.5)), dpi=300)

    # 上层：蜜蜂图坐标系（SHAP 值）
    ax_bee = fig.add_axes([bee_left, 0.12, bee_width, 0.75])

    # 下层：条形图坐标系（Mean SHAP）- 通过 twiny() 共享 y 轴
    ax_bar = ax_bee.twiny()

    # ═ 第三步：设置图层关系和透明度 ═
    ax_bar.set_zorder(0)
    ax_bee.set_zorder(1)
    ax_bee.patch.set_alpha(0)  # 蜜蜂图背景透明，条形图露出来

    # ═ 第四步：绘制条形图（下层） ═
    y_pos = np.arange(n_features)

    # ★ 条形图颜色协调：使用 dependence colormap 的浅色版本
    ax_bar.barh(
        y=y_pos,
        width=mean_shap_sorted,
        height=0.6,
        color=pal.get("bar_color", "#FFB6C6"),
        alpha=0.5,  # 透明度降低，让点云更突出
        edgecolor="none",
        zorder=0
    )

    # 设置条形图 x 轴
    xlim_bar = mean_shap_sorted.max() * 1.15
    ax_bar.set_xlim(0, xlim_bar)
    ax_bar.set_xlabel("Mean (|SHAP| value)", fontsize=11, fontweight="bold")

    # ★ 百分比和数值标注在最左边（如果启用）
    if with_label:
        for i, (val, pct) in enumerate(zip(mean_shap_sorted, percent_sorted)):
            # 标注在条形图左边外侧
            ax_bar.text(
                x=-xlim_bar * 0.08,
                y=i,
                s=f"{val:.3f}\n({pct:.1f}%)",
                va="center",
                ha="right",
                fontsize=9,
                fontweight="bold",
                color="black"
            )

    # 设置条形图 y 轴（共享，但隐藏标签）
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([])
    ax_bar.invert_yaxis()

    # ═ 第五步：绘制蜜蜂图（上层） ═
    cmap = plt.get_cmap(pal["dependence"])

    # 获取特征值的最小和最大值
    feature_min = X_sorted.min(axis=0)
    feature_max = X_sorted.max(axis=0)

    # 对每个特征绘制蜜蜂点云
    for idx in range(n_features):
        feature_values = X_sorted[:, idx]
        shap_values = sv_sorted[:, idx]

        # 归一化特征值到 [0, 1]
        if feature_max[idx] - feature_min[idx] > 0:
            norm_values = (feature_values - feature_min[idx]) / (feature_max[idx] - feature_min[idx])
        else:
            norm_values = np.ones_like(feature_values) * 0.5

        # 根据特征值选择颜色
        colors = cmap(norm_values)

        # 绘制散点，加入随机抖动避免重叠
        y_pos_scatter = np.random.normal(idx, 0.08, size=len(shap_values))
        ax_bee.scatter(
            shap_values, y_pos_scatter,
            c=[colors[i] for i in range(len(colors))],
            alpha=0.5, s=25, rasterized=True, zorder=2
        )

    # 设置蜜蜂图 x 轴
    shap_min = sv_sorted.min()
    shap_max = sv_sorted.max()
    shap_range = max(abs(shap_min), abs(shap_max))
    xlim_bee = shap_range * 1.1

    ax_bee.set_xlim(-xlim_bee, xlim_bee)
    ax_bee.axvline(x=0, color="gray", linestyle="--", linewidth=1.5, alpha=0.6)
    ax_bee.set_xlabel("SHAP value (impact on model output)", fontsize=11, fontweight="bold")

    # 设置蜜蜂图 y 轴（共享）
    ax_bee.set_yticks(y_pos)
    ax_bee.set_yticklabels(labels_sorted, fontsize=10, fontweight="bold")
    ax_bee.invert_yaxis()

    # ═ 第六步：添加 colorbar ═
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.96, 0.12, 0.015, 0.75])
    cbar = plt.colorbar(sm, cax=cbar_ax, label="Feature value")

    # ═ 第七步：添加标题（居中） ═
    fig.suptitle("SHAP Summary Plot (Ultimate Overlay)", fontsize=14, fontweight="bold", y=0.98, x=0.5)

    # ★ 生成两个版本的图表
    if with_label:
        plt.savefig(out_dir / f"shap_ultimate_overlay_{model_name}_labeled.png", dpi=300, bbox_inches="tight")
        print(f"    ✓ ultimate_overlay_labeled")
    else:
        plt.savefig(out_dir / f"shap_ultimate_overlay_{model_name}.png", dpi=300, bbox_inches="tight")
        print(f"    ✓ ultimate_overlay")

    plt.close()


# ═════════════════════════════════════════════════════════════════════
# 其他绘图函数（保持不变）
# ═════════════════════════════════════════════════════════════════════

def plot_shap_beeswarm(sv: np.ndarray, X_plot: np.ndarray, feature_cols: List[str],
                       model_name: str, out_dir: Path, pal: Dict):
    """SHAP 蜜蜂图"""
    labels = [_feat_label(f) for f in feature_cols]
    n_features = len(feature_cols)

    fig, ax = plt.subplots(figsize=(11, max(5, n_features * 0.6)))

    mean_abs_shap = np.abs(sv).mean(axis=0)
    feature_order = np.argsort(mean_abs_shap)[::-1]

    cmap = plt.get_cmap(pal["dependence"])
    feature_min = X_plot.min(axis=0)
    feature_max = X_plot.max(axis=0)

    for idx, feature_idx in enumerate(feature_order):
        feature_values = X_plot[:, feature_idx]
        shap_values = sv[:, feature_idx]

        if feature_max[feature_idx] - feature_min[feature_idx] > 0:
            norm_values = (feature_values - feature_min[feature_idx]) / (
                        feature_max[feature_idx] - feature_min[feature_idx])
        else:
            norm_values = np.ones_like(feature_values) * 0.5

        colors = cmap(norm_values)

        y_pos = np.random.normal(idx, 0.04, size=len(shap_values))
        ax.scatter(shap_values, y_pos, c=[colors[i] for i in range(len(colors))],
                   alpha=0.5, s=20, rasterized=True)

    ax.set_yticks(range(len(feature_order)))
    ax.set_yticklabels([labels[i] for i in feature_order], fontsize=9)

    ax.set_xlabel("SHAP value (impact on model output)", fontsize=10)
    ax.set_title("Feature Impact", fontsize=12)
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, label="Feature value")

    plt.tight_layout()
    plt.savefig(out_dir / f"shap_beeswarm_{model_name}.png", dpi=300)
    plt.close()
    print(f"    ✓ beeswarm")


def plot_shap_bar(sv: np.ndarray, feature_cols: List[str],
                  model_name: str, out_dir: Path, pal: Dict):
    """SHAP 条形图"""
    labels = [_feat_label(f) for f in feature_cols]
    mean_abs = np.abs(sv).mean(axis=0)
    sidx = np.argsort(mean_abs)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(range(len(sidx)), mean_abs[sidx],
                   color=[_feat_color(feature_cols[i], pal) for i in sidx],
                   edgecolor="white", linewidth=0.6, height=0.6)

    for bar, val in zip(bars, mean_abs[sidx]):
        ax.text(val + mean_abs.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8, color="#444")

    ax.set_yticks(range(len(sidx)))
    ax.set_yticklabels([labels[i] for i in sidx], fontsize=9)
    ax.set_xlabel("Mean (|SHAP Value|)", fontsize=10)
    ax.set_title("Feature Importance", fontsize=12)
    ax.set_xlim(0, mean_abs.max() * 1.18)
    _add_layer_legend(ax, pal)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_bar_{model_name}.png")
    plt.close()
    print(f"    ✓ bar")


def plot_shap_dependence(sv: np.ndarray, X_plot: np.ndarray, feature_cols: List[str],
                         model_name: str, out_dir: Path, pal: Dict, top_n: int = 6):
    """SHAP 依赖图"""
    mean_abs = np.abs(sv).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:top_n]
    n_cols = min(3, len(top_idx))
    n_rows = (len(top_idx) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    axes = np.array(axes).flatten()
    cmap = plt.get_cmap(pal["dependence"])

    for pi, fi in enumerate(top_idx):
        ax = axes[pi]
        xv, yv = X_plot[:, fi], sv[:, fi]
        vmax = np.abs(yv).max()
        sc = ax.scatter(xv, yv, c=yv, cmap=cmap, alpha=0.4, s=12,
                        vmin=-vmax, vmax=vmax, rasterized=True)
        plt.colorbar(sc, ax=ax, shrink=0.7)
        ax.axhline(0, color="gray", lw=1, ls="--", alpha=0.6)
        lbl = _feat_label(feature_cols[fi])
        ax.set_xlabel(lbl, fontsize=9)
        ax.set_ylabel("SHAP value", fontsize=9)
        ax.set_title(lbl, fontsize=10)

    for i in range(len(top_idx), len(axes)):
        axes[i].set_visible(False)

    plt.suptitle("SHAP Dependence Plots", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_dependence_{model_name}.png")
    plt.close()
    print(f"    ✓ dependence")


def plot_shap_heatmap(sv: np.ndarray, feature_cols: List[str],
                      model_name: str, out_dir: Path, pal: Dict):
    """SHAP 相关性热力图"""
    labels = [_feat_label(f) for f in feature_cols]
    corr = pd.DataFrame(sv, columns=labels).corr()
    fig, ax = plt.subplots(figsize=(max(8, len(feature_cols)), max(7, len(feature_cols) - 1)))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap=pal["heatmap"], center=0, ax=ax,
                linewidths=0.5, annot_kws={"size": 8})
    ax.set_title("SHAP Correlation", fontsize=12)
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_interaction_{model_name}.png")
    plt.close()
    print(f"    ✓ heatmap")


def plot_model_comparison(comp_df: pd.DataFrame, target: str, out_dir: Path, pal: Dict):
    """模型对比图"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    models = comp_df["Model"].tolist()
    model_colors = dict(zip(["RandomForest", "XGBoost", "LightGBM", "CatBoost"], pal["models"]))
    colors = [model_colors.get(m, "#999") for m in models]

    axes[0].bar(models, comp_df["R²_CV"], yerr=comp_df["R²_CV_std"],
                color=colors, edgecolor="white", capsize=5, width=0.55)
    axes[0].set_title("5-fold CV R²", fontsize=12)
    axes[0].set_ylabel("R²")

    axes[1].bar(models, comp_df["RMSE_CV"], color=colors, edgecolor="white", width=0.55)
    axes[1].set_title("5-fold CV RMSE", fontsize=12)
    axes[1].set_ylabel("RMSE")

    for ax in axes:
        ax.set_xticklabels(models, rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png")
    plt.close()
    print(f"    ✓ model_comparison")


def plot_temporal_shap(temporal_df: pd.DataFrame, model_name: str,
                       out_dir: Path, pal: Dict):
    """时间序列 SHAP"""
    years_list = temporal_df.index.tolist()
    feature_cols = temporal_df.columns.tolist()
    labels = [_feat_label(f) for f in feature_cols]

    x = np.arange(len(feature_cols))
    n_yr = len(years_list)
    width = 0.8 / n_yr
    colors = pal["years"]

    fig, ax = plt.subplots(figsize=(max(10, len(feature_cols) * 1.4), 6))
    for i, yr in enumerate(years_list):
        ax.bar(x + i * width, temporal_df.loc[yr].values, width,
               label=str(yr), color=colors[i % len(colors)],
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x + width * (n_yr - 1) / 2)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Mean (|SHAP Value|)", fontsize=10)
    ax.set_title("Temporal Feature Importance", fontsize=12)
    ax.legend(title="Year", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_temporal_{model_name}.png")
    plt.close()
    print(f"    ✓ temporal")


def plot_continental_shap(cont_df: pd.DataFrame, feature_cols: List[str],
                          model_name: str, out_dir: Path, pal: Dict):
    """大洲异质性"""
    labels = [_feat_label(f) for f in feature_cols]
    cont_norm = cont_df.div(cont_df.max(axis=1) + 1e-9, axis=0)

    fig, ax = plt.subplots(figsize=(max(10, len(labels)), max(6, len(cont_df))))
    sns.heatmap(cont_norm, annot=cont_df.round(4), fmt=".4f",
                cmap=pal["heatmap"], ax=ax, linewidths=0.5,
                annot_kws={"size": 8})
    ax.set_title("Continental Heterogeneity", fontsize=12)
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_continent_{model_name}.png")
    plt.close()
    print(f"    ✓ continent")


def plot_cross_target_comparison(summary_rows: List[Dict], out_dir: Path, pal: Dict):
    """三因变量对比"""
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = pal["models"][:3]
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
    plt.savefig(out_dir / "cross_target_comparison.png")
    plt.close()
    print(f"    ✓ cross_target")


# ═════════════════════════════════════════════════════════════════════
# 主流程
# ═════════════════════════════════════════════════════════════════════

def process_all_palettes():
    """为所有色系生成完整的图表集"""

    _hdr("多色系可视化生成（终极完美版）")

    target_dirs = [d for d in RESULTS_ROOT.iterdir() if d.is_dir() and d.name not in [".", ".."]]

    if not target_dirs:
        print(f"❌ 未找到结果目录！检查 RESULTS_ROOT: {RESULTS_ROOT}")
        return

    for palette_name, pal in PALETTES.items():
        _hdr(f"生成色系: {pal['name']} ({palette_name})")

        output_root = OUTPUT_BASE / palette_name
        output_root.mkdir(parents=True, exist_ok=True)

        summary_rows = []

        for target_dir in sorted(target_dirs):
            target_name = target_dir.name
            print(f"\n  目标变量: {target_name}")

            out_target_dir = output_root / target_name
            out_target_dir.mkdir(parents=True, exist_ok=True)

            model_csv = target_dir / "model_comparison.csv"
            if model_csv.exists():
                comp_df = pd.read_csv(model_csv)
                plot_model_comparison(comp_df, target_name, out_target_dir, pal)
                best_model = comp_df.iloc[0]["Model"]
                best_r2 = comp_df.iloc[0]["R²_CV"]
                summary_rows.append({
                    "target": target_name,
                    "best_model": best_model,
                    "R²_CV": best_r2,
                    "RMSE_CV": comp_df.iloc[0]["RMSE_CV"],
                })
            else:
                print(f"    ⚠️  未找到: {model_csv}")
                continue

            for model_name in ["RandomForest", "XGBoost", "LightGBM", "CatBoost"]:
                shap_file = target_dir / f"shap_values_{model_name}.npy"
                x_file = target_dir / f"shap_X_{model_name}.npy"

                if not shap_file.exists() or not x_file.exists():
                    continue

                print(f"    {model_name}:")
                sv = np.load(shap_file)
                X = np.load(x_file)

                modeling_csv = target_dir / "modeling_data.csv"
                if modeling_csv.exists():
                    df = pd.read_csv(modeling_csv)
                    feature_cols = [c for c in df.columns if c != target_name]
                else:
                    feature_cols = list(FEAT_LABELS.keys())[:6]

                plot_shap_beeswarm(sv, X, feature_cols, model_name, out_target_dir, pal)
                plot_shap_ultimate_overlay(sv, X, feature_cols, model_name, out_target_dir, pal,
                                           with_label=False)  # ★ 不带标注
                plot_shap_ultimate_overlay(sv, X, feature_cols, model_name, out_target_dir, pal,
                                           with_label=True)  # ★ 带标注
                plot_shap_bar(sv, feature_cols, model_name, out_target_dir, pal)
                plot_shap_dependence(sv, X, feature_cols, model_name, out_target_dir, pal)
                plot_shap_heatmap(sv, feature_cols, model_name, out_target_dir, pal)

            temporal_csv = target_dir / "shap_temporal_values.csv"
            if temporal_csv.exists():
                temporal_df = pd.read_csv(temporal_csv, index_col=0)
                plot_temporal_shap(temporal_df, best_model, out_target_dir, pal)

            continent_csv = target_dir / "shap_continent_values.csv"
            if continent_csv.exists():
                cont_df = pd.read_csv(continent_csv, index_col=0)

                modeling_csv = target_dir / "modeling_data.csv"
                if modeling_csv.exists():
                    df = pd.read_csv(modeling_csv)
                    feature_cols = [c for c in df.columns if c != target_name]
                else:
                    feature_cols = list(FEAT_LABELS.keys())[:6]

                plot_continental_shap(cont_df, feature_cols, best_model, out_target_dir, pal)

        if summary_rows:
            print(f"\n  生成多目标对比图...")
            plot_cross_target_comparison(summary_rows, output_root, pal)

            pd.DataFrame(summary_rows).to_csv(
                output_root / "cross_target_summary.csv", index=False, encoding="utf-8-sig"
            )
            print(f"    ✓ cross_target_summary.csv")

        print(f"\n  ✅ {pal['name']} 色系完成！\n")

    print(f"{'=' * 62}")
    print(f"  ✅ 全部完成！")
    print(f"  所有色系已保存到: {OUTPUT_BASE}")
    print(f"  ★ 包含终极叠加图（ultimate_overlay）")
    print(f"  ★ 基于 Journal of Cleaner Production (2025)")
    print(f"  ★ 双坐标轴设计（twiny），专业论文级别")
    print(f"{'=' * 62}\n")


if __name__ == "__main__":
    process_all_palettes()