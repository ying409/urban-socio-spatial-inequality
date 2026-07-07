
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from typing import Optional

# ══════════════════════════════════════════════════════════════
# 路径配置
# ══════════════════════════════════════════════════════════════
OUTPUT_ROOT = Path(r"C:\Users\matebook\Desktop\社会空间分异\过程记录\output")
FIG_DIR     = Path(r"C:\Users\matebook\Desktop\社会空间分异\过程记录\Q3-NEW Figure")

TARGET_VARS = {
    "gini_2d": "SSI",
    "gini_3d": "LSI",
    "delta":   "Δ (LSI−SSI)",
}

FEAT_LABELS = {
    "annual_prec":     "Annual Precipitation",
    "impervious":      "Impervious Surface Ratio",
    "land_cover_shdi": "Land-cover Diversity (SHDI)",
    "human_footprint": "Human Footprint Index",
    "gdp_pc":          "GDP per Capita",
    "pop_total":       "Population Total",
}

FEATURE_META = {
    "annual_prec":     "physical",
    "impervious":      "physical",
    "land_cover_shdi": "physical",
    "human_footprint": "social",
    "gdp_pc":          "social",
    "pop_total":       "social",
}

EXCLUDE_CONTINENTS = {"Unknown"}

# ══════════════════════════════════════════════════════════════
# 配色
# ══════════════════════════════════════════════════════════════

# ★ 每个变量独立颜色（物理3色 / 社会3色，色系区分）
# 物理：暖红系；社会：冷蓝系
FEAT_COLORS = {
    # 物理特征 → 暖色调
    "Annual Precipitation":        "#C0392B",   # 深红
    "Impervious Surface Ratio":    "#E67E22",   # 橙
    "Land-cover Diversity (SHDI)": "#8E44AD",   # 紫
    # 社会特征 → 冷色调
    "Human Footprint Index":       "#2980B9",   # 蓝
    "GDP per Capita":              "#16A085",   # 青绿
    "Population Total":            "#27AE60",   # 绿
}

# 线型：物理实线，社会虚线
def _linestyle(feat_label: str) -> str:
    for k, v in FEAT_LABELS.items():
        if v == feat_label:
            return "-" if FEATURE_META.get(k) == "physical" else "--"
    return "-"

def _feat_color(feat_label: str) -> str:
    """根据 display label 返回颜色"""
    return FEAT_COLORS.get(feat_label, "#555555")

def _feat_color_by_key(key: str) -> str:
    label = FEAT_LABELS.get(key, key)
    return FEAT_COLORS.get(label, "#555555")

PAL = {
    "gini_2d":    "#2166AC",
    "gini_3d":    "#C8303A",
    "delta":      "#4DAC26",
    "bg":         "#FFFFFF",
    "grid":       "#E8E5E0",
    "continents": {
        "Africa":        "#E6A817",
        "Asia":          "#E05C4B",
        "Europe":        "#4CAF7D",
        "North_America": "#5B8DB8",
        "Oceania":       "#4DB8B8",
        "South_America": "#9B75B8",
    },
}

DIVBAR_CMAP = LinearSegmentedColormap.from_list(
    "divbar", ["#2166AC", "#D1E5F0", "#FFFFFF", "#FDDBC7", "#C8303A"]
)

BASE_FS   = 11
TITLE_FS  = 13
SUPTITLE  = 15
TICK_FS   = 10
LEGEND_FS = 9.5
ANNOT_FS  = 8.5

plt.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":          BASE_FS,
    "axes.titlesize":     TITLE_FS,
    "axes.labelsize":     BASE_FS,
    "xtick.labelsize":    TICK_FS,
    "ytick.labelsize":    TICK_FS,
    "legend.fontsize":    LEGEND_FS,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.linewidth":     0.8,
    "axes.grid":          True,
    "axes.grid.axis":     "x",
    "grid.color":         PAL["grid"],
    "grid.linewidth":     0.5,
    "xtick.major.width":  0.8,
    "ytick.major.width":  0.8,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.facecolor":  PAL["bg"],
    "axes.facecolor":     PAL["bg"],
    "figure.facecolor":   PAL["bg"],
})


def _feat_label(f: str) -> str:
    return FEAT_LABELS.get(f, f)

def _cont_color(cont: str) -> str:
    return PAL["continents"].get(cont, "#888888")


# ══════════════════════════════════════════════════════════════
# 加载数据
# ══════════════════════════════════════════════════════════════
def load_temporal(target: str) -> Optional[pd.DataFrame]:
    csv = OUTPUT_ROOT / target / "shap_temporal_values.csv"
    if not csv.exists():
        print(f"  ⚠️  缺失: {csv}")
        return None
    df = pd.read_csv(csv, index_col=0)
    df.columns = [_feat_label(c) if c in FEAT_LABELS else c for c in df.columns]
    df.index = df.index.astype(int)
    return df


def load_continent(target: str) -> Optional[pd.DataFrame]:
    csv = OUTPUT_ROOT / target / "shap_continent_values.csv"
    if not csv.exists():
        print(f"  ⚠️  缺失: {csv}")
        return None
    df = pd.read_csv(csv, index_col=0)
    df.columns = [_feat_label(c) if c in FEAT_LABELS else c for c in df.columns]
    df = df[~df.index.isin(EXCLUDE_CONTINENTS)]
    return df


# ══════════════════════════════════════════════════════════════
# ① 时间异质性：折线图 + 哑铃图
# ══════════════════════════════════════════════════════════════

_SHORT_LABELS = {
    "Annual Precipitation":        "Ann. Precip.",
    "Impervious Surface Ratio":    "Impervious",
    "Land-cover Diversity (SHDI)": "Land-cover Div.",
    "Human Footprint Index":       "Human Footprint",
    "GDP per Capita":              "GDP per Capita",
    "Population Total":            "Population",
}


def _place_inline_labels(ax, years, feats, df, min_gap_ratio=0.09):
    """
    图内标注：在峰/谷值处打标签，防止重叠。
    返回标注所占的 y 范围。
    """
    all_vals = np.array([df[f].values for f in feats])
    y_min, y_max = all_vals.min(), all_vals.max()
    y_range = y_max - y_min if y_max > y_min else 1e-6
    min_gap = y_range * min_gap_ratio

    medians = {f: np.median(df[f].values) for f in feats}
    global_median = np.median(list(medians.values()))

    anchors = {}
    for feat in feats:
        vals = df[feat].values
        if medians[feat] >= global_median:
            peak_i  = int(np.argmax(vals))
            direction = "up"
        else:
            peak_i  = int(np.argmin(vals))
            direction = "down"
        anchors[feat] = (years[peak_i], vals[peak_i], direction)

    up_feats   = [f for f in feats if anchors[f][2] == "up"]
    down_feats = [f for f in feats if anchors[f][2] == "down"]

    def _resolve(feat_list, direction):
        if not feat_list:
            return {}
        sign = 1 if direction == "up" else -1
        sorted_fl = sorted(feat_list,
                           key=lambda f: anchors[f][1],
                           reverse=(direction == "up"))
        adjusted = {}
        used_y = []
        for feat in sorted_fl:
            x_yr, y_val, _ = anchors[feat]
            y_try = y_val + sign * min_gap * 0.6
            for _ in range(40):
                if not any(abs(y_try - uy) < min_gap for uy in used_y):
                    break
                y_try += sign * min_gap * 0.75
            used_y.append(y_try)
            adjusted[feat] = (x_yr, y_val, y_try, direction)
        return adjusted

    adjusted = {}
    adjusted.update(_resolve(up_feats, "up"))
    adjusted.update(_resolve(down_feats, "down"))

    for feat in feats:
        x_yr, y_val, y_text, direction = adjusted[feat]
        c     = _feat_color(feat)
        short = _SHORT_LABELS.get(feat, feat)
        va    = "bottom" if direction == "up" else "top"
        ax.annotate(
            short,
            xy=(x_yr, y_val),
            xytext=(x_yr, y_text),
            fontsize=8.5, color=c, va=va, ha="center",
            fontweight="semibold",
            arrowprops=dict(arrowstyle="-", color=c, lw=0.8,
                            connectionstyle="arc3,rad=0.0"),
            bbox=dict(boxstyle="round,pad=0.18", fc="white",
                      ec=c, lw=0.65, alpha=0.90),
        )

    y_bot = min((y_text for _, _, y_text, d in adjusted.values() if d == "down"),
                default=y_min)
    y_top = max((y_text for _, _, y_text, d in adjusted.values() if d == "up"),
                default=y_max)
    return y_min, y_max, min_gap, y_bot, y_top


def plot_temporal_combined():
    print("\n[1] 时间异质性复合图（折线 + 哑铃）...")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data = {}
    for t in TARGET_VARS:
        df = load_temporal(t)
        if df is not None:
            data[t] = df

    if not data:
        print("  ❌ 没有找到任何 shap_temporal_values.csv，跳过")
        return

    n_targets = len(data)
    fig = plt.figure(figsize=(15, 4.5 * n_targets), facecolor=PAL["bg"])
    outer_gs = gridspec.GridSpec(
        n_targets, 1, figure=fig,
        hspace=0.62,
        left=0.06, right=0.97, top=0.93, bottom=0.08
    )

    for row_i, (target, df) in enumerate(data.items()):
        inner_gs = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer_gs[row_i],
            width_ratios=[1.55, 1], wspace=0.30
        )
        ax_line = fig.add_subplot(inner_gs[0])
        ax_dumb = fig.add_subplot(inner_gs[1])

        years = df.index.tolist()
        feats = df.columns.tolist()

        # —— 左：折线图 ——
        # 每条线用独立颜色 + 线型区分物理/社会
        for feat in feats:
            vals = df[feat].values
            c    = _feat_color(feat)
            ls   = _linestyle(feat)
            ax_line.plot(years, vals,
                         marker="o", markersize=5,
                         linewidth=2.0, color=c, alpha=0.92,
                         linestyle=ls, zorder=3)

        # 不再使用图内文字标注，图例已足够说明
        # y 轴留白适当减小（不需要给标注留空间）
        all_vals = np.concatenate([df[f].values for f in feats])
        y_pad = (all_vals.max() - all_vals.min()) * 0.20
        ax_line.set_ylim(all_vals.min() * 0.88,
                         all_vals.max() + y_pad)

        ax_line.set_title(f"{TARGET_VARS[target]} — Temporal Dynamics",
                          fontsize=TITLE_FS, fontweight="normal", pad=6)
        ax_line.set_xlabel("Year", fontsize=BASE_FS)
        ax_line.set_ylabel("Mean |SHAP|", fontsize=BASE_FS)
        ax_line.set_xticks(years)
        ax_line.tick_params(labelsize=TICK_FS)
        ax_line.set_facecolor(PAL["bg"])
        ax_line.spines["right"].set_visible(False)
        ax_line.spines["top"].set_visible(False)
        ax_line.set_xlim(years[0] - 0.8, years[-1] + 0.8)

        # ★ 图例：放在折线图坐标轴外部正下方，彻底避免重叠
        phys_handles = []
        soc_handles  = []
        for feat in feats:
            c  = _feat_color(feat)
            ls = _linestyle(feat)
            h  = mlines.Line2D([], [], color=c, linewidth=1.8,
                               linestyle=ls, marker="o", markersize=4,
                               label=_SHORT_LABELS.get(feat, feat))
            if ls == "-":
                phys_handles.append(h)
            else:
                soc_handles.append(h)

        sep_phys = mlines.Line2D([], [], color="gray", linewidth=1.4,
                                 linestyle="-",  label="— Physical")
        sep_soc  = mlines.Line2D([], [], color="gray", linewidth=1.4,
                                 linestyle="--", label="-- Social")

        all_handles = [sep_phys] + phys_handles + [sep_soc] + soc_handles
        # bbox_to_anchor=(0.5, -0.22) 将图例锚定在轴下方，loc="upper center" 使其水平居中
        ax_line.legend(handles=all_handles,
                       fontsize=LEGEND_FS,
                       loc="upper center",
                       bbox_to_anchor=(0.5, -0.18),
                       framealpha=0.92,
                       edgecolor="#cccccc",
                       ncol=4,
                       handlelength=2.0,
                       labelspacing=0.30,
                       columnspacing=0.8,
                       borderpad=0.5)

        # —— 右：哑铃图 ——
        if len(years) >= 2:
            yr_first, yr_last = years[0], years[-1]
            v_first = df.loc[yr_first].values
            v_last  = df.loc[yr_last].values

            for fi in range(len(feats)):
                c = _feat_color(feats[fi])
                ax_dumb.plot([v_first[fi], v_last[fi]], [fi, fi],
                             color="#cccccc", linewidth=1.6, zorder=1)
                ax_dumb.scatter(v_first[fi], fi,
                                color=PAL["gini_2d"], s=52,
                                marker="o", zorder=3, alpha=0.9)
                ax_dumb.scatter(v_last[fi], fi,
                                color=PAL["gini_3d"], s=52,
                                marker="D", zorder=3)
                delta = v_last[fi] - v_first[fi]
                arrow_x = max(v_first[fi], v_last[fi]) + \
                          (df.values.max() - df.values.min()) * 0.03
                ax_dumb.text(
                    arrow_x, fi,
                    f"{'↑' if delta >= 0 else '↓'}{abs(delta):.3f}",
                    va="center", fontsize=ANNOT_FS,
                    color=PAL["gini_3d"] if delta > 0 else PAL["gini_2d"]
                )

            ax_dumb.set_yticks(range(len(feats)))
            ax_dumb.set_yticklabels(feats, fontsize=TICK_FS)
            ax_dumb.set_xlabel("Mean |SHAP|", fontsize=BASE_FS)
            ax_dumb.set_title(f"{yr_first} → {yr_last} Change",
                              fontsize=TITLE_FS, fontweight="normal")
            ax_dumb.tick_params(labelsize=TICK_FS)
            ax_dumb.set_facecolor(PAL["bg"])
            ax_dumb.spines["right"].set_visible(False)
            ax_dumb.spines["top"].set_visible(False)

            legend_handles = [
                plt.scatter([], [], color=PAL["gini_2d"],
                            marker="o", s=38, label=str(yr_first)),
                plt.scatter([], [], color=PAL["gini_3d"],
                            marker="D", s=38, label=str(yr_last)),
            ]
            ax_dumb.legend(handles=legend_handles, fontsize=LEGEND_FS,
                           loc="upper right", framealpha=0.88)

    fig.suptitle("Temporal Heterogeneity of SHAP Feature Importance",
                 fontsize=SUPTITLE, fontweight="normal", y=0.985)

    out_path = FIG_DIR / "temporal_shap_combined.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAL["bg"])
    plt.close()
    print(f"  ✓ 已保存: {out_path}")


# ══════════════════════════════════════════════════════════════
# ② 时间特征排名 Bump Chart
# ══════════════════════════════════════════════════════════════
def plot_temporal_rank_change():
    print("\n[2] 时间特征排名 Bump Chart...")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data = {}
    for t in TARGET_VARS:
        df = load_temporal(t)
        if df is not None:
            data[t] = df

    if not data:
        return

    n_targets = len(data)
    fig, axes = plt.subplots(1, n_targets,
                             figsize=(5.5 * n_targets, 5.5),
                             facecolor=PAL["bg"])
    if n_targets == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.1, wspace=0.35)

    for ax, (target, df) in zip(axes, data.items()):
        years = df.index.tolist()
        feats = df.columns.tolist()
        n_f   = len(feats)

        ranks = df.rank(axis=1, ascending=False).astype(int)

        for feat in feats:
            rank_vals = ranks[feat].values
            c  = _feat_color(feat)
            ls = _linestyle(feat)

            ax.plot(years, rank_vals, marker="o", markersize=8,
                    linewidth=2.2, color=c, alpha=0.9, linestyle=ls, zorder=3)
            ax.text(years[0] - 0.25, rank_vals[0], feat,
                    va="center", ha="right", fontsize=TICK_FS, color=c)
            ax.text(years[-1] + 0.25, rank_vals[-1], feat,
                    va="center", ha="left", fontsize=TICK_FS, color=c)

        ax.set_yticks(range(1, n_f + 1))
        ax.set_yticklabels([f"#{i}" for i in range(1, n_f + 1)], fontsize=TICK_FS)
        ax.invert_yaxis()
        ax.set_xticks(years)
        ax.set_xticklabels(years, fontsize=TICK_FS)
        ax.set_xlabel("Year", fontsize=BASE_FS)
        ax.set_ylabel("Importance Rank", fontsize=BASE_FS)
        ax.set_title(f"{TARGET_VARS[target]}\nFeature Rank over Time",
                     fontsize=TITLE_FS, fontweight="normal")
        ax.set_xlim(years[0] - 1.8, years[-1] + 1.8)
        ax.set_facecolor(PAL["bg"])
        ax.grid(axis="y", color=PAL["grid"], linewidth=0.5)

    handles = [
        mlines.Line2D([], [], color="gray", linewidth=1.5,
                      linestyle="-",  label="Physical features"),
        mlines.Line2D([], [], color="gray", linewidth=1.5,
                      linestyle="--", label="Social features"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               fontsize=LEGEND_FS, framealpha=0.9, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Temporal Rank Change of Feature Importance (Bump Chart)",
                 fontsize=SUPTITLE, fontweight="normal")

    out_path = FIG_DIR / "temporal_rank_bump.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAL["bg"])
    plt.close()
    print(f"  ✓ 已保存: {out_path}")


# ══════════════════════════════════════════════════════════════
# ③ 时间堆叠面积图
# ══════════════════════════════════════════════════════════════
def plot_stacked_area():
    print("\n[3] 时间堆叠面积图...")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data = {}
    for t in TARGET_VARS:
        df = load_temporal(t)
        if df is not None:
            data[t] = df

    if not data:
        return

    n_targets = len(data)
    fig, axes = plt.subplots(1, n_targets,
                             figsize=(5.5 * n_targets, 4.5),
                             facecolor=PAL["bg"])
    if n_targets == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.07, right=0.92, top=0.88, bottom=0.1, wspace=0.38)

    for ax, (target, df) in zip(axes, data.items()):
        years = df.index.tolist()
        feats = df.columns.tolist()
        vals  = df[feats].values.T
        colors_feat = [_feat_color(f) for f in feats]

        ax.stackplot(years, vals, labels=feats, colors=colors_feat, alpha=0.82)
        ax.set_title(f"{TARGET_VARS[target]} — Stacked Feature Importance",
                     fontsize=TITLE_FS, fontweight="normal")
        ax.set_xlabel("Year", fontsize=BASE_FS)
        ax.set_ylabel("Mean |SHAP| (stacked)", fontsize=BASE_FS)
        ax.set_xticks(years)
        ax.tick_params(labelsize=TICK_FS)
        ax.set_facecolor(PAL["bg"])
        ax.grid(axis="y", color=PAL["grid"], linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", fontsize=LEGEND_FS - 1, framealpha=0.85,
                  bbox_to_anchor=(1.01, 1.0))

    fig.suptitle("Temporal Dynamics — Stacked Area Chart",
                 fontsize=SUPTITLE, fontweight="normal")

    out_path = FIG_DIR / "temporal_stacked_area.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAL["bg"])
    plt.close()
    print(f"  ✓ 已保存: {out_path}")


# ══════════════════════════════════════════════════════════════
# ④ 时间发散条形图
# ══════════════════════════════════════════════════════════════
def plot_diverging_bar_temporal():
    print("\n[4] 时间发散条形图...")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data = {}
    for t in TARGET_VARS:
        df = load_temporal(t)
        if df is not None:
            data[t] = df

    if not data:
        return

    n_targets = len(data)

    fig, axes = plt.subplots(
        n_targets, 1,
        figsize=(12, 3.2 * n_targets),
        facecolor=PAL["bg"]
    )
    if n_targets == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.14, right=0.97, top=0.92, bottom=0.06, hspace=0.55)

    for ax, (target, df) in zip(axes, data.items()):
        years = df.index.tolist()
        feats = df.columns.tolist()
        n_f   = len(feats)
        n_y   = len(years)

        mean_all = df.mean(axis=0)
        df_dev   = df.subtract(mean_all, axis=1)
        abs_max  = df_dev.abs().max(axis=0).replace(0, 1e-12)
        df_norm  = df_dev.divide(abs_max, axis=1)

        group_width = 0.75
        bar_w = group_width / n_y

        for yi, year in enumerate(years):
            for fi, feat in enumerate(feats):
                val   = df_norm.loc[year, feat]
                x     = fi + (yi - (n_y - 1) / 2) * bar_w
                c     = _feat_color(feat)
                alpha = 0.4 + 0.55 * abs(val)
                ax.bar(x, val, width=bar_w * 0.88,
                       color=c, alpha=alpha, zorder=3)

        ax.axhline(0, color="#555555", linewidth=0.8, zorder=4)
        ax.set_xticks(range(n_f))
        ax.set_xticklabels(feats, rotation=28, ha="right", fontsize=TICK_FS)
        ax.set_ylabel("Normalized Deviation", fontsize=BASE_FS)
        ax.set_title(f"{TARGET_VARS[target]} — Feature Importance Deviation from Mean",
                     fontsize=TITLE_FS, fontweight="normal")
        ax.tick_params(labelsize=TICK_FS)
        ax.set_facecolor(PAL["bg"])
        ax.set_xlim(-0.55, n_f - 0.45)
        ax.grid(axis="y", color=PAL["grid"], linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Temporal Heterogeneity — Diverging Bar Chart (Deviation from Mean)",
                 fontsize=SUPTITLE, fontweight="normal")

    year_colors = plt.cm.RdBu_r(np.linspace(0.1, 0.9, len(list(data.values())[0].index)))
    handles_yr = [mpatches.Patch(color=year_colors[i], label=str(yr))
                  for i, yr in enumerate(list(data.values())[0].index.tolist())]
    fig.legend(handles=handles_yr, loc="lower center", ncol=len(handles_yr),
               fontsize=LEGEND_FS, framealpha=0.9, bbox_to_anchor=(0.5, -0.01),
               title="Year (left to right within each feature group)")

    out_path = FIG_DIR / "temporal_diverging_bar.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAL["bg"])
    plt.close()
    print(f"  ✓ 已保存: {out_path}")


# ══════════════════════════════════════════════════════════════
# ⑤–⑥ 大洲气泡热力图 + 雷达图
# ══════════════════════════════════════════════════════════════
def plot_continent_combined():
    print("\n[5] 大洲异质性复合图...")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data = {}
    for t in TARGET_VARS:
        df = load_continent(t)
        if df is not None:
            data[t] = df

    if not data:
        print("  ❌ 没有找到任何 shap_continent_values.csv，跳过")
        return

    _plot_bubble_heatmap(data)
    _plot_radar(data)


def _plot_bubble_heatmap(data: dict):
    all_conts = sorted(set().union(*[set(df.index) for df in data.values()]))
    all_feats = list(data[list(data.keys())[0]].columns)
    n_targets = len(data)
    n_conts   = len(all_conts)

    fig, axes = plt.subplots(
        1, n_targets,
        figsize=(6.5 * n_targets, max(4.5, n_conts * 1.0)),
        facecolor=PAL["bg"]
    )
    if n_targets == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.10, right=0.90, top=0.90, bottom=0.20, wspace=0.38)

    cmap = plt.get_cmap("RdBu_r")

    for ax, (target, df) in zip(axes, data.items()):
        df_norm = df.div(df.max(axis=0) + 1e-12)
        conts   = df.index.tolist()
        feats   = df.columns.tolist()
        n_c, n_f = len(conts), len(feats)

        xs, ys, sizes, colors_arr = [], [], [], []
        for ci, cont in enumerate(conts):
            for fi, feat in enumerate(feats):
                val  = df.loc[cont, feat]
                norm = df_norm.loc[cont, feat]
                xs.append(fi)
                ys.append(ci)
                sizes.append(norm * 1600 + 60)
                colors_arr.append(cmap(norm))

        ax.scatter(xs, ys, s=sizes, c=colors_arr, alpha=0.85,
                   edgecolors="white", linewidths=0.5, zorder=3)

        for ci, cont in enumerate(conts):
            for fi, feat in enumerate(feats):
                val  = df.loc[cont, feat]
                norm = df_norm.loc[cont, feat]
                text_color = "#1A1A1A" if norm < 0.7 else "#333333"
                ax.text(fi, ci, f"{val:.3f}", ha="center", va="center",
                        fontsize=ANNOT_FS, color=text_color, fontweight="bold")

        ax.set_xticks(range(n_f))
        ax.set_xticklabels(feats, rotation=40, ha="right", fontsize=TICK_FS)
        ax.set_yticks(range(n_c))
        ax.set_yticklabels(conts, fontsize=TICK_FS + 1)
        ax.set_title(f"{TARGET_VARS[target]}", fontsize=TITLE_FS, fontweight="normal")
        ax.set_xlim(-0.6, n_f - 0.4)
        ax.set_ylim(-0.6, n_c - 0.4)
        ax.set_facecolor(PAL["bg"])
        ax.grid(True, color=PAL["grid"], linewidth=0.4, zorder=0)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation="vertical",
                        fraction=0.012, pad=0.02, shrink=0.75)
    cbar.set_label("Normalized Mean |SHAP|", fontsize=BASE_FS)
    cbar.ax.tick_params(labelsize=TICK_FS)

    fig.suptitle("Continental Heterogeneity — Bubble Heatmap",
                 fontsize=SUPTITLE, fontweight="normal")

    out_path = FIG_DIR / "continent_bubble_heatmap.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAL["bg"])
    plt.close()
    print(f"  ✓ 已保存: {out_path}")


def _plot_radar(data: dict):
    all_conts = sorted(set().union(*[set(df.index) for df in data.values()]))
    feats     = list(list(data.values())[0].columns)
    n_f       = len(feats)
    n_conts   = len(all_conts)

    angles = np.linspace(0, 2 * np.pi, n_f, endpoint=False).tolist()
    angles += angles[:1]

    n_cols = min(3, n_conts)
    n_rows = (n_conts + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(4.8 * n_cols, 4.5 * n_rows),
        facecolor=PAL["bg"],
        subplot_kw=dict(polar=True)
    )
    fig.subplots_adjust(left=0.05, right=0.95, top=0.88, bottom=0.08,
                        hspace=0.45, wspace=0.35)
    axes = np.array(axes).flatten() if n_conts > 1 else [axes]

    target_colors = {
        "gini_2d": PAL["gini_2d"],
        "gini_3d": PAL["gini_3d"],
        "delta":   PAL["delta"],
    }

    for ai, cont in enumerate(all_conts):
        ax = axes[ai]
        for target, df in data.items():
            if cont not in df.index:
                continue
            vals      = df.loc[cont, feats].values
            vals_norm = vals / (df[feats].max().values + 1e-12)
            vals_norm = np.clip(vals_norm, 0, 1)
            vals_plot = np.concatenate([vals_norm, [vals_norm[0]]])

            c = target_colors[target]
            ax.plot(angles, vals_plot, color=c, linewidth=1.8,
                    label=TARGET_VARS[target])
            ax.fill(angles, vals_plot, color=c, alpha=0.12)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(feats, size=TICK_FS)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"],
                           size=TICK_FS - 2, color="#888")
        ax.set_ylim(0, 1.05)
        ax.set_title(cont, size=TITLE_FS, fontweight="normal", pad=12)
        ax.grid(color=PAL["grid"], linewidth=0.7)
        ax.spines["polar"].set_visible(False)
        ax.set_facecolor(PAL["bg"])

    legend_handles = [
        mpatches.Patch(color=target_colors[t], label=TARGET_VARS[t])
        for t in TARGET_VARS
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=3, fontsize=LEGEND_FS, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.01))

    for ai in range(n_conts, len(axes)):
        axes[ai].set_visible(False)

    fig.suptitle("Continental Heterogeneity — Radar Plot",
                 fontsize=SUPTITLE, fontweight="normal")

    out_path = FIG_DIR / "continent_radar.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAL["bg"])
    plt.close()
    print(f"  ✓ 已保存: {out_path}")


# ══════════════════════════════════════════════════════════════
# ⑦ 大洲棒棒糖图
# ══════════════════════════════════════════════════════════════
def plot_lollipop_continent():
    print("\n[6] 大洲棒棒糖图...")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data = {}
    for t in TARGET_VARS:
        df = load_continent(t)
        if df is not None:
            data[t] = df

    if not data:
        return

    n_targets = len(data)
    fig, axes = plt.subplots(
        n_targets, 1,
        figsize=(11, 4.8 * n_targets),
        facecolor=PAL["bg"]
    )
    if n_targets == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.08, hspace=0.52)

    for ax, (target, df) in zip(axes, data.items()):
        feats = df.columns.tolist()
        conts = df.index.tolist()
        n_f   = len(feats)
        n_c   = len(conts)

        group_width = 0.72
        bar_w = group_width / n_c

        for fi, feat in enumerate(feats):
            for ci, cont in enumerate(conts):
                val = df.loc[cont, feat]
                x   = fi + (ci - (n_c - 1) / 2) * bar_w
                c   = _cont_color(cont)
                ax.vlines(x, 0, val, colors=c, linewidth=1.6, alpha=0.75)
                ax.scatter(x, val, color=c, s=55, zorder=4, alpha=0.92)

        ax.set_xticks(range(n_f))
        ax.set_xticklabels(feats, rotation=25, ha="right", fontsize=TICK_FS)
        ax.set_ylabel("Mean |SHAP|", fontsize=BASE_FS)
        ax.set_title(
            f"{TARGET_VARS[target]} — Continental Feature Importance (Lollipop)",
            fontsize=TITLE_FS, fontweight="normal"
        )
        ax.tick_params(labelsize=TICK_FS)
        ax.set_facecolor(PAL["bg"])
        ax.grid(axis="y", color=PAL["grid"], linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(-0.55, n_f - 0.45)
        ax.set_ylim(bottom=0)

        handles = [mpatches.Patch(color=_cont_color(c), label=c) for c in conts]
        ax.legend(handles=handles, fontsize=LEGEND_FS, loc="upper right",
                  framealpha=0.88, ncol=2, edgecolor="#ddd")

    fig.suptitle("Continental Heterogeneity — Lollipop Chart",
                 fontsize=SUPTITLE, fontweight="normal")

    out_path = FIG_DIR / "continent_lollipop.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAL["bg"])
    plt.close()
    print(f"  ✓ 已保存: {out_path}")


# ══════════════════════════════════════════════════════════════
# ⑧ SSI vs LSI 大洲斜率图
# ══════════════════════════════════════════════════════════════
def plot_slope_ssi_lsi():
    print("\n[7] SSI vs LSI 大洲斜率图...")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df_ssi = load_continent("gini_2d")
    df_lsi = load_continent("gini_3d")

    if df_ssi is None or df_lsi is None:
        print("  ❌ 缺少 SSI 或 LSI 数据，跳过")
        return

    feats = df_ssi.columns.tolist()
    conts = [c for c in df_ssi.index.tolist() if c not in EXCLUDE_CONTINENTS]

    n_f    = len(feats)
    n_cols = 3
    n_rows = (n_f + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(4.2 * n_cols, 3.8 * n_rows),
        facecolor=PAL["bg"]
    )
    fig.subplots_adjust(left=0.08, right=0.94, top=0.90, bottom=0.06,
                        hspace=0.52, wspace=0.42)
    axes = np.array(axes).flatten()

    for fi, feat in enumerate(feats):
        ax = axes[fi]
        for cont in conts:
            if cont not in df_ssi.index or cont not in df_lsi.index:
                continue
            v_ssi = df_ssi.loc[cont, feat]
            v_lsi = df_lsi.loc[cont, feat]
            c     = _cont_color(cont)

            ax.plot([0, 1], [v_ssi, v_lsi], color=c, linewidth=1.8,
                    marker="o", markersize=5.5, alpha=0.88)
            ax.text(-0.10, v_ssi, cont, va="center", ha="right",
                    fontsize=TICK_FS - 1, color=c)
            delta = v_lsi - v_ssi
            ax.text(1.10, v_lsi,
                    f"{'↑' if delta >= 0 else '↓'}{abs(delta):.3f}",
                    va="center", ha="left", fontsize=TICK_FS - 1, color=c)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["SSI", "LSI"], fontsize=TICK_FS + 1)
        ax.set_title(feat, fontsize=TICK_FS + 1, fontweight="normal")
        ax.set_ylabel("Mean |SHAP|", fontsize=BASE_FS)
        ax.set_xlim(-0.55, 1.55)
        ax.tick_params(labelsize=TICK_FS)
        ax.set_facecolor(PAL["bg"])
        ax.grid(axis="y", color=PAL["grid"], linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for fi in range(n_f, len(axes)):
        axes[fi].set_visible(False)

    fig.suptitle("SSI vs LSI — Continental Slope Chart by Feature",
                 fontsize=SUPTITLE, fontweight="normal")

    out_path = FIG_DIR / "continent_slope_ssi_lsi.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=PAL["bg"])
    plt.close()
    print(f"  ✓ 已保存: {out_path}")


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════
def main():
    print("=" * 62)
    print("  时间 & 大洲异质性可视化（v3 — 颜色/线型优化版）")
    print(f"  输入: {OUTPUT_ROOT}")
    print(f"  输出: {FIG_DIR}")
    print("=" * 62)

    if not OUTPUT_ROOT.exists():
        print(f"\n❌ 输入目录不存在: {OUTPUT_ROOT}")
        return

    print("\n── 检查数据文件 ──")
    for t in TARGET_VARS:
        t_dir = OUTPUT_ROOT / t
        has_temporal  = (t_dir / "shap_temporal_values.csv").exists()
        has_continent = (t_dir / "shap_continent_values.csv").exists()
        print(f"  {t:<10s}  temporal={'✓' if has_temporal else '✗'}  "
              f"continent={'✓' if has_continent else '✗'}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    plot_temporal_combined()
    plot_temporal_rank_change()
    plot_stacked_area()
    plot_diverging_bar_temporal()
    plot_continent_combined()
    plot_lollipop_continent()
    plot_slope_ssi_lsi()

    print("\n" + "=" * 62)
    print(f"  ✅ 全部完成！")
    print(f"  输出目录: {FIG_DIR}")
    print("  v3 修改说明:")
    print("    ① 折线图：每变量独立颜色（暖色=物理，冷色=社会）")
    print("    ② 折线图：物理特征实线(-)，社会特征虚线(--)")
    print("    ③ 图例：放右上角，显示变量颜色+线型，不遮挡标注")
    print("    ④ Bump/堆叠面积图同步使用新颜色方案")
    print("=" * 62)


if __name__ == "__main__":
    main()