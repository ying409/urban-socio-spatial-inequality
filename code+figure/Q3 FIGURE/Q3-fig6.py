

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.gridspec as gridspec
from typing import Optional

# ══════════════════════════════════════════════════════════════
# 路径配置
# ══════════════════════════════════════════════════════════════
OUTPUT_ROOT = Path(r"C:\Users\matebook\Desktop\社会空间分异\过程记录\output\Q3\output")
FIG_DIR     = Path(r"F:\Q3\Fig6")
PANEL_DIR   = FIG_DIR / "panels"

TARGET_VARS = {
    "gini_2d": "GII",
    "gini_3d": "LII",
    "delta":   "Δ (LII−GII)",
}

FILE_TAGS = {
    "gini_2d": "GII",
    "gini_3d": "LII",
    "delta":   "Delta",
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


LAYOUT = {
    "composite_figsize": (15, 21),
    "row_bands": {
        "gini_2d": {"top": 0.975, "bottom": 0.800},
        "gini_3d": {"top": 0.760, "bottom": 0.585},
        "delta":   {"top": 0.535, "bottom": 0.360},
    },
    "bubble_band": {"top": 0.292, "bottom": 0.137},
    "left_margin":  0.06,
    "right_margin": 0.93,
    "bubble_left_margin":  0.06,
    "bubble_right_margin": 0.93,
    "line_dumbbell_width_ratios": [1.55, 1],
    "line_dumbbell_wspace": 0.38,
    "bubble_width_ratios": [1, 1, 1],
    "bubble_wspace": 0.40,
    "bubble_cbar_width": 0.006,
    "bubble_cbar_pad": 0.012,
    "legend_y_offset": -0.10,
    "panel_label_dx": -0.12,
    "panel_label_dy": 1.02,
    "panel_label_fontsize": 15,
    "bubble_xtick_rotation": 40,
}

PANEL_FIGSIZE = {
    "line":     (8.5, 5),
    "dumbbell": (6.2, 5),
    "bubble":   (6.5, 5),
}

# ══════════════════════════════════════════════════════════════
FEAT_COLORS = {
    "Annual Precipitation":        "#C0392B",
    "Impervious Surface Ratio":    "#E67E22",
    "Land-cover Diversity (SHDI)": "#8E44AD",
    "Human Footprint Index":       "#2980B9",
    "GDP per Capita":              "#16A085",
    "Population Total":            "#27AE60",
}

_SHORT_LABELS = {
    "Annual Precipitation":        "Ann. Precip.",
    "Impervious Surface Ratio":    "Impervious",
    "Land-cover Diversity (SHDI)": "Land-cover Div.",
    "Human Footprint Index":       "Human Footprint",
    "GDP per Capita":              "GDP per Capita",
    "Population Total":            "Population",
}


def _linestyle(feat_label: str) -> str:
    for k, v in FEAT_LABELS.items():
        if v == feat_label:
            return "-" if FEATURE_META.get(k) == "physical" else "--"
    return "-"


def _feat_color(feat_label: str) -> str:
    return FEAT_COLORS.get(feat_label, "#555555")


PAL = {
    "gini_2d": "#2166AC",
    "gini_3d": "#C8303A",
    "delta":   "#4DAC26",
    "grid":    "#E8E5E0",
    "continents": {
        "Africa":        "#E6A817",
        "Asia":          "#E05C4B",
        "Europe":        "#4CAF7D",
        "North_America": "#5B8DB8",
        "Oceania":       "#4DB8B8",
        "South_America": "#9B75B8",
    },
}

BASE_FS   = 11
TITLE_FS  = 13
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
    "savefig.transparent": True,
    "figure.facecolor":   "none",
    "axes.facecolor":     "none",
})


def _feat_label(f: str) -> str:
    return FEAT_LABELS.get(f, f)


def _cont_color(cont: str) -> str:
    return PAL["continents"].get(cont, "#888888")


def _add_border(ax, lw: float = 0.9, color: str = "#333333"):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(lw)
        spine.set_color(color)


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
def draw_temporal_line(ax, target: str, df: pd.DataFrame, show_legend: bool = True):
    years = df.index.tolist()
    feats = df.columns.tolist()

    for feat in feats:
        vals = df[feat].values
        c  = _feat_color(feat)
        ls = _linestyle(feat)
        ax.plot(years, vals, marker="o", markersize=5, linewidth=2.0,
                 color=c, alpha=0.92, linestyle=ls, zorder=3)

    all_vals = np.concatenate([df[f].values for f in feats])
    y_pad = (all_vals.max() - all_vals.min()) * 0.20
    ax.set_ylim(all_vals.min() * 0.88, all_vals.max() + y_pad)

    ax.set_title(f"{TARGET_VARS[target]} — Temporal Dynamics",
                 fontsize=TITLE_FS, fontweight="normal", pad=6)
    ax.set_xlabel("Year", fontsize=BASE_FS)
    ax.set_ylabel("Mean |SHAP|", fontsize=BASE_FS)
    ax.set_xticks(years)
    ax.tick_params(labelsize=TICK_FS)
    ax.set_facecolor("none")
    ax.set_xlim(years[0] - 0.8, years[-1] + 0.8)

    if show_legend:
        phys_handles, soc_handles = [], []
        for feat in feats:
            c, ls = _feat_color(feat), _linestyle(feat)
            h = mlines.Line2D([], [], color=c, linewidth=1.8, linestyle=ls,
                               marker="o", markersize=4,
                               label=_SHORT_LABELS.get(feat, feat))
            (phys_handles if ls == "-" else soc_handles).append(h)

        sep_phys = mlines.Line2D([], [], color="gray", linewidth=1.4,
                                  linestyle="-", label="— Physical")
        sep_soc = mlines.Line2D([], [], color="gray", linewidth=1.4,
                                 linestyle="--", label="-- Social")
        all_handles = [sep_phys] + phys_handles + [sep_soc] + soc_handles

        ax.legend(handles=all_handles, fontsize=LEGEND_FS, loc="upper center",
                  bbox_to_anchor=(0.5, LAYOUT["legend_y_offset"]), framealpha=0.92,
                  edgecolor="#cccccc", ncol=4, handlelength=2.0,
                  labelspacing=0.30, columnspacing=0.8, borderpad=0.5)

    _add_border(ax)


def draw_dumbbell(ax, target: str, df: pd.DataFrame):
    years = df.index.tolist()
    feats = df.columns.tolist()

    if len(years) < 2:
        return

    yr_first, yr_last = years[0], years[-1]
    v_first = df.loc[yr_first].values
    v_last  = df.loc[yr_last].values

    for fi in range(len(feats)):
        ax.plot([v_first[fi], v_last[fi]], [fi, fi],
                 color="#cccccc", linewidth=1.6, zorder=1)
        ax.scatter(v_first[fi], fi, color=PAL["gini_2d"], s=52,
                    marker="o", zorder=3, alpha=0.9)
        ax.scatter(v_last[fi], fi, color=PAL["gini_3d"], s=52,
                    marker="D", zorder=3)
        delta = v_last[fi] - v_first[fi]
        arrow_x = max(v_first[fi], v_last[fi]) + \
                  (df.values.max() - df.values.min()) * 0.03
        ax.text(arrow_x, fi, f"{'↑' if delta >= 0 else '↓'}{abs(delta):.3f}",
                 va="center", fontsize=ANNOT_FS,
                 color=PAL["gini_3d"] if delta > 0 else PAL["gini_2d"])

    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats, fontsize=TICK_FS)
    ax.set_xlabel("Mean |SHAP|", fontsize=BASE_FS)
    ax.set_title(f"{yr_first} → {yr_last} Change",
                 fontsize=TITLE_FS, fontweight="normal")
    ax.tick_params(labelsize=TICK_FS)
    ax.set_facecolor("none")

    legend_handles = [
        plt.scatter([], [], color=PAL["gini_2d"], marker="o", s=38, label=str(yr_first)),
        plt.scatter([], [], color=PAL["gini_3d"], marker="D", s=38, label=str(yr_last)),
    ]
    ax.legend(handles=legend_handles, fontsize=LEGEND_FS,
              loc="upper right", framealpha=0.88)

    _add_border(ax)


def draw_bubble(ax, target: str, df: pd.DataFrame, cmap):
    df_norm = df.div(df.max(axis=0) + 1e-12)
    conts = df.index.tolist()
    feats = df.columns.tolist()

    xs, ys, sizes, colors_arr = [], [], [], []
    for ci, cont in enumerate(conts):
        for fi, feat in enumerate(feats):
            norm = df_norm.loc[cont, feat]
            xs.append(fi); ys.append(ci)
            sizes.append(norm * 1600 + 60)
            colors_arr.append(cmap(norm))

    ax.scatter(xs, ys, s=sizes, c=colors_arr, alpha=0.85,
                edgecolors="white", linewidths=0.5, zorder=3)

    for ci, cont in enumerate(conts):
        for fi, feat in enumerate(feats):
            val = df.loc[cont, feat]
            norm = df_norm.loc[cont, feat]
            text_color = "#1A1A1A" if norm < 0.7 else "#333333"
            ax.text(fi, ci, f"{val:.3f}", ha="center", va="center",
                     fontsize=ANNOT_FS, color=text_color, fontweight="bold")

    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels(feats, rotation=LAYOUT["bubble_xtick_rotation"],
                        ha="right", fontsize=TICK_FS)
    ax.set_yticks(range(len(conts)))
    ax.set_yticklabels(conts, fontsize=TICK_FS + 1)
    ax.set_title(f"{TARGET_VARS[target]}", fontsize=TITLE_FS, fontweight="normal")
    ax.set_xlim(-0.6, len(feats) - 0.4)
    ax.set_ylim(-0.6, len(conts) - 0.4)
    ax.set_facecolor("none")
    ax.grid(True, color=PAL["grid"], linewidth=0.4, zorder=0)

    _add_border(ax)


# ══════════════════════════════════════════════════════════════
def save_individual(fig, path: Path):
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"  ✓ 已保存: {path}")


def make_panels_line_dumbbell():
    print("\n[单图 a-f] 折线图 + 哑铃图 ...")
    letters_line = {"gini_2d": "a", "gini_3d": "c", "delta": "e"}
    letters_dumb = {"gini_2d": "b", "gini_3d": "d", "delta": "f"}

    for target in TARGET_VARS:
        df = load_temporal(target)
        if df is None:
            continue

        fig, ax = plt.subplots(figsize=PANEL_FIGSIZE["line"], facecolor="none")
        draw_temporal_line(ax, target, df)
        save_individual(
            fig,
            PANEL_DIR / f"{letters_line[target]}_{FILE_TAGS[target]}_temporal_line.png",
        )

        fig2, ax2 = plt.subplots(figsize=PANEL_FIGSIZE["dumbbell"], facecolor="none")
        draw_dumbbell(ax2, target, df)
        save_individual(
            fig2,
            PANEL_DIR / f"{letters_dumb[target]}_{FILE_TAGS[target]}_change_dumbbell.png",
        )


def make_panels_bubble():
    print("\n[单图 g-i] 大洲气泡热力图 ...")
    letters = {"gini_2d": "g", "gini_3d": "h", "delta": "i"}
    cmap = plt.get_cmap("RdBu_r")

    for target in TARGET_VARS:
        df = load_continent(target)
        if df is None:
            continue

        fig, ax = plt.subplots(figsize=PANEL_FIGSIZE["bubble"], facecolor="none")
        draw_bubble(ax, target, df, cmap)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Normalized Mean |SHAP|", fontsize=BASE_FS)
        cbar.ax.tick_params(labelsize=TICK_FS)

        save_individual(
            fig,
            PANEL_DIR / f"{letters[target]}_{FILE_TAGS[target]}_bubble_heatmap.png",
        )


# ══════════════════════════════════════════════════════════════
def make_composite():
    print("\n[组合图] Fig6 ...")

    data_temporal = {t: load_temporal(t) for t in TARGET_VARS}
    data_temporal = {t: df for t, df in data_temporal.items() if df is not None}
    data_cont = {t: load_continent(t) for t in TARGET_VARS}
    data_cont = {t: df for t, df in data_cont.items() if df is not None}

    if not data_temporal or not data_cont:
        print("  ❌ 缺少数据，无法生成组合图")
        return

    fig = plt.figure(figsize=LAYOUT["composite_figsize"], facecolor="none")

    panel_letters_line   = {"gini_2d": "a", "gini_3d": "c", "delta": "e"}
    panel_letters_dumb   = {"gini_2d": "b", "gini_3d": "d", "delta": "f"}
    panel_letters_bubble = {"gini_2d": "g", "gini_3d": "h", "delta": "i"}

    cmap = plt.get_cmap("RdBu_r")

    target_keys = list(TARGET_VARS.keys())
    for idx, target in enumerate(target_keys):
        df_t = data_temporal.get(target)
        if df_t is None:
            continue
        band = LAYOUT["row_bands"][target]
        gs = gridspec.GridSpec(
            1, 2, figure=fig,
            left=LAYOUT["left_margin"], right=LAYOUT["right_margin"],
            top=band["top"], bottom=band["bottom"],
            width_ratios=LAYOUT["line_dumbbell_width_ratios"],
            wspace=LAYOUT["line_dumbbell_wspace"],
        )
        ax_line = fig.add_subplot(gs[0, 0])
        ax_dumb = fig.add_subplot(gs[0, 1])

        show_legend = (idx == len(target_keys) - 1)
        draw_temporal_line(ax_line, target, df_t, show_legend=show_legend)
        draw_dumbbell(ax_dumb, target, df_t)

        ax_line.text(LAYOUT["panel_label_dx"], LAYOUT["panel_label_dy"],
                      panel_letters_line[target], transform=ax_line.transAxes,
                      fontsize=LAYOUT["panel_label_fontsize"], fontweight="bold")
        ax_dumb.text(LAYOUT["panel_label_dx"], LAYOUT["panel_label_dy"],
                      panel_letters_dumb[target], transform=ax_dumb.transAxes,
                      fontsize=LAYOUT["panel_label_fontsize"], fontweight="bold")

    band = LAYOUT["bubble_band"]
    gs_bottom = gridspec.GridSpec(
        1, 3, figure=fig,
        left=LAYOUT["bubble_left_margin"], right=LAYOUT["bubble_right_margin"],
        top=band["top"], bottom=band["bottom"],
        width_ratios=LAYOUT["bubble_width_ratios"],
        wspace=LAYOUT["bubble_wspace"],
    )

    bubble_axes = {}
    for ci, target in enumerate(TARGET_VARS):
        df_c = data_cont.get(target)
        if df_c is None:
            continue
        ax = fig.add_subplot(gs_bottom[0, ci])
        draw_bubble(ax, target, df_c, cmap)
        ax.text(LAYOUT["panel_label_dx"] - 0.03, LAYOUT["panel_label_dy"] + 0.04,
                 panel_letters_bubble[target], transform=ax.transAxes,
                 fontsize=LAYOUT["panel_label_fontsize"], fontweight="bold")
        bubble_axes[target] = ax
    last_target = list(TARGET_VARS)[-1]
    last_ax = bubble_axes.get(last_target)
    if last_ax is not None:
        fig.canvas.draw()
        pos = last_ax.get_position()
        cax_left = pos.x1 + LAYOUT["bubble_cbar_pad"]
        cax = fig.add_axes([cax_left, pos.y0, LAYOUT["bubble_cbar_width"], pos.height])

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label("Normalized Mean |SHAP|", fontsize=BASE_FS)
        cbar.ax.tick_params(labelsize=TICK_FS)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "Fig6_composite.png"
    fig.savefig(out_path, dpi=300, transparent=True)
    plt.close(fig)
    print(f"  ✓ 组合图已保存: {out_path}")


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════
def main():
    print("=" * 62)
    print("  Fig6 生成脚本（GII / LII / Δ(LII-GII)）")
    print(f"  输入: {OUTPUT_ROOT}")
    print(f"  输出: {FIG_DIR}")
    print("=" * 62)

    if not OUTPUT_ROOT.exists():
        print(f"\n❌ 输入目录不存在: {OUTPUT_ROOT}")
        return

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)

    make_panels_line_dumbbell()
    make_panels_bubble()
    make_composite()

    print("\n" + "=" * 62)
    print("  ✅ 全部完成！")
    print(f"  单图目录: {PANEL_DIR}")
    print(f"  组合图:   {FIG_DIR / 'Fig6_composite.png'}")
    print("=" * 62)
    print("\n  如果组合图仍需要微调，请修改脚本顶部的 LAYOUT 字典：")
    print("    - row_bands / bubble_band 的 top/bottom")
    print("    - line_dumbbell_wspace")
    print("    - bubble_left_margin / bubble_right_margin")
    print("    - bubble_wspace")
    print("    - bubble_cbar_pad / bubble_cbar_width")
    print("    - legend_y_offset")
    print("=" * 62)


if __name__ == "__main__":
    main()