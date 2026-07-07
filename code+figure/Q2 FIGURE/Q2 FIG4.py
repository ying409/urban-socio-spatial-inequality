# -*- coding: utf-8 -*-


import math
import warnings
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import geopandas as gpd

warnings.filterwarnings("ignore")

# ================================================================
# CONFIG
# ================================================================
DATA_DIR = Path(r"F:\Q2\Q2-data")
WORLD_SHP = Path(
    r"F:\全球数据集\world-map-with-correct-china-serbia"
    r"\word-map-with-correct-china-serbia.shp"
)
OUT_DIR = Path(r"F:\Q2-Fig3")

YEARS = [2000, 2005, 2010, 2015, 2020]

# ================================================================
# CONFIG
# ================================================================
TYPOLOGY_ORDER = ["HG-Reduce", "HG-Expand", "LG-Reduce", "LG-Expand"]

TYPOLOGY_COLORS = {
    "HG-Reduce": "#B2182B",
    "HG-Expand": "#EF8A62",
    "LG-Reduce": "#92C5DE",
    "LG-Expand": "#2166AC",
}

DPI = 300

# ================================================================
MAP_STYLES = {
    "grey":  dict(facecolor="#E5E5E5", edgecolor="#BFBFBF", linewidth=0.3),
    "white": dict(facecolor="#FFFFFF", edgecolor="#808080", linewidth=0.5),
}

MAP_YLIM = (-60, 85)
MAP_FIG_HEIGHT = 5.5
PANEL_TOP = 0.90
PANEL_BOTTOM = 0.12

FIGSIZE_MAP_SINGLE = (7.0, MAP_FIG_HEIGHT)
FIGSIZE_LAT_SINGLE = (3.2, MAP_FIG_HEIGHT)
FIGSIZE_BAR_SINGLE = (5, 4)
FIGSIZE_PIE_SINGLE = (6, 6)

# ================================================================
MAP_COLS = dict(lon="lon", lat="lat", typology="typology", continent="continent")

LAT_COLS = dict(
    year="year", lat_bin="lat_bin", lat_center="lat_center",
    typology="typology", count="count",
)

VBAR_COLS = dict(
    year="year", continent="continent", typology="typology", value="pct",
)

DONUT_COLS = dict(
    year="year", continent="continent", typology="typology",
    share="pct_within_continent", of_global="continent_pct_of_global",
)

SUMMARY_COLS = dict(year="year", continent="continent", n="cities_count")

GLOBAL_LINE_COLS = dict(year="year")

MAP_SUMMARY_COLS = dict(year="year", typology="typology", count="count")

CONTINENT_PIE_POS = {
    "N. America": (0.00, 0.58),
    "Europe":     (0.32, 0.68),
    "Asia":       (0.80, 0.45),
    "S. America": (0.13, 0.06),
    "Africa":     (0.56, 0.08),
    "Oceania":    (0.85, 0.00),
}

PIE_UNIFORM_SIZE = (0.22, 0.23)

FIG2x2_FIGSIZE = (14, 10)
FIG2x2_WIDTH_RATIOS = [2.6, 0.8]
FIG2x2_HEIGHT_RATIOS = [1, 1]
FIG2x2_WSPACE = 0.06
FIG2x2_HSPACE = 0.02

FIG2x2_LEFT = 0.02
FIG2x2_RIGHT = 0.99
FIG2x2_TOP = 0.98
FIG2x2_BOTTOM = 0.04
FIG2x2_ROW_GAP = 0.045

PANEL_LABEL_OFFSET_X = -0.01
PANEL_LABEL_OFFSET_Y = 1.015
PANEL_LABEL_FONTSIZE = 15

PIE_DONUT_WIDTH = 0.30
PIE_LABEL_FONTSIZE = 5.5
PIE_CENTER_FONTSIZE = 5.5
PIE_PCTDISTANCE = 0.86
PIE_CENTER_TEXT_Y = -0.15


def ensure_dirs():
    for chart in ["latitude_profile", "continent_share_bar", "continent_share_pie"]:
        for layout in ["combined", "individual"]:
            for frame in ["framed", "frameless"]:
                (OUT_DIR / chart / layout / frame).mkdir(parents=True, exist_ok=True)

    for layout in ["combined", "individual"]:
        for frame in ["framed", "frameless"]:
            for style in MAP_STYLES:
                (OUT_DIR / "maps" / layout / frame / style).mkdir(parents=True, exist_ok=True)

    for frame in ["framed", "frameless"]:
        (OUT_DIR / "global_summary" / frame).mkdir(parents=True, exist_ok=True)
        for style in MAP_STYLES:
            (OUT_DIR / "fig1_combined" / frame / style).mkdir(parents=True, exist_ok=True)


def style_axes(ax, framed=True):

    if framed:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_color("black")
    else:
        for spine in ax.spines.values():
            spine.set_visible(False)


def save_fig(fig, path):

    fig.savefig(path, dpi=DPI, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("  已保存:", path)


def save_fig_fixed(fig, path):

    fig.savefig(path, dpi=DPI, transparent=True)
    plt.close(fig)
    print("  已保存:", path)


def legend_patches():
    return [mpatches.Patch(color=TYPOLOGY_COLORS[t], label=t) for t in TYPOLOGY_ORDER]


def _continent_sort_key(name):

    n = str(name).lower().strip()
    if "africa" in n:
        return 3
    if "asia" in n:
        return 4
    if "europe" in n:
        return 2
    if "oceania" in n:
        return 5
    if "america" in n:
        if n.startswith("n") or "north" in n:
            return 0
        if n.startswith("s") or "south" in n:
            return 1
        return 0.5
    return 6


def _continent_pos_key(name):

    n = str(name).lower().strip()
    if "africa" in n:
        return "Africa"
    if "asia" in n:
        return "Asia"
    if "europe" in n:
        return "Europe"
    if "oceania" in n or "australia" in n:
        return "Oceania"
    if "america" in n:
        if n.startswith("n") or "north" in n:
            return "N. America"
        if n.startswith("s") or "south" in n:
            return "S. America"
    return None


def get_continents(df, col):

    uniq = [c for c in df[col].dropna().unique()]
    return sorted(uniq, key=_continent_sort_key)


def build_continent_colors(continents):
    cmap = plt.cm.tab10(np.linspace(0, 1, max(len(continents), 1)))
    return {c: cmap[i] for i, c in enumerate(continents)}


def inspect_columns():

    files = [
        "data_continent_typology_share.csv",
        "data_donut_charts.csv",
        "data_full_subset.csv",
        "data_global_share_line.csv",
        "data_global_share_stacked.csv",
        "data_latitude_profile.csv",
        "data_map_2000.csv",
        "data_map_summary.csv",
        "data_summary_cities_by_continent.csv",
        "data_vbar_stacked.csv",
    ]
    for f in files:
        p = DATA_DIR / f
        if p.exists():
            print(f"\n=== {f} ===")
            print(pd.read_csv(p, nrows=3).columns.tolist())
        else:
            print(f"\n[缺失] {f}")


def load_world():
    return gpd.read_file(WORLD_SHP)


# ================================================================
# 1.
# ================================================================
def plot_map(ax, world, df_year, framed=True, show_legend=True, map_style="grey"):

    style = MAP_STYLES[map_style]
    world.plot(
        ax=ax, color=style["facecolor"], edgecolor=style["edgecolor"],
        linewidth=style["linewidth"], zorder=1,
    )
    for typ in TYPOLOGY_ORDER:
        sub = df_year[df_year[MAP_COLS["typology"]] == typ]
        ax.scatter(
            sub[MAP_COLS["lon"]],
            sub[MAP_COLS["lat"]],
            s=4,
            color=TYPOLOGY_COLORS[typ],
            alpha=0.75,
            linewidths=0,
            zorder=2,
            label=typ,
        )
    ax.set_xlim(-180, 180)
    ax.set_ylim(*MAP_YLIM)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    style_axes(ax, framed=framed)
    if show_legend:
        ax.legend(handles=legend_patches(), loc="lower left", fontsize=6, frameon=False)


def make_maps(world):
    print("\n[1/6] 生成世界地图（灰色 / 纯白 两套底图配色）...")
    data = {y: pd.read_csv(DATA_DIR / f"data_map_{y}.csv") for y in YEARS}

    for framed in (True, False):
        tag = "framed" if framed else "frameless"
        for style in MAP_STYLES:
            for y in YEARS:
                fig, ax = plt.subplots(figsize=FIGSIZE_MAP_SINGLE)
                fig.subplots_adjust(top=PANEL_TOP, bottom=PANEL_BOTTOM, left=0.02, right=0.98)
                plot_map(ax, world, data[y], framed=framed, show_legend=True, map_style=style)
                ax.set_title(f"{y}", fontsize=9)
                save_fig_fixed(fig, OUT_DIR / "maps" / "individual" / tag / style / f"map_{y}.png")

    for framed in (True, False):
        tag = "framed" if framed else "frameless"
        for style in MAP_STYLES:
            fig = plt.figure(figsize=(FIGSIZE_MAP_SINGLE[0] * len(YEARS), FIGSIZE_MAP_SINGLE[1]))
            fig.subplots_adjust(top=PANEL_TOP, bottom=PANEL_BOTTOM, left=0.02, right=0.98, wspace=0.05)
            gs = GridSpec(1, len(YEARS), figure=fig)
            for i, y in enumerate(YEARS):
                ax = fig.add_subplot(gs[0, i])
                plot_map(ax, world, data[y], framed=framed, show_legend=True, map_style=style)
                ax.set_title(f"{y}", fontsize=9)
            save_fig_fixed(fig, OUT_DIR / "maps" / "combined" / tag / style / "maps_5years.png")


# ================================================================
# 2.
# ================================================================
def plot_latitude_profile(ax, df_year, framed=True, show_legend=True):
    df_p = (
        df_year.pivot_table(
            index=LAT_COLS["lat_center"],
            columns=LAT_COLS["typology"],
            values=LAT_COLS["count"],
            aggfunc="sum",
        )
        .reindex(columns=TYPOLOGY_ORDER)
        .fillna(0)
        .sort_index()
    )
    centers = df_p.index.values.astype(float)
    if len(centers) > 1:
        diffs = np.diff(np.sort(centers))
        pos = diffs[diffs > 0]
        bin_h = float(np.min(pos)) if len(pos) else 5.0
    else:
        bin_h = 5.0

    lefts = np.zeros(len(df_p))
    for typ in TYPOLOGY_ORDER:
        ax.barh(
            centers, df_p[typ], left=lefts, height=bin_h * 0.9,
            color=TYPOLOGY_COLORS[typ], label=typ,
        )
        lefts += df_p[typ].values

    ax.set_ylim(*MAP_YLIM)
    ax.set_yticks([-60, -30, 0, 30, 60])
    ax.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"])
    ax.set_xlabel("Number of cities", fontsize=7)
    ax.tick_params(labelsize=7)
    style_axes(ax, framed=framed)
    if show_legend:
        ax.legend(loc="lower right", fontsize=6, frameon=False)


def make_latitude_profiles():
    print("\n[2/6] 生成纬度剖面图...")
    df = pd.read_csv(DATA_DIR / "data_latitude_profile.csv")

    for framed in (True, False):
        tag = "framed" if framed else "frameless"
        for y in YEARS:
            fig, ax = plt.subplots(figsize=FIGSIZE_LAT_SINGLE)
            fig.subplots_adjust(top=PANEL_TOP, bottom=PANEL_BOTTOM, left=0.22, right=0.95)
            plot_latitude_profile(ax, df[df[LAT_COLS["year"]] == y], framed=framed, show_legend=True)
            ax.set_title(f"{y}", fontsize=9)
            save_fig_fixed(fig, OUT_DIR / "latitude_profile" / "individual" / tag / f"latprofile_{y}.png")

    for framed in (True, False):
        tag = "framed" if framed else "frameless"
        fig, axes = plt.subplots(
            1, len(YEARS), figsize=(FIGSIZE_LAT_SINGLE[0] * len(YEARS), FIGSIZE_LAT_SINGLE[1])
        )
        fig.subplots_adjust(top=PANEL_TOP, bottom=PANEL_BOTTOM, left=0.06, right=0.98, wspace=0.3)
        for i, (ax, y) in enumerate(zip(axes, YEARS)):
            plot_latitude_profile(
                ax,
                df[df[LAT_COLS["year"]] == y],
                framed=framed,
                show_legend=True,
            )
            ax.set_title(f"{y}", fontsize=9)
        save_fig_fixed(fig, OUT_DIR / "latitude_profile" / "combined" / tag / "latprofile_5years.png")


# ================================================================
# 3a.
# ================================================================
def plot_continent_bar(ax, df_year, continents, framed=True):
    df_p = (
        df_year.pivot_table(
            index=VBAR_COLS["continent"],
            columns=VBAR_COLS["typology"],
            values=VBAR_COLS["value"],
            aggfunc="sum",
        )
        .reindex(index=continents, columns=TYPOLOGY_ORDER)
        .fillna(0)
    )
    bottoms = np.zeros(len(df_p))
    x = np.arange(len(df_p))
    for typ in TYPOLOGY_ORDER:
        ax.bar(x, df_p[typ], bottom=bottoms, color=TYPOLOGY_COLORS[typ], width=0.6, label=typ)
        bottoms += df_p[typ].values
    ax.set_xticks(x)
    ax.set_xticklabels(df_p.index, rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("Share (%)", fontsize=7)
    ax.tick_params(labelsize=6)
    style_axes(ax, framed=framed)


def make_continent_bars():
    print("\n[3/6] 生成各洲类型占比条形图...")
    df = pd.read_csv(DATA_DIR / "data_vbar_stacked.csv")
    continents = get_continents(df, VBAR_COLS["continent"])

    for framed in (True, False):
        tag = "framed" if framed else "frameless"
        for y in YEARS:
            fig, ax = plt.subplots(figsize=FIGSIZE_BAR_SINGLE)
            plot_continent_bar(ax, df[df[VBAR_COLS["year"]] == y], continents, framed=framed)
            ax.set_title(f"{y}", fontsize=9)
            save_fig(fig, OUT_DIR / "continent_share_bar" / "individual" / tag / f"contbar_{y}.png")

    for framed in (True, False):
        tag = "framed" if framed else "frameless"
        fig, axes = plt.subplots(
            1, len(YEARS), figsize=(FIGSIZE_BAR_SINGLE[0] * len(YEARS), FIGSIZE_BAR_SINGLE[1]),
            sharey=True,
        )
        for ax, y in zip(axes, YEARS):
            plot_continent_bar(ax, df[df[VBAR_COLS["year"]] == y], continents, framed=framed)
            ax.set_title(f"{y}", fontsize=9)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False,
            bbox_to_anchor=(0.5, -0.05),
        )
        save_fig(fig, OUT_DIR / "continent_share_bar" / "combined" / tag / "contbar_5years.png")


# ================================================================
# 3b.
# ================================================================
def _draw_one_donut(ax, df_year, continent, framed,
                     donut_width=None, label_fontsize=None,
                     center_fontsize=None, pctdistance=None,
                     center_text_y=None):

    donut_width = 0.4 if donut_width is None else donut_width
    label_fontsize = 5 if label_fontsize is None else label_fontsize
    center_fontsize = 6 if center_fontsize is None else center_fontsize
    pctdistance = 0.8 if pctdistance is None else pctdistance
    center_text_y = -0.05 if center_text_y is None else center_text_y

    sub = (
        df_year[df_year[DONUT_COLS["continent"]] == continent]
        .set_index(DONUT_COLS["typology"])
        .reindex(TYPOLOGY_ORDER)
        .fillna(0)
    )
    values = sub[DONUT_COLS["share"]].values
    colors = [TYPOLOGY_COLORS[t] for t in TYPOLOGY_ORDER]
    ax.pie(
        values,
        colors=colors,
        startangle=90,
        wedgeprops=dict(width=donut_width, edgecolor="white", linewidth=0.5),
        autopct=lambda p: f"{p:.1f}%" if p > 0 else "",
        pctdistance=pctdistance,
        textprops={"fontsize": label_fontsize},
    )
    center_txt = continent
    rows = df_year[df_year[DONUT_COLS["continent"]] == continent]
    if len(rows) and DONUT_COLS["of_global"] in df_year.columns:
        og = rows[DONUT_COLS["of_global"]].iloc[0]
        center_txt = f"{continent}\n{og:.1f}%\n"
    ax.text(0, center_text_y, center_txt, ha="center", va="center", fontsize=center_fontsize)
    if not framed:
        ax.set_frame_on(False)


def make_continent_pies():
    print("\n[4/6] 生成各洲类型占比环形图...")
    df = pd.read_csv(DATA_DIR / "data_donut_charts.csv")
    continents = get_continents(df, DONUT_COLS["continent"])
    ncols = 3
    nrows = math.ceil(len(continents) / ncols)

    for framed in (True, False):
        tag = "framed" if framed else "frameless"
        for y in YEARS:
            fig = plt.figure(figsize=FIGSIZE_PIE_SINGLE)
            gs = GridSpec(nrows, ncols, figure=fig, wspace=0.3, hspace=0.3)
            df_y = df[df[DONUT_COLS["year"]] == y]
            for i, cont in enumerate(continents):
                ax = fig.add_subplot(gs[i // ncols, i % ncols])
                _draw_one_donut(ax, df_y, cont, framed)
                ax.set_title(cont, fontsize=7)
            fig.suptitle(f"{y}", fontsize=10)
            fig.legend(handles=legend_patches(), loc="lower center", ncol=4, fontsize=7, frameon=False)
            save_fig(fig, OUT_DIR / "continent_share_pie" / "individual" / tag / f"pies_{y}.png")

    for framed in (True, False):
        tag = "framed" if framed else "frameless"
        fig = plt.figure(figsize=(FIGSIZE_PIE_SINGLE[0] * len(YEARS) * 0.65, FIGSIZE_PIE_SINGLE[1] * 0.95))
        outer = GridSpec(1, len(YEARS), figure=fig, wspace=0.2)
        for i, y in enumerate(YEARS):
            sub_gs = outer[0, i].subgridspec(nrows, ncols, wspace=0.3, hspace=0.35)
            df_y = df[df[DONUT_COLS["year"]] == y]
            for j, cont in enumerate(continents):
                ax = fig.add_subplot(sub_gs[j // ncols, j % ncols])
                _draw_one_donut(ax, df_y, cont, framed)
                ax.set_title(cont, fontsize=5, pad=1)
            fig.text((i + 0.5) / len(YEARS), 0.97, f"{y}", ha="center", fontsize=8)
        fig.legend(handles=legend_patches(), loc="lower center", ncol=4, fontsize=8, frameon=False)
        save_fig(fig, OUT_DIR / "continent_share_pie" / "combined" / tag / "pies_5years.png")


# ================================================================
# 4.
# ================================================================
def make_global_summary():
    print("\n[5/6] 生成全球汇总图...")

    df_sum = pd.read_csv(DATA_DIR / "data_summary_cities_by_continent.csv")
    continents = get_continents(df_sum, SUMMARY_COLS["continent"])
    colors = build_continent_colors(continents)
    df_p = (
        df_sum.pivot_table(
            index=SUMMARY_COLS["year"], columns=SUMMARY_COLS["continent"],
            values=SUMMARY_COLS["n"], aggfunc="sum",
        )
        .reindex(columns=continents)
        .fillna(0)
    )
    for framed in (True, False):
        tag = "framed" if framed else "frameless"
        fig, ax = plt.subplots(figsize=(6, 4.5))
        bottoms = np.zeros(len(df_p))
        x = np.arange(len(df_p))
        for cont in continents:
            ax.bar(x, df_p[cont], bottom=bottoms, color=colors[cont], width=0.6, label=cont)
            bottoms += df_p[cont].values
        ax.set_xticks(x)
        ax.set_xticklabels(df_p.index.astype(int), fontsize=8)
        ax.set_ylabel("Number of cities", fontsize=8)
        ax.legend(loc="upper left", fontsize=6, frameon=False, ncol=2)
        style_axes(ax, framed=framed)
        save_fig(fig, OUT_DIR / "global_summary" / tag / "global_summary_by_continent.png")

    df_line = pd.read_csv(DATA_DIR / "data_global_share_line.csv")
    pct_cols = [c for c in df_line.columns if c.endswith("_pct")]
    cont_names = sorted([c[:-4] for c in pct_cols], key=_continent_sort_key)
    colors2 = build_continent_colors(cont_names)
    for framed in (True, False):
        tag = "framed" if framed else "frameless"
        fig, ax = plt.subplots(figsize=(6, 4))
        for cont in cont_names:
            ax.plot(
                df_line[GLOBAL_LINE_COLS["year"]], df_line[f"{cont}_pct"],
                marker="o", ms=4, lw=1.5, color=colors2[cont], label=cont,
            )
        ax.set_xlabel("Year", fontsize=8)
        ax.set_ylabel("Share of global cities (%)", fontsize=8)
        ax.legend(loc="best", fontsize=6, frameon=False, ncol=2)
        style_axes(ax, framed=framed)
        save_fig(fig, OUT_DIR / "global_summary" / tag / "continent_share_trend.png")

    df_typ = pd.read_csv(DATA_DIR / "data_map_summary.csv")
    df_typ_p = (
        df_typ.pivot_table(
            index=MAP_SUMMARY_COLS["year"], columns=MAP_SUMMARY_COLS["typology"],
            values=MAP_SUMMARY_COLS["count"], aggfunc="sum",
        )
        .reindex(columns=TYPOLOGY_ORDER)
        .fillna(0)
    )
    df_typ_pct = df_typ_p.div(df_typ_p.sum(axis=1), axis=0) * 100
    for framed in (True, False):
        tag = "framed" if framed else "frameless"
        fig, ax = plt.subplots(figsize=(6, 4))
        for typ in TYPOLOGY_ORDER:
            ax.plot(
                df_typ_pct.index, df_typ_pct[typ], marker="o", ms=4, lw=1.5,
                color=TYPOLOGY_COLORS[typ], label=typ,
            )
        ax.set_xlabel("Year", fontsize=8)
        ax.set_ylabel("Global share (%)", fontsize=8)
        ax.legend(loc="best", fontsize=6, frameon=False)
        style_axes(ax, framed=framed)
        save_fig(fig, OUT_DIR / "global_summary" / tag / "global_typology_trend.png")


# ================================================================
# 5.
# ================================================================
def plot_map_with_pies(ax, world, df_map_year, df_donut_year, year, framed=True, map_style="grey"):

    style = MAP_STYLES[map_style]
    world.plot(
        ax=ax, color=style["facecolor"], edgecolor=style["edgecolor"],
        linewidth=style["linewidth"], zorder=1,
    )
    for typ in TYPOLOGY_ORDER:
        sub = df_map_year[df_map_year[MAP_COLS["typology"]] == typ]
        ax.scatter(
            sub[MAP_COLS["lon"]],
            sub[MAP_COLS["lat"]],
            s=3.5,
            color=TYPOLOGY_COLORS[typ],
            alpha=0.75,
            linewidths=0,
            zorder=2,
        )
    ax.set_xlim(-180, 180)
    ax.set_ylim(*MAP_YLIM)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    style_axes(ax, framed=framed)

    total_n = len(df_map_year)
    counts = df_map_year[MAP_COLS["typology"]].value_counts()
    handles = [
        mpatches.Patch(color=TYPOLOGY_COLORS[t], label=f"{t}   n={int(counts.get(t, 0))}")
        for t in TYPOLOGY_ORDER
    ]
    leg = ax.legend(
        handles=handles,
        loc="lower left",
        fontsize=5.5,
        frameon=True,
        title=f"{year}  total n={total_n}",
        title_fontsize=6.5,
        borderaxespad=0.4,
        handlelength=1.2,
        labelspacing=0.35,
    )
    leg.get_frame().set_alpha(0.85)
    leg.get_frame().set_edgecolor("black")
    leg.get_frame().set_linewidth(0.5)
    leg._legend_box.align = "left"

    continents_in_data = get_continents(df_donut_year, DONUT_COLS["continent"])
    for cont in continents_in_data:
        key = _continent_pos_key(cont)
        if key is None or key not in CONTINENT_PIE_POS:
            continue
        x, y = CONTINENT_PIE_POS[key]
        w, h = PIE_UNIFORM_SIZE
        axins = ax.inset_axes([x, y, w, h])
        axins.set_facecolor("none")
        _draw_one_donut(
            axins, df_donut_year, cont, framed=False,
            donut_width=PIE_DONUT_WIDTH,
            label_fontsize=PIE_LABEL_FONTSIZE,
            center_fontsize=PIE_CENTER_FONTSIZE,
            pctdistance=PIE_PCTDISTANCE,
            center_text_y=PIE_CENTER_TEXT_Y,
        )


def make_fig_2x2_map_pie_lat(world):
    print("\n[6/6] 生成 2x2 组合图（地图+饼图 + 纬度剖面, 2000 & 2020, 灰色/纯白 两套底图）...")

    map_data = {y: pd.read_csv(DATA_DIR / f"data_map_{y}.csv") for y in (2000, 2020)}
    donut_all = pd.read_csv(DATA_DIR / "data_donut_charts.csv")
    lat_all = pd.read_csv(DATA_DIR / "data_latitude_profile.csv")

    panel_labels = ["a", "b", "c", "d"]

    for framed in (True, False):
        tag = "framed" if framed else "frameless"

        for map_style in MAP_STYLES:

            fig = plt.figure(figsize=FIG2x2_FIGSIZE)
            gs = GridSpec(
                2, 2, figure=fig,
                width_ratios=FIG2x2_WIDTH_RATIOS, height_ratios=FIG2x2_HEIGHT_RATIOS,
                wspace=FIG2x2_WSPACE, hspace=FIG2x2_HSPACE,
                left=FIG2x2_LEFT, right=FIG2x2_RIGHT, top=FIG2x2_TOP, bottom=FIG2x2_BOTTOM,
            )

            axes_map = {}
            axes_lat = {}

            for row, year in enumerate((2000, 2020)):
                ax_map = fig.add_subplot(gs[row, 0])
                plot_map_with_pies(
                    ax_map, world, map_data[year],
                    donut_all[donut_all[DONUT_COLS["year"]] == year],
                    year, framed=framed, map_style=map_style,
                )

                ax_lat = fig.add_subplot(gs[row, 1])
                plot_latitude_profile(
                    ax_lat, lat_all[lat_all[LAT_COLS["year"]] == year],
                    framed=framed, show_legend=True,
                )

                axes_map[row] = ax_map
                axes_lat[row] = ax_lat

            fig.canvas.draw()
            pos_maps = {}
            for row in (0, 1):
                pos_map = axes_map[row].get_position()
                pos_lat = axes_lat[row].get_position()
                axes_lat[row].set_position([pos_lat.x0, pos_map.y0, pos_lat.width, pos_map.height])
                pos_maps[row] = pos_map

            current_gap = pos_maps[0].y0 - (pos_maps[1].y0 + pos_maps[1].height)
            shift = current_gap - FIG2x2_ROW_GAP
            if abs(shift) > 1e-9:
                for ax in (axes_map[1], axes_lat[1]):
                    p = ax.get_position()
                    ax.set_position([p.x0, p.y0 + shift, p.width, p.height])

            for row in (0, 1):
                ax_map = axes_map[row]
                ax_lat = axes_lat[row]
                ax_map.text(
                    PANEL_LABEL_OFFSET_X, PANEL_LABEL_OFFSET_Y, panel_labels[row * 2],
                    transform=ax_map.transAxes,
                    fontsize=PANEL_LABEL_FONTSIZE, fontweight="bold", va="bottom", ha="right",
                )
                ax_lat.text(
                    PANEL_LABEL_OFFSET_X, PANEL_LABEL_OFFSET_Y, panel_labels[row * 2 + 1],
                    transform=ax_lat.transAxes,
                    fontsize=PANEL_LABEL_FONTSIZE, fontweight="bold", va="bottom", ha="right",
                )

            out_path = OUT_DIR / "fig1_combined" / tag / map_style / "fig1_map_pie_lat_2x2.png"
            fig.savefig(out_path, dpi=DPI, transparent=True)
            plt.close(fig)
            print("  已保存:", out_path)


def main():
    ensure_dirs()
    world = load_world()
    make_maps(world)
    make_latitude_profiles()
    make_continent_bars()
    make_continent_pies()
    make_global_summary()
    make_fig_2x2_map_pie_lat(world)
    print("\n全部完成！输出目录：", OUT_DIR)


if __name__ == "__main__":
    # inspect_columns()
    main()