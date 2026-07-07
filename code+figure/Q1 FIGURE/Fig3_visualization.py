# -*- coding: utf-8 -*-
"""

"""

import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.gridspec as gridspec
import geopandas as gpd
from scipy import stats

# =====================================================================
# 1. CONFIG
# =====================================================================

DATA_DIR = Path(r"F:\Q1-data")
WORLD_SHP = Path(
    r"F:\全球数据集\world-map-with-correct-china-serbia"
    r"\word-map-with-correct-china-serbia.shp"
)
OUT_DIR = Path(r"F:\Q1-Fig2")

SUBDIRS = {
    "bubble": OUT_DIR / "01_bubble_map",
    "pyramid": OUT_DIR / "02_pyramid_bar",
    "coupling": OUT_DIR / "03_coupling_scatter",
    "coupling_alt": OUT_DIR / "03b_coupling_alt",
    "composite": OUT_DIR / "04_composite",
    "ridgeline": OUT_DIR / "05_ridgeline",
    "box_violin": OUT_DIR / "06_box_violin",
    "stacked_area": OUT_DIR / "07_stacked_area",
    "bump_chart": OUT_DIR / "08_bump_chart",
    "forest_plot": OUT_DIR / "09_forest_plot",
    "yearly_maps": OUT_DIR / "10_yearly_maps",
}
for p in SUBDIRS.values():
    p.mkdir(parents=True, exist_ok=True)

FILE_DELTA = DATA_DIR / "DeltaBubble_2000_2020.xlsx"
FILE_PYRAMID = DATA_DIR / "Pyramid_TopBottom_Cities.xlsx"
FILE_COUPLING = DATA_DIR / "Coupling_GII_LII_Yearly.xlsx"

COLS_DELTA = {
    "city": ["city", "City", "城市", "name", "region", "Region"],
    "lon": ["lon", "Lon", "longitude", "Longitude", "经度", "x"],
    "lat": ["lat", "Lat", "latitude", "Latitude", "纬度", "y"],
    "gii_delta": ["gii_delta", "GII_delta", "delta_gii", "delta_GII", "GII_Delta", "GII变化量", "d_GII"],
    "lii_delta": ["lii_delta", "LII_delta", "delta_lii", "delta_LII", "LII_Delta", "LII变化量", "d_LII"],
}

COLS_PYRAMID = {
    "year": ["year", "Year", "年份"],
    "city": ["city", "City", "城市", "name", "region", "Region"],
    "gii": ["GII", "gii", "GII_value"],
    "lii": ["LII", "lii", "LII_value"],
    "continent": ["continent", "Continent", "大洲"],
}

COLS_COUPLING = {
    "year": ["year", "Year", "年份"],
    "city": ["city", "City", "城市", "name", "region", "Region"],
    "continent": ["continent", "Continent", "大洲"],
    "gii": ["GII", "gii", "GII_value"],
    "lii": ["LII", "lii", "LII_value"],
    "lon": ["lon", "Lon", "longitude", "Longitude", "经度", "x"],
    "lat": ["lat", "Lat", "latitude", "Latitude", "纬度", "y"],
}

YEARS_5 = [2000, 2005, 2010, 2015, 2020]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "savefig.dpi": 300,
    "figure.dpi": 150,
})

LAND_COLOR = "white"
LAND_EDGE = "grey"
CMAP_GII = plt.cm.viridis
CMAP_LII = plt.cm.magma

MAP_XLIM = (-180, 180)
MAP_YLIM = (-60, 85)
MAP_ASPECT = (MAP_YLIM[1] - MAP_YLIM[0]) / (MAP_XLIM[1] - MAP_XLIM[0])

CONTINENT_COLORS = {
    "North America": mcolors.to_hex(CMAP_GII(0.15)),
    "Europe":        mcolors.to_hex(CMAP_GII(0.42)),
    "Oceania":       mcolors.to_hex(CMAP_GII(0.68)),
    "Africa":        mcolors.to_hex(CMAP_LII(0.35)),
    "South America": mcolors.to_hex(CMAP_LII(0.60)),
    "Asia":          mcolors.to_hex(CMAP_LII(0.85)),
}
CONTINENT_ORDER = list(CONTINENT_COLORS.keys())

COLOR_LII_DOMINANT = "#DC0000"
COLOR_GII_DOMINANT = "#3C5488"

COLOR_DELTA_POS = COLOR_LII_DOMINANT
COLOR_DELTA_NEG = COLOR_GII_DOMINANT

TOPJOURNAL_YEAR_COLORS = ["#0072B5", "#BC3C29", "#E18727", "#20854E", "#7876B1"]

CONTINENT_ALIAS_MAP = {
    "africa": "Africa",
    "asia": "Asia",
    "europe": "Europe",
    "north america": "North America",
    "n america": "North America",
    "n. america": "North America",
    "northern america": "North America",
    "south america": "South America",
    "s america": "South America",
    "s. america": "South America",
    "oceania": "Oceania",
    "australia": "Oceania",
    "australia and oceania": "Oceania",
}


def normalize_continent(raw_value) -> str:
    s = str(raw_value).strip()
    s_key = " ".join(s.lower().replace(".", "").replace("_", " ").replace("-", " ").split())
    return CONTINENT_ALIAS_MAP.get(s_key, s)



def resolve_col(df: pd.DataFrame, candidates: list, required_name: str, optional: bool = False):
    for c in candidates:
        if c in df.columns:
            return c
    if optional:
        return None
    raise KeyError(
        f"[列名匹配失败] 需要字段 '{required_name}', 但在候选 {candidates} 中均未找到。\n"
        f"该文件实际列名为: {list(df.columns)}\n"
        f"请在脚本顶部 CONFIG 的对应字典中加入正确列名。"
    )


def resolve_all(df: pd.DataFrame, col_map: dict, optional_keys: set = frozenset()) -> dict:
    return {k: resolve_col(df, v, k, optional=(k in optional_keys)) for k, v in col_map.items()}


def load_world() -> gpd.GeoDataFrame:
    world = gpd.read_file(WORLD_SHP)
    if world.crs is not None and world.crs.to_epsg() != 4326:
        world = world.to_crs(epsg=4326)
    return world


WORLD = None


def get_world():
    global WORLD
    if WORLD is None:
        WORLD = load_world()
    return WORLD


def style_axis(ax, frame: bool, is_map: bool = True):
    if is_map:
        ax.set_xticks([])
        ax.set_yticks([])
    if frame:
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_edgecolor("black")
            s.set_linewidth(0.9)
    else:
        for s in ax.spines.values():
            s.set_visible(False)
    ax.set_facecolor("none")


def panel_title(ax, letter, text, fontsize=10, loc="center", letter_x=-0.05):
    """
    """
    if letter:
        ax.text(
            letter_x, 1.03, rf"$\mathbf{{{letter}}}$",
            transform=ax.transAxes, fontsize=fontsize + 1,
            ha="left", va="bottom", zorder=10,
        )
    ax.set_title(text, fontsize=fontsize, pad=6, loc=loc)


def save_fig(fig, subfolder: str, name: str, frame_tag: str):
    out_path = SUBDIRS[subfolder] / f"{name}_{frame_tag}.png"
    fig.savefig(out_path, transparent=True, bbox_inches="tight", pad_inches=0.05)
    print(f"[saved] {out_path}")


def plot_basemap(ax):
    world = get_world()
    world.plot(ax=ax, color=LAND_COLOR, edgecolor=LAND_EDGE, linewidth=0.4, zorder=0)
    ax.set_xlim(*MAP_XLIM)
    ax.set_ylim(*MAP_YLIM)
    ax.set_box_aspect(MAP_ASPECT)


def map_figsize(ncols, panel_w=6.5, extra_h=1.6):
    h = panel_w * MAP_ASPECT + extra_h
    w = panel_w * ncols
    return (w, h)

def bubble_size(abs_delta, s_min=2, s_max=55, gamma=0.6):
    denom = np.nanmax(abs_delta) + 1e-12
    return s_min + (s_max - s_min) * (abs_delta / denom) ** gamma


def add_size_legend(ax, abs_delta, s_min=2, s_max=55, gamma=0.6, loc_xy=(0.02, 0.06)):
    q_vals = np.nanpercentile(abs_delta, [30, 65, 100])
    q_sizes = bubble_size(q_vals, s_min, s_max, gamma)
    x0, y0 = loc_xy
    dy = 0.045
    for i, (val, sz) in enumerate(zip(q_vals, q_sizes)):
        yy = y0 + i * dy
        ax.scatter([x0], [yy], s=sz, transform=ax.transAxes, color="none",
                   edgecolors="#555555", linewidths=0.7, clip_on=False, zorder=5)
        ax.text(x0 + 0.035, yy, f"|Δ| = {val:.3f}", transform=ax.transAxes,
                fontsize=6.5, va="center", ha="left")

def load_delta_data():
    df = pd.read_excel(FILE_DELTA)
    cm = resolve_all(df, COLS_DELTA)
    return df, cm


def make_bubble_panel(ax, lon, lat, delta, vmax, cmap, title, letter=None):
    plot_basemap(ax)
    abs_delta = np.abs(delta)
    size = bubble_size(abs_delta)
    sc = ax.scatter(
        lon, lat, c=delta, s=size, cmap=cmap,
        vmin=-vmax, vmax=vmax, alpha=0.55,
        edgecolors="none", linewidths=0, zorder=2,
    )
    panel_title(ax, letter, title, letter_x=-0.02)
    add_size_legend(ax, abs_delta)
    return sc


def figure1_bubble_delta():
    df, cm = load_delta_data()
    lon = df[cm["lon"]].to_numpy()
    lat = df[cm["lat"]].to_numpy()
    gii_d = df[cm["gii_delta"]].to_numpy()
    lii_d = df[cm["lii_delta"]].to_numpy()
    vmax = np.nanmax(np.abs(np.concatenate([gii_d, lii_d])))

    for frame in (True, False):
        ftag = "framed" if frame else "frameless"

        fig, axes = plt.subplots(1, 2, figsize=map_figsize(2), constrained_layout=True)
        sc1 = make_bubble_panel(axes[0], lon, lat, gii_d, vmax, CMAP_GII, "ΔGII (2020 - 2000)", "a")
        sc2 = make_bubble_panel(axes[1], lon, lat, lii_d, vmax, CMAP_LII, "ΔLII (2020 - 2000)", "b")
        for ax in axes:
            style_axis(ax, frame, is_map=True)
        cax1 = axes[0].inset_axes([0.15, -0.09, 0.7, 0.03])
        cax2 = axes[1].inset_axes([0.15, -0.09, 0.7, 0.03])
        fig.colorbar(sc1, cax=cax1, orientation="horizontal")
        fig.colorbar(sc2, cax=cax2, orientation="horizontal")
        save_fig(fig, "bubble", "Fig1_bubble_combined", ftag)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=map_figsize(1), constrained_layout=True)
        sc = make_bubble_panel(ax, lon, lat, gii_d, vmax, CMAP_GII, "ΔGII (2020 - 2000)")
        style_axis(ax, frame, is_map=True)
        cax = ax.inset_axes([0.25, -0.10, 0.5, 0.032])
        fig.colorbar(sc, cax=cax, orientation="horizontal")
        save_fig(fig, "bubble", "Fig1_bubble_GII", ftag)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=map_figsize(1), constrained_layout=True)
        sc = make_bubble_panel(ax, lon, lat, lii_d, vmax, CMAP_LII, "ΔLII (2020 - 2000)")
        style_axis(ax, frame, is_map=True)
        cax = ax.inset_axes([0.25, -0.10, 0.5, 0.032])
        fig.colorbar(sc, cax=cax, orientation="horizontal")
        save_fig(fig, "bubble", "Fig1_bubble_LII", ftag)
        plt.close(fig)


def load_pyramid_data():
    df_raw = pd.read_excel(FILE_PYRAMID)
    print(f"[诊断] {FILE_PYRAMID.name} 实际列名: {list(df_raw.columns)}")
    cm = resolve_all(df_raw, COLS_PYRAMID, optional_keys={"continent"})
    df = df_raw.rename(columns={v: k for k, v in cm.items() if v is not None})
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["delta"] = df["lii"] - df["gii"]
    if "continent" in df.columns:
        df["continent"] = df["continent"].apply(normalize_continent)
    return df


def make_pyramid_panel(ax, sub, year, n_top=8, letter=None, letter_x=-0.05, step=0.78, height=0.60):
    """
    """
    d = sub.dropna(subset=["gii", "lii"]).copy()
    d["delta"] = d["lii"] - d["gii"]
    top = d.sort_values("delta", ascending=False).head(n_top).reset_index(drop=True)   # LII 主导
    bot = d.sort_values("delta", ascending=True).head(n_top).reset_index(drop=True)    # GII 主导

    n = max(len(top), len(bot))
    if n == 0:
        ax.axis("off")
        return
    y = np.arange(n)[::-1] * step

    if len(top):
        ax.barh(y[:len(top)], top["delta"], color=COLOR_LII_DOMINANT, height=height, zorder=3, alpha=0.92)
        for yy, v, name in zip(y[:len(top)], top["delta"], top["city"]):
            ax.text(v + 0.002, yy, f"{name}  {v:+.3f}", va="center", ha="left", fontsize=8)
    if len(bot):
        ax.barh(y[:len(bot)], bot["delta"], color=COLOR_GII_DOMINANT, height=height, zorder=3, alpha=0.92)
        for yy, v, name in zip(y[:len(bot)], bot["delta"], bot["city"]):
            ax.text(v - 0.002, yy, f"{name}  {v:+.3f}", va="center", ha="right", fontsize=8)

    ax.axvline(0, color="#666666", linewidth=0.7, zorder=4)
    xmax = max(
        top["delta"].abs().max() if len(top) else 0,
        bot["delta"].abs().max() if len(bot) else 0,
    ) * 1.9 + 1e-6
    ax.set_xlim(-xmax, xmax)
    ax.set_ylim(-step, n * step)
    ax.set_yticks([])

    ax.text(0.02, 1.0, "GII dominant", transform=ax.transAxes, fontsize=8,
            color=COLOR_GII_DOMINANT, ha="left", va="bottom", fontweight="bold")
    ax.text(0.98, 1.0, "LII dominant", transform=ax.transAxes, fontsize=8,
            color=COLOR_LII_DOMINANT, ha="right", va="bottom", fontweight="bold")

    panel_title(ax, letter, f"{int(year)}", fontsize=9, letter_x=letter_x)
    ax.set_xlabel(r"$\Delta$ = LII $-$ GII")


def make_pyramid_multiyear_panel(ax, df, n_top=5, letter="h", letter_x=-0.05, step=0.55, height=0.40):
    """
    """
    n_year = len(YEARS_5)
    gap = 0.55 * step
    y_cursor = 0.0
    xmax = 1e-6
    year_segments = []

    for yi, yr in enumerate(YEARS_5):
        dsub = df[df["year"] == yr].dropna(subset=["gii", "lii"]).copy()
        if dsub.empty:
            continue
        dsub["delta"] = dsub["lii"] - dsub["gii"]
        top_lii = dsub.sort_values("delta", ascending=False).head(n_top).reset_index(drop=True)
        top_gii = dsub.sort_values("delta", ascending=True).head(n_top).reset_index(drop=True)
        n_rows = max(len(top_lii), len(top_gii))
        if n_rows == 0:
            continue
        year_color = TOPJOURNAL_YEAR_COLORS[yi % len(TOPJOURNAL_YEAR_COLORS)]
        y0 = y_cursor
        yy = y0 + np.arange(n_rows)[::-1] * step

        if len(top_lii):
            ax.barh(yy[:len(top_lii)], top_lii["delta"], color=year_color,
                    height=height, zorder=3, alpha=0.92)
            for yv, v, name in zip(yy[:len(top_lii)], top_lii["delta"], top_lii["city"]):
                ax.text(v + 0.002, yv, f"{name}  {v:+.3f}", va="center", ha="left", fontsize=7.5)
        if len(top_gii):
            ax.barh(yy[:len(top_gii)], top_gii["delta"], color=year_color,
                    height=height, zorder=3, alpha=0.92)
            for yv, v, name in zip(yy[:len(top_gii)], top_gii["delta"], top_gii["city"]):
                ax.text(v - 0.002, yv, f"{name}  {v:+.3f}", va="center", ha="right", fontsize=7.5)

        xmax = max(xmax, top_lii["delta"].abs().max() if len(top_lii) else 0,
                   top_gii["delta"].abs().max() if len(top_gii) else 0)
        seg_top = y0 + (n_rows - 1) * step
        seg_mid = (y0 + seg_top) / 2
        year_segments.append((y0 - step / 2, seg_top + step / 2, seg_mid, yr, year_color))
        y_cursor = seg_top + step + gap

    if not year_segments:
        ax.axis("off")
        return

    ax.axvline(0, color="#666666", linewidth=0.7, zorder=4)
    ax.set_xlim(-xmax * 1.55, xmax * 1.55)
    ax.set_ylim(year_segments[0][0] - 0.2, year_segments[-1][1] + 0.2)
    ax.set_yticks([])

    for (y_lo, y_hi, y_mid, yr, year_color) in year_segments[:-1]:
        ax.axhline(y_hi + gap / 2, color="#D5D5D5", linewidth=0.6, zorder=1)
    for (y_lo, y_hi, y_mid, yr, year_color) in year_segments:
        ax.text(-xmax * 1.48, y_mid, str(int(yr)), fontsize=9.5, fontweight="bold",
                color=year_color, va="center", ha="left")

    ax.text(0.02, 1.0, "GII dominant", transform=ax.transAxes, fontsize=8,
            color="#555555", ha="left", va="bottom", fontweight="bold")
    ax.text(0.98, 1.0, "LII dominant", transform=ax.transAxes, fontsize=8,
            color="#555555", ha="right", va="bottom", fontweight="bold")

    panel_title(ax, letter, "Top-5 Cities by Year (color = year, each year shown independently)",
                fontsize=9, letter_x=letter_x)
    ax.set_xlabel(r"$\Delta$ = LII $-$ GII")


def figure2_pyramid_cities():
    df = load_pyramid_data()
    letters = ["c", "d", "e", "f", "g"]

    for frame in (True, False):
        ftag = "framed" if frame else "frameless"

        fig, axes = plt.subplots(1, 5, figsize=(19, 4.6), constrained_layout=True)
        for i, yr in enumerate(YEARS_5):
            sub = df[df["year"] == yr]
            if sub.empty:
                axes[i].axis("off")
                continue
            make_pyramid_panel(axes[i], sub, yr, letter=letters[i])
            style_axis(axes[i], frame, is_map=False)
        save_fig(fig, "pyramid", "Fig2_pyramid_combined", ftag)
        plt.close(fig)

        for yr in YEARS_5:
            sub = df[df["year"] == yr]
            if sub.empty:
                continue
            fig, ax = plt.subplots(figsize=(4.6, 4.6), constrained_layout=True)
            make_pyramid_panel(ax, sub, yr)
            style_axis(ax, frame, is_map=False)
            save_fig(fig, "pyramid", f"Fig2_pyramid_{int(yr)}", ftag)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.2, 11), constrained_layout=True)
        make_pyramid_multiyear_panel(ax, df, n_top=5)
        style_axis(ax, frame, is_map=False)
        save_fig(fig, "pyramid", "Fig2_pyramid_multiyear_overlay", ftag)
        plt.close(fig)

        for yr in YEARS_5:
            sub = df[df["year"] == yr]
            if sub.empty:
                continue

    figure2c_pyramid_long_charts()


def make_pyramid_long_year_segment(ax, sub_year, year, direction, n_top, color):
    """

    """
    d = sub_year.dropna(subset=["gii", "lii"]).copy()
    d["delta"] = d["lii"] - d["gii"]
    if direction == "lii":
        top = d.sort_values("delta", ascending=False).head(n_top).reset_index(drop=True)
        top["delta"] = top["delta"].abs()
        sign = 1
    else:
        top = d.sort_values("delta", ascending=True).head(n_top).reset_index(drop=True)
        top["delta"] = top["delta"].abs()
        sign = -1

    n = len(top)
    if n == 0:
        ax.axis("off")
        return
    step, height = 0.78, 0.60
    y = np.arange(n)[::-1] * step
    bar_vals = sign * top["delta"]
    ax.barh(y, bar_vals, color=color, height=height, zorder=3, alpha=0.92)
    xmax = top["delta"].max() * 1.35 + 1e-9
    ha = "left" if sign > 0 else "right"
    label_offset = xmax * 0.015 * sign
    for yy, v, name in zip(y, bar_vals, top["city"]):
        ax.text(v + label_offset, yy, f"{name}  {abs(v):.3f}", va="center", ha=ha, fontsize=8)
    if sign > 0:
        ax.set_xlim(0, xmax)
    else:
        ax.set_xlim(-xmax, 0)
    ax.set_ylim(-step, n * step)
    ax.set_yticks([])
    ax.set_title(f"{int(year)}", loc="left", fontsize=10, fontweight="bold", color=color, pad=6)


def figure2c_pyramid_long_charts(n_top=10):
    """
    """
    df = load_pyramid_data()
    directions = [
        ("lii", "LII_dominant", "LII-Dominant Cities"),
        ("gii", "GII_dominant", "GII-Dominant Cities"),
    ]
    for direction, tag, label in directions:
        for frame in (True, False):
            ftag = "framed" if frame else "frameless"
            fig, axes = plt.subplots(len(YEARS_5), 1, figsize=(6.5, 2.6 * len(YEARS_5)),
                                      constrained_layout=True)
            for i, yr in enumerate(YEARS_5):
                sub = df[df["year"] == yr]
                color = TOPJOURNAL_YEAR_COLORS[i % len(TOPJOURNAL_YEAR_COLORS)]
                make_pyramid_long_year_segment(axes[i], sub, yr, direction, n_top, color)
                style_axis(axes[i], frame, is_map=False)
            axes[-1].set_xlabel(r"$|\Delta|$ = $|$LII $-$ GII$|$")
            save_fig(fig, "pyramid", f"Fig2_pyramid_long_{tag}", ftag)
            plt.close(fig)


def load_coupling_data():
    df = pd.read_excel(FILE_COUPLING)
    cm = resolve_all(df, COLS_COUPLING, optional_keys={"continent", "lon", "lat"})
    df = df.rename(columns={v: k for k, v in cm.items() if v is not None})
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    if "continent" not in df.columns:
        df["continent"] = "Other"
    else:
        df["continent"] = df["continent"].apply(normalize_continent)
    return df


def make_coupling_panel(ax, sub, year, letter=None, letter_x=-0.05):
    gii = sub["gii"].to_numpy(dtype=float)
    lii = sub["lii"].to_numpy(dtype=float)
    mask = np.isfinite(gii) & np.isfinite(lii)
    gii, lii = gii[mask], lii[mask]
    cont = sub["continent"].to_numpy()[mask]

    known_mask = np.isin(cont, CONTINENT_ORDER)
    gii, lii, cont = gii[known_mask], lii[known_mask], cont[known_mask]

    lo = min(np.nanmin(gii), np.nanmin(lii)) * 0.95
    hi = max(np.nanmax(gii), np.nanmax(lii)) * 1.05

    try:
        xy = np.vstack([gii, lii])
        kde = stats.gaussian_kde(xy)
        gx, gy = np.mgrid[lo:hi:80j, lo:hi:80j]
        gpos = np.vstack([gx.ravel(), gy.ravel()])
        dens = np.reshape(kde(gpos), gx.shape)
        ax.contour(gx, gy, dens, levels=5, colors="#8A8A8A", linewidths=0.5, alpha=0.7, zorder=1)
    except Exception as e:
        print(f"[KDE跳过 {year}] {e}")

    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#444444", linewidth=0.8, zorder=2)

    for c in CONTINENT_ORDER:
        m = cont == c
        if m.sum() == 0:
            continue
        ax.scatter(gii[m], lii[m], s=10, color=CONTINENT_COLORS[c], alpha=0.75,
                   edgecolors="none", zorder=3, label=c)

    if len(gii) > 2:
        r, p = stats.pearsonr(gii, lii)
        p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        ax.text(0.04, 0.94, f"r = {r:.2f}\n{p_text}", transform=ax.transAxes,
                fontsize=7.5, va="top", ha="left")

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    panel_title(ax, letter, f"{int(year)}", fontsize=9, letter_x=letter_x)
    ax.set_xlabel("GII")
    ax.set_ylabel("LII")


def make_coupling_trajectory_panel(ax, df, letter="n", letter_x=-0.05):
    """
    """
    means = (df[df["year"].isin(YEARS_5)]
             .groupby(["year", "continent"])[["gii", "lii"]].mean().reset_index())
    means = means[means["continent"].isin(CONTINENT_ORDER)]
    if means.empty:
        ax.axis("off")
        return

    lo = means[["gii", "lii"]].min().min() * 0.9
    hi = means[["gii", "lii"]].max().max() * 1.1
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#444444", linewidth=0.8, zorder=1)

    for c in CONTINENT_ORDER:
        sub = means[means["continent"] == c].sort_values("year")
        if len(sub) < 2:
            continue
        ax.plot(sub["gii"], sub["lii"], color=CONTINENT_COLORS[c], linewidth=1.6, alpha=0.85, zorder=2)
        ax.scatter(sub["gii"].iloc[0], sub["lii"].iloc[0], s=42, facecolor="white",
                   edgecolor=CONTINENT_COLORS[c], linewidth=1.3, zorder=3)
        ax.annotate(
            "", xy=(sub["gii"].iloc[-1], sub["lii"].iloc[-1]),
            xytext=(sub["gii"].iloc[-2], sub["lii"].iloc[-2]),
            arrowprops=dict(arrowstyle="-|>", color=CONTINENT_COLORS[c], lw=1.6), zorder=3,
        )
        ax.text(sub["gii"].iloc[-1], sub["lii"].iloc[-1], f"  {c}", fontsize=6.5,
                color=CONTINENT_COLORS[c], va="center", ha="left", fontweight="bold")

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("GII")
    ax.set_ylabel("LII")
    panel_title(ax, letter, f"{YEARS_5[0]}–{YEARS_5[-1]} Continental Trajectory", fontsize=9, letter_x=letter_x)


def make_trajectory_slopegraph_panel(ax, df, letter=None, letter_x=-0.05):
    """
    """
    means = (df[df["year"].isin(YEARS_5)]
             .groupby(["year", "continent"])[["gii", "lii"]].mean().reset_index())
    means["delta"] = means["lii"] - means["gii"]
    means = means[means["continent"].isin(CONTINENT_ORDER)]
    if means.empty:
        ax.axis("off")
        return

    x = np.arange(len(YEARS_5))
    for c in CONTINENT_ORDER:
        sub = means[means["continent"] == c].set_index("year").reindex(YEARS_5)
        ax.plot(x, sub["delta"], color=CONTINENT_COLORS[c], linewidth=1.8,
                marker="o", markersize=4, zorder=3)
        ax.text(x[-1] + 0.08, sub["delta"].iloc[-1], c, color=CONTINENT_COLORS[c],
                fontsize=8, fontweight="bold", va="center", ha="left")

    ax.axhline(0, color="#888888", linewidth=0.7, linestyle="--", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in YEARS_5])
    ax.set_xlim(-0.3, len(YEARS_5) - 0.3 + 1.3)
    ax.set_ylabel(r"$\Delta$ = LII $-$ GII (continental mean)")
    panel_title(ax, letter, "Continental Δ Trend, 2000–2020 (Slopegraph)", fontsize=9, letter_x=letter_x)


def make_trajectory_smallmultiples_panel(fig, gs_cell, df):
    """
    """
    means = (df[df["year"].isin(YEARS_5)]
             .groupby(["year", "continent"])[["gii", "lii"]].mean().reset_index())
    means = means[means["continent"].isin(CONTINENT_ORDER)]
    inner = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_cell, wspace=0.22, hspace=0.30)
    for i, c in enumerate(CONTINENT_ORDER):
        ax = fig.add_subplot(inner[i // 3, i % 3])
        sub = means[means["continent"] == c].set_index("year").reindex(YEARS_5)
        ax.plot(YEARS_5, sub["gii"], color=mcolors.to_hex(CMAP_GII(0.4)),
                marker="o", markersize=3, linewidth=1.4, label="GII")
        ax.plot(YEARS_5, sub["lii"], color=mcolors.to_hex(CMAP_LII(0.55)),
                marker="s", markersize=3, linewidth=1.4, label="LII")
        ax.set_title(c, fontsize=8, fontweight="bold", color=CONTINENT_COLORS[c])
        ax.tick_params(labelsize=6)
        if i == 0:
            ax.legend(fontsize=6, frameon=False, loc="best")
    return fig


def make_trajectory_dumbbell_panel(ax, df, letter=None, letter_x=-0.05):
    """
    """
    means = (df[df["year"].isin([YEARS_5[0], YEARS_5[-1]])]
             .groupby(["year", "continent"])[["gii", "lii"]].mean().reset_index())
    means["delta"] = means["lii"] - means["gii"]
    means = means[means["continent"].isin(CONTINENT_ORDER)]
    if means.empty:
        ax.axis("off")
        return

    piv = means.pivot(index="continent", columns="year", values="delta").reindex(CONTINENT_ORDER)
    piv = piv.dropna(how="all")
    y = np.arange(len(piv))[::-1]

    for yi, cont in zip(y, piv.index):
        v0, v1 = piv.loc[cont, YEARS_5[0]], piv.loc[cont, YEARS_5[-1]]
        color = CONTINENT_COLORS[cont]
        ax.plot([v0, v1], [yi, yi], color=color, linewidth=2.2, alpha=0.75, zorder=2)
        ax.scatter([v0], [yi], s=55, facecolor="white", edgecolor=color, linewidth=1.6, zorder=3)
        ax.scatter([v1], [yi], s=55, facecolor=color, edgecolor=color, linewidth=1.2, zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(piv.index, fontsize=8.5)
    ax.axvline(0, color="#888888", linewidth=0.7, linestyle="--", zorder=1)
    ax.set_xlabel(r"$\Delta$ = LII $-$ GII (continental mean)")
    ax.scatter([], [], s=55, facecolor="white", edgecolor="#555555", linewidth=1.6, label=f"{YEARS_5[0]}")
    ax.scatter([], [], s=55, facecolor="#555555", edgecolor="#555555", linewidth=1.2, label=f"{YEARS_5[-1]}")
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    panel_title(ax, letter, f"{YEARS_5[0]}–{YEARS_5[-1]} Continental Change (Dumbbell)", fontsize=9, letter_x=letter_x)


def figure3c_coupling_trajectory_alt():
    """
    """
    df = load_coupling_data()
    for frame in (True, False):
        ftag = "framed" if frame else "frameless"

        fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
        make_trajectory_slopegraph_panel(ax, df)
        style_axis(ax, frame, is_map=False)
        save_fig(fig, "coupling", "Fig3_trajectory_styleA_slopegraph", ftag)
        plt.close(fig)

        fig = plt.figure(figsize=(8.5, 6))
        gs_full = gridspec.GridSpec(1, 1, figure=fig)
        make_trajectory_smallmultiples_panel(fig, gs_full[0, 0], df)
        fig.suptitle("Continental GII & LII Trends, 2000–2020 (Small Multiples)", fontsize=11, y=0.99)
        fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.08)
        save_fig(fig, "coupling", "Fig3_trajectory_styleB_smallmultiples", ftag)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
        make_trajectory_dumbbell_panel(ax, df)
        style_axis(ax, frame, is_map=False)
        save_fig(fig, "coupling", "Fig3_trajectory_styleC_dumbbell", ftag)
        plt.close(fig)


def figure3_coupling():
    df = load_coupling_data()
    letters = ["i", "j", "k", "l", "m"]

    for frame in (True, False):
        ftag = "framed" if frame else "frameless"

        fig, axes = plt.subplots(1, 5, figsize=(19, 4.4), constrained_layout=True)
        for i, yr in enumerate(YEARS_5):
            sub = df[df["year"] == yr]
            if sub.empty:
                axes[i].axis("off")
                continue
            make_coupling_panel(axes[i], sub, yr, letter=letters[i])
            style_axis(axes[i], frame, is_map=False)
        handles, labels_ = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels_, loc="lower center", ncol=len(labels_),
                   bbox_to_anchor=(0.5, -0.06), frameon=False)
        save_fig(fig, "coupling", "Fig3_coupling_combined", ftag)
        plt.close(fig)

        for yr in YEARS_5:
            sub = df[df["year"] == yr]
            if sub.empty:
                continue
            fig, ax = plt.subplots(figsize=(4.6, 4.6), constrained_layout=True)
            make_coupling_panel(ax, sub, yr)
            style_axis(ax, frame, is_map=False)
            ax.legend(loc="lower right", fontsize=6, frameon=False)
            save_fig(fig, "coupling", f"Fig3_coupling_{int(yr)}", ftag)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(6.4, 6.4), constrained_layout=True)
        make_coupling_trajectory_panel(ax, df)
        style_axis(ax, frame, is_map=False)
        save_fig(fig, "coupling", "Fig3_coupling_trajectory_2000_2020", ftag)
        plt.close(fig)

def make_coupling_hexbin_panel(ax, sub, year, letter=None, letter_x=-0.05):
    gii = sub["gii"].to_numpy(dtype=float)
    lii = sub["lii"].to_numpy(dtype=float)
    mask = np.isfinite(gii) & np.isfinite(lii)
    gii, lii = gii[mask], lii[mask]
    if len(gii) < 5:
        ax.axis("off")
        return
    lo = min(gii.min(), lii.min()) * 0.95
    hi = max(gii.max(), lii.max()) * 1.05
    hb = ax.hexbin(gii, lii, gridsize=26, cmap=CMAP_GII, mincnt=1,
                    extent=(lo, hi, lo, hi), linewidths=0.1)
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="white", linewidth=0.9, alpha=0.85, zorder=3)
    plt.colorbar(hb, ax=ax, fraction=0.046, pad=0.03, label="City count")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("GII")
    ax.set_ylabel("LII")
    panel_title(ax, letter, f"{int(year)} (Hexbin Density)", fontsize=9, letter_x=letter_x)


def make_coupling_joint_panel(fig, gs_cell, sub, year):
    inner = gridspec.GridSpecFromSubplotSpec(4, 4, subplot_spec=gs_cell, wspace=0.05, hspace=0.05)
    ax_main = fig.add_subplot(inner[1:, :3])
    ax_top = fig.add_subplot(inner[0, :3], sharex=ax_main)
    ax_right = fig.add_subplot(inner[1:, 3], sharey=ax_main)

    gii = sub["gii"].to_numpy(dtype=float)
    lii = sub["lii"].to_numpy(dtype=float)
    mask = np.isfinite(gii) & np.isfinite(lii)
    gii, lii = gii[mask], lii[mask]
    cont = sub["continent"].to_numpy()[mask]
    known = np.isin(cont, CONTINENT_ORDER)
    gii, lii, cont = gii[known], lii[known], cont[known]

    for c in CONTINENT_ORDER:
        m = cont == c
        if m.sum() == 0:
            continue
        ax_main.scatter(gii[m], lii[m], s=8, color=CONTINENT_COLORS[c], alpha=0.7, edgecolors="none")

    if len(gii):
        lo = min(gii.min(), lii.min()) * 0.95
        hi = max(gii.max(), lii.max()) * 1.05
        ax_main.plot([lo, hi], [lo, hi], linestyle="--", color="#444444", linewidth=0.8)
        ax_main.set_xlim(lo, hi)
        ax_main.set_ylim(lo, hi)
    ax_main.set_xlabel("GII")
    ax_main.set_ylabel("LII")

    ax_top.hist(gii, bins=25, color=mcolors.to_hex(CMAP_GII(0.4)), alpha=0.85)
    ax_right.hist(lii, bins=25, orientation="horizontal", color=mcolors.to_hex(CMAP_LII(0.55)), alpha=0.85)
    for a in (ax_top, ax_right):
        a.axis("off")
    ax_main.set_title(f"{int(year)} (Joint Distribution)", fontsize=9, pad=28)
    return ax_main


def figure3b_coupling_alt_styles():
    df = load_coupling_data()
    for frame in (True, False):
        ftag = "framed" if frame else "frameless"

        fig, axes = plt.subplots(1, 5, figsize=(19, 4.6), constrained_layout=True)
        letters = ["i", "j", "k", "l", "m"]
        for i, yr in enumerate(YEARS_5):
            sub = df[df["year"] == yr]
            if sub.empty:
                axes[i].axis("off")
                continue
            make_coupling_hexbin_panel(axes[i], sub, yr, letter=letters[i])
            style_axis(axes[i], frame, is_map=False)
        save_fig(fig, "coupling_alt", "Fig3alt_hexbin_combined", ftag)
        plt.close(fig)

        for yr in YEARS_5:
            sub = df[df["year"] == yr]
            if sub.empty:
                continue
            fig = plt.figure(figsize=(5, 5))
            gs_full = gridspec.GridSpec(1, 1, figure=fig)
            make_coupling_joint_panel(fig, gs_full[0, 0], sub, yr)
            save_fig(fig, "coupling_alt", f"Fig3alt_joint_{int(yr)}", ftag)
            plt.close(fig)

def compute_regression_band(x, y, n_grid=100, ci=0.95):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    slope, intercept, r, p, se = stats.linregress(x, y)
    xs = np.linspace(x.min(), x.max(), n_grid)
    y_pred = intercept + slope * xs
    resid = y - (intercept + slope * x)
    dof = max(n - 2, 1)
    s_err = np.sqrt(np.sum(resid ** 2) / dof)
    mean_x = x.mean()
    ss_x = np.sum((x - mean_x) ** 2) + 1e-12
    se_fit = s_err * np.sqrt(1.0 / n + (xs - mean_x) ** 2 / ss_x)
    t_val = stats.t.ppf(0.5 + ci / 2, dof)
    band = t_val * se_fit
    return xs, y_pred, y_pred - band, y_pred + band, r, p


def make_coupling_regression_panel(ax, sub, year, letter=None, letter_x=-0.05):
    gii = sub["gii"].to_numpy(dtype=float)
    lii = sub["lii"].to_numpy(dtype=float)
    mask = np.isfinite(gii) & np.isfinite(lii)
    gii, lii = gii[mask], lii[mask]
    cont = sub["continent"].to_numpy()[mask]
    known_mask = np.isin(cont, CONTINENT_ORDER)
    gii, lii, cont = gii[known_mask], lii[known_mask], cont[known_mask]
    if len(gii) < 3:
        ax.axis("off")
        return

    lo = min(gii.min(), lii.min()) * 0.95
    hi = max(gii.max(), lii.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#AAAAAA", linewidth=0.8, zorder=1)

    xs, y_pred, y_lo, y_hi, r, p = compute_regression_band(gii, lii)
    ax.fill_between(xs, y_lo, y_hi, color="#4C72B0", alpha=0.18, zorder=2, linewidth=0)
    ax.plot(xs, y_pred, color="#4C72B0", linewidth=1.6, zorder=3)

    for c in CONTINENT_ORDER:
        m = cont == c
        if m.sum() == 0:
            continue
        ax.scatter(gii[m], lii[m], s=10, color=CONTINENT_COLORS[c], alpha=0.8,
                   edgecolors="none", zorder=4, label=c)

    p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    ax.text(0.04, 0.94, f"r = {r:.2f}\n{p_text}", transform=ax.transAxes,
            fontsize=7.5, va="top", ha="left")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    panel_title(ax, letter, f"{int(year)} (Regression Fit)", fontsize=9, letter_x=letter_x)
    ax.set_xlabel("GII")
    ax.set_ylabel("LII")


def make_coupling_overlay_by_year_panel(ax, df):
    sub = df.dropna(subset=["gii", "lii"])
    lo = min(sub["gii"].min(), sub["lii"].min()) * 0.95
    hi = max(sub["gii"].max(), sub["lii"].max()) * 1.05
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#AAAAAA", linewidth=0.8, zorder=1)

    r_lines = []
    for i, yr in enumerate(YEARS_5):
        d = sub[sub["year"] == yr]
        gii = d["gii"].to_numpy(dtype=float)
        lii = d["lii"].to_numpy(dtype=float)
        if len(gii) < 3:
            continue
        frac = i / (len(YEARS_5) - 1)
        color = plt.cm.plasma(0.12 + 0.76 * frac)
        ax.scatter(gii, lii, s=9, color=color, alpha=0.65, edgecolors="none", zorder=3)
        r, p = stats.pearsonr(gii, lii)
        r_lines.append(f"{int(yr)}: r = {r:.2f}")

    gii_all = sub["gii"].to_numpy(dtype=float)
    lii_all = sub["lii"].to_numpy(dtype=float)
    if len(gii_all) > 3:
        xs, y_pred, y_lo, y_hi, r_all, p_all = compute_regression_band(gii_all, lii_all)
        ax.fill_between(xs, y_lo, y_hi, color="#333333", alpha=0.12, zorder=2, linewidth=0)
        ax.plot(xs, y_pred, color="#333333", linewidth=1.8, zorder=4)
        p_text = "p < 0.001" if p_all < 0.001 else f"p = {p_all:.3f}"
        ax.text(0.04, 0.96, f"Pooled r = {r_all:.2f}\n{p_text}", transform=ax.transAxes,
                fontsize=8, va="top", ha="left", fontweight="bold")
    ax.text(0.98, 0.04, "\n".join(r_lines), transform=ax.transAxes,
            fontsize=7, va="bottom", ha="right", family="monospace")

    sm = plt.cm.ScalarMappable(cmap=plt.cm.plasma, norm=mcolors.Normalize(vmin=YEARS_5[0], vmax=YEARS_5[-1]))
    cax = ax.inset_axes([0.60, 0.03, 0.35, 0.03])
    plt.colorbar(sm, cax=cax, orientation="horizontal", ticks=YEARS_5)
    cax.tick_params(labelsize=6)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("GII")
    ax.set_ylabel("LII")
    ax.set_title("All Years Overlaid (color = year)", fontsize=10, pad=6)


def make_pearson_trend_panel(ax, df):
    years, rs, lo_ci, hi_ci, sig = [], [], [], [], []
    for yr in YEARS_5:
        d = df[df["year"] == yr].dropna(subset=["gii", "lii"])
        gii = d["gii"].to_numpy(dtype=float)
        lii = d["lii"].to_numpy(dtype=float)
        if len(gii) < 4:
            continue
        r, p = stats.pearsonr(gii, lii)
        n = len(gii)
        z = np.arctanh(np.clip(r, -0.999999, 0.999999))
        se = 1.0 / np.sqrt(n - 3)
        z_crit = 1.959964
        lo_r, hi_r = np.tanh(z - z_crit * se), np.tanh(z + z_crit * se)
        years.append(yr)
        rs.append(r)
        lo_ci.append(r - lo_r)
        hi_ci.append(hi_r - r)
        sig.append(p < 0.05)

    if not years:
        ax.axis("off")
        return

    color = "#BC3C29"
    ax.errorbar(years, rs, yerr=[lo_ci, hi_ci], color=color, marker="o", markersize=6,
                linewidth=1.8, capsize=3, zorder=3)
    for yr, r, s in zip(years, rs, sig):
        marker = "*" if s else ""
        ax.text(yr, r + (0.03 if r >= 0 else -0.05), f"{r:.2f}{marker}", fontsize=8,
                ha="center", va="bottom" if r >= 0 else "top", color=color, fontweight="bold")
    ax.axhline(0, color="#888888", linewidth=0.7, linestyle="--", zorder=1)
    ax.set_xticks(years)
    ax.set_xticklabels([str(int(y)) for y in years])
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Pearson $r$ (GII vs. LII)")
    ax.set_xlabel("Year")
    ax.set_title("Pearson Correlation Trend, 2000–2020 (* p < 0.05)", fontsize=10, pad=6)


def figure3d_pearson_multiyear_alt():
    df = load_coupling_data()

    for frame in (True, False):
        ftag = "framed" if frame else "frameless"

        fig, axes = plt.subplots(1, 5, figsize=(19, 4.4), constrained_layout=True)
        for i, yr in enumerate(YEARS_5):
            sub = df[df["year"] == yr]
            if sub.empty:
                axes[i].axis("off")
                continue
            make_coupling_regression_panel(axes[i], sub, yr)
            style_axis(axes[i], frame, is_map=False)
        handles, labels_ = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels_, loc="lower center", ncol=len(labels_),
                       bbox_to_anchor=(0.5, -0.06), frameon=False)
        save_fig(fig, "coupling", "Fig3_pearson_styleA_regression_combined", ftag)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.6, 6.6), constrained_layout=True)
        make_coupling_overlay_by_year_panel(ax, df)
        style_axis(ax, frame, is_map=False)
        save_fig(fig, "coupling", "Fig3_pearson_styleB_overlay", ftag)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
        make_pearson_trend_panel(ax, df)
        style_axis(ax, frame, is_map=False)
        save_fig(fig, "coupling", "Fig3_pearson_styleC_r_trend", ftag)
        plt.close(fig)

RIDGELINE_PALETTES = {
    "viridis": plt.cm.viridis,
    "cividis": plt.cm.cividis,
    "plasma": plt.cm.plasma,
    "mako_blue": plt.cm.PuBuGn,
    "flare_red": plt.cm.YlOrRd,
}


def figure5_ridgeline_delta():
    df = load_coupling_data()
    df = df.dropna(subset=["gii", "lii"]).copy()
    df["delta"] = df["lii"] - df["gii"]

    years = YEARS_5
    n = len(years)
    finite_delta = df["delta"].replace([np.inf, -np.inf], np.nan).dropna()
    if finite_delta.empty:
        print("[Figure5 跳过] 无有效 delta 数据。")
        return
    lo, hi = finite_delta.quantile(0.01), finite_delta.quantile(0.99)
    xs = np.linspace(lo, hi, 400)

    for palette_name, cmap in RIDGELINE_PALETTES.items():
        for frame in (True, False):
            ftag = "framed" if frame else "frameless"
            fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
            overlap = 0.55
            for i, yr in enumerate(years):
                frac = i / (n - 1)
                color = cmap(0.15 + 0.65 * frac)
                vals = df.loc[df["year"] == yr, "delta"].to_numpy()
                vals = vals[np.isfinite(vals)]
                if len(vals) < 5:
                    continue
                kde = stats.gaussian_kde(vals)
                dens = kde(xs)
                dens = dens / dens.max()
                base = i * overlap
                ax.fill_between(xs, base, base + dens, color=color, alpha=0.85, zorder=n - i, linewidth=0)
                ax.plot(xs, base + dens, color="white", linewidth=0.8, zorder=n - i + 0.5)
                ax.text(hi, base + 0.16, str(int(yr)), fontsize=8, color=color,
                        fontweight="bold", ha="right")
            ax.axvline(0, color="#666666", linestyle="--", linewidth=0.8, zorder=n + 1)
            ax.set_yticks([])
            ax.set_xlabel(r"$\Delta$ = LII $-$ GII")
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(frame)
            save_fig(fig, "ridgeline", f"Fig5_ridgeline_delta_{palette_name}", ftag)
            plt.close(fig)


def mannwhitney_stars(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "ns"


def add_consecutive_year_brackets(ax, data_by_year, years, y_top, bracket_step, fontsize=7):
    cur_y = y_top
    for i in range(len(years) - 1):
        y1, y2 = years[i], years[i + 1]
        a = data_by_year.get(y1)
        b = data_by_year.get(y2)
        if a is None or b is None or len(a) < 3 or len(b) < 3:
            continue
        try:
            _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        except Exception:
            continue
        label = mannwhitney_stars(p)
        cur_y += bracket_step
        x1, x2 = i + 1, i + 2
        ax.plot([x1, x1, x2, x2],
                [cur_y, cur_y + bracket_step * 0.15, cur_y + bracket_step * 0.15, cur_y],
                color="#333333", linewidth=0.8, zorder=5, clip_on=False)
        ax.text((x1 + x2) / 2, cur_y + bracket_step * 0.2, label,
                ha="center", va="bottom", fontsize=fontsize, zorder=5, clip_on=False)
    return cur_y + bracket_step * 1.3


def make_box_violin_panel(ax, df, value_col, title, color, letter=None, letter_x=-0.05):
    data_by_year, box_data, positions = {}, [], []
    for i, yr in enumerate(YEARS_5):
        vals = df.loc[df["year"] == yr, value_col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        data_by_year[yr] = vals
        box_data.append(vals if len(vals) else np.array([np.nan]))
        positions.append(i + 1)

    vp = ax.violinplot(box_data, positions=positions, showextrema=False, widths=0.75)
    for body in vp["bodies"]:
        body.set_facecolor(color)
        body.set_alpha(0.32)
        body.set_edgecolor("none")

    bp = ax.boxplot(box_data, positions=positions, widths=0.17, showfliers=False,
                     patch_artist=True, medianprops=dict(color="#222222", linewidth=1.2),
                     whiskerprops=dict(color="#333333", linewidth=0.9),
                     capprops=dict(color="#333333", linewidth=0.9))
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor("#222222")

    all_vals = np.concatenate([v for v in box_data if np.isfinite(v).any()])
    if len(all_vals) == 0:
        ax.axis("off")
        return
    y_top = np.nanpercentile(all_vals, 99)
    y_range = np.nanmax(all_vals) - np.nanmin(all_vals) + 1e-9
    bracket_step = y_range * 0.09
    final_top = add_consecutive_year_brackets(ax, data_by_year, YEARS_5, y_top, bracket_step)

    ax.set_xticks(positions)
    ax.set_xticklabels([str(y) for y in YEARS_5])
    ax.set_ylim(top=final_top)
    panel_title(ax, letter, title, fontsize=9, letter_x=letter_x)
    ax.set_ylabel(value_col.upper())
    ax.set_xlabel("Year")


def figure6_box_violin_matrix():
    df = load_coupling_data()
    specs = [
        ("gii", "GII Distribution by Year", mcolors.to_hex(CMAP_GII(0.45))),
        ("lii", "LII Distribution by Year", mcolors.to_hex(CMAP_LII(0.55))),
    ]

    for frame in (True, False):
        ftag = "framed" if frame else "frameless"

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6), constrained_layout=True)
        for ax, (col, label, color), letter in zip(axes, specs, ["a", "b"]):
            make_box_violin_panel(ax, df, col, label, color, letter=letter)
            style_axis(ax, frame, is_map=False)
        save_fig(fig, "box_violin", "Fig6_box_violin_combined", ftag)
        plt.close(fig)

        for col, label, color in specs:
            fig, ax = plt.subplots(figsize=(6, 5.6), constrained_layout=True)
            make_box_violin_panel(ax, df, col, label, color)
            style_axis(ax, frame, is_map=False)
            save_fig(fig, "box_violin", f"Fig6_box_violin_{col.upper()}", ftag)
            plt.close(fig)


def figure7_continent_stacked_area():
    df = load_coupling_data()
    df = df[df["continent"].isin(CONTINENT_ORDER)].copy()
    df["delta"] = df["lii"] - df["gii"]
    df["abs_delta"] = df["delta"].abs()

    counts = (df[df["year"].isin(YEARS_5)]
              .groupby(["year", "continent"]).size().unstack(fill_value=0)
              .reindex(columns=CONTINENT_ORDER, fill_value=0)
              .reindex(YEARS_5, fill_value=0))

    abs_delta_mean = (df[df["year"].isin(YEARS_5)]
                      .groupby(["year", "continent"])["abs_delta"].mean()
                      .unstack(fill_value=0)
                      .reindex(columns=CONTINENT_ORDER, fill_value=0)
                      .reindex(YEARS_5, fill_value=0))
    row_sum = abs_delta_mean.sum(axis=1).replace(0, np.nan)
    abs_delta_share = abs_delta_mean.div(row_sum, axis=0).fillna(0) * 100

    colors = [CONTINENT_COLORS[c] for c in CONTINENT_ORDER]

    def draw_count(ax):
        ax.stackplot(YEARS_5, [counts[c].to_numpy() for c in CONTINENT_ORDER],
                     colors=colors, alpha=0.88, labels=CONTINENT_ORDER)
        ax.set_title("City Count by Continent", fontsize=10, pad=6)
        ax.set_xlabel("Year")
        ax.set_ylabel("Number of Cities")
        ax.set_xticks(YEARS_5)

    def draw_share(ax):
        ax.stackplot(YEARS_5, [abs_delta_share[c].to_numpy() for c in CONTINENT_ORDER],
                     colors=colors, alpha=0.88, labels=CONTINENT_ORDER)
        ax.set_title(r"Share of Mean $|\Delta|$ = $|$LII$-$GII$|$ by Continent", fontsize=10, pad=6)
        ax.set_xlabel("Year")
        ax.set_ylabel("Share (%)")
        ax.set_xticks(YEARS_5)
        ax.set_ylim(0, 100)

    for frame in (True, False):
        ftag = "framed" if frame else "frameless"

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), constrained_layout=True)
        draw_count(axes[0])
        draw_share(axes[1])
        for ax in axes:
            style_axis(ax, frame, is_map=False)
        handles, labels_ = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels_, loc="lower center", ncol=len(labels_),
                   bbox_to_anchor=(0.5, -0.06), frameon=False, fontsize=8)
        save_fig(fig, "stacked_area", "Fig7_stacked_area_combined", ftag)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 5.2), constrained_layout=True)
        draw_count(ax)
        style_axis(ax, frame, is_map=False)
        ax.legend(loc="upper left", fontsize=7, frameon=False)
        save_fig(fig, "stacked_area", "Fig7_stacked_area_city_count", ftag)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 5.2), constrained_layout=True)
        draw_share(ax)
        style_axis(ax, frame, is_map=False)
        ax.legend(loc="upper left", fontsize=7, frameon=False)
        save_fig(fig, "stacked_area", "Fig7_stacked_area_delta_share", ftag)
        plt.close(fig)



def figure8_bump_chart_city_ranks(top_n=18):
    df = load_coupling_data()
    df = df.dropna(subset=["gii", "lii"]).copy()
    df["delta"] = df["lii"] - df["gii"]

    rank_wide = {}
    for yr in YEARS_5:
        sub = df[df["year"] == yr].copy()
        if sub.empty:
            continue
        sub["rank"] = sub["delta"].rank(ascending=False, method="min")
        rank_wide[yr] = sub.set_index("city")["rank"]
    if not rank_wide:
        print("[Figure8 跳过] 无有效数据。")
        return
    rank_df = pd.DataFrame(rank_wide).reindex(columns=YEARS_5)
    n_total_cities = rank_df.shape[0]

    avail_years = [y for y in YEARS_5 if y in rank_df.columns and rank_df[y].notna().any()]
    if len(avail_years) < 2:
        print("[Figure8 跳过] 可用年份不足两个。")
        return
    first_y, last_y = avail_years[0], avail_years[-1]
    complete = rank_df.dropna(subset=[first_y, last_y])
    if complete.empty:
        print("[Figure8 跳过] 首末年份无交集城市。")
        return
    rank_change = (complete[first_y] - complete[last_y]).abs()
    top_cities = rank_change.sort_values(ascending=False).head(top_n).index
    plot_df = rank_df.loc[top_cities]

    for frame in (True, False):
        ftag = "framed" if frame else "frameless"
        fig, ax = plt.subplots(figsize=(9, max(6, len(plot_df) * 0.42)), constrained_layout=True)
        x = np.arange(len(YEARS_5))
        cmap_bump = plt.cm.turbo
        n_lines = max(len(plot_df) - 1, 1)
        for i, city in enumerate(plot_df.index):
            y = plot_df.loc[city].to_numpy(dtype=float)
            color = cmap_bump(i / n_lines)
            valid = np.isfinite(y)
            if valid.sum() < 2:
                continue
            ax.plot(x[valid], y[valid], color=color, linewidth=1.6, marker="o",
                    markersize=4, alpha=0.85, zorder=3)
            idxs = np.where(valid)[0]
            first_idx, last_idx = idxs[0], idxs[-1]
            ax.text(x[first_idx] - 0.12, y[first_idx], city, fontsize=7, ha="right",
                    va="center", color=color)
            ax.text(x[last_idx] + 0.12, y[last_idx], city, fontsize=7, ha="left",
                    va="center", color=color, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([str(y) for y in YEARS_5])
        ax.invert_yaxis()
        ax.set_ylabel(r"Rank by $\Delta$ = LII $-$ GII (1 = most LII-dominant)")
        ax.set_xlabel("Year")
        ax.set_xlim(-0.9, len(YEARS_5) - 1 + 0.9)
        ax.set_title(f"Top {len(plot_df)} Rank-Change Cities, {int(first_y)}"
                     f"\u2013{int(last_y)} (out of {n_total_cities} total)", fontsize=10, pad=8)
        style_axis(ax, frame, is_map=False)
        save_fig(fig, "bump_chart", "Fig8_bump_chart_city_ranks", ftag)
        plt.close(fig)

def compute_group_ci(vals, ci=0.95):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n < 2:
        return np.nan, np.nan, np.nan, n
    mean = vals.mean()
    se = vals.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(0.5 + ci / 2, n - 1)
    return mean, mean - t_crit * se, mean + t_crit * se, n


def make_forest_panel(ax, sub, year, letter=None, letter_x=-0.05):
    sub = sub.dropna(subset=["gii", "lii"]).copy()
    sub["delta"] = sub["lii"] - sub["gii"]
    rows = []
    for c in CONTINENT_ORDER:
        vals = sub.loc[sub["continent"] == c, "delta"].to_numpy()
        rows.append((c, *compute_group_ci(vals)))

    y = np.arange(len(rows))[::-1]
    for yi, (c, mean, lo, hi, n) in zip(y, rows):
        if not np.isfinite(mean):
            continue
        color = CONTINENT_COLORS[c]
        ax.plot([lo, hi], [yi, yi], color=color, linewidth=1.6, zorder=2)
        ax.scatter([mean], [yi], s=45, color=color, zorder=3, edgecolors="#222222", linewidths=0.5)
        ax.text(hi, yi, f"  n={n}", fontsize=6.5, va="center", ha="left", color="#555555")

    ax.axvline(0, color="#888888", linewidth=0.8, linestyle="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlabel(r"Mean $\Delta$ = LII $-$ GII (95% CI)")
    panel_title(ax, letter, f"{int(year)}", fontsize=9, letter_x=letter_x)


def figure9_forest_plot():
    df = load_coupling_data()
    letters = ["a", "b", "c", "d", "e"]

    for frame in (True, False):
        ftag = "framed" if frame else "frameless"

        fig, axes = plt.subplots(1, 5, figsize=(19, 4.2), constrained_layout=True)
        for i, yr in enumerate(YEARS_5):
            sub = df[df["year"] == yr]
            if sub.empty:
                axes[i].axis("off")
                continue
            make_forest_panel(axes[i], sub, yr, letter=letters[i])
            style_axis(axes[i], frame, is_map=False)
        save_fig(fig, "forest_plot", "Fig9_forest_combined", ftag)
        plt.close(fig)

        for yr in YEARS_5:
            sub = df[df["year"] == yr]
            if sub.empty:
                continue
            fig, ax = plt.subplots(figsize=(5, 4.2), constrained_layout=True)
            make_forest_panel(ax, sub, yr)
            style_axis(ax, frame, is_map=False)
            save_fig(fig, "forest_plot", f"Fig9_forest_{int(yr)}", ftag)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
        sub0 = df[df["year"] == YEARS_5[0]]
        sub1 = df[df["year"] == YEARS_5[-1]]
        y_base = np.arange(len(CONTINENT_ORDER))[::-1]
        dodge = 0.18
        for yr_sub, offset, marker, alpha in [(sub0, dodge, "o", 0.55), (sub1, -dodge, "s", 0.95)]:
            yr_sub = yr_sub.dropna(subset=["gii", "lii"]).copy()
            yr_sub["delta"] = yr_sub["lii"] - yr_sub["gii"]
            for yi, c in zip(y_base, CONTINENT_ORDER):
                vals = yr_sub.loc[yr_sub["continent"] == c, "delta"].to_numpy()
                mean, lo, hi, n = compute_group_ci(vals)
                if not np.isfinite(mean):
                    continue
                color = CONTINENT_COLORS[c]
                yy = yi + offset
                ax.plot([lo, hi], [yy, yy], color=color, linewidth=1.4, alpha=alpha, zorder=2)
                ax.scatter([mean], [yy], s=42, color=color, marker=marker, alpha=alpha,
                           zorder=3, edgecolors="#222222", linewidths=0.5)

        ax.axvline(0, color="#888888", linewidth=0.8, linestyle="--", zorder=1)
        ax.set_yticks(y_base)
        ax.set_yticklabels(CONTINENT_ORDER, fontsize=8.5)
        ax.set_xlabel(r"Mean $\Delta$ = LII $-$ GII (95% CI)")
        ax.scatter([], [], s=42, color="#666666", marker="o", alpha=0.55, label=f"{YEARS_5[0]}")
        ax.scatter([], [], s=42, color="#666666", marker="s", alpha=0.95, label=f"{YEARS_5[-1]}")
        ax.legend(loc="lower right", fontsize=7.5, frameon=False)
        ax.set_title(f"{YEARS_5[0]} vs {YEARS_5[-1]} Continental Comparison", fontsize=10, pad=6)
        style_axis(ax, frame, is_map=False)
        save_fig(fig, "forest_plot", "Fig9_forest_2000_vs_2020", ftag)
        plt.close(fig)

def figure10_yearly_bubble_maps():
    df = load_coupling_data()
    if "lon" not in df.columns or "lat" not in df.columns:
        print("[Figure10 跳过] Coupling_GII_LII_Yearly.xlsx 未解析出 lon/lat 列, 无法绘制年度地图 "
              "(请在 COLS_COUPLING 中补充正确的经纬度列名)。")
        return

    df = df.dropna(subset=["gii", "lii", "lon", "lat"]).copy()
    df["delta"] = df["lii"] - df["gii"]
    if df.empty:
        print("[Figure10 跳过] 无有效数据。")
        return
    vmax = np.nanmax(np.abs(df["delta"]))
    letters = ["a", "b", "c", "d", "e"]

    for frame in (True, False):
        ftag = "framed" if frame else "frameless"

        fig, axes = plt.subplots(1, 5, figsize=map_figsize(5, panel_w=4.2), constrained_layout=True)
        sc_ref = None
        for i, yr in enumerate(YEARS_5):
            ax = axes[i]
            sub = df[df["year"] == yr]
            if sub.empty:
                ax.axis("off")
                continue
            plot_basemap(ax)
            abs_delta = np.abs(sub["delta"].to_numpy())
            size = bubble_size(abs_delta, s_max=40)
            sc = ax.scatter(sub["lon"], sub["lat"], c=sub["delta"], s=size,
                             cmap="RdBu_r", vmin=-vmax, vmax=vmax, alpha=0.7,
                             edgecolors="none", linewidths=0, zorder=2)
            sc_ref = sc
            panel_title(ax, letters[i], f"{int(yr)}", letter_x=-0.02)
            style_axis(ax, frame, is_map=True)
        if sc_ref is not None:
            cax = fig.add_axes([0.25, -0.03, 0.5, 0.025])
            fig.colorbar(sc_ref, cax=cax, orientation="horizontal", label=r"$\Delta$ = LII $-$ GII")
        save_fig(fig, "yearly_maps", "Fig10_yearly_bubble_maps_combined", ftag)
        plt.close(fig)

        for yr in YEARS_5:
            sub = df[df["year"] == yr]
            if sub.empty:
                continue
            fig, ax = plt.subplots(figsize=map_figsize(1), constrained_layout=True)
            plot_basemap(ax)
            abs_delta = np.abs(sub["delta"].to_numpy())
            size = bubble_size(abs_delta, s_max=55)
            sc = ax.scatter(sub["lon"], sub["lat"], c=sub["delta"], s=size,
                             cmap="RdBu_r", vmin=-vmax, vmax=vmax, alpha=0.7,
                             edgecolors="none", linewidths=0, zorder=2)
            panel_title(ax, None, f"{int(yr)}", letter_x=-0.02)
            style_axis(ax, frame, is_map=True)
            cax = ax.inset_axes([0.25, -0.10, 0.5, 0.032])
            fig.colorbar(sc, cax=cax, orientation="horizontal", label=r"$\Delta$ = LII $-$ GII")
            save_fig(fig, "yearly_maps", f"Fig10_yearly_bubble_map_{int(yr)}", ftag)
            plt.close(fig)

def figure4_composite():
    delta_df, delta_cm = load_delta_data()
    lon = delta_df[delta_cm["lon"]].to_numpy()
    lat = delta_df[delta_cm["lat"]].to_numpy()
    gii_d = delta_df[delta_cm["gii_delta"]].to_numpy()
    lii_d = delta_df[delta_cm["lii_delta"]].to_numpy()
    vmax = np.nanmax(np.abs(np.concatenate([gii_d, lii_d])))

    pyr_df = load_pyramid_data()
    cpl_df = load_coupling_data()

    letters_pyr = ["c", "d", "e", "f", "g"]
    letters_cpl = ["i", "j", "k", "l", "m"]

    for frame in (True, False):
        ftag = "framed" if frame else "frameless"

        fig = plt.figure(figsize=(19, 24), constrained_layout=False)
        gs = gridspec.GridSpec(
            5, 10, figure=fig,
            height_ratios=[0.95, 1.05, 2.3, 1.05, 1.25],
            hspace=0.30, wspace=0.40,
            left=0.035, right=0.985, top=0.975, bottom=0.03,
        )

        ax_a = fig.add_subplot(gs[0, 0:5])
        ax_b = fig.add_subplot(gs[0, 5:10])
        sc1 = make_bubble_panel(ax_a, lon, lat, gii_d, vmax, CMAP_GII, "ΔGII (2020 - 2000)", "a")
        sc2 = make_bubble_panel(ax_b, lon, lat, lii_d, vmax, CMAP_LII, "ΔLII (2020 - 2000)", "b")
        style_axis(ax_a, frame, is_map=True)
        style_axis(ax_b, frame, is_map=True)
        cax1 = ax_a.inset_axes([0.15, -0.11, 0.7, 0.03])
        cax2 = ax_b.inset_axes([0.15, -0.11, 0.7, 0.03])
        fig.colorbar(sc1, cax=cax1, orientation="horizontal")
        fig.colorbar(sc2, cax=cax2, orientation="horizontal")

        for i, yr in enumerate(YEARS_5):
            ax = fig.add_subplot(gs[1, i * 2:(i + 1) * 2])
            sub = pyr_df[pyr_df["year"] == yr]
            if sub.empty:
                ax.axis("off")
                continue
            make_pyramid_panel(ax, sub, yr, letter=letters_pyr[i])
            style_axis(ax, frame, is_map=False)

        ax_h = fig.add_subplot(gs[2, 1:9])
        make_pyramid_multiyear_panel(ax_h, pyr_df, n_top=5, letter="h")
        style_axis(ax_h, frame, is_map=False)

        cpl_axes = []
        for i, yr in enumerate(YEARS_5):
            ax = fig.add_subplot(gs[3, i * 2:(i + 1) * 2])
            sub = cpl_df[cpl_df["year"] == yr]
            if sub.empty:
                ax.axis("off")
                continue
            make_coupling_panel(ax, sub, yr, letter=letters_cpl[i])
            style_axis(ax, frame, is_map=False)
            cpl_axes.append(ax)
        if cpl_axes:
            handles, labels_ = cpl_axes[0].get_legend_handles_labels()
            fig.legend(handles, labels_, loc="lower center", ncol=len(labels_),
                       bbox_to_anchor=(0.5, 0.235), frameon=False, fontsize=8)

        ax_n = fig.add_subplot(gs[4, 2:8])
        make_coupling_trajectory_panel(ax_n, cpl_df, letter="n")
        style_axis(ax_n, frame, is_map=False)

        save_fig(fig, "composite", "Fig_composite_ab_cg_h_im_n", ftag)
        plt.close(fig)

if __name__ == "__main__":
    print("=== Figure 1: GII/LII 变化气泡对比图 ===")
    try:
        figure1_bubble_delta()
    except Exception as e:
        print(f"[Figure1 出错] {e}")

    print("\n=== Figure 2: 城市金字塔条形图(Δ排序) + 五年叠加排名图 ===")
    try:
        figure2_pyramid_cities()
    except Exception as e:
        print(f"[Figure2 出错] {e}")

    print("\n=== Figure 3: GII-LII 耦合散点图 + 20年轨迹图 ===")
    try:
        figure3_coupling()
    except Exception as e:
        print(f"[Figure3 出错] {e}")

    print("\n=== Figure 3b: 耦合图 ===")
    try:
        figure3b_coupling_alt_styles()
    except Exception as e:
        print(f"[Figure3b 出错] {e}")

    print("\n=== Figure 3c: 大洲轨迹图 ===")
    try:
        figure3c_coupling_trajectory_alt()
    except Exception as e:
        print(f"[Figure3c 出错] {e}")

    print("\n=== Figure 3d: 皮尔逊相关系数 ===")
    try:
        figure3d_pearson_multiyear_alt()
    except Exception as e:
        print(f"[Figure3d 出错] {e}")

    print("\n=== Figure 4: 组图拼接 ===")
    try:
        figure4_composite()
    except Exception as e:
        print(f"[Figure4 出错] {e}")

    print("\n=== Figure 5: Δ(GII-LII) 分布山脊图 ===")
    try:
        figure5_ridgeline_delta()
    except Exception as e:
        print(f"[Figure5 出错] {e}")

    print("\n=== Figure 6: GII/LII 分布箱线图+小提琴图矩阵 ===")
    try:
        figure6_box_violin_matrix()
    except Exception as e:
        print(f"[Figure6 出错] {e}")

    print("\n=== Figure 7: 大洲堆叠面积图(城市数 / Δ贡献占比) ===")
    try:
        figure7_continent_stacked_area()
    except Exception as e:
        print(f"[Figure7 出错] {e}")

    print("\n=== Figure 8: 城市 Δ 排名变化 Bump Chart ===")
    try:
        figure8_bump_chart_city_ranks()
    except Exception as e:
        print(f"[Figure8 出错] {e}")

    print("\n=== Figure 9: 森林图(大洲 Δ 均值 + 95% CI) ===")
    try:
        figure9_forest_plot()
    except Exception as e:
        print(f"[Figure9 出错] {e}")

    print("\n=== Figure 10: 五年份分面气泡地图 ===")
    try:
        figure10_yearly_bubble_maps()
    except Exception as e:
        print(f"[Figure10 出错] {e}")

    print(f"\n全部完成, 输出目录: {OUT_DIR}")