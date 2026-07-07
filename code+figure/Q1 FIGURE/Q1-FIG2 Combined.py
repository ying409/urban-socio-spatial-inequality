# -*- coding: utf-8 -*-

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch

try:
    import geopandas as gpd
except ImportError as e:
    raise ImportError("需要 geopandas: pip install geopandas shapely pyogrio") from e

warnings.filterwarnings("ignore")

# =====================================================================================
# ①
# =====================================================================================

DATA_DIR = Path(r"F:\Q1-data")
FP_GSI_COORDS = DATA_DIR / "gsi_summary_with_coords.xlsx"
WORLD_SHP = Path(
    r"F:\全球数据集\world-map-with-correct-china-serbia"
    r"\word-map-with-correct-china-serbia.shp"
)

OUT_DIR = Path(r"F:\Q1-Figures-final\Fig_Combined")
OUT_NAME = "Map_Violin_Combined_v2"

YEARS = [2000, 2005, 2010, 2015, 2020]
METRICS = ["GII", "LII"]
METRIC_LABELS = {"GII": "GII", "LII": "LII"}

COL_LON, COL_LAT, COL_YEAR, COL_CONTINENT = "lon", "lat", "year", "continent"
CONTINENT_ORDER = ["Africa", "Asia", "Europe", "North America", "South America", "Oceania"]

DPI = 300
FONT_FAMILY = "Arial"
plt.rcParams["font.family"] = FONT_FAMILY
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

MAP_CMAP = {"GII": "viridis", "LII": "plasma"}
YEAR_COLORS = {2000: "#B94A48", 2005: "#E2A13D", 2010: "#EFE2AE",
               2015: "#A9D6CF", 2020: "#3F7D7A"}

LON_MIN, LON_MAX = -180, 180
LAT_MIN, LAT_MAX = -60, 85
MAP_BOX_ASPECT = (LAT_MAX - LAT_MIN) / (LON_MAX - LON_MIN)
FIG_WIDTH_IN = 13.0
MARGIN_LEFT_IN = 0.75
MARGIN_RIGHT_IN = 0.15
MARGIN_TOP_IN = 0.35
MARGIN_BOTTOM_IN = 0.25
WSPACE_MAP = 0.08
HSPACE_MAP = 0.10
CBAR_ROW_HEIGHT_IN = 0.42
CBAR_THICKNESS_ASPECT = 55

VIOLIN_ROW_HEIGHT_IN = 2.10
HSPACE_VIOLIN = 0.30

GAP_MAP_TO_CBAR_IN = 0.15
GAP_CBAR_TO_VIOLIN_IN = 0.15


# =====================================================================================
# ②
# =====================================================================================

CONTINENT_ALIAS_MAP = {
    "africa": "Africa", "asia": "Asia", "europe": "Europe",
    "north america": "North America", "n america": "North America",
    "n. america": "North America", "northern america": "North America",
    "south america": "South America", "s america": "South America",
    "s. america": "South America", "oceania": "Oceania", "australia": "Oceania",
    "australia and oceania": "Oceania", "australia/oceania": "Oceania",
}
SOUTH_AMERICA_COUNTRIES = {
    "argentina", "bolivia", "brazil", "chile", "colombia", "ecuador",
    "guyana", "paraguay", "peru", "suriname", "uruguay", "venezuela",
    "french guiana",
}
AMERICAS_ALIAS = {"americas", "america", "north and south america", "the americas"}


def _normalize_continent(raw_value: str) -> str:
    s = str(raw_value).strip()
    s_key = " ".join(s.lower().replace(".", "").replace("_", " ").split())
    return CONTINENT_ALIAS_MAP.get(s_key, s)


def _split_americas(continent_val: str, country_val: str) -> str:
    key = " ".join(str(continent_val).lower().replace(".", "").split())
    if key in AMERICAS_ALIAS:
        c_key = str(country_val).strip().lower()
        return "South America" if c_key in SOUTH_AMERICA_COUNTRIES else "North America"
    return continent_val


def load_world():
    print(f"读取底图: {WORLD_SHP}")
    return gpd.read_file(WORLD_SHP)


def load_data() -> pd.DataFrame:
    df_raw = pd.read_excel(FP_GSI_COORDS)
    df = df_raw.rename(columns={
        COL_LON: "lon", COL_LAT: "lat", COL_YEAR: "year", COL_CONTINENT: "continent",
    })
    keep_cols = ["lon", "lat", "year", "continent"] + METRICS
    if "country" in df.columns:
        keep_cols.append("country")
    df = df[keep_cols].copy()
    df = df[df["year"].isin(YEARS)]
    df["continent"] = df["continent"].apply(_normalize_continent)
    if "country" in df.columns:
        df["continent"] = [
            _split_americas(c, ctry) for c, ctry in zip(df["continent"], df["country"])
        ]
    df = df.reset_index(drop=True)
    return df


# =====================================================================================
# ③
# =====================================================================================

def _draw_one_map(ax, world, sub, metric, norm, cmap):
    world.boundary.plot(ax=ax, linewidth=0.4, color="grey", zorder=1)
    ax.scatter(sub["lon"], sub["lat"], c=sub[metric], cmap=cmap, norm=norm,
               s=4, linewidths=0, zorder=2)
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def make_swatch_legend(ax, colors_dict, keys, **legend_kwargs):
    handles = [Patch(facecolor=colors_dict[k], edgecolor="black", label=str(k)) for k in keys]
    return ax.legend(handles=handles, **legend_kwargs)


def _draw_violin_row(ax, df_metric, metric):
    n_years = len(YEARS)
    group_width = 0.8
    step = group_width / n_years

    for i, cont in enumerate(CONTINENT_ORDER):
        for j, yr in enumerate(YEARS):
            vals = df_metric.loc[
                (df_metric["continent"] == cont) & (df_metric["year"] == yr), metric
            ].dropna().values
            if len(vals) == 0:
                continue
            pos = i - group_width / 2 + step * (j + 0.5)
            parts = ax.violinplot(
                [vals], positions=[pos], widths=step * 0.92,
                showmeans=False, showmedians=True, showextrema=False,
            )
            for body in parts["bodies"]:
                body.set_facecolor(YEAR_COLORS[yr])
                body.set_edgecolor("black")
                body.set_linewidth(0.5)
                body.set_alpha(0.95)
            parts["cmedians"].set_color("white")
            parts["cmedians"].set_linewidth(1.6)

    ax.set_xticks(range(len(CONTINENT_ORDER)))
    ax.set_xticklabels(CONTINENT_ORDER, fontsize=12)
    ax.set_xlim(-0.6, len(CONTINENT_ORDER) - 0.4)
    ax.set_ylabel(metric, fontsize=11)
    ax.tick_params(axis="y", labelsize=8)
    make_swatch_legend(ax, YEAR_COLORS, YEARS, title="Year", fontsize=8,
                        title_fontsize=9, ncol=len(YEARS), loc="upper right")


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}_transparent.png", dpi=DPI, transparent=True)
    fig.savefig(out_dir / f"{name}_white.png", dpi=DPI, transparent=False, facecolor="white")
    print(f"  已保存: {out_dir / f'{name}_transparent.png'}")
    print(f"  已保存: {out_dir / f'{name}_white.png'}")


# =====================================================================================
# ④
# =====================================================================================

def build_combined_figure(df: pd.DataFrame, world) -> plt.Figure:
    n_map_rows = len(YEARS)      # 5
    n_violin_rows = len(METRICS)  # 2

    avail_width_in = FIG_WIDTH_IN - MARGIN_LEFT_IN - MARGIN_RIGHT_IN
    col_width_in = avail_width_in / (2 + WSPACE_MAP)
    map_row_height_in = col_width_in * MAP_BOX_ASPECT
    maps_block_height_in = (
        n_map_rows * map_row_height_in
        + (n_map_rows - 1) * HSPACE_MAP * map_row_height_in
    )

    cbar_block_height_in = CBAR_ROW_HEIGHT_IN

    violin_block_height_in = (
        n_violin_rows * VIOLIN_ROW_HEIGHT_IN
        + (n_violin_rows - 1) * HSPACE_VIOLIN * VIOLIN_ROW_HEIGHT_IN
    )

    fig_height_in = (
        MARGIN_TOP_IN + maps_block_height_in
        + GAP_MAP_TO_CBAR_IN + cbar_block_height_in
        + GAP_CBAR_TO_VIOLIN_IN + violin_block_height_in
        + MARGIN_BOTTOM_IN
    )

    print(f"[尺寸计算] 地图块高度={maps_block_height_in:.2f}in, "
          f"色带块高度={cbar_block_height_in:.2f}in, "
          f"小提琴块高度={violin_block_height_in:.2f}in, "
          f"总图高={fig_height_in:.2f}in")

    fig = plt.figure(figsize=(FIG_WIDTH_IN, fig_height_in))

    left_frac = MARGIN_LEFT_IN / FIG_WIDTH_IN
    right_frac = 1 - MARGIN_RIGHT_IN / FIG_WIDTH_IN
    top_frac = 1 - MARGIN_TOP_IN / fig_height_in
    bottom_frac = MARGIN_BOTTOM_IN / fig_height_in

    outer_gs = gridspec.GridSpec(
        5, 1, figure=fig,
        height_ratios=[
            maps_block_height_in, GAP_MAP_TO_CBAR_IN,
            cbar_block_height_in, GAP_CBAR_TO_VIOLIN_IN,
            violin_block_height_in,
        ],
        left=left_frac, right=right_frac, top=top_frac, bottom=bottom_frac,
        hspace=0,
    )

    maps_gs = gridspec.GridSpecFromSubplotSpec(
        n_map_rows, 2, subplot_spec=outer_gs[0], hspace=HSPACE_MAP, wspace=WSPACE_MAP,
    )
    cbar_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer_gs[2], wspace=WSPACE_MAP,
    )
    violin_gs = gridspec.GridSpecFromSubplotSpec(
        n_violin_rows, 1, subplot_spec=outer_gs[4], hspace=HSPACE_VIOLIN,
    )

    norms = {}
    for m in METRICS:
        vmin, vmax = df[m].quantile([0.02, 0.98])
        norms[m] = Normalize(vmin=vmin, vmax=vmax)

    panel_letters_map = [chr(ord("a") + i) for i in range(n_map_rows * 2)]
    li = 0
    for r, year in enumerate(YEARS):
        for c, metric in enumerate(METRICS):
            ax = fig.add_subplot(maps_gs[r, c])
            sub = df[df["year"] == year]
            _draw_one_map(ax, world, sub, metric, norms[metric], MAP_CMAP[metric])
            ax.text(-0.02, 1.00
                    , panel_letters_map[li], transform=ax.transAxes,
                    fontsize=13, fontweight="bold", va="bottom", ha="right")
            if r == 0:
                ax.set_title(METRIC_LABELS[metric], fontsize=12)
            if c == 0:
                ax.set_ylabel(str(year), fontsize=12)
            li += 1

    for c, metric in enumerate(METRICS):
        cax = fig.add_subplot(cbar_gs[0, c])
        cax.set_axis_off()
        sm = ScalarMappable(norm=norms[metric], cmap=MAP_CMAP[metric])
        cb = fig.colorbar(sm, ax=cax, orientation="horizontal",
                           fraction=1.0, pad=0.0, aspect=CBAR_THICKNESS_ASPECT)
        cb.ax.tick_params(labelsize=8)


    map_x_offset_in = -0.02 * col_width_in
    violin_width_in = avail_width_in  
    violin_x_offset_frac = map_x_offset_in / violin_width_in

    panel_letters_violin = ["k", "l"]
    for i, metric in enumerate(METRICS):
        ax = fig.add_subplot(violin_gs[i, 0])
        sub_metric = df[["continent", "year", metric]].dropna()
        _draw_violin_row(ax, sub_metric, metric)
        ax.text(violin_x_offset_frac, 1.02, panel_letters_violin[i], transform=ax.transAxes,
                fontsize=13, fontweight="bold", va="bottom", ha="right")

    return fig


def main():
    world = load_world()
    df = load_data()
    print(f"[数据] 共 {len(df)} 行")

    fig = build_combined_figure(df, world)
    _save(fig, OUT_DIR, OUT_NAME)
    plt.close(fig)
    print("\n组合图完成。")


if __name__ == "__main__":
    main()