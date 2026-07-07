# -*- coding: utf-8 -*-

import warnings
from pathlib import Path
from itertools import product
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
import seaborn as sns

try:
    import geopandas as gpd
except ImportError as e:
    raise ImportError(
        "需要 geopandas 才能画底图, 请先执行: pip install geopandas shapely pyogrio"
    ) from e

warnings.filterwarnings("ignore")

# =====================================================================================
# ①
# =====================================================================================

DATA_DIR = Path(r"F:\Q1-data")
FP_GSI_COORDS = DATA_DIR / "gsi_summary_with_coords.xlsx"
FP_BOX_FULL = DATA_DIR / "Boxplot_ContinentStats_Full.xlsx"
FP_BOX_SIMPLE = DATA_DIR / "Boxplot_ContinentStats_Simplified.xlsx"

WORLD_SHP = Path(
    r"F:\全球数据集\world-map-with-correct-china-serbia"
    r"\word-map-with-correct-china-serbia.shp"
)

OUT_DIR = Path(r"F:\Q1-Figures-final")
OUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = [2000, 2005, 2010, 2015, 2020]
METRICS = ["GII", "LII"]
METRIC_LABELS = {"GII": "GII", "LII": "LII"}
COL_LON = "lon"
COL_LAT = "lat"
COL_YEAR = "year"
COL_CONTINENT = "continent"
CONTINENT_ORDER = ["Africa", "Asia", "Europe", "North America", "South America", "Oceania"]

DPI = 300
FIG_FMT = "png"
FONT_FAMILY = "Arial"
plt.rcParams["font.family"] = FONT_FAMILY
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

MAP_CMAP = {"GII": "viridis", "LII": "plasma"}

CONTINENT_COLORS = {
    "Africa": "#D9A441",
    "Asia": "#C0504D",
    "Europe": "#4F81BD",
    "North America": "#77A869",
    "South America": "#8064A2",
    "Oceania": "#4BACC6",
}

YEAR_COLORS = {
    2000: "#B94A48",
    2005: "#E2A13D",
    2010: "#EFE2AE",
    2015: "#A9D6CF",
    2020: "#3F7D7A",
}

LON_MIN, LON_MAX = -180, 180
LAT_MIN, LAT_MAX = -60, 85
MAP_BOX_ASPECT = (LAT_MAX - LAT_MIN) / (LON_MAX - LON_MIN)
LABEL_MODES = [("labeled", True), ("clean", False)]
BORDER_MODES = [("bordered", True), ("noborder", False)]


# =====================================================================================
# ②
# =====================================================================================

def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    transparent_path = path.parent / f"{path.stem}_transparent{path.suffix}"
    white_path = path.parent / f"{path.stem}_white{path.suffix}"

    fig.savefig(transparent_path, dpi=DPI, bbox_inches="tight", transparent=True)
    fig.savefig(white_path, dpi=DPI, bbox_inches="tight", transparent=False, facecolor="white")

    print(f"  已保存: {transparent_path}")
    print(f"  已保存: {white_path}")


def strip_axes_text(ax):
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels([])
    ax.set_yticklabels([])


def apply_border(ax, border: bool):
    if not border:
        for spine in ax.spines.values():
            spine.set_visible(False)


def strip_colorbar_text(cb):
    cb.set_label("")


def remove_legend(ax):
    leg = ax.get_legend()
    if leg is not None:
        leg.remove()


def make_swatch_legend(ax, colors_dict, keys, labeled, **legend_kwargs):
    handles = [Patch(facecolor=colors_dict[k], edgecolor="black",
                      label=str(k) if labeled else "") for k in keys]
    return ax.legend(handles=handles, **legend_kwargs)


def load_world():
    print(f"读取底图: {WORLD_SHP}")
    return gpd.read_file(WORLD_SHP)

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
    "australia/oceania": "Oceania",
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


def load_data() -> pd.DataFrame:
    """读取原始逐点数据, 同时供地图 和 箱线图/小提琴图 使用。"""
    df_raw = pd.read_excel(FP_GSI_COORDS)
    print(f"[数据] 读取到 {FP_GSI_COORDS.name}, 列名: {list(df_raw.columns)}")

    df = df_raw.rename(columns={
        COL_LON: "lon", COL_LAT: "lat", COL_YEAR: "year", COL_CONTINENT: "continent",
    })
    keep_cols = ["lon", "lat", "year", "continent"] + METRICS
    if "country" in df.columns:
        keep_cols.append("country")
    missing = [c for c in keep_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"gsi_summary_with_coords.xlsx 缺少列: {missing}, "
            f"请检查①参数配置区列名映射。当前实际列名: {list(df.columns)}"
        )
    df = df[keep_cols].copy()
    df = df[df["year"].isin(YEARS)]

    print("[诊断] 原始 continent 列取值计数(归一化前):")
    print(df["continent"].value_counts(dropna=False).to_string())

    df["continent"] = df["continent"].apply(_normalize_continent)
    if "country" in df.columns:
        df["continent"] = [
            _split_americas(c, ctry) for c, ctry in zip(df["continent"], df["country"])
        ]
    else:
        print("[警告] 数据里没有 country 列, 无法自动拆分 'Americas' 这类合并写法。")

    print("[诊断] 归一化/拆分后的 continent 列取值计数:")
    print(df["continent"].value_counts(dropna=False).to_string())

    missing_continents = [c for c in CONTINENT_ORDER if c not in df["continent"].unique()]
    if missing_continents:
        print(f"[警告] 仍然缺少以下大洲的数据, 请检查原表: {missing_continents}")

    df = df.reset_index(drop=True)
    return df


# =====================================================================================
# ③
# =====================================================================================

def _draw_one_map(ax, world, sub, metric, norm, cmap, labeled, border):
    world.boundary.plot(ax=ax, linewidth=0.4, color="grey", zorder=1)
    ax.scatter(
        sub["lon"], sub["lat"], c=sub[metric], cmap=cmap, norm=norm,
        s=4, linewidths=0, zorder=2,
    )
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_box_aspect(MAP_BOX_ASPECT)
    ax.set_xticks([])
    ax.set_yticks([])
    apply_border(ax, border)


def make_maps(df: pd.DataFrame, world):
    print("\n=== 正在生成 图1: 地图 (5年 × GII/LII) ===")
    out_root = OUT_DIR / "Fig1_Map"

    norms = {}
    for m in METRICS:
        vmin, vmax = df[m].quantile([0.02, 0.98])
        norms[m] = Normalize(vmin=vmin, vmax=vmax)

    panel_letters = [chr(ord("a") + i) for i in range(len(YEARS) * len(METRICS))]

    for (lmode, labeled), (bmode, border) in product(LABEL_MODES, BORDER_MODES):
        annotate = labeled or (lmode == "clean" and bmode == "bordered")

        fig, axes = plt.subplots(
            len(YEARS), len(METRICS),
            figsize=(6 * len(METRICS), (6 * MAP_BOX_ASPECT + 0.3) * len(YEARS)),
            constrained_layout=True,
        )
        li = 0
        for r, year in enumerate(YEARS):
            for c, metric in enumerate(METRICS):
                ax = axes[r, c]
                sub = df[df["year"] == year]
                _draw_one_map(ax, world, sub, metric, norms[metric], MAP_CMAP[metric], labeled, border)
                if annotate:
                    ax.text(-0.02, 1.05, panel_letters[li], transform=ax.transAxes,
                            fontsize=13, fontweight="bold", va="bottom", ha="right")
                    if r == 0:
                        ax.set_title(METRIC_LABELS[metric], fontsize=12)
                    if c == 0:
                        ax.set_ylabel(str(year), fontsize=12)
                li += 1

        for c, metric in enumerate(METRICS):
            sm = ScalarMappable(norm=norms[metric], cmap=MAP_CMAP[metric])
            cb = fig.colorbar(sm, ax=list(axes[:, c]), orientation="horizontal",
                               shrink=0.6, pad=0.02, aspect=35)
            if annotate:
                cb.set_label(METRIC_LABELS[metric], fontsize=10)
            else:
                strip_colorbar_text(cb)
            if not border:
                cb.outline.set_visible(False)

        _save(fig, out_root / f"Map_panel_{lmode}_{bmode}.{FIG_FMT}")
        plt.close(fig)

    for (lmode, labeled), (bmode, border) in product(LABEL_MODES, BORDER_MODES):
        idx = 0
        for year in YEARS:
            for metric in METRICS:
                fig, ax = plt.subplots(figsize=(6, 6 * MAP_BOX_ASPECT + 1.0), constrained_layout=True)
                sub = df[df["year"] == year]
                _draw_one_map(ax, world, sub, metric, norms[metric], MAP_CMAP[metric], labeled, border)
                sm = ScalarMappable(norm=norms[metric], cmap=MAP_CMAP[metric])
                cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.046, pad=0.06)
                if labeled:
                    ax.set_title(f"{METRIC_LABELS[metric]} - {year}", fontsize=12)
                    cb.set_label(METRIC_LABELS[metric], fontsize=10)
                    ax.text(-0.02, 1.05, panel_letters[idx], transform=ax.transAxes,
                            fontsize=13, fontweight="bold", va="bottom", ha="right")
                else:
                    strip_colorbar_text(cb)
                if not border:
                    cb.outline.set_visible(False)
                fname = f"Map_{metric}_{year}_{lmode}_{bmode}.{FIG_FMT}"
                _save(fig, out_root / "individual" / fname)
                plt.close(fig)
                idx += 1


# =====================================================================================
# ④
# =====================================================================================

def _draw_dist_A(ax, sub_year_df, metric, kind, labeled, border):
    palette = [CONTINENT_COLORS[c] for c in CONTINENT_ORDER]
    common = dict(data=sub_year_df, x="continent", y=metric, order=CONTINENT_ORDER, ax=ax)

    if kind == "box":
        sns.boxplot(
            **common, palette=palette, width=0.6, showmeans=True, fliersize=1.5, linewidth=0.8,
            meanprops=dict(marker="o", markerfacecolor="white", markeredgecolor="black", markersize=5),
        )
    else:  # violin
        sns.violinplot(
            **common, palette=palette, cut=0, linewidth=0.8, inner=None, density_norm="width",
        )
        medians = sub_year_df.groupby("continent")[metric].median()
        for i, cont in enumerate(CONTINENT_ORDER):
            if cont in medians.index:
                ax.hlines(medians.loc[cont], i - 0.28, i + 0.28,
                          colors="white", linewidth=1.6, zorder=5)

    if labeled:
        ax.set_xlabel("")
        ax.set_ylabel(metric, fontsize=10)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
    else:
        strip_axes_text(ax)
    apply_border(ax, border)


def make_dist_style_A(df: pd.DataFrame, kind: str):
    label = "Boxplot" if kind == "box" else "Violin"
    print(f"\n=== 正在生成 图2: {label}-样式A (附件2风格, 5×2网格, 六大洲) ===")
    out_root = OUT_DIR / f"Fig2_{label}_StyleA"
    panel_letters = [chr(ord("a") + i) for i in range(len(YEARS) * len(METRICS))]

    # ---------- panel  ----------
    for (lmode, labeled), (bmode, border) in product(LABEL_MODES, BORDER_MODES):
        fig, axes = plt.subplots(
            len(YEARS), len(METRICS), figsize=(4.4 * len(METRICS), 2.6 * len(YEARS)),
            constrained_layout=True,
        )
        li = 0
        for r, year in enumerate(YEARS):
            for c, metric in enumerate(METRICS):
                ax = axes[r, c]
                sub = df[df["year"] == year]
                _draw_dist_A(ax, sub, metric, kind, labeled, border)
                if labeled:
                    ax.text(-0.06, 1.08, panel_letters[li], transform=ax.transAxes,
                            fontsize=12, fontweight="bold", va="bottom", ha="right")
                    if r == 0:
                        ax.set_title(f"{METRIC_LABELS[metric]} by continent", fontsize=11)
                    if c == 0:
                        ax.set_ylabel(f"{year}\n{metric}", fontsize=10)
                li += 1
        _save(fig, out_root / f"{label}A_panel_{lmode}_{bmode}.{FIG_FMT}")
        plt.close(fig)

    # ---------- individual  ----------
    for (lmode, labeled), (bmode, border) in product(LABEL_MODES, BORDER_MODES):
        idx = 0
        for year in YEARS:
            for metric in METRICS:
                fig, ax = plt.subplots(figsize=(4.4, 2.8), constrained_layout=True)
                sub = df[df["year"] == year]
                _draw_dist_A(ax, sub, metric, kind, labeled, border)
                if labeled:
                    ax.set_title(f"{METRIC_LABELS[metric]} - {year}", fontsize=11)
                    ax.text(-0.06, 1.08, panel_letters[idx], transform=ax.transAxes,
                            fontsize=12, fontweight="bold", va="bottom", ha="right")
                fname = f"{label}A_{metric}_{year}_{lmode}_{bmode}.{FIG_FMT}"
                _save(fig, out_root / "individual" / fname)
                plt.close(fig)
                idx += 1


# =====================================================================================
# ⑤
# =====================================================================================

def _draw_box_B(ax, df_metric, metric, labeled, border):
    common = dict(
        data=df_metric, x="continent", y=metric, order=CONTINENT_ORDER,
        hue="year", hue_order=YEARS, palette=YEAR_COLORS, ax=ax,
    )
    sns.boxplot(**common, width=0.6, gap=0.15, fliersize=1.0, linewidth=0.6)

    if labeled:
        ax.set_xlabel("")
        ax.set_ylabel(metric, fontsize=11)
        ax.tick_params(axis="x", labelsize=9)
        ax.legend(title="Year", fontsize=8, title_fontsize=9, ncol=len(YEARS), loc="upper right")
    else:
        strip_axes_text(ax)
        remove_legend(ax)
        make_swatch_legend(ax, YEAR_COLORS, YEARS, labeled=False,
                            loc="upper right", handlelength=1.0, handleheight=1.0, frameon=True)
    apply_border(ax, border)


def _draw_violin_B(ax, df_metric, metric, labeled, border):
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
    ax.set_xticklabels(CONTINENT_ORDER)
    ax.set_xlim(-0.6, len(CONTINENT_ORDER) - 0.4)

    if labeled:
        ax.set_xlabel("")
        ax.set_ylabel(metric, fontsize=11)
        ax.tick_params(axis="x", labelsize=9)
        make_swatch_legend(ax, YEAR_COLORS, YEARS, labeled=True,
                            title="Year", fontsize=8, title_fontsize=9,
                            ncol=len(YEARS), loc="upper right")
    else:
        strip_axes_text(ax)
        make_swatch_legend(ax, YEAR_COLORS, YEARS, labeled=False,
                            loc="upper right", handlelength=1.0, handleheight=1.0, frameon=True)
    apply_border(ax, border)


def make_dist_style_B(df: pd.DataFrame, kind: str):
    label = "Boxplot" if kind == "box" else "Violin"
    draw_fn = _draw_box_B if kind == "box" else _draw_violin_B
    print(f"\n=== 正在生成 图3: {label}-样式B (附件3风格, 单幅按年份分组, 六大洲) ===")
    out_root = OUT_DIR / f"Fig3_{label}_StyleB"
    panel_letters = ["a", "b"]

    # ---------- panel  ----------
    for (lmode, labeled), (bmode, border) in product(LABEL_MODES, BORDER_MODES):
        fig, axes = plt.subplots(len(METRICS), 1, figsize=(10, 4.2 * len(METRICS)),
                                  constrained_layout=True)
        for i, metric in enumerate(METRICS):
            ax = axes[i]
            draw_fn(ax, df, metric, labeled, border)
            if labeled:
                ax.text(-0.04, 1.05, panel_letters[i], transform=ax.transAxes,
                        fontsize=13, fontweight="bold", va="bottom", ha="right")
        _save(fig, out_root / f"{label}B_panel_{lmode}_{bmode}.{FIG_FMT}")
        plt.close(fig)

    # ---------- individual ----------
    for (lmode, labeled), (bmode, border) in product(LABEL_MODES, BORDER_MODES):
        for i, metric in enumerate(METRICS):
            fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
            draw_fn(ax, df, metric, labeled, border)
            if labeled:
                ax.set_title(f"{metric} by continent, 2000-2020", fontsize=12)
                ax.text(-0.04, 1.05, panel_letters[i], transform=ax.transAxes,
                        fontsize=13, fontweight="bold", va="bottom", ha="right")
            fname = f"{label}B_{metric}_{lmode}_{bmode}.{FIG_FMT}"
            _save(fig, out_root / "individual" / fname)
            plt.close(fig)


# =====================================================================================
# ⑥
# =====================================================================================

def main():
    world = load_world()
    df = load_data()
    print(f"[数据] 处理完成, 共 {len(df)} 行, 年份: {sorted(df['year'].unique())}, "
          f"大洲: {sorted(df['continent'].unique())}")

    make_maps(df, world)

    make_dist_style_A(df, "box")
    make_dist_style_A(df, "violin")
    make_dist_style_B(df, "box")
    make_dist_style_B(df, "violin")

    print("\n全部图件已生成, 输出目录:")
    print(f"  {OUT_DIR}")


if __name__ == "__main__":
    main()