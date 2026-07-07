# -*- coding: utf-8 -*-

import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

import Fig3_visualization as F

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
})

OUT_DIR = F.OUT_DIR / "11_composite_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS_5 = F.YEARS_5

LETTER_FONTSIZE = 15
LETTER_X_MAP = -0.03
LEFT, RIGHT = 0.035, 0.985
LETTER_COL_X = LEFT - 0.020
LETTER_DY_A = 0.004
LETTER_DY_C = 0.010
LETTER_DY_E = 0.008
LETTER_DY_D = 0.010
WSPACE_5 = 0.175
LEGEND_Y = 0.020
BOTTOM_MARGIN = 0.030
GAP_ROW1_ROW2 = 0.049
GAP_CD_TO_E = 0.07
HSPACE_CONT = 0.38
RP_ANNOTATION_FONTSIZE = 9

CONTINENT_ORDER = ["Africa", "Asia", "Europe", "North America", "South America", "Oceania"]


def add_panel_letter(ax, letter, letter_x):
    if not letter:
        return
    ax.text(letter_x, 1.05, rf"$\mathbf{{{letter}}}$", transform=ax.transAxes,
            fontsize=LETTER_FONTSIZE, ha="left", va="bottom", zorder=10)


def add_letter_fixed(fig, ax, letter, x, dy):
    if not letter:
        return
    y = ax.get_position().y1 + dy
    fig.text(x, y, rf"$\mathbf{{{letter}}}$",
              fontsize=LETTER_FONTSIZE, ha="left", va="bottom", zorder=10)


def boost_rp_annotation_fontsize(ax, fontsize=RP_ANNOTATION_FONTSIZE):
    for txt in ax.texts:
        content = txt.get_text().lower()
        if ("r =" in content) or ("r=" in content) or content.strip().startswith("p") or "p <" in content or "p<" in content:
            txt.set_fontsize(fontsize)


def make_continent_panel(ax, cpl_df, continent):
    sub = cpl_df[(cpl_df["continent"] == continent) & (cpl_df["year"].isin(YEARS_5))]
    grp = sub.groupby("year")[["gii", "lii"]].mean().reindex(YEARS_5)

    color_gii = F.mcolors.to_hex(F.CMAP_GII(0.45))
    color_lii = F.mcolors.to_hex(F.CMAP_LII(0.55))

    ax.plot(YEARS_5, grp["gii"].to_numpy(), color=color_gii, marker="o",
            markersize=5, linewidth=1.9, label="GII", zorder=3)
    ax.plot(YEARS_5, grp["lii"].to_numpy(), color=color_lii, marker="s",
            markersize=5, linewidth=1.9, label="LII", zorder=3)

    ax.set_xticks(YEARS_5)
    ax.set_xticklabels([str(y) for y in YEARS_5], rotation=40, ha="right")
    pad = (YEARS_5[-1] - YEARS_5[0]) * 0.04
    ax.set_xlim(YEARS_5[0] - pad, YEARS_5[-1] + pad)

    title_color = F.CONTINENT_COLORS.get(continent, "#333333")
    ax.set_title(continent, fontweight="bold", color=title_color, pad=6)

    if continent == "North America":
        ax.legend(frameon=False, loc="best", fontsize=9)


def make_pyramid_multiyear_panel_notitle(ax, df, n_top=5, step=0.55, height=0.40,
                                         year_y_shift=-0.25):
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
        year_color = F.TOPJOURNAL_YEAR_COLORS[yi % len(F.TOPJOURNAL_YEAR_COLORS)]
        y0 = y_cursor
        yy = y0 + F.np.arange(n_rows)[::-1] * step

        if len(top_lii):
            ax.barh(yy[:len(top_lii)], top_lii["delta"], color=year_color,
                    height=height, zorder=3, alpha=0.92)
            for yv, v, name in zip(yy[:len(top_lii)], top_lii["delta"], top_lii["city"]):
                ax.text(v + 0.002, yv, f"{name}  {v:+.3f}", va="center", ha="left", fontsize=9)
        if len(top_gii):
            ax.barh(yy[:len(top_gii)], top_gii["delta"], color=year_color,
                    height=height, zorder=3, alpha=0.92)
            for yv, v, name in zip(yy[:len(top_gii)], top_gii["delta"], top_gii["city"]):
                ax.text(v - 0.002, yv, f"{name}  {v:+.3f}", va="center", ha="right", fontsize=9)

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
    ax.set_xlim(-xmax * 1.5, xmax * 1.5)
    ax.set_ylim(year_segments[0][0] - 0.2, year_segments[-1][1] + 0.2)
    ax.set_yticks([])

    for (y_lo, y_hi, y_mid, yr, year_color) in year_segments[:-1]:
        ax.axhline(y_hi + gap / 2, color="#D5D5D5", linewidth=0.6, zorder=1)
    for (y_lo, y_hi, y_mid, yr, year_color) in year_segments:
        ax.text(-xmax * 1.43, y_mid + year_y_shift, str(int(yr)),
                fontsize=11, fontweight="bold",
                color=year_color, va="center", ha="left")
    ax.text(0.02, 1.02, "GII dominant", transform=ax.transAxes, fontsize=10,
            color="#555555", ha="left", va="bottom", fontweight="bold")
    ax.text(0.98, 1.02, "LII dominant", transform=ax.transAxes, fontsize=10,
            color="#555555", ha="right", va="bottom", fontweight="bold")

    ax.set_xlabel(r"$\Delta$ = LII $-$ GII")


def figure_new_composite():
    delta_df, delta_cm = F.load_delta_data()
    lon = delta_df[delta_cm["lon"]].to_numpy()
    lat = delta_df[delta_cm["lat"]].to_numpy()
    gii_d = delta_df[delta_cm["gii_delta"]].to_numpy()
    lii_d = delta_df[delta_cm["lii_delta"]].to_numpy()
    vmax = F.np.nanmax(F.np.abs(F.np.concatenate([gii_d, lii_d])))

    pyr_df = F.load_pyramid_data()
    cpl_df = F.load_coupling_data()

    continent_grid = [
        ("Africa", 0, 0), ("Asia", 0, 1), ("Europe", 0, 2),
        ("North America", 1, 0), ("South America", 1, 1), ("Oceania", 1, 2),
    ]

    for frame in (True, False):
        ftag = "framed" if frame else "frameless"

        fig = plt.figure(figsize=(19, 18.2), constrained_layout=False)
        fig.patch.set_alpha(0.0)

        gs_top_bottom = 0.745
        gs_outer_top = gs_top_bottom - GAP_ROW1_ROW2

        gs_top = gridspec.GridSpec(
            1, 10, figure=fig,
            left=LEFT, right=RIGHT, top=0.975, bottom=gs_top_bottom,
        )

        gs_outer = gridspec.GridSpec(
            2, 1, figure=fig, height_ratios=[2.05, 1.15], hspace=GAP_CD_TO_E,
            left=LEFT, right=RIGHT, top=gs_outer_top, bottom=BOTTOM_MARGIN,
        )

        ax_a = fig.add_subplot(gs_top[0, 0:5])
        ax_b = fig.add_subplot(gs_top[0, 5:10])
        sc1 = F.make_bubble_panel(ax_a, lon, lat, gii_d, vmax, F.CMAP_GII,
                                   "ΔGII (2020 - 2000)", None)
        sc2 = F.make_bubble_panel(ax_b, lon, lat, lii_d, vmax, F.CMAP_LII,
                                   "ΔLII (2020 - 2000)", None)
        F.style_axis(ax_a, frame, is_map=True)
        F.style_axis(ax_b, frame, is_map=True)

        ax_a.set_anchor("W")
        ax_b.set_anchor("E")

        add_letter_fixed(fig, ax_a, "a", LETTER_COL_X, LETTER_DY_A)
        add_panel_letter(ax_b, "b", LETTER_X_MAP)

        cax1 = ax_a.inset_axes([0.15, -0.11, 0.7, 0.03])
        cax2 = ax_b.inset_axes([0.15, -0.11, 0.7, 0.03])
        fig.colorbar(sc1, cax=cax1, orientation="horizontal")
        fig.colorbar(sc2, cax=cax2, orientation="horizontal")

        gs_cd5 = gridspec.GridSpecFromSubplotSpec(
            1, 5, subplot_spec=gs_outer[0], wspace=WSPACE_5
        )
        gs_e5 = gridspec.GridSpecFromSubplotSpec(
            1, 5, subplot_spec=gs_outer[1], wspace=WSPACE_5
        )


        gs_continents = gridspec.GridSpecFromSubplotSpec(
            2, 3, subplot_spec=gs_cd5[0, 0:3], wspace=WSPACE_5, hspace=HSPACE_CONT
        )

        ax_first_continent = None
        for continent, row, col in continent_grid:
            ax = fig.add_subplot(gs_continents[row, col])
            make_continent_panel(ax, cpl_df, continent)
            F.style_axis(ax, frame, is_map=False)
            if continent == "Africa":
                ax_first_continent = ax

        ax_d = fig.add_subplot(gs_cd5[0, 3:5])
        make_pyramid_multiyear_panel_notitle(ax_d, pyr_df, n_top=5)
        F.style_axis(ax_d, frame, is_map=False)

        add_letter_fixed(fig, ax_first_continent, "c", LETTER_COL_X, LETTER_DY_C)
        y_d = ax_first_continent.get_position().y1 + LETTER_DY_D
        fig.text(ax_d.get_position().x0 - 0.045, y_d, r"$\mathbf{d}$",
                  fontsize=LETTER_FONTSIZE, ha="left", va="bottom", zorder=10)

        cpl_axes = []
        ax_first_coupling = None
        for i, yr in enumerate(YEARS_5):
            ax = fig.add_subplot(gs_e5[0, i])
            sub = cpl_df[cpl_df["year"] == yr]
            if sub.empty:
                ax.axis("off")
                continue
            F.make_coupling_panel(ax, sub, yr, letter=None)
            boost_rp_annotation_fontsize(ax)
            F.style_axis(ax, frame, is_map=False)
            cpl_axes.append(ax)
            if i == 0:
                ax_first_coupling = ax

        if ax_first_coupling is not None:
            add_letter_fixed(fig, ax_first_coupling, "e", LETTER_COL_X, LETTER_DY_E)

        legend_handles = [
            Line2D([0], [0], marker="o", linestyle="", markersize=7,
                    color=F.CONTINENT_COLORS[c], label=c)
            for c in CONTINENT_ORDER if c in F.CONTINENT_COLORS
        ]
        if legend_handles:
            fig.legend(handles=legend_handles, loc="lower center",
                       ncol=len(legend_handles), bbox_to_anchor=(0.5, LEGEND_Y),
                       frameon=False)

        out_path = OUT_DIR / f"Fig_new_composite_v9_{ftag}.png"
        fig.savefig(out_path, transparent=True, bbox_inches="tight", pad_inches=0.05)
        print(f"[saved] {out_path}")
        plt.close(fig)


if __name__ == "__main__":
    figure_new_composite()