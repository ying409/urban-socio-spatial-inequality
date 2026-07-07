# export_all_plot_data.py

from pathlib import Path
import pandas as pd

# =========================
# 路径
# =========================
OUTPUT_ROOT = Path(r"C:\Users\matebook\Desktop\社会空间分异\过程记录\output")

OUT_XLSX = Path(
    r"C:\Users\matebook\Desktop\社会空间分异\过程记录\Q3-NEW Figure\all_plot_data.xlsx"
)

TARGET_VARS = {
    "gini_2d": "SSI",
    "gini_3d": "LSI",
    "delta":   "Delta"
}

FEAT_LABELS = {
    "annual_prec":     "Annual Precipitation",
    "impervious":      "Impervious Surface Ratio",
    "land_cover_shdi": "Land-cover Diversity (SHDI)",
    "human_footprint": "Human Footprint Index",
    "gdp_pc":          "GDP per Capita",
    "pop_total":       "Population Total",
}

EXCLUDE_CONTINENTS = {"Unknown"}

# =========================
def load_temporal(target):
    f = OUTPUT_ROOT / target / "shap_temporal_values.csv"
    if not f.exists():
        return None

    df = pd.read_csv(f, index_col=0)

    df.columns = [
        FEAT_LABELS.get(c, c)
        for c in df.columns
    ]

    return df


def load_continent(target):
    f = OUTPUT_ROOT / target / "shap_continent_values.csv"
    if not f.exists():
        return None

    df = pd.read_csv(f, index_col=0)

    df.columns = [
        FEAT_LABELS.get(c, c)
        for c in df.columns
    ]

    df = df[~df.index.isin(EXCLUDE_CONTINENTS)]

    return df


# =========================
with pd.ExcelWriter(
    OUT_XLSX,
    engine="openpyxl"
) as writer:

    for target, target_name in TARGET_VARS.items():

        # ==================================
        # 1 Temporal Raw
        # ==================================
        temporal = load_temporal(target)

        if temporal is not None:

            temporal.to_excel(
                writer,
                sheet_name=f"{target_name}_Temporal"
            )

            # ==========================
            # 2 Bump Chart Rank
            # ==========================
            ranks = temporal.rank(
                axis=1,
                ascending=False
            ).astype(int)

            ranks.to_excel(
                writer,
                sheet_name=f"{target_name}_Rank"
            )

            # ==========================
            # 3 Dumbbell Data
            # ==========================
            first_year = temporal.index.min()
            last_year  = temporal.index.max()

            dumbbell = pd.DataFrame({
                "Feature": temporal.columns,
                str(first_year):
                    temporal.loc[first_year].values,
                str(last_year):
                    temporal.loc[last_year].values,
            })

            dumbbell["Change"] = (
                dumbbell[str(last_year)]
                - dumbbell[str(first_year)]
            )

            dumbbell.to_excel(
                writer,
                sheet_name=f"{target_name}_Dumbbell",
                index=False
            )

            # ==========================
            # 4 Diverging Bar
            # ==========================
            mean_all = temporal.mean(axis=0)

            dev = temporal.subtract(
                mean_all,
                axis=1
            )

            dev.to_excel(
                writer,
                sheet_name=f"{target_name}_Deviation"
            )

            # ==========================
            # 5 Normalized Deviation
            # ==========================
            abs_max = dev.abs().max(axis=0)

            norm_dev = dev.divide(
                abs_max,
                axis=1
            )

            norm_dev.to_excel(
                writer,
                sheet_name=f"{target_name}_NormDev"
            )

        # ==================================
        # 6 Continent Raw
        # ==================================
        continent = load_continent(target)

        if continent is not None:

            continent.to_excel(
                writer,
                sheet_name=f"{target_name}_Continent"
            )

            # ==========================
            # 7 Bubble Heatmap Normalized
            # ==========================
            bubble = continent.div(
                continent.max(axis=0),
                axis=1
            )

            bubble.to_excel(
                writer,
                sheet_name=f"{target_name}_BubbleNorm"
            )

            # ==========================
            # 8 Radar Normalized
            # ==========================
            radar = continent.div(
                continent.max(axis=0),
                axis=1
            )

            radar.to_excel(
                writer,
                sheet_name=f"{target_name}_RadarNorm"
            )

    # ======================================
    # 9 SSI vs LSI Slope Data
    # ======================================
    ssi = load_continent("gini_2d")
    lsi = load_continent("gini_3d")

    if ssi is not None and lsi is not None:

        slope_rows = []

        for continent in ssi.index:

            for feature in ssi.columns:

                slope_rows.append({
                    "Continent": continent,
                    "Feature": feature,
                    "SSI": ssi.loc[continent, feature],
                    "LSI": lsi.loc[continent, feature],
                    "Difference":
                        lsi.loc[continent, feature]
                        - ssi.loc[continent, feature]
                })

        slope_df = pd.DataFrame(slope_rows)

        slope_df.to_excel(
            writer,
            sheet_name="SSI_LSI_Slope",
            index=False
        )

print("=" * 60)
print("✓ 所有图表数据已导出")
print(OUT_XLSX)
print("=" * 60)