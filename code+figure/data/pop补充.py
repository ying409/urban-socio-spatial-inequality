"""
pop_filter_patch.py  ——  用 GHS-POP 补全缺失国家的人口数据
================================================================
针对以下国家在 LandScan 中人口为 0 的问题，改用 GHS-POP 数据源重新计算：
  Bolivia, Brunei, DRC, Congo, Curaçao, Israel, Jamaica,
  Korea (South & North), Kuwait, Laos, Lesotho, Moldova,
  North Macedonia, Palestine, Qatar, Eswatini, Syria,
  Trinidad and Tobago, Türkiye, Taiwan, Tanzania

流程：
  1. 读取已有 city_population.csv
  2. 识别 pop_max == 0 的记录（或指定国家）
  3. 对这些记录用 GHS-POP .tif（从 zip 解压）重新做 zonal statistics
  4. 合并回原 CSV，输出 city_population_patched.csv

用法：
  python pop_filter_patch.py
================================================================
"""

from __future__ import annotations

import time
import zipfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
from shapely.geometry import mapping

warnings.filterwarnings("ignore")

# ================================================================
# CONFIG
# ================================================================
OUT             = Path(r"F:\output")
GADM_TEMP       = OUT / "temp" / "gadm"
INPUT_CSV       = OUT / "city_population.csv"
OUTPUT_CSV      = OUT / "city_population_patched.csv"
GHS_TEMP        = OUT / "temp" / "ghs_pop"

GHS_ZIP = {
    2000: Path(r"F:\全球数据集\GHS-POP\GHS_POP_E2000_GLOBE_R2023A_54009_100_V1_0.zip"),
    2005: Path(r"F:\全球数据集\GHS-POP\GHS_POP_E2005_GLOBE_R2023A_54009_100_V1_0.zip"),
    2010: Path(r"F:\全球数据集\GHS-POP\GHS_POP_E2010_GLOBE_R2023A_54009_100_V1_0.zip"),
    2015: Path(r"F:\全球数据集\GHS-POP\GHS_POP_E2015_GLOBE_R2023A_54009_100_V1_0.zip"),
    2020: Path(r"F:\全球数据集\GHS-POP\GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0.zip"),
}

TIME_POINTS = [2000, 2005, 2010, 2015, 2020]

# 需要补全的国家 —— 用 GADM NAME_0 字段匹配（同时兼容多种写法）
TARGET_COUNTRY_NAMES = {
    # GADM NAME_0 可能的写法（小写后匹配）
    "bolivia",
    "plurinational state of bolivia",
    "brunei",
    "brunei darussalam",
    "democratic republic of the congo",
    "congo, the democratic republic of the",
    "dr congo",
    "drc",
    "congo",                         # 视情况，避免误伤Republic of Congo可单独处理
    "curaçao",
    "curacao",
    "israel",
    "jamaica",
    "korea",
    "republic of korea",
    "korea, republic of",
    "south korea",
    "kuwait",
    "laos",
    "lao people's democratic republic",
    "lao pdr",
    "lesotho",
    "moldova",
    "republic of moldova",
    "moldova, republic of",
    "north macedonia",
    "macedonia",
    "korea, democratic people's republic of",
    "north korea",
    "democratic people's republic of korea",
    "palestine",
    "state of palestine",
    "west bank",           # GADM 有时单独列出
    "qatar",
    "eswatini",
    "swaziland",           # 旧名
    "syria",
    "syrian arab republic",
    "trinidad and tobago",
    "turkey",
    "türkiye",
    "taiwan",
    "taiwan, province of china",
    "tanzania",
    "united republic of tanzania",
    "tanzania, united republic of",
}

MIN_POPULATION = 100_000


# ================================================================
# 工具函数
# ================================================================

def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {msg}")


def _extract_ghs(year: int) -> Path:
    """解压 GHS-POP zip，返回 .tif 路径。"""
    dest = GHS_TEMP / str(year)
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / ".extracted"

    if not marker.exists():
        zip_path = GHS_ZIP[year]
        if not zip_path.exists():
            raise FileNotFoundError(f"GHS-POP zip 不存在：{zip_path}")
        _log(f"  解压 GHS-POP {year} → {dest}")
        with zipfile.ZipFile(str(zip_path), "r") as z:
            z.extractall(str(dest))
        marker.touch()

    tifs = list(dest.rglob("*.tif"))
    if not tifs:
        raise FileNotFoundError(f"GHS-POP {year} 解压后未找到 .tif 文件：{dest}")
    return tifs[0]


def _get_gdf_for_target_countries() -> gpd.GeoDataFrame:
    """从已解压的 GADM gdb 读取目标国家的 ADM_2 边界。"""
    gdbs = list(GADM_TEMP.rglob("*.gdb"))
    if not gdbs:
        raise FileNotFoundError(
            f"未找到 GADM .gdb，请先运行 pop_filter.py 完成解压：{GADM_TEMP}"
        )
    gdb = gdbs[0]
    _log(f"读取 GADM：{gdb}")
    gdf = gpd.read_file(str(gdb), layer="gadm")
    gdf = gdf[gdf["GID_2"].notna() & (gdf["GID_2"] != "")].copy()

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    # 用小写国家名筛选
    gdf["_name0_lower"] = gdf["NAME_0"].fillna("").str.lower().str.strip()
    mask = gdf["_name0_lower"].isin(TARGET_COUNTRY_NAMES)
    gdf_target = gdf[mask].copy()
    _log(f"目标国家 ADM_2 数量：{len(gdf_target)}")

    # 打印实际匹配到的国家，便于核验
    matched = sorted(gdf_target["NAME_0"].unique())
    _log(f"实际匹配国家（{len(matched)} 个）：")
    for c in matched:
        _log(f"    {c}")

    return gdf_target


def _reproject_geom_to_src_crs(gdf: gpd.GeoDataFrame,
                                 src: rasterio.DatasetReader) -> gpd.GeoDataFrame:
    """将 GeoDataFrame 投影到栅格的 CRS。"""
    src_crs = src.crs
    if gdf.crs != src_crs:
        return gdf.to_crs(src_crs)
    return gdf


def _zonal_sum(geom, src: rasterio.DatasetReader) -> float:
    """对单个几何体做 zonal statistics（求和），处理负值和 nodata。"""
    try:
        nodata = src.nodata if src.nodata is not None else -9999
        out_image, _ = rio_mask(src, [mapping(geom)], crop=True, nodata=nodata)
        arr = out_image[0].astype(np.float64)
        # 屏蔽 nodata 和负值
        arr[arr == nodata] = 0
        arr[arr < 0] = 0
        return float(arr.sum())
    except Exception:
        return 0.0


# ================================================================
# 主流程
# ================================================================

def main():
    t_all = time.time()
    _log("=" * 60)
    _log("pop_filter_patch.py  ——  GHS-POP 补全缺失国家人口")
    _log("=" * 60)

    # ----------------------------------------------------------------
    # Step 0：检查输入
    # ----------------------------------------------------------------
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"原始 CSV 不存在，请先运行 pop_filter.py：{INPUT_CSV}")

    df_orig = pd.read_csv(INPUT_CSV)
    _log(f"原始记录数：{len(df_orig):,}")

    # ----------------------------------------------------------------
    # Step 1：读取 GADM 目标国家边界
    # ----------------------------------------------------------------
    _log("\nStep 1：读取目标国家 ADM_2 边界...")
    gdf_target = _get_gdf_for_target_countries()

    if len(gdf_target) == 0:
        _log("警告：未匹配到任何目标国家！请检查 GADM NAME_0 字段和 TARGET_COUNTRY_NAMES。")
        _log("以下是 GADM 中所有国家名称（前50个，供参考）：")
        gdbs = list(GADM_TEMP.rglob("*.gdb"))
        gdf_all = gpd.read_file(str(gdbs[0]), layer="gadm")
        all_names = sorted(gdf_all["NAME_0"].dropna().unique())
        for n in all_names[:50]:
            print(f"    {n}")
        return

    # ----------------------------------------------------------------
    # Step 2：逐年份做 zonal statistics（GHS-POP 为 Mollweide 投影）
    # ----------------------------------------------------------------
    _log("\nStep 2：GHS-POP zonal statistics（逐年份）...")
    pop_new: dict[str, list[float]] = {f"pop_{y}": [] for y in TIME_POINTS}

    for year in TIME_POINTS:
        col = f"pop_{year}"
        tif = _extract_ghs(year)
        _log(f"  {year}：{tif.name}")
        t0 = time.time()

        with rasterio.open(str(tif)) as src:
            gdf_proj = _reproject_geom_to_src_crs(gdf_target, src)
            total = len(gdf_proj)
            pops = []
            for i, (_, row) in enumerate(gdf_proj.iterrows()):
                pop = _zonal_sum(row.geometry, src)
                pops.append(pop)
                if (i + 1) % 500 == 0:
                    elapsed = time.time() - t0
                    eta = elapsed / (i + 1) * (total - i - 1)
                    print(f"\r    {i+1:,}/{total:,}  "
                          f"耗时={elapsed:.0f}s  ETA={eta:.0f}s", end="")
            print()

        pop_new[col] = pops
        _log(f"  {year} 完成  {time.time()-t0:.0f}s")

    # ----------------------------------------------------------------
    # Step 3：构建补丁 DataFrame，以 GID_2 为唯一键
    # ----------------------------------------------------------------
    _log("\nStep 3：整理补丁数据...")

    def _iso3_to_iso2(iso3: str) -> str:
        try:
            import pycountry
            c = pycountry.countries.get(alpha_3=iso3.upper())
            return c.alpha_2 if c else ""
        except Exception:
            return ""

    patch_df = gdf_target[["GID_2", "NAME_2", "NAME_0", "GID_0"]].copy().reset_index(drop=True)
    patch_df["city"]    = patch_df["NAME_2"].fillna("")
    patch_df["country"] = patch_df["NAME_0"].fillna("")
    patch_df["iso2"]    = patch_df["GID_0"].str.upper().str.strip().apply(_iso3_to_iso2)

    for col, vals in pop_new.items():
        patch_df[col] = vals

    patch_df["pop_max"] = patch_df[[f"pop_{y}" for y in TIME_POINTS]].max(axis=1)

    # 统计
    _log(f"  补丁记录数：{len(patch_df):,}")
    zero_after = (patch_df["pop_max"] == 0).sum()
    _log(f"  补丁后仍为 0 的记录：{zero_after}（可能为无人区或数据盲区）")

    # ----------------------------------------------------------------
    # Step 4：将补丁合并回原始 CSV
    # ----------------------------------------------------------------
    _log("\nStep 4：合并回原始 CSV...")

    # 原始 CSV 中，用 country + city 作为匹配键（与 GADM NAME_0/NAME_2 对应）
    # 先把目标国家的旧记录从原始 CSV 中移除，再追加新的补丁记录
    target_countries_in_orig = df_orig["country"].str.lower().str.strip().isin(TARGET_COUNTRY_NAMES)
    df_keep   = df_orig[~target_countries_in_orig].copy()
    df_remove = df_orig[target_countries_in_orig].copy()
    _log(f"  原始 CSV 中目标国家记录数：{len(df_remove):,}")
    _log(f"  保留的其他国家记录数：{len(df_keep):,}")

    patch_out = patch_df[["city", "country", "iso2",
                           "pop_2000", "pop_2005", "pop_2010",
                           "pop_2015", "pop_2020", "pop_max"]].copy()

    df_final = pd.concat([df_keep, patch_out], ignore_index=True)
    _log(f"  合并后总记录数：{len(df_final):,}")

    # ----------------------------------------------------------------
    # Step 5：输出
    # ----------------------------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    _log(f"\n补丁结果已保存 → {OUTPUT_CSV}")

    # 简要统计
    _print_summary(df_final, patch_df)

    elapsed = time.time() - t_all
    _log(f"\n全部完成  {elapsed:.0f}s（{elapsed/60:.1f}min）")


def _print_summary(df_final: pd.DataFrame, patch_df: pd.DataFrame) -> None:
    total    = len(df_final)
    filtered = (df_final["pop_max"] >= MIN_POPULATION).sum()
    _log(f"\n最终筛选统计（阈值={MIN_POPULATION:,}）：")
    _log(f"  全部 ADM_2：{total:,}")
    _log(f"  人口达标：{filtered:,}  ({filtered/total*100:.1f}%)")

    # 补丁国家的统计
    _log(f"\n补丁国家内部统计（GHS-POP）：")
    top = (patch_df[patch_df["pop_max"] >= MIN_POPULATION]
           .groupby("country").size()
           .sort_values(ascending=False))
    for country, cnt in top.items():
        _log(f"  {country:<35} {cnt:>4} 个达标城市")

    # 补丁后仍为 0 的国家（可能真的没数据）
    zero_countries = (patch_df[patch_df["pop_max"] == 0]
                      .groupby("country").size()
                      .sort_values(ascending=False))
    if len(zero_countries):
        _log(f"\n警告：以下国家补丁后仍全部为 0，请人工核查：")
        for c, n in zero_countries.items():
            _log(f"  {c}: {n} 个单元全为 0")


if __name__ == "__main__":
    main()