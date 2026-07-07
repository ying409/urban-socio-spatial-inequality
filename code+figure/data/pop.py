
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
from shapely.geometry import mapping

warnings.filterwarnings("ignore")

# ================================================================
# CONFIG
# ================================================================
OUT          = Path(r"F:\output")
GADM_ZIP     = Path(r"F:\全球数据集\全球行政边界\gadm_410-gdb.zip")
GADM_TEMP    = OUT / "temp" / "gadm"
OUTPUT_CSV   = OUT / "city_population.csv"
MIN_POPULATION = 100_000   # 筛选阈值，10万

LANDSCAN = {
    2000: Path(r"F:\output\temp\landscan_2000\landscan-global-2000.tif"),
    2005: Path(r"F:\output\temp\landscan_2005\landscan-global-2005.tif"),
    2010: Path(r"F:\output\temp\landscan_2010\landscan-global-2010.tif"),
    2015: Path(r"F:\output\temp\landscan_2015\landscan-global-2015.tif"),
    2020: Path(r"F:\output\temp\landscan_2020\landscan-global-2020.tif"),
}

TIME_POINTS = [2000, 2005, 2010, 2015, 2020]


# ================================================================
# 工具
# ================================================================

def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {msg}")


def _ensure_gadm_extracted() -> Path:
    marker = GADM_TEMP / ".extracted"
    if marker.exists():
        gdbs = list(GADM_TEMP.rglob("*.gdb"))
        if gdbs:
            return gdbs[0]

    if not GADM_ZIP.exists():
        raise FileNotFoundError(f"GADM zip 不存在：{GADM_ZIP}")

    _log(f"解压 GADM gdb...")
    GADM_TEMP.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(GADM_ZIP), "r") as z:
        z.extractall(str(GADM_TEMP))
    marker.touch()

    gdbs = list(GADM_TEMP.rglob("*.gdb"))
    if not gdbs:
        raise FileNotFoundError("解压后未找到 .gdb 文件")
    return gdbs[0]


def _iso3_to_iso2(iso3: str) -> str:
    try:
        import pycountry
        c = pycountry.countries.get(alpha_3=iso3.upper())
        return c.alpha_2 if c else ""
    except Exception:
        return ""


def _zonal_sum(gdf_row, src) -> float:
    try:
        geom = [mapping(gdf_row.geometry)]
        out_image, _ = rio_mask(src, geom, crop=True, nodata=0)
        arr = out_image[0].astype(np.float64)
        arr[arr < 0] = 0   # LandScan 无效值处理
        return float(arr.sum())
    except Exception:
        return 0.0


# ================================================================
# 主流程
# ================================================================

def main():
    t_all = time.time()
    _log("=" * 60)
    _log("pop_filter.py  ——  LandScan × GADM ADM_2 人口统计")
    _log("=" * 60)

    # 检查 LandScan 文件
    for year, path in LANDSCAN.items():
        if not path.exists():
            raise FileNotFoundError(f"LandScan {year} 不存在：{path}")
    _log("LandScan 文件检查通过")

    # 断点续跑：如果已有结果直接加载
    if OUTPUT_CSV.exists():
        _log(f"发现已有结果：{OUTPUT_CSV}")
        df_exist = pd.read_csv(OUTPUT_CSV)
        _log(f"已有 {len(df_exist)} 条记录，直接输出筛选结果")
        _print_summary(df_exist)
        return

    # ----------------------------------------------------------------
    # Step 1：读取 GADM ADM_2
    # ----------------------------------------------------------------
    _log("Step 1：读取 GADM ADM_2 边界...")
    gdb = _ensure_gadm_extracted()
    gdf = gpd.read_file(str(gdb), layer="gadm")
    gdf = gdf[gdf["GID_2"].notna() & (gdf["GID_2"] != "")].copy()

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    _log(f"  共 {len(gdf)} 个 ADM_2 单元")

    # 提取基本信息
    gdf["iso3"]    = gdf["GID_0"].str.upper().str.strip()
    gdf["iso2"]    = gdf["iso3"].apply(_iso3_to_iso2)
    gdf["country"] = gdf["NAME_0"].fillna("")
    gdf["city"]    = gdf["NAME_2"].fillna("")

    # ----------------------------------------------------------------
    # Step 2：逐年份做 zonal statistics
    # ----------------------------------------------------------------
    pop_cols = {}

    for year in TIME_POINTS:
        ls_path = LANDSCAN[year]
        col     = f"pop_{year}"
        _log(f"Step 2：{year} 年 LandScan zonal statistics...")
        t0 = time.time()

        pops = []
        with rasterio.open(str(ls_path)) as src:
            # 确保 CRS 一致
            if gdf.crs != src.crs:
                gdf_proj = gdf.to_crs(src.crs)
            else:
                gdf_proj = gdf

            total = len(gdf_proj)
            for i, (_, row) in enumerate(gdf_proj.iterrows()):
                pop = _zonal_sum(row, src)
                pops.append(pop)
                if (i + 1) % 5000 == 0:
                    elapsed = time.time() - t0
                    eta     = elapsed / (i + 1) * (total - i - 1)
                    print(f"\r  {i+1:,}/{total:,}  "
                          f"耗时={elapsed:.0f}s  ETA={eta:.0f}s", end="")

        print()
        pop_cols[col] = pops
        _log(f"  {year} 完成  {time.time()-t0:.0f}s")

    # ----------------------------------------------------------------
    # Step 3：整理结果，计算 pop_max，输出 CSV
    # ----------------------------------------------------------------
    _log("Step 3：整理结果...")

    result = gdf[["city", "country", "iso2"]].copy().reset_index(drop=True)
    for col, vals in pop_cols.items():
        result[col] = vals

    result["pop_max"] = result[[f"pop_{y}" for y in TIME_POINTS]].max(axis=1)

    # 输出完整 CSV
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    _log(f"完整结果已保存 → {OUTPUT_CSV}")

    _print_summary(result)

    elapsed = time.time() - t_all
    _log(f"全部完成  {elapsed:.0f}s（{elapsed/60:.1f}min）")


def _print_summary(df: pd.DataFrame) -> None:
    """打印筛选统计。"""
    total    = len(df)
    filtered = (df["pop_max"] >= MIN_POPULATION).sum()
    _log(f"\n筛选统计（阈值={MIN_POPULATION:,}）：")
    _log(f"  全部 ADM_2：{total:,}")
    _log(f"  人口达标：{filtered:,}  ({filtered/total*100:.1f}%)")
    _log(f"  过滤掉：{total-filtered:,}  ({(total-filtered)/total*100:.1f}%)")

    # 按国家统计
    df_filter = df[df["pop_max"] >= MIN_POPULATION]
    top = (df_filter.groupby("country")
                    .size()
                    .sort_values(ascending=False)
                    .head(20))
    _log(f"\n城市数最多的20个国家：")
    for country, cnt in top.items():
        _log(f"  {country:<30} {cnt:>5} 个")


if __name__ == "__main__":
    main()