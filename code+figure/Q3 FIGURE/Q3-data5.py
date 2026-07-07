
from __future__ import annotations

import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
# ① ──
# ══════════════════════════════════════════════════════════════

OUT_DIR      = Path(r"F:\Q3-output")
PANEL_CSV    = OUT_DIR / "panel_data.csv"
BOUNDARY_ROOT = Path(r"F:\output")

GHS_DIR = Path(r"F:\全球数据集\GHS-BUILT-S")

GHS_YEAR_FILES: dict[int, Path] = {
    2000: GHS_DIR / "GHS_BUILT_S_E2000_GLOBE_R2023A_54009_100_V1_0.tif",
    2005: GHS_DIR / "GHS_BUILT_S_E2005_GLOBE_R2023A_54009_100_V1_0.tif",
    2010: GHS_DIR / "GHS_BUILT_S_E2010_GLOBE_R2023A_54009_100_V1_0.tif",
    2015: GHS_DIR / "GHS_BUILT_S_E2015_GLOBE_R2023A_54009_100_V1_0.tif",
    2020: GHS_DIR / "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0.tif",
}

TIME_POINTS = [2000, 2005, 2010, 2015, 2020]

EQUAL_AREA_CRS = "EPSG:6933"   # WGS 84 / NSIDC EASE-Grid 2.0 Global

PARTIAL_CSV = OUT_DIR / "compactness_partial.csv"

# ══════════════════════════════════════════════════════════════
# ②
# ══════════════════════════════════════════════════════════════

def _hdr(title: str) -> None:
    print(f"\n{'═'*60}\n  {title}\n{'═'*60}")


def _geom_json(geom) -> list | None:

    if geom is None:
        return None
    try:
        return [geom.__geo_interface__]
    except Exception:
        return None


def _boundary_area_m2(geom) -> float:

    try:
        import pyproj
        from shapely.ops import transform as shp_transform

        transformer = pyproj.Transformer.from_crs(
            "EPSG:4326", EQUAL_AREA_CRS, always_xy=True
        )
        geom_proj = shp_transform(transformer.transform, geom)
        return float(geom_proj.area)
    except Exception:
        return np.nan


def _ghs_built_sum_m2(tif_path: Path, geom) -> float:

    try:
        import rasterio
        from rasterio.mask import mask as rio_mask

        gj = _geom_json(geom)
        if gj is None:
            return np.nan

        with rasterio.open(tif_path) as src:

            out, _ = rio_mask(
                src, gj, crop=True, nodata=src.nodata,
                all_touched=True, indexes=[1]
            )
            nd = src.nodata if src.nodata is not None else 65535

        data = out[0].astype(float)
        data[data == nd]    = np.nan
        data[data < 0]      = np.nan
        data[data > 10_000] = np.nan

        valid = data[np.isfinite(data)]
        return float(np.nansum(valid)) if len(valid) > 0 else np.nan

    except Exception as e:
        return np.nan


# ══════════════════════════════════════════════════════════════
# ③
# ══════════════════════════════════════════════════════════════

def load_city_geoms() -> dict[str, object]:
    import geopandas as gpd

    city_geoms: dict[str, object] = {}
    city_dirs: list[Path] = []

    for country_dir in BOUNDARY_ROOT.iterdir():
        if country_dir.is_dir():
            city_dirs.extend(d for d in country_dir.iterdir() if d.is_dir())

    print(f"  扫描 {len(city_dirs)} 个城市目录...")

    for cd in tqdm(city_dirs, desc="  加载边界", unit="城市",
                   ncols=80, leave=False):
        name = cd.name
        if name in city_geoms:
            continue
        for yd in sorted(cd.iterdir()):
            bp = yd / "boundary.gpkg"
            if bp.exists():
                try:
                    gdf = gpd.read_file(bp)
                    if not gdf.empty:
                        city_geoms[name] = gdf.geometry.iloc[0]
                except Exception:
                    pass
                break

    print(f"  城市边界加载完成：{len(city_geoms)} 个")
    return city_geoms


# ══════════════════════════════════════════════════════════════
# ④
# ══════════════════════════════════════════════════════════════

def compute_city_compactness(
    city: str,
    geom,
    years: list[int],
    log_lines: list[str],
) -> list[dict]:

    boundary_area = _boundary_area_m2(geom)
    if not np.isfinite(boundary_area) or boundary_area <= 0:
        log_lines.append(f"  [WARN] {city}: 边界面积无效，跳过所有年份")
        return [{"city": city, "year": yr, "compactness": np.nan}
                for yr in years]

    records = []
    for year in years:
        tif = GHS_YEAR_FILES.get(year)
        if tif is None or not tif.exists():
            log_lines.append(f"  [MISS] {city} {year}: GHS 文件不存在 → NaN")
            records.append({"city": city, "year": year, "compactness": np.nan})
            continue

        built_m2 = _ghs_built_sum_m2(tif, geom)
        if not np.isfinite(built_m2):
            log_lines.append(f"  [WARN] {city} {year}: 建成面积提取失败 → NaN")
            records.append({"city": city, "year": year, "compactness": np.nan})
            continue

        compactness = min(built_m2 / boundary_area, 1.0)
        records.append({"city": city, "year": year,
                        "compactness": round(compactness, 6)})

    return records


# ══════════════════════════════════════════════════════════════
# ⑤
# ══════════════════════════════════════════════════════════════

def run_compactness() -> pd.DataFrame:
    _hdr("城市紧凑度计算（GHS-BUILT-S / 城市边界面积）")
    t0 = time.time()

    # ── 检查 GHS 文件 ─────────────────────────────────────────
    print("\n  [GHS-BUILT-S] 文件检查：")
    available_years: list[int] = []
    for yr, p in sorted(GHS_YEAR_FILES.items()):
        exists = p.exists()
        flag   = "✓" if exists else "❌ 不存在"
        print(f"    {yr}  {flag}  {p.name}")
        if exists:
            available_years.append(yr)

    if not available_years:
        raise FileNotFoundError(
            "未找到任何 GHS-BUILT-S 文件！\n"
            "请下载并放置于：" + str(GHS_DIR) + "\n"
            "下载地址：https://ghsl.jrc.ec.europa.eu/ghs_bu_s2023.php\n"
            "选择：GHS_BUILT_S，Epoch=2000/2005/2010/2015/2020，"
            "Resolution=100m，CRS=Mollweide"
        )

    missing_yrs = [yr for yr in TIME_POINTS if yr not in available_years]
    if missing_yrs:
        print(f"\n  ⚠ 目标年份 {missing_yrs} 无 GHS 文件 → compactness=NaN（不 fallback）")

    # ── 加载城市信息 ──────────────────────────────────────────
    if not PANEL_CSV.exists():
        raise FileNotFoundError(
            f"未找到 {PANEL_CSV}，请先运行 step7a_data_extraction.py")

    panel = pd.read_csv(PANEL_CSV, encoding="utf-8-sig",
                        usecols=lambda c: c in {"city", "year", "lon", "lat"})
    cities_meta = panel.drop_duplicates("city")[["city"] +
                   [c for c in ["lon", "lat"] if c in panel.columns]]
    print(f"\n  面板城市数：{len(cities_meta)}")

    city_geoms = load_city_geoms()


    done_cities: set[str] = set()
    write_header = True
    if PARTIAL_CSV.exists():
        try:
            existing = pd.read_csv(PARTIAL_CSV, usecols=["city"],
                                   encoding="utf-8-sig")
            done_cities = set(existing["city"].unique())
            write_header = False
            print(f"  ✅ 续跑模式：已有 {len(done_cities)} 个城市，跳过")
        except Exception as e:
            print(f"  ⚠ 无法读取断点文件（重新开始）：{e}")


    log_lines: list[str] = []
    all_records: list[dict] = []

    pending = [(row["city"],
                city_geoms.get(row["city"]))
               for _, row in cities_meta.iterrows()
               if row["city"] not in done_cities]

    print(f"  待处理：{len(pending)} 个城市 × {len(TIME_POINTS)} 年份\n")

    city_bar = tqdm(pending, desc="  城市进度", unit="城市",
                    ncols=80, position=0)

    for city, geom in city_bar:
        city_bar.set_postfix_str(city[:22])

        if geom is None:
            log_lines.append(f"  [SKIP] {city}: 无边界几何，全部年份 NaN")
            records = [{"city": city, "year": yr, "compactness": np.nan}
                       for yr in TIME_POINTS]
        else:
            records = compute_city_compactness(
                city, geom, TIME_POINTS, log_lines)

        city_df = pd.DataFrame(records)
        city_df.to_csv(PARTIAL_CSV, mode="a",
                       header=write_header, index=False,
                       encoding="utf-8-sig")
        write_header = False
        all_records.extend(records)

    city_bar.close()


    if PARTIAL_CSV.exists():
        result_df = pd.read_csv(PARTIAL_CSV, encoding="utf-8-sig")
    else:
        result_df = pd.DataFrame(all_records)

    result_df = result_df.drop_duplicates(
        subset=["city", "year"], keep="first")

    print(f"\n  计算完成，用时 {time.time()-t0:.1f}s")
    return result_df, log_lines


# ══════════════════════════════════════════════════════════════
# ⑥
# ══════════════════════════════════════════════════════════════

def update_panel(result_df: pd.DataFrame) -> None:
    _hdr("更新 panel_data.csv（追加 compactness 列）")

    panel = pd.read_csv(PANEL_CSV, encoding="utf-8-sig")
    panel["year"] = pd.to_numeric(panel["year"], errors="coerce")

    if "compactness" in panel.columns:
        panel = panel.drop(columns=["compactness"])
        print("  已删除旧 compactness 列")

    result_df["year"] = pd.to_numeric(result_df["year"], errors="coerce")
    panel = panel.merge(
        result_df[["city", "year", "compactness"]],
        on=["city", "year"], how="left"
    )

    panel.to_csv(PANEL_CSV, index=False, encoding="utf-8-sig")
    n_valid = panel["compactness"].notna().sum()
    n_total = len(panel)
    rate    = n_valid / n_total * 100
    print(f"  compactness 填充率：{n_valid}/{n_total}（{rate:.1f}%）")
    print(f"  均值：{panel['compactness'].mean():.4f}")
    print(f"  中位数：{panel['compactness'].median():.4f}")
    print(f"  最大值：{panel['compactness'].max():.4f}")
    print(f"  ✅ panel_data.csv 已更新 → {PANEL_CSV}")


def write_log(result_df: pd.DataFrame, log_lines: list[str]) -> None:
    lines = [
        "=" * 60,
        "城市紧凑度计算日志  step7c_compactness.py",
        "=" * 60, "",
        "■ 定义",
        "  compactness = GHS建成面积之和(m²) / 城市边界面积(m²)",
        "  数据：GHS-BUILT-S R2023A，100m，Mollweide",
        "",
        "■ 统计",
        f"  城市数：{result_df['city'].nunique()}",
        f"  记录数：{len(result_df)}",
    ]

    for yr in TIME_POINTS:
        sub = result_df[result_df["year"] == yr]["compactness"]
        rate = sub.notna().mean() * 100
        lines.append(f"  {yr}  非空率：{rate:.1f}%  "
                     f"均值：{sub.mean():.4f}  "
                     f"中位数：{sub.median():.4f}")

    lines += ["", "■ 警告 / 缺失记录（前 100 条）"]
    lines += log_lines[:100]
    if len(log_lines) > 100:
        lines.append(f"  ... 共 {len(log_lines)} 条警告（已截断）")

    out = OUT_DIR / "compactness_log.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  日志 → {out}")


def diagnose() -> None:
    _hdr("路径诊断")

    print(f"  panel_data.csv : {'✓' if PANEL_CSV.exists() else '❌'}")
    print(f"  boundary_root  : {'✓' if BOUNDARY_ROOT.exists() else '❌'}")
    print(f"  GHS_DIR        : {'✓' if GHS_DIR.exists() else '❌'}")

    print("\n  GHS-BUILT-S 文件：")
    for yr, p in sorted(GHS_YEAR_FILES.items()):
        size = f"{p.stat().st_size / 1e9:.1f} GB" if p.exists() else "—"
        flag = "✓" if p.exists() else "❌"
        print(f"    {yr}  {flag}  {size:>8s}  {p.name}")

    print("\n  GHS_DIR 中现有 .tif 文件（前 10 个）：")
    if GHS_DIR.exists():
        for f in sorted(GHS_DIR.glob("*.tif"))[:10]:
            print(f"    {f.name}  ({f.stat().st_size/1e9:.1f} GB)")
    else:
        print("    目录不存在")

    if PARTIAL_CSV.exists():
        snap = pd.read_csv(PARTIAL_CSV, usecols=["city"],
                           encoding="utf-8-sig")
        print(f"\n  断点文件：{snap['city'].nunique()} 个城市已完成")
    else:
        print("\n  断点文件：不存在（首次运行）")


def main() -> None:
    t_start = time.time()
    print("=" * 60)
    print("  step7c_compactness.py  城市紧凑度计算")
    print("  定义：GHS建成面积 / 城市边界面积")
    print("=" * 60)

    diagnose()

    result_df, log_lines = run_compactness()

    # 保存独立结果
    out_csv = OUT_DIR / "compactness.csv"
    result_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n  ✅ compactness.csv → {out_csv}")

    update_panel(result_df)
    write_log(result_df, log_lines)

    print(f"\n{'='*60}")
    print(f"  全部完成！总用时：{time.time()-t_start:.1f}s")
    print(f"  输出目录：{OUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()