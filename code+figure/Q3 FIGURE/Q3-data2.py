

from __future__ import annotations

import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

OUT_STEP4  = Path(r"F:\output\_segregation\gsi_summary.xlsx")
OUT_STEP6  = Path(r"F:\output\_typology\city_typology_by_year.csv")
DATA_ROOT  = Path(r"F:\全球数据集")
OUT_DIR    = Path(r"F:\Q3-output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TIME_POINTS = [2000, 2005, 2010, 2015, 2020]

GDP_TIF_PATH   = (DATA_ROOT / "全球栅格gdp" /
                  "【25109】全球1990-2022年人均国内生产总值(GDP)" /
                  "rast_adm0_gdp_perCapita_1990_2022.tif")
GDP_START_YEAR = 1990

GAIA_TILE_DIR  = DATA_ROOT / "全球逐年不透水面数据"
WC_ROOT        = DATA_ROOT / "全球气候数据"
LC_DIR         = DATA_ROOT / "全球土地覆盖数据"
HFP_DIR        = DATA_ROOT / "全球人类足迹数据"

PARTIAL_CSV    = OUT_DIR / "panel_data_partial.csv"
PATCHED_CSV    = OUT_DIR / "panel_data_patched.csv"
PANEL_OUT      = OUT_DIR / "panel_data.csv"


def _to_wgs84(geom, src_epsg: int | None = None):

    if geom is None:
        return None
    try:
        import pyproj
        from shapely.ops import transform

        bounds = geom.bounds  # (minx, miny, maxx, maxy)
        if (abs(bounds[0]) <= 180 and abs(bounds[2]) <= 180 and
                abs(bounds[1]) <= 90  and abs(bounds[3]) <= 90):
            return geom

        if src_epsg is not None:
            src_crs = pyproj.CRS.from_epsg(src_epsg)
        else:
            src_crs = pyproj.CRS.from_epsg(3857)

        transformer = pyproj.Transformer.from_crs(
            src_crs, pyproj.CRS.from_epsg(4326), always_xy=True)
        return transform(transformer.transform, geom)
    except Exception:
        return geom


def _geom_to_wgs84_json(geom) -> list | None:
    g = _to_wgs84(geom)
    if g is None:
        return None
    try:
        return [g.__geo_interface__]
    except Exception:
        return None


def _find_hfp_tif(year: int) -> Path | None:
    for f in HFP_DIR.glob("hfp*.tif"):
        m = re.search(r'hfp(\d{4})\.tif', f.name, re.IGNORECASE)
        if m and int(m.group(1)) == year and f.stat().st_size / 1e6 > 100:
            return f
    return None


def _extract_human_footprint_fixed(geom, year: int) -> float:

    tif = _find_hfp_tif(year)
    if tif is None:
        return np.nan
    try:
        import rasterio
        from rasterio.mask import mask as rio_mask
        import pyproj
        from shapely.ops import transform

        geom_wgs = _to_wgs84(geom)
        if geom_wgs is None:
            return np.nan

        with rasterio.open(tif) as src:
            raster_crs = src.crs


            if raster_crs and not raster_crs.is_geographic:
                wgs84 = pyproj.CRS.from_epsg(4326)
                t = pyproj.Transformer.from_crs(
                    wgs84, raster_crs, always_xy=True)
                geom_proj = transform(t.transform, geom_wgs)
            elif raster_crs and raster_crs.to_epsg() != 4326:
                wgs84 = pyproj.CRS.from_epsg(4326)
                t = pyproj.Transformer.from_crs(
                    wgs84, raster_crs, always_xy=True)
                geom_proj = transform(t.transform, geom_wgs)
            else:
                geom_proj = geom_wgs

            try:
                gj = [geom_proj.__geo_interface__]
            except Exception:
                return np.nan

            nd = src.nodata
            try:
                out, _ = rio_mask(src, gj, crop=True,
                                  nodata=nd if nd is not None else -9999,
                                  indexes=[1])
            except Exception:
                from rasterio.sample import sample_gen
                try:
                    cx = (geom_wgs.bounds[0] + geom_wgs.bounds[2]) / 2
                    cy = (geom_wgs.bounds[1] + geom_wgs.bounds[3]) / 2

                    if raster_crs and raster_crs.to_epsg() != 4326:
                        wgs84 = pyproj.CRS.from_epsg(4326)
                        t2 = pyproj.Transformer.from_crs(
                            wgs84, raster_crs, always_xy=True)
                        cx, cy = t2.transform(cx, cy)
                    vals = list(sample_gen(src, [(cx, cy)]))
                    v = float(vals[0][0])
                    if nd is not None and v == nd:
                        return np.nan
                    return v if np.isfinite(v) and v >= 0 else np.nan
                except Exception:
                    return np.nan

        data = out[0].astype(float)
        if nd is not None:
            data[data == nd] = np.nan

        data[(data < 0) | (data > 100)] = np.nan
        valid = data[np.isfinite(data)]
        return float(np.nanmean(valid)) if len(valid) > 0 else np.nan
    except Exception as e:
        return np.nan

def _extract_gdp_fixed(geom, year: int) -> float:
    if not GDP_TIF_PATH.exists():
        return np.nan
    band = year - GDP_START_YEAR + 1

    geom_wgs = _to_wgs84(geom)
    if geom_wgs is None:
        return np.nan

    try:
        import rasterio
        from rasterio.mask import mask as rio_mask

        gj = [geom_wgs.__geo_interface__]

        with rasterio.open(GDP_TIF_PATH) as src:
            if band < 1 or band > src.count:
                return np.nan
            nd = src.nodata  # 4294967295.0
            out, _ = rio_mask(src, gj, crop=True,
                              nodata=nd if nd is not None else 4294967295,
                              indexes=[band])

        data = out[0].astype(float)


        NODATA_VALUES = {4294967295.0, 4294967295, 16866.0, 16866}
        for nv in NODATA_VALUES:
            data[data == nv] = np.nan

        if nd is not None:
            data[data == float(nd)] = np.nan


        data[(data <= 0) | (data > 500_000)] = np.nan

        valid = data[np.isfinite(data)]
        if len(valid) == 0:
            return np.nan

        q1, q3 = np.percentile(valid, [25, 75])
        iqr = q3 - q1
        valid = valid[(valid >= q1 - 3*iqr) & (valid <= q3 + 3*iqr)]
        return float(np.nanmean(valid)) if len(valid) > 0 else np.nan

    except Exception:
        return np.nan


def _find_wc_prec_files(year: int) -> list[Path]:
    return sorted(WC_ROOT.glob(f"*prec*_{year}-*.tif"))


def _extract_annual_prec_fixed(geom, year: int) -> float:
    files = _find_wc_prec_files(year)
    if not files:
        return np.nan

    geom_wgs = _to_wgs84(geom)
    if geom_wgs is None:
        return np.nan

    gj = None
    try:
        gj = [geom_wgs.__geo_interface__]
    except Exception:
        pass

    monthly_vals = []
    for f in files:
        val = np.nan
        try:
            import rasterio
            from rasterio.mask import mask as rio_mask
            from rasterio.sample import sample_gen

            with rasterio.open(f) as src:
                nd = src.nodata


                if gj is not None:
                    try:
                        out, _ = rio_mask(src, gj, crop=True,
                                          nodata=nd if nd is not None else -9999,
                                          indexes=[1])
                        data = out[0].astype(float)
                        if nd is not None:
                            data[data == nd] = np.nan
                        data[data < 0] = np.nan
                        valid = data[np.isfinite(data)]
                        if len(valid) > 0:
                            val = float(np.nanmean(valid))
                    except Exception:
                        pass


                if not np.isfinite(val):
                    cx = (geom_wgs.bounds[0] + geom_wgs.bounds[2]) / 2
                    cy = (geom_wgs.bounds[1] + geom_wgs.bounds[3]) / 2
                    pts = list(sample_gen(src, [(cx, cy)]))
                    v = float(pts[0][0])
                    if nd is None or v != nd:
                        if v >= 0:
                            val = v
        except Exception:
            pass

        if np.isfinite(val):
            monthly_vals.append(val)

    return float(sum(monthly_vals)) if monthly_vals else np.nan



def _parse_gaia_tile_bounds(tile: Path):

    name = tile.stem.upper()


    m = re.search(r'(\d+)(E|W)[_\s]*(\d+)(N|S)', name)
    if m:
        lon = int(m.group(1)) * (1 if m.group(2) == 'E' else -1)
        lat = int(m.group(3)) * (1 if m.group(4) == 'N' else -1)
        return (lon, lat, lon + 5, lat + 5)

    m = re.search(r'(E|W)(\d+)(N|S)(\d+)', name)
    if m:
        lon = int(m.group(2)) * (1 if m.group(1) == 'E' else -1)
        lat = int(m.group(4)) * (1 if m.group(3) == 'N' else -1)
        return (lon, lat, lon + 5, lat + 5)


    parts = re.findall(r'-?\d+', name)
    if len(parts) >= 5:
        try:
            coords = [p for p in parts if len(p) <= 4 and abs(int(p)) <= 180]
            if len(coords) >= 2:
                lon, lat = int(coords[-2]), int(coords[-1])
                if -180 <= lon <= 180 and -90 <= lat <= 90:
                    return (lon, lat, lon + 5, lat + 5)
        except Exception:
            pass

    return None


def _extract_gaia_fixed(tile_dir: Path, geom, year: int) -> float:

    if not tile_dir.exists():
        return np.nan

    geom_wgs = _to_wgs84(geom)
    if geom_wgs is None:
        return np.nan

    city_bounds = geom_wgs.bounds  # (minx, miny, maxx, maxy)

    try:
        import rasterio
        from rasterio.merge import merge as rio_merge
        from rasterio.mask import mask as rio_mask
        import rasterio.io


        target_band = year - 1984
        if target_band < 1:
            return np.nan

        intersecting = []
        all_tiles = list(tile_dir.glob("*.tif"))

        if not hasattr(_extract_gaia_fixed, '_printed_sample'):
            _extract_gaia_fixed._printed_sample = True
            samples = all_tiles[:5]
            if samples:
                print(f"\n  [GAIA 调试] 瓦片文件名样本：")
                for s in samples:
                    parsed = _parse_gaia_tile_bounds(s)
                    print(f"    {s.name}  → 解析结果: {parsed}")

        for tile in all_tiles:
            bounds = _parse_gaia_tile_bounds(tile)
            if bounds is None:
                continue
            t_lon_min, t_lat_min, t_lon_max, t_lat_max = bounds

            if (t_lon_max < city_bounds[0] or t_lon_min > city_bounds[2] or
                    t_lat_max < city_bounds[1] or t_lat_min > city_bounds[3]):
                continue
            intersecting.append(tile)

        if not intersecting:
            return np.nan

        gj = [geom_wgs.__geo_interface__]

        if len(intersecting) == 1:
            with rasterio.open(intersecting[0]) as src:
                if target_band > src.count:
                    return np.nan
                nd = src.nodata
                try:
                    out, _ = rio_mask(src, gj, crop=True,
                                      nodata=nd if nd is not None else 0,
                                      indexes=[target_band])
                except Exception:
                    return np.nan
        else:

            src_files = [rasterio.open(t) for t in intersecting]
            try:
                mosaic, mosaic_tr = rio_merge(
                    src_files, indexes=[target_band])
            finally:
                for s in src_files:
                    s.close()

            profile = rasterio.open(intersecting[0]).profile.copy()
            nd = profile.get("nodata", 0)
            profile.update(height=mosaic.shape[1], width=mosaic.shape[2],
                           transform=mosaic_tr, count=1)

            with rasterio.io.MemoryFile() as mf:
                with mf.open(**profile) as ds:
                    ds.write(mosaic[0:1])
                    try:
                        out, _ = rio_mask(ds, gj, crop=True, nodata=nd)
                    except Exception:
                        return np.nan

        data = out[0].astype(float)
        nd_val = nd if nd is not None else 0
        data[data == nd_val] = np.nan
        valid = data[np.isfinite(data)]
        if len(valid) == 0:
            return np.nan

        return float(np.sum(valid > 0) / len(valid))

    except Exception as e:
        return np.nan




def _load_city_geoms() -> dict:
    city_geoms = {}
    try:
        import geopandas as gpd
        boundary_root = Path(r"F:\output")
        city_dirs = []
        for country_dir in boundary_root.iterdir():
            if country_dir.is_dir():
                city_dirs.extend(d for d in country_dir.iterdir()
                                 if d.is_dir())
        print(f"  扫描 {len(city_dirs)} 个城市目录...")
        for cd in tqdm(city_dirs, desc="  加载边界", unit="城市",
                       ncols=80, leave=False):
            name = cd.name
            if name in city_geoms:
                continue
            for yd in cd.iterdir():
                bp = yd / "boundary.gpkg"
                if bp.exists():
                    try:
                        gdf = gpd.read_file(bp)
                        if not gdf.empty:
                            city_geoms[name] = gdf.geometry.iloc[0]
                    except Exception:
                        pass
                    break
        print(f"  加载城市边界：{len(city_geoms)} 个")
    except Exception as e:
        print(f"  警告：无法加载城市边界（{e}）")
    return city_geoms


def _get_geom(city_name: str, lon, lat, city_geoms: dict):
    if city_name in city_geoms:
        return city_geoms[city_name]
    if pd.notna(lon) and pd.notna(lat):
        try:
            from shapely.geometry import Point
            from shapely.ops import transform
            import pyproj
            wgs84 = pyproj.CRS("EPSG:4326")
            aeqd  = pyproj.CRS(
                f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84")
            fwd = pyproj.Transformer.from_crs(wgs84, aeqd, always_xy=True)
            inv = pyproj.Transformer.from_crs(aeqd, wgs84, always_xy=True)
            pt  = transform(fwd.transform, Point(lon, lat))
            buf = pt.buffer(15000)
            return transform(inv.transform, buf)
        except Exception:
            pass
    return None


PATCH_COLS = ["human_footprint", "gdp_pc", "annual_prec", "impervious"]


def load_panel_meta() -> pd.DataFrame:

    df = pd.read_excel(OUT_STEP4)
    rename_map = {
        "region": "city", "Region": "city",
        "gini2d": "gini_2d", "Gini_2D": "gini_2d",
        "Year": "year",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items()
                             if k in df.columns and v not in df.columns})
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["city", "year"])

    if OUT_STEP6.exists():
        meta = pd.read_csv(OUT_STEP6, encoding="utf-8-sig")
        fc = meta.columns[0]
        if fc.startswith("Unnamed") or fc not in ("city", "City"):
            meta = meta.rename(columns={fc: "city"})
        meta = meta.drop_duplicates(subset=["city"], keep="first")
        supp = [c for c in ["city", "continent", "lon", "lat", "country"]
                if c in meta.columns]
        df = df.merge(meta[supp], on="city", how="left", suffixes=("", "_m"))
        for col in ["continent", "lon", "lat", "country"]:
            if f"{col}_m" in df.columns:
                df[col] = df.get(col, pd.Series(dtype=float)).fillna(df[f"{col}_m"])
                df.drop(columns=[f"{col}_m"], inplace=True)

    return df.drop_duplicates(subset=["city", "year"])


def patch_extract():
    t0 = time.time()
    print("=" * 60)
    print("  step7a_patch_features.py  补丁提取  v1")
    print("=" * 60)


    if not PARTIAL_CSV.exists():
        raise FileNotFoundError(
            f"未找到 {PARTIAL_CSV}，请先运行 step7a 至少完成步骤2")

    print(f"\n  读取已有特征：{PARTIAL_CSV}")
    partial = pd.read_csv(PARTIAL_CSV, encoding="utf-8-sig")
    print(f"  已有记录：{len(partial)} 行  城市：{partial['city'].nunique()}")


    print("\n  加载城市元数据...")
    panel_meta = load_panel_meta()
    cities_info = (panel_meta.drop_duplicates("city")
                   [["city"] + [c for c in ["lon", "lat"]
                                if c in panel_meta.columns]])

    city_geoms = _load_city_geoms()


    print(f"\n  开始补提取 {PATCH_COLS}")
    print(f"  共 {len(cities_info)} 个城市 × {len(TIME_POINTS)} 年份\n")

    patch_records: dict[tuple, dict] = {}

    bar = tqdm(cities_info.iterrows(), total=len(cities_info),
               desc="  补提取进度", unit="城市", ncols=80)

    for _, row in bar:
        city = row["city"]
        bar.set_postfix_str(city[:20])

        geom = _get_geom(city,
                         row.get("lon", np.nan),
                         row.get("lat", np.nan),
                         city_geoms)

        for year in TIME_POINTS:
            rec = {"city": city, "year": year}

            rec["human_footprint"] = _extract_human_footprint_fixed(geom, year)
            rec["gdp_pc"]          = _extract_gdp_fixed(geom, year)
            rec["annual_prec"]     = _extract_annual_prec_fixed(geom, year)
            rec["impervious"]      = (_extract_gaia_fixed(GAIA_TILE_DIR, geom, year)
                                      if GAIA_TILE_DIR.exists() else np.nan)

            patch_records[(city, year)] = rec

    bar.close()


    print("\n  合并补丁到已有数据...")
    patch_df = pd.DataFrame(list(patch_records.values()))

    for col in PATCH_COLS:
        if col in partial.columns:
            partial = partial.drop(columns=[col])

    merged = partial.merge(
        patch_df[["city", "year"] + PATCH_COLS],
        on=["city", "year"], how="left"
    )
    merged = merged.drop_duplicates(subset=["city", "year"], keep="first")

    merged.to_csv(PATCHED_CSV, index=False, encoding="utf-8-sig")
    print(f"  ✅ 补丁结果已保存 → {PATCHED_CSV}")


    merged.to_csv(PARTIAL_CSV, index=False, encoding="utf-8-sig")
    print(f"  ✅ 已覆盖 panel_data_partial.csv")

    print("\n  补丁后非空率：")
    for col in PATCH_COLS:
        if col in merged.columns:
            rate = merged[col].notna().mean()
            flag = "✓" if rate > 0.5 else ("⚠" if rate > 0 else "❌")
            print(f"    {flag}  {col:<22s}  {rate*100:5.1f}%")


    if "gdp_pc" in merged.columns:
        pct_16866 = (merged["gdp_pc"] == 16866).mean() * 100
        print(f"\n    gdp_pc 中 16866 占比：{pct_16866:.1f}%  ← 目标 0%")

    print(f"\n  补提取完成，用时 {time.time()-t0:.1f}s")
    return merged


LC_YEAR_FILES = {
    2000: LC_DIR / "ESACCI-LC-L4-LCCS-Map-300m-P1Y-2000-v2.0.7cds.tif",
    2005: LC_DIR / "ESACCI-LC-L4-LCCS-Map-300m-P1Y-2005-v2.0.7cds.tif",
    2010: LC_DIR / "ESACCI-LC-L4-LCCS-Map-300m-P1Y-2010-v2.0.7cds.tif",
    2015: LC_DIR / "ESACCI-LC-L4-LCCS-Map-300m-P1Y-2015-v2.0.7cds.tif",
    2020: LC_DIR / "C3S-LC-L4-LCCS-Map-300m-P1Y-2020-v2.1.1.tif",
}


def prepare_features(partial: pd.DataFrame):

    print("\n" + "═" * 60)
    print("  特征工程 & 生成 panel_data.csv")
    print("═" * 60)
    t0 = time.time()


    df_gini = pd.read_excel(OUT_STEP4)
    rename_map = {
        "region": "city", "Region": "city",
        "gini2d": "gini_2d", "Gini_2D": "gini_2d",
        "gini3d": "gini_3d", "Gini_3D": "gini_3d",
        "Year": "year",
    }
    df_gini = df_gini.rename(
        columns={k: v for k, v in rename_map.items()
                 if k in df_gini.columns and v not in df_gini.columns})
    df_gini["gini_2d"] = pd.to_numeric(df_gini["gini_2d"], errors="coerce")
    df_gini["gini_3d"] = pd.to_numeric(df_gini["gini_3d"], errors="coerce")
    df_gini["year"]    = pd.to_numeric(df_gini["year"], errors="coerce").astype("Int64")
    df_gini["delta"]   = df_gini["gini_3d"] - df_gini["gini_2d"]
    df_gini = df_gini.dropna(subset=["city", "year", "gini_2d", "gini_3d"])
    df_gini = df_gini.drop_duplicates(subset=["city", "year"], keep="first")

    if OUT_STEP6.exists():
        meta = pd.read_csv(OUT_STEP6, encoding="utf-8-sig")
        fc = meta.columns[0]
        if fc.startswith("Unnamed") or fc not in ("city", "City"):
            meta = meta.rename(columns={fc: "city"})
        meta = meta.drop_duplicates(subset=["city"], keep="first")
        supp = [c for c in ["city", "continent", "lon", "lat", "country"]
                if c in meta.columns]
        df_gini = df_gini.merge(meta[supp], on="city", how="left",
                                suffixes=("", "_m"))
        for col in ["continent", "lon", "lat", "country"]:
            if f"{col}_m" in df_gini.columns:
                if col not in df_gini.columns:
                    df_gini[col] = df_gini[f"{col}_m"]
                else:
                    df_gini[col] = df_gini[col].fillna(df_gini[f"{col}_m"])
                df_gini.drop(columns=[f"{col}_m"], inplace=True)

    feat_cols_avail = [c for c in partial.columns
                       if c not in ("city", "year")]
    df = df_gini.merge(
        partial[["city", "year"] + feat_cols_avail],
        on=["city", "year"], how="left"
    )
    df = df.drop_duplicates(subset=["city", "year"], keep="first")


    df["year_idx"] = (df["year"] - 2000) / 5

    from sklearn.preprocessing import LabelEncoder
    if "continent" in df.columns:
        le = LabelEncoder()
        df["continent_code"] = le.fit_transform(
            df["continent"].fillna("Unknown"))
    else:
        df["continent_code"] = 0

    baseline = (df[df["year"] == 2000]
                .groupby("city")["gini_2d"]
                .first()
                .rename("gini_2d_baseline"))
    df = df.merge(baseline, on="city", how="left")

    candidate_features = [
        "annual_prec", "impervious", "land_cover_shdi",
        "human_footprint", "gdp_pc", "pop_growth", "ntl_gini",
        "gini_2d_baseline", "year_idx", "continent_code",
        "pop_size", "gini_2d",
    ]
    feature_cols = [c for c in candidate_features if c in df.columns]

    miss_rate  = df[feature_cols].isnull().mean()
    drop_feats = miss_rate[miss_rate > 0.8].index.tolist()
    if drop_feats:
        print(f"  移除缺失率>80%的特征：{drop_feats}")
        feature_cols = [c for c in feature_cols if c not in drop_feats]

    valid_mask = (df["delta"].notna() &
                  df[feature_cols].notna().any(axis=1))
    df = df[valid_mask].copy()

    for col in feature_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    print(f"  最终特征（{len(feature_cols)}）：{feature_cols}")
    print(f"  有效样本：{len(df)}  城市：{df['city'].nunique()}")

    df.to_csv(PANEL_OUT, index=False, encoding="utf-8-sig")
    print(f"\n  ✅ panel_data.csv 已更新 → {PANEL_OUT}")

    feat_list_out = OUT_DIR / "feature_cols.txt"
    feat_list_out.write_text("\n".join(feature_cols), encoding="utf-8")
    print(f"  ✅ feature_cols.txt 已更新 → {feat_list_out}")

    print("\n  最终特征缺失率：")
    for col in feature_cols:
        miss = df[col].isnull().mean()
        flag = "✓" if miss == 0 else "⚠"
        print(f"    {flag}  {col:<22s}  {miss*100:.1f}%")

    if "gdp_pc" in df.columns:
        pct = (df["gdp_pc"] == 16866).mean() * 100
        print(f"\n    gdp_pc 中 16866 占比：{pct:.1f}%  ← 目标 0%")

    print(f"\n  特征工程完成，用时 {time.time()-t0:.1f}s")
    return df, feature_cols

if __name__ == "__main__":
    t_start = time.time()


    print("\n" + "=" * 60)
    print("  文件格式诊断")
    print("=" * 60)

    print(f"\n  [HFP] {HFP_DIR}")
    for f in sorted(HFP_DIR.glob("hfp*.tif"))[:5]:
        size_mb = f.stat().st_size / 1e6
        print(f"    {f.name}  ({size_mb:.0f}MB)")

    print(f"\n  [GAIA] {GAIA_TILE_DIR}")
    gaia_samples = list(GAIA_TILE_DIR.glob("*.tif"))[:5]
    for f in gaia_samples:
        parsed = _parse_gaia_tile_bounds(f)
        print(f"    {f.name}  → 解析: {parsed}")

    print(f"\n  [WorldClim] {WC_ROOT}")
    wc_samples = list(WC_ROOT.glob("*prec*_2000-*.tif"))[:3]
    for f in wc_samples:
        print(f"    {f.name}")

    print("\n" + "=" * 60)

    patched = patch_extract()

    prepare_features(patched)

    print(f"\n{'='*60}")
    print(f"  补丁脚本完成！总用时：{time.time()-t_start:.1f}s")
    print(f"  输出目录：{OUT_DIR}")
    print(f"{'='*60}")