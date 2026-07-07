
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
# 路径配置
# ══════════════════════════════════════════════════════════════
OUT_STEP4     = Path(r"F:\output\_segregation\gsi_summary.xlsx")
OUT_STEP6     = Path(r"F:\output\_typology\city_typology_by_year.csv")
DATA_ROOT     = Path(r"F:\全球数据集")
OUT_DIR       = Path(r"F:\Q3-output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

GAIA_TILE_DIR = DATA_ROOT / "全球逐年不透水面数据"
LC_DIR        = DATA_ROOT / "全球土地覆盖数据"

PARTIAL_CSV   = OUT_DIR / "panel_data_partial.csv"
PATCH4_CSV    = OUT_DIR / "panel_data_patch4.csv"
PANEL_OUT     = OUT_DIR / "panel_data.csv"

TIME_POINTS   = [2000, 2005, 2010, 2015, 2020]
PATCH_COLS    = ["impervious"]

# threshold = 38 - (year - 1985)
GAIA_THRESHOLD = {y: 38 - (y - 1985) for y in TIME_POINTS}
# {2000: 23, 2005: 18, 2010: 13, 2015: 8, 2020: 3}

def _to_wgs84(geom):
    if geom is None:
        return None
    try:
        import pyproj
        from shapely.ops import transform
        bounds = geom.bounds
        if (abs(bounds[0]) <= 180 and abs(bounds[2]) <= 180 and
                abs(bounds[1]) <= 90  and abs(bounds[3]) <= 90):
            return geom
        t = pyproj.Transformer.from_crs(
            pyproj.CRS.from_epsg(3857),
            pyproj.CRS.from_epsg(4326), always_xy=True)
        return transform(t.transform, geom)
    except Exception:
        return geom



def _parse_gaia_tile_bounds(tile: Path):
    stem = tile.stem
    parts = stem.split('_')

    if len(parts) >= 2:
        try:
            lat_top = int(parts[-1])
            lon     = int(parts[-2])
            if -180 <= lon <= 180 and -90 <= lat_top <= 90:
                return (lon, lat_top - 5, lon + 5, lat_top)
                #        lon_min  lat_min   lon_max  lat_max
        except ValueError:
            pass

    name_up = stem.upper()
    m = re.search(r'(\d+)(E|W)[_\s]*(\d+)(N|S)', name_up)
    if m:
        lon     = int(m.group(1)) * (1 if m.group(2) == 'E' else -1)
        lat_top = int(m.group(3)) * (1 if m.group(4) == 'N' else -1)
        return (lon, lat_top - 5, lon + 5, lat_top)

    return None


def _extract_gaia_v4(geom, year: int) -> float:

    if not GAIA_TILE_DIR.exists():
        return np.nan

    geom_wgs = _to_wgs84(geom)
    if geom_wgs is None:
        return np.nan

    threshold = GAIA_THRESHOLD.get(year)
    if threshold is None:
        return np.nan

    city_bounds = geom_wgs.bounds  # (minx, miny, maxx, maxy)

    intersecting = []
    for tile in GAIA_TILE_DIR.glob("*.tif"):
        b = _parse_gaia_tile_bounds(tile)
        if b is None:
            continue
        # b = (lon_min, lat_min, lon_max, lat_max)
        if (b[2] <= city_bounds[0] or b[0] >= city_bounds[2] or
                b[3] <= city_bounds[1] or b[1] >= city_bounds[3]):
            continue
        intersecting.append(tile)

    if not intersecting:
        return np.nan

    try:
        import rasterio
        import rasterio.io
        from rasterio.mask import mask as rio_mask
        from rasterio.merge import merge as rio_merge

        gj = [geom_wgs.__geo_interface__]


        if len(intersecting) == 1:
            with rasterio.open(intersecting[0]) as src:
                nd = src.nodata
                fill = nd if nd is not None else -128
                try:
                    out, _ = rio_mask(src, gj, crop=True,
                                      nodata=fill, indexes=[1])
                except Exception:
                    return np.nan
            raw = out[0]

        else:
            srcs = [rasterio.open(t) for t in intersecting]
            try:
                mosaic, mosaic_tr = rio_merge(srcs, indexes=[1])
            finally:
                for s in srcs:
                    s.close()

            with rasterio.open(intersecting[0]) as ref:
                profile = ref.profile.copy()
                nd = ref.nodata
            fill = nd if nd is not None else -128
            profile.update(height=mosaic.shape[1], width=mosaic.shape[2],
                           transform=mosaic_tr, count=1)

            with rasterio.io.MemoryFile() as mf:
                with mf.open(**profile) as ds:
                    ds.write(mosaic[0:1])
                    try:
                        out, _ = rio_mask(ds, gj, crop=True, nodata=fill)
                    except Exception:
                        return np.nan
            raw = out[0]


        data = raw.astype(float)

        if nd is not None:
            data[data == float(nd)] = np.nan
        data[data < 0] = np.nan

        valid = data[np.isfinite(data)]
        if len(valid) == 0:
            return np.nan

        urban = valid[valid >= threshold]

        return float(len(urban) / len(valid))

    except Exception:
        return np.nan


def _verify_single_city(city_name: str, geom, year: int = 2000):
    geom_wgs = _to_wgs84(geom)
    if geom_wgs is None:
        print(f"  [{city_name}] 几何体为 None")
        return

    threshold = GAIA_THRESHOLD[year]
    city_bounds = geom_wgs.bounds

    print(f"\n  [验证] 城市={city_name}  年份={year}  阈值={threshold}")
    print(f"  WGS84 边界: {tuple(round(v,4) for v in city_bounds)}")

    hits = []
    for tile in GAIA_TILE_DIR.glob("*.tif"):
        b = _parse_gaia_tile_bounds(tile)
        if b and not (b[2] <= city_bounds[0] or b[0] >= city_bounds[2] or
                      b[3] <= city_bounds[1] or b[1] >= city_bounds[3]):
            hits.append((tile, b))

    print(f"  相交瓦片数: {len(hits)}")
    if not hits:
        print("  ✗ 无相交瓦片")
        return

    tile, b = hits[0]
    print(f"  首个瓦片: {tile.name}  边界={b}")
    try:
        import rasterio
        from rasterio.mask import mask as rio_mask
        gj = [geom_wgs.__geo_interface__]
        with rasterio.open(tile) as src:
            nd = src.nodata
            fill = nd if nd is not None else -128
            print(f"  波段数={src.count}  nodata={nd}  CRS={src.crs}")
            out, _ = rio_mask(src, gj, crop=True, nodata=fill, indexes=[1])
        raw = out[0].astype(float)
        if nd is not None:
            raw[raw == float(nd)] = np.nan
        raw[raw < 0] = np.nan
        valid = raw[np.isfinite(raw)]
        if len(valid) == 0:
            print("  ✗ 有效像素为0")
            return
        unique, counts = np.unique(valid[np.isfinite(valid)], return_counts=True)
        print(f"  有效像素: {len(valid)}")
        print(f"  像素值分布（前10）: {list(zip(unique[:10].astype(int), counts[:10]))}")
        urban = valid[valid >= threshold]
        ratio = len(urban) / len(valid)
        print(f"  urban像素(>={threshold}): {len(urban)}  比例: {ratio*100:.1f}%  ✓")
    except Exception as e:
        print(f"  ✗ 读取失败: {e}")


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
        print(f"  警告：{e}")
    return city_geoms


def _get_geom(city_name, lon, lat, city_geoms):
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
            return transform(inv.transform, pt.buffer(15000))
        except Exception:
            pass
    return None


def _load_panel_meta() -> pd.DataFrame:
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


def patch4_extract():
    t0 = time.time()
    print("=" * 60)
    print("  step7a_patch4_impervious.py  v1")
    print("  专项修复：impervious（GAIA 像素值编码）")
    print("=" * 60)
    print(f"\n  年份阈值对照：")
    for y, thr in GAIA_THRESHOLD.items():
        print(f"    {y} → 像素值 >= {thr} 视为城市化")

    # 加载数据
    if not PARTIAL_CSV.exists():
        raise FileNotFoundError(f"未找到 {PARTIAL_CSV}")

    print(f"\n  读取已有特征：{PARTIAL_CSV}")
    partial = pd.read_csv(PARTIAL_CSV, encoding="utf-8-sig")
    print(f"  已有记录：{len(partial)} 行  城市：{partial['city'].nunique()}")

    print("\n  加载城市元数据...")
    panel_meta  = _load_panel_meta()
    cities_info = (panel_meta.drop_duplicates("city")
                   [["city"] + [c for c in ["lon", "lat"]
                                if c in panel_meta.columns]])
    city_geoms  = _load_city_geoms()

    print("\n" + "─" * 60)
    print("  单城市验证（提取前检查逻辑）")
    print("─" * 60)
    verified = 0
    for _, row in cities_info.iterrows():
        if verified >= 3:
            break
        geom = _get_geom(row["city"], row.get("lon", np.nan),
                         row.get("lat", np.nan), city_geoms)
        if geom is None:
            continue
        _verify_single_city(row["city"], geom, year=2000)
        verified += 1

    print(f"\n  开始提取 impervious")
    print(f"  共 {len(cities_info)} 个城市 × {len(TIME_POINTS)} 年份\n")

    patch_records: dict[tuple, dict] = {}
    bar = tqdm(cities_info.iterrows(), total=len(cities_info),
               desc="  补提取进度", unit="城市", ncols=80)

    for _, row in bar:
        city = row["city"]
        bar.set_postfix_str(city[:20])
        geom = _get_geom(city, row.get("lon", np.nan),
                         row.get("lat", np.nan), city_geoms)
        for year in TIME_POINTS:
            rec = {"city": city, "year": year}
            rec["impervious"] = _extract_gaia_v4(geom, year)
            patch_records[(city, year)] = rec

    bar.close()

    print("\n  合并补丁到已有数据...")
    patch_df = pd.DataFrame(list(patch_records.values()))

    if "impervious" in partial.columns:
        partial = partial.drop(columns=["impervious"])

    merged = partial.merge(
        patch_df[["city", "year", "impervious"]],
        on=["city", "year"], how="left"
    ).drop_duplicates(subset=["city", "year"], keep="first")

    merged.to_csv(PATCH4_CSV,  index=False, encoding="utf-8-sig")
    merged.to_csv(PARTIAL_CSV, index=False, encoding="utf-8-sig")
    print(f"  ✅ 备份 → {PATCH4_CSV}")
    print(f"  ✅ 已覆盖 panel_data_partial.csv")

    rate = merged["impervious"].notna().mean()
    flag = "✓" if rate > 0.5 else ("⚠" if rate > 0 else "❌")
    print(f"\n  补丁后非空率：")
    print(f"    {flag}  impervious  {rate*100:.1f}%")

    if rate > 0:
        vals = merged["impervious"].dropna()
        print(f"\n  impervious 值域：{vals.min():.3f} ~ {vals.max():.3f}")
        print(f"  均值：{vals.mean():.3f}  中位数：{vals.median():.3f}")
        # 各年份非空率
        for y in TIME_POINTS:
            sub = merged[merged["year"] == y]["impervious"]
            yr = sub.notna().mean()
            print(f"    {y}：{yr*100:.1f}%")

    print(f"\n  提取完成，用时 {time.time()-t0:.1f}s")
    return merged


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

    feat_cols_avail = [c for c in partial.columns if c not in ("city", "year")]
    df = df_gini.merge(
        partial[["city", "year"] + feat_cols_avail],
        on=["city", "year"], how="left"
    ).drop_duplicates(subset=["city", "year"], keep="first")

    df["year_idx"] = (df["year"] - 2000) / 5

    from sklearn.preprocessing import LabelEncoder
    if "continent" in df.columns:
        le = LabelEncoder()
        df["continent_code"] = le.fit_transform(
            df["continent"].fillna("Unknown"))
    else:
        df["continent_code"] = 0

    baseline = (df[df["year"] == 2000]
                .groupby("city")["gini_2d"].first()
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
    (OUT_DIR / "feature_cols.txt").write_text(
        "\n".join(feature_cols), encoding="utf-8")
    print(f"\n  ✅ panel_data.csv → {PANEL_OUT}")

    print("\n  最终特征缺失率（填充后）：")
    for col in feature_cols:
        miss = df[col].isnull().mean()
        print(f"    {'✓' if miss==0 else '⚠'}  {col:<22s}  {miss*100:.1f}%")

    print(f"\n  特征工程完成，用时 {time.time()-t0:.1f}s")
    return df, feature_cols


if __name__ == "__main__":
    t_start = time.time()
    patched = patch4_extract()
    prepare_features(patched)
    print(f"\n{'='*60}")
    print(f"  四次补丁完成！总用时：{time.time()-t_start:.1f}s")
    print(f"  输出目录：{OUT_DIR}")
    print(f"{'='*60}")