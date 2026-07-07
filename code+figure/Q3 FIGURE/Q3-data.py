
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
OUT_STEP4  = Path(r"F:\output\_segregation\gsi_summary.xlsx")
OUT_STEP6  = Path(r"F:\output\_typology\city_typology.csv")
DATA_ROOT  = Path(r"F:\全球数据集")
OUT_DIR    = Path(r"F:\Q3-output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TIME_POINTS = [2000, 2005, 2010, 2015, 2020]

# ── GDP ──────────────────────────────────────────────────────
GDP_TIF_PATH   = (DATA_ROOT / "全球栅格gdp" /
                  "【25109】全球1990-2022年人均国内生产总值(GDP)" /
                  "rast_adm0_gdp_perCapita_1990_2022.tif")
GDP_START_YEAR = 1990   # band 1 = 1990年

GAIA_TILE_DIR  = DATA_ROOT / "全球逐年不透水面数据"

WC_ROOT = DATA_ROOT / "全球气候数据"

# ── ESA CCI 土地覆盖 ─────────────────────────────────────────
LC_DIR = DATA_ROOT / "全球土地覆盖数据"
LC_YEAR_FILES = {
    2000: LC_DIR / "ESACCI-LC-L4-LCCS-Map-300m-P1Y-2000-v2.0.7cds.tif",
    2005: LC_DIR / "ESACCI-LC-L4-LCCS-Map-300m-P1Y-2005-v2.0.7cds.tif",
    2010: LC_DIR / "ESACCI-LC-L4-LCCS-Map-300m-P1Y-2010-v2.0.7cds.tif",
    2015: LC_DIR / "ESACCI-LC-L4-LCCS-Map-300m-P1Y-2015-v2.0.7cds.tif",
    2020: LC_DIR / "C3S-LC-L4-LCCS-Map-300m-P1Y-2020-v2.1.1.tif",
}

LCCS_REMAP: dict[int, int] = {}
for v in [10, 20, 30, 40]:
    LCCS_REMAP[v] = 1
for v in [50,60,61,62,70,71,72,80,81,82,90,100,160,170]:
    LCCS_REMAP[v] = 2
for v in [110,120,121,122,130,140,150,151,152,153,180]:
    LCCS_REMAP[v] = 3
LCCS_REMAP[190] = 4
for v in [200,201,202,220]:
    LCCS_REMAP[v] = 5
LCCS_REMAP[210] = 6
N_LC_CLASSES = 6

# ── NTL ──────────────────────────────────────────────────────
NTL_DIR = DATA_ROOT / "全球夜间灯光数据集"
NTL_YEAR_SUBDIRS = {
    2000: "dataverse_files/2000_Version1",
    2005: "dataverse_files/2005_Version1",
    2010: "dataverse_files/2010_Version1",
    2015: "dataverse_files/2015_HasMask_Version1",
    2020: "dataverse_files/2020_HasMask_Version1",
}


HFP_DIR = DATA_ROOT / "全球人类足迹数据"


PARTIAL_CSV = OUT_DIR / "panel_data_partial.csv"


def _hdr(step: int, title: str) -> None:
    print(f"\n{'═'*60}\n  步骤 {step}  {title}\n{'═'*60}")


def _gini_from_array(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr) & (arr >= 0)]
    if len(arr) < 2:
        return np.nan
    arr = np.sort(arr)
    n = len(arr)
    cumsum = np.cumsum(arr)
    return float((2 * np.sum(np.arange(1, n+1) * arr) -
                  (n+1) * cumsum[-1]) / (n * cumsum[-1]))


def _geom_json(geom) -> list | None:
    if geom is None:
        return None
    try:
        return [geom.__geo_interface__]
    except Exception:
        return None


def _shannon_diversity(class_array: np.ndarray) -> float:
    valid = class_array[(class_array >= 1) & (class_array <= N_LC_CLASSES)]
    n = len(valid)
    if n < 10:
        return np.nan
    shdi = 0.0
    for cls in range(1, N_LC_CLASSES + 1):
        p = np.sum(valid == cls) / n
        if p > 0:
            shdi -= p * np.log(p)
    return float(shdi)


def _find_ntl_tif(year: int) -> Path | None:
    if year in NTL_YEAR_SUBDIRS:
        c = NTL_DIR / NTL_YEAR_SUBDIRS[year] / f"LongNTL_{year}.tif"
        if c.exists():
            return c
    matches = list(NTL_DIR.rglob(f"LongNTL_{year}.tif"))
    return matches[0] if matches else None


def _find_hfp_tif(year: int) -> Path | None:
  
    for f in HFP_DIR.glob("hfp*.tif"):
        m = re.search(r'hfp(\d{4})\.tif', f.name, re.IGNORECASE)
        if m and int(m.group(1)) == year and f.stat().st_size / 1e6 > 100:
            return f
    return None


def _find_wc_prec_files(year: int) -> list[Path]:
   
    return sorted(WC_ROOT.glob(f"*prec*_{year}-*.tif"))


def _clip_raster(tif_path: Path, geom, band: int = 1) -> np.ndarray | None:
    try:
        import rasterio
        from rasterio.mask import mask as rio_mask

        gj = _geom_json(geom)
        if gj is None:
            return None
        with rasterio.open(tif_path) as src:
            out, _ = rio_mask(src, gj, crop=True,
                              nodata=src.nodata, indexes=[band])
            data = out[0].astype(float)
            nd = src.nodata if src.nodata is not None else -9999
        data[data == nd] = np.nan
        valid = data[np.isfinite(data)]
        return valid if len(valid) > 0 else None
    except Exception:
        return None


def _raster_mean(tif_path: Path, geom, band: int = 1) -> float:
    v = _clip_raster(tif_path, geom, band)
    return float(np.nanmean(v)) if v is not None else np.nan


def _raster_sum(tif_path: Path, geom, band: int = 1) -> float:
    v = _clip_raster(tif_path, geom, band)
    return float(np.nansum(v)) if v is not None else np.nan


def _raster_sum_log(tif_path: Path, geom, band: int = 1) -> float:
    v = _clip_raster(tif_path, geom, band)
    if v is None:
        return np.nan
    s = float(np.nansum(v))
    return float(np.log1p(s)) if s > 0 else 0.0


def _raster_gini(tif_path: Path, geom, band: int = 1) -> float:
    v = _clip_raster(tif_path, geom, band)
    return _gini_from_array(v) if v is not None else np.nan

def _extract_annual_prec(geom, year: int) -> float:
    files = _find_wc_prec_files(year)
    if not files:
        return np.nan
    vals = [_raster_mean(f, geom) for f in files]
    vals = [v for v in vals if np.isfinite(v)]
    return float(sum(vals)) if vals else np.nan


def _extract_gdp(geom, year: int) -> float:
    if not GDP_TIF_PATH.exists():
        return np.nan
    band = year - GDP_START_YEAR + 1

    try:
        import rasterio
        from rasterio.mask import mask as rio_mask

        gj = _geom_json(geom)
        if gj is None:
            return np.nan

        with rasterio.open(GDP_TIF_PATH) as src:
            if band < 1 or band > src.count:
                return np.nan
            nd  = src.nodata          # 4294967295.0
            out, _ = rio_mask(src, gj, crop=True,
                               nodata=nd, indexes=[band])

        data = out[0].astype(float)
        if nd is not None:
            data[data == nd] = np.nan
        data[(data <= 0) | (data > 1_000_000)] = np.nan
        valid = data[np.isfinite(data)]
        return float(np.nanmean(valid)) if len(valid) > 0 else np.nan

    except Exception:
        return np.nan


def _extract_human_footprint(geom, year: int) -> float:
    tif = _find_hfp_tif(year)
    if tif is None:
        return np.nan
    return _raster_mean(tif, geom)


def _extract_gaia(tile_dir: Path, geom, year: int) -> float:
    try:
        import rasterio
        from rasterio.merge import merge as rio_merge
        from rasterio.mask import mask as rio_mask
        from shapely.geometry import shape as sshape
        import rasterio.io

        gj = _geom_json(geom)
        if gj is None:
            return np.nan

        city_box = sshape(gj[0]).bounds
        intersecting = []
        for tile in tile_dir.glob("GAIA_1985_2022_*.tif"):
            parts = tile.stem.split("_")
            if len(parts) < 5:
                continue
            try:
                t_lon = float(parts[3])
                t_lat = float(parts[4])
            except ValueError:
                continue
            if (t_lon + 5 < city_box[0] or t_lon > city_box[2] or
                    t_lat + 5 < city_box[1] or t_lat > city_box[3]):
                continue
            intersecting.append(tile)

        if not intersecting:
            return np.nan

        src_files = [rasterio.open(t) for t in intersecting]
        try:
            mosaic, mosaic_tr = rio_merge(src_files)
        finally:
            for s in src_files:
                s.close()

        profile = rasterio.open(intersecting[0]).profile.copy()
        profile.update(height=mosaic.shape[1], width=mosaic.shape[2],
                       transform=mosaic_tr, count=1)
        nd = profile.get("nodata", 0)

        with rasterio.io.MemoryFile() as mf:
            with mf.open(**profile) as ds:
                ds.write(mosaic[0:1])
                out, _ = rio_mask(ds, gj, crop=True, nodata=nd)

        data = out[0].astype(float)
        data[data == nd] = np.nan
        valid = data[np.isfinite(data)]
        if len(valid) == 0:
            return np.nan
        return float(np.sum(valid > 0) / len(valid))
    except Exception:
        return np.nan


def _extract_lc_shdi(geom, year: int) -> float:
    try:
        import rasterio
        from rasterio.mask import mask as rio_mask

        lc_file = LC_YEAR_FILES.get(year)
        if lc_file is None:
            nearest = min(LC_YEAR_FILES.keys(), key=lambda y: abs(y - year))
            lc_file = LC_YEAR_FILES[nearest]
        if not lc_file.exists():
            return np.nan

        gj = _geom_json(geom)
        if gj is None:
            return np.nan

        with rasterio.open(lc_file) as src:
            out, _ = rio_mask(src, gj, crop=True,
                              nodata=src.nodata, indexes=[1])
        raw = out[0].flatten().astype(np.int32)
        valid_raw = raw[(raw >= 10) & (raw <= 220)]
        if len(valid_raw) < 10:
            return np.nan

        remapped = np.zeros(len(valid_raw), dtype=np.int32)
        for lccs_val, cls in LCCS_REMAP.items():
            remapped[valid_raw == lccs_val] = cls
        return _shannon_diversity(remapped)
    except Exception:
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
            fwd   = pyproj.Transformer.from_crs(wgs84, aeqd, always_xy=True)
            inv   = pyproj.Transformer.from_crs(aeqd, wgs84, always_xy=True)
            pt    = transform(fwd.transform, Point(lon, lat))
            buf   = pt.buffer(15000)
            return transform(inv.transform, buf)
        except Exception:
            pass
    return None


def load_gini_panel() -> pd.DataFrame:
    _hdr(1, "加载 Gini 面板数据")
    t0 = time.time()

    if not OUT_STEP4.exists():
        raise FileNotFoundError(f"未找到 Step4 文件：{OUT_STEP4}")

    df = pd.read_excel(OUT_STEP4)
    rename_map = {
        "region": "city", "Region": "city",
        "gini2d": "gini_2d", "Gini_2D": "gini_2d",
        "gini3d": "gini_3d", "Gini_3D": "gini_3d",
        "Year": "year",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items()
                             if k in df.columns and v not in df.columns})
    df["gini_2d"] = pd.to_numeric(df["gini_2d"], errors="coerce")
    df["gini_3d"] = pd.to_numeric(df["gini_3d"], errors="coerce")
    df["year"]    = pd.to_numeric(df["year"],    errors="coerce").astype("Int64")
    df["delta"]   = df["gini_3d"] - df["gini_2d"]
    df = df.dropna(subset=["city", "year", "gini_2d", "gini_3d"])

    # 丢弃已废弃列
    for old_col in ["flood_freq", "mean_temp"]:
        if old_col in df.columns:
            df = df.drop(columns=[old_col])
            print(f"  已丢弃旧列 {old_col}")

    before = len(df)
    df = df.drop_duplicates(subset=["city", "year"], keep="first")
    if len(df) < before:
        print(f"  去重：移除 {before - len(df)} 条重复行")

    keep = (["city", "year", "gini_2d", "gini_3d", "delta"] +
            [c for c in ["continent", "lon", "lat", "country"]
             if c in df.columns])
    df = df[keep]

    if OUT_STEP6.exists():
        meta = pd.read_csv(OUT_STEP6, encoding="utf-8-sig")
        fc   = meta.columns[0]
        if fc.startswith("Unnamed") or fc not in ("city", "City"):
            meta = meta.rename(columns={fc: "city"})
        meta = meta.drop_duplicates(subset=["city"], keep="first")
        supp = [c for c in ["city", "continent", "lon", "lat", "country",
                             "gini_2d_mean", "delta_mean", "majority_type"]
                if c in meta.columns]
        df = df.merge(meta[supp], on="city", how="left", suffixes=("", "_m"))
        for col in ["continent", "lon", "lat", "country"]:
            if f"{col}_m" in df.columns:
                df[col] = df[col].fillna(df[f"{col}_m"])
                df.drop(columns=[f"{col}_m"], inplace=True)
        print(f"  合并 Step6 元数据：{len(meta)} 个城市")

    df = df.sort_values(["city", "year"]).reset_index(drop=True)
    print(f"  面板：{len(df)} 条 / {df['city'].nunique()} 城市")
    print(f"  时间范围：{sorted(df['year'].dropna().unique().tolist())}")
    print(f"  用时 {time.time()-t0:.1f}s")
    return df


def _process_one_city(city: str, lon, lat, geom, years: list[int],
                      ls_dir: Path) -> list[dict]:

    def _ls_tif(y: int) -> Path | None:
        p = ls_dir / f"landscan-global-{y}.tif"
        if p.exists():
            return p
        matches = list(ls_dir.glob(f"landscan-global-{y}.tif"))
        return matches[0] if matches else None

    records = []
    for year in years:
        rec = {"city": city, "year": year}
        rec["annual_prec"] = _extract_annual_prec(geom, year)
        rec["impervious"] = (_extract_gaia(GAIA_TILE_DIR, geom, year)
                             if GAIA_TILE_DIR.exists() else np.nan)
        rec["land_cover_shdi"] = _extract_lc_shdi(geom, year)
        rec["human_footprint"] = _extract_human_footprint(geom, year)
        rec["gdp_pc"] = _extract_gdp(geom, year)

        if ls_dir.exists():
            tif_cur  = _ls_tif(year)
            tif_prev = _ls_tif(year - 5)
            if tif_cur and tif_prev:
                v_cur  = _raster_sum(tif_cur,  geom)
                v_prev = _raster_sum(tif_prev, geom)
                rec["pop_growth"] = (
                    ((v_cur - v_prev) / v_prev) * 100
                    if np.isfinite(v_cur) and np.isfinite(v_prev) and v_prev > 0
                    else np.nan)
            else:
                rec["pop_growth"] = np.nan
        else:
            rec["pop_growth"] = np.nan
        ntl_tif = _find_ntl_tif(year)
        rec["ntl_gini"] = _raster_gini(ntl_tif, geom) if ntl_tif else np.nan
        tif_pop = _ls_tif(year) if ls_dir.exists() else None
        rec["pop_size"] = _raster_sum_log(tif_pop, geom) if tif_pop else np.nan

        records.append(rec)
    return records


def extract_features(panel: pd.DataFrame) -> pd.DataFrame:
    _hdr(2, "提取栅格自变量")
    t0 = time.time()
    wc_year_counts: dict[int, int] = {}
    for f in WC_ROOT.glob("*prec*_????-??.tif"):
        m = re.search(r'_(\d{4})-\d{2}\.tif', f.name)
        if m:
            yr = int(m.group(1))
            wc_year_counts[yr] = wc_year_counts.get(yr, 0) + 1
    if wc_year_counts:
        print(f"  WorldClim 降水可用年份（★ 仅匹配年份才提取，无 fallback）：")
        for yr, cnt in sorted(wc_year_counts.items()):
            flag = "✓" if cnt == 12 else f"⚠ 仅{cnt}个月"
            print(f"    {yr}  {flag}")
        missing = [yr for yr in TIME_POINTS if yr not in wc_year_counts]
        if missing:
            print(f"  ⚠ 目标年份 {missing} 无 WorldClim 数据 → annual_prec 将为 NaN")
    else:
        print("  ❌ WorldClim：未找到逐年月度文件，annual_prec 全部为 NaN")

    hfp_valid: dict[int, Path] = {}
    for f in HFP_DIR.glob("hfp*.tif"):
        m = re.search(r'hfp(\d{4})\.tif', f.name, re.IGNORECASE)
        if m and f.stat().st_size / 1e6 > 100:
            hfp_valid[int(m.group(1))] = f
    print(f"  Human Footprint 有效年份（★ 仅匹配年份才提取，无 fallback）："
          f"{sorted(hfp_valid.keys())}")
    missing_hfp = [yr for yr in TIME_POINTS if yr not in hfp_valid]
    if missing_hfp:
        print(f"  ⚠ 目标年份 {missing_hfp} 无 HFP 数据 → human_footprint 将为 NaN")

    city_geoms = _load_city_geoms()
    cities_info = (panel.drop_duplicates("city")
                   [["city"] + [c for c in ["lon", "lat"]
                                if c in panel.columns]])
    ls_dir = DATA_ROOT / "Landscan全球人口数据"
    done_cities: set[str] = set()
    if PARTIAL_CSV.exists():
        try:
            existing = pd.read_csv(PARTIAL_CSV, usecols=["city"],
                                   encoding="utf-8-sig")
            done_cities = set(existing["city"].unique())
            print(f"  ✅ 续跑模式：已有 {len(done_cities)} 个城市的记录，跳过")
        except Exception as e:
            print(f"  ⚠ 无法读取断点文件（将重新开始）：{e}")

    all_new_records: list[dict] = []
    write_header = not PARTIAL_CSV.exists()     

    feat_cols = ["annual_prec", "impervious", "land_cover_shdi",
                 "human_footprint", "gdp_pc", "pop_growth",
                 "ntl_gini", "pop_size"]

    cities_list = list(cities_info.iterrows())
    pending = [(_, row) for _, row in cities_list
               if row["city"] not in done_cities]

    print(f"  共 {len(cities_list)} 个城市  ×  {len(TIME_POINTS)} 年份  ="
          f"  {len(cities_list)*len(TIME_POINTS)} 任务")
    if done_cities:
        print(f"  待处理：{len(pending)} 个城市（{len(done_cities)} 已跳过）")

    city_bar = tqdm(pending, desc="  城市进度", unit="城市",
                    ncols=80, position=0)

    for _, row in city_bar:
        city = row["city"]
        city_bar.set_postfix_str(city[:20])

        geom = _get_geom(city,
                         row.get("lon", np.nan),
                         row.get("lat", np.nan),
                         city_geoms)

        city_records = _process_one_city(
            city, row.get("lon"), row.get("lat"),
            geom, TIME_POINTS, ls_dir)

        city_df = pd.DataFrame(city_records)
        city_df.to_csv(PARTIAL_CSV, mode="a",
                       header=write_header, index=False,
                       encoding="utf-8-sig")
        write_header = False         

        all_new_records.extend(city_records)

    city_bar.close()

    if PARTIAL_CSV.exists():
        feat_df = pd.read_csv(PARTIAL_CSV, encoding="utf-8-sig")
    else:
        feat_df = pd.DataFrame(all_new_records)

    feat_df = feat_df.drop_duplicates(subset=["city", "year"], keep="first")

    print("\n  特征非空率（提取后）：")
    for col in feat_cols:
        if col in feat_df.columns:
            rate = feat_df[col].notna().mean()
            flag = "✓" if rate > 0.5 else ("⚠" if rate > 0 else "❌")
            print(f"    {flag}  {col:<22s}  {rate*100:5.1f}%")

    panel = panel.merge(feat_df, on=["city", "year"], how="left")
    panel = panel.drop_duplicates(subset=["city", "year"], keep="first")

    print(f"\n  特征提取完成，用时 {time.time()-t0:.1f}s")
    return panel


def prepare_features(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    _hdr(3, "特征工程 & 数据准备")
    t0 = time.time()

    df = panel.copy()
    df["year_idx"] = (df["year"] - 2000) / 5

    from sklearn.preprocessing import LabelEncoder
    if "continent" in df.columns:
        le = LabelEncoder()
        df["continent_code"] = le.fit_transform(
            df["continent"].fillna("Unknown"))
        print(f"  大洲编码：{dict(zip(le.transform(le.classes_), le.classes_))}")
    else:
        df["continent_code"] = 0

    if "compactness" not in df.columns:
        df["compactness"] = np.nan

    baseline = (df[df["year"] == 2000]
                .groupby("city")["gini_2d"]
                .first()
                .rename("gini_2d_baseline"))
    df = df.merge(baseline, on="city", how="left")

    candidate_features = [
        "compactness", "annual_prec",
        "impervious", "land_cover_shdi",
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
    print(f"  时间范围：{sorted(df['year'].dropna().unique().tolist())}")
    print(f"  用时 {time.time()-t0:.1f}s")
    return df, feature_cols

def write_data_quality_report(panel_raw: pd.DataFrame,
                               df_final: pd.DataFrame,
                               feature_cols: list[str]) -> None:
    lines = [
        "=" * 60,
        "数据质量报告  step7a_data_extraction.py  v6",
        "=" * 60, "",
        "■ 原始面板",
        f"  行数：{len(panel_raw)}",
        f"  城市数：{panel_raw['city'].nunique()}",
        f"  年份：{sorted(panel_raw['year'].dropna().unique().tolist())}",
        "",
        "■ 最终面板（特征工程后）",
        f"  行数：{len(df_final)}",
        f"  城市数：{df_final['city'].nunique()}",
        f"  特征数：{len(feature_cols)}",
        "",
        "■ 各特征缺失率（中位数填充后应均为 0%）",
    ]
    for col in feature_cols:
        if col in df_final.columns:
            miss = df_final[col].isnull().mean()
            lines.append(f"  {col:<25s}  {miss*100:5.1f}%")

    lines += ["", "■ 目标变量 delta 分布",
              f"  均值：{df_final['delta'].mean():.6f}",
              f"  标准差：{df_final['delta'].std():.6f}",
              f"  最小值：{df_final['delta'].min():.6f}",
              f"  最大值：{df_final['delta'].max():.6f}"]

    lines += ["", "■ gdp_pc 分布（修复后，不应再出现 16866）"]
    if "gdp_pc" in df_final.columns:
        g = df_final["gdp_pc"]
        lines += [f"  均值：{g.mean():.2f}",
                  f"  标准差：{g.std():.2f}",
                  f"  最小值：{g.min():.2f}",
                  f"  最大值：{g.max():.2f}",
                  f"  16866 占比：{(g == 16866).mean()*100:.1f}%  ← 应为 0%"]

    lines += ["", "■ annual_prec 覆盖情况（★ v6：仅实际年份，无 fallback）"]
    if "annual_prec" in df_final.columns:
        by_year = df_final.groupby("year")["annual_prec"].apply(
            lambda s: f"{s.notna().mean()*100:.1f}% 非空")
        for yr, info in by_year.items():
            lines.append(f"  {yr}  {info}")

    lines += ["", "■ human_footprint 覆盖情况（★ v6：仅实际年份，无 fallback）"]
    if "human_footprint" in df_final.columns:
        by_year = df_final.groupby("year")["human_footprint"].apply(
            lambda s: f"{s.notna().mean()*100:.1f}% 非空")
        for yr, info in by_year.items():
            lines.append(f"  {yr}  {info}")

    out = OUT_DIR / "data_quality_report_v6.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  数据质量报告 → {out}")
    print("\n".join(lines))


def main():
    t_total = time.time()
    print("=" * 60)
    print("  step7a_data_extraction.py  数据提取与清洗  v6")
    print("=" * 60)

    panel_raw = load_gini_panel()
    panel     = extract_features(panel_raw)
    df, feature_cols = prepare_features(panel)

    out = OUT_DIR / "panel_data.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n  ✅ 面板数据已保存 → {out}")

    write_data_quality_report(panel_raw, df, feature_cols)

    feat_list_out = OUT_DIR / "feature_cols.txt"
    feat_list_out.write_text("\n".join(feature_cols), encoding="utf-8")
    print(f"  ✅ 特征列名已保存 → {feat_list_out}")

    print(f"\n{'='*60}")
    print(f"  step7a 完成！总用时：{time.time()-t_total:.1f}s")
    print(f"  输出目录：{OUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    print("=" * 60)
    print("  路径诊断  v6")
    print("=" * 60)

    # WorldClim 降水
    print("\n  [WorldClim 降水] 逐年月度文件（★ v6：严格按年匹配）：")
    wc_years: dict[int, int] = {}
    for f in WC_ROOT.glob("*prec*_????-??.tif"):
        m = re.search(r'_(\d{4})-(\d{2})\.tif', f.name)
        if m:
            wc_years[int(m.group(1))] = wc_years.get(int(m.group(1)), 0) + 1
    if wc_years:
        for yr, cnt in sorted(wc_years.items()):
            flag = "✓" if cnt == 12 else f"⚠ 仅{cnt}个月"
            in_scope = "← 目标年" if yr in TIME_POINTS else ""
            print(f"    {yr}  {flag}  {in_scope}")
        missing = [yr for yr in TIME_POINTS if yr not in wc_years]
        if missing:
            print(f"  ⚠ 目标年 {missing} 无数据 → annual_prec=NaN（不 fallback）")
    else:
        print("    ❌ 未找到逐年月度文件")
        samples = list(WC_ROOT.glob("*prec*.tif"))[:5]
        for s in samples:
            print(f"    现有文件：{s.name}")

    # Human Footprint
    print("\n  [Human Footprint] 文件列表（★ v6：严格按年匹配）：")
    hfp_any = False
    for f in sorted(HFP_DIR.glob("hfp*.tif")):
        size_mb = f.stat().st_size / 1e6
        m = re.search(r'hfp(\d{4})\.tif', f.name, re.IGNORECASE)
        yr_str = m.group(1) if m else "?"
        ok = size_mb > 100
        flag = "✓" if ok else "⚠ 疑似损坏(<100MB)"
        in_scope = "← 目标年" if (m and int(yr_str) in TIME_POINTS and ok) else ""
        print(f"    {flag}  {f.name}  ({size_mb:.0f}MB)  {in_scope}")
        if ok:
            hfp_any = True
    if not hfp_any:
        print("    ❌ 无有效文件")
    missing_hfp = [yr for yr in TIME_POINTS if yr not in {
        int(re.search(r'hfp(\d{4})', f.name).group(1))
        for f in HFP_DIR.glob("hfp*.tif")
        if re.search(r'hfp(\d{4})', f.name) and f.stat().st_size / 1e6 > 100
    }]
    if missing_hfp:
        print(f"  ⚠ 目标年 {missing_hfp} 无 HFP 数据 → human_footprint=NaN（不 fallback）")

    # GDP
    print(f"\n  [GDP] {GDP_TIF_PATH.name}")
    if GDP_TIF_PATH.exists():
        try:
            import rasterio
            with rasterio.open(GDP_TIF_PATH) as src:
                print(f"    波段数：{src.count}  nodata：{src.nodata}  dtype：{src.dtypes[0]}")
                for yr in TIME_POINTS:
                    b = yr - GDP_START_YEAR + 1
                    ok = "✓" if 1 <= b <= src.count else "❌ 超出范围"
                    print(f"    {yr} → band {b}  {ok}")
        except Exception as e:
            print(f"    ❌ 读取失败：{e}")
    else:
        print("    ❌ 文件不存在")

    # 增量文件状态
    print(f"\n  [增量断点文件]  {PARTIAL_CSV}")
    if PARTIAL_CSV.exists():
        try:
            snap = pd.read_csv(PARTIAL_CSV, usecols=["city"],
                               encoding="utf-8-sig")
            print(f"    已存在：{snap['city'].nunique()} 个城市的记录"
                  f"（续跑时将自动跳过）")
        except Exception as e:
            print(f"    读取失败：{e}")
    else:
        print("    不存在（首次运行将从头开始）")

    print("\n" + "=" * 60)
    main()