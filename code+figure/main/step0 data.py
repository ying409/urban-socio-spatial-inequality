

import io
import json
import shutil
import zipfile
import tarfile
from pathlib import Path
from typing import Optional

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from rasterio.merge import merge
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.windows import from_bounds as win_from_bounds
import rasterio.windows
from shapely.geometry import Point


# ============================================================
# 0. 路径配置
# ============================================================
RAW  = Path(r"F:\全球数据集")
OUT  = Path(r"F:\output")
TEMP = OUT / "temp"
OUT.mkdir(parents=True, exist_ok=True)
TEMP.mkdir(parents=True, exist_ok=True)

PILOT_CITIES = {
    "Hong_Kong": Point(114.1694, 22.3193),
    "Beijing":   Point(116.4074, 39.9042),
    "Lagos":     Point(3.3792,   6.5244),
    "New_York":  Point(-74.0060, 40.7128),
}

TIME_POINTS = [2000, 2005, 2010, 2015, 2020]
TARGET_CRS  = "EPSG:4326"
TARGET_RES  = 0.0009
RES_SUFFIX  = "100m"

# 行政边界
GUB_DIR  = RAW / "全球城市边界数据"
GADM_ZIP = RAW / "全球行政边界" / "gadm_410-gdb.zip"

# 数据源
LS_DIR    = RAW / "Landscan全球人口数据"
NTL_DIR   = RAW / "全球夜间灯光数据集" / "dataverse_files"
HYDRO_ZIP = RAW / "全球水文数据" / "g3wbm_v1.3.zip"

# DEM：GEBCO 2025 GeoTIFF 分块 zip
GEBCO_ZIP_MAIN    = RAW / "全球高程dem数据" / "gebco_2025_geotiff.zip"
GEBCO_ZIP_SUBICE  = RAW / "全球高程dem数据" / "gebco_2025_sub_ice_topo_geotiff.zip"
GEBCO_ZIP_PRIORITY = [GEBCO_ZIP_MAIN, GEBCO_ZIP_SUBICE]

GHS_S_DIR = RAW / "全球建筑面积"
GHS_V_DIR = RAW / "全球建筑体积"

# 临时目录
HYDRO_DIR  = TEMP / "hydro"
GHS_S_TEMP = TEMP / "ghs_s"
GHS_V_TEMP = TEMP / "ghs_v"
GADM_TEMP  = TEMP / "gadm"
GEBCO_TEMP = TEMP / "gebco"
for _d in [HYDRO_DIR, GHS_S_TEMP, GHS_V_TEMP, GADM_TEMP, GEBCO_TEMP]:
    _d.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. 通用工具
# ============================================================
def get_city_dir(city_name, year):
    # type: (str, int) -> Path
    d = OUT / city_name / str(year)
    d.mkdir(parents=True, exist_ok=True)
    return d

def get_static_dir(city_name):
    # type: (str) -> Path
    d = OUT / city_name / "static"
    d.mkdir(parents=True, exist_ok=True)
    return d

def _out_name(base):
    # type: (str) -> str
    return base.replace("_100m", "_{}".format(RES_SUFFIX))

def log(msg, indent=0):
    # type: (str, int) -> None
    print("  " * indent + msg)


def clip_and_resample(src_path, city_gdf, out_path,
                      reference_path=None,
                      resampling=Resampling.bilinear):
    # type: (Path, Optional[gpd.GeoDataFrame], Path, Optional[Path], Resampling) -> bool
    try:
        tmp = out_path.parent / ("_tmp_" + out_path.name)

        if city_gdf is not None:
            with rasterio.open(src_path) as src:
                city_r     = city_gdf.to_crs(src.crs)
                geoms      = [json.loads(city_r.to_json())["features"][0]["geometry"]]
                nodata_val = np.nan if np.issubdtype(src.dtypes[0], np.floating) else -9999
                clipped, transform = mask(src, geoms, crop=True, nodata=nodata_val)
                meta = src.meta.copy()
                meta.update({
                    "height": clipped.shape[1], "width": clipped.shape[2],
                    "transform": transform, "nodata": nodata_val, "dtype": "float32",
                })
                with rasterio.open(tmp, "w", **meta) as dst:
                    dst.write(clipped.astype("float32"))
            clip_src = tmp
        else:
            clip_src = src_path

        with rasterio.open(clip_src) as src:
            if reference_path and Path(reference_path).exists():
                with rasterio.open(reference_path) as ref:
                    t, w, h = ref.transform, ref.width, ref.height
                    dst_crs = ref.crs
            else:
                t, w, h = calculate_default_transform(
                    src.crs, TARGET_CRS, src.width, src.height,
                    *src.bounds, resolution=TARGET_RES
                )
                dst_crs = TARGET_CRS

            meta = src.meta.copy()
            meta.update({"crs": dst_crs, "transform": t,
                         "width": w, "height": h, "dtype": "float32"})
            with rasterio.open(out_path, "w", **meta) as dst:
                for i in range(1, src.count + 1):
                    reproject(
                        source=rasterio.band(src, i),
                        destination=rasterio.band(dst, i),
                        src_transform=src.transform, src_crs=src.crs,
                        dst_transform=t,             dst_crs=dst_crs,
                        resampling=resampling,
                    )
        if tmp.exists():
            tmp.unlink()
        return True

    except Exception as e:
        log("错误(clip_and_resample)：{}".format(e), 2)
        tmp_p = out_path.parent / ("_tmp_" + out_path.name)
        if tmp_p.exists():
            tmp_p.unlink()
        return False


def tif_intersects_city(tif_path, city_gdf):
    # type: (Path, gpd.GeoDataFrame) -> bool
    try:
        with rasterio.open(tif_path) as src:
            city_r = city_gdf.to_crs(src.crs)
            minx, miny, maxx, maxy = city_r.total_bounds
            b = src.bounds
            return not (b.right < minx or b.left > maxx or
                        b.top  < miny or b.bottom > maxy)
    except Exception:
        return False


def clip_first_then_mosaic(tif_list, city_gdf, out_path,
                           reference_path=None):
    # type: (list, gpd.GeoDataFrame, Path, Optional[Path]) -> bool
    tmp_clips = []
    tmp_dir   = out_path.parent / ("_clips_" + out_path.stem)
    tmp_dir.mkdir(exist_ok=True)

    try:
        for idx, tif in enumerate(tif_list):
            try:
                with rasterio.open(tif) as src:
                    city_in_src = city_gdf.to_crs(src.crs)
                    minx_s, miny_s, maxx_s, maxy_s = city_in_src.total_bounds
                    pad_s = abs(src.res[0]) * 10
                    win = win_from_bounds(
                        minx_s - pad_s, miny_s - pad_s,
                        maxx_s + pad_s, maxy_s + pad_s,
                        src.transform
                    )
                    win = win.intersection(
                        rasterio.windows.Window(0, 0, src.width, src.height)
                    )
                    if win.width < 1 or win.height < 1:
                        continue
                    data = src.read(window=win)
                    if data.size == 0:
                        continue
                    meta = src.meta.copy()
                    meta.update({
                        "height": int(win.height), "width": int(win.width),
                        "transform": src.window_transform(win), "dtype": "float32",
                    })
                    clip_path = tmp_dir / "clip_{:04d}.tif".format(idx)
                    with rasterio.open(clip_path, "w", **meta) as dst:
                        dst.write(data.astype("float32"))
                    tmp_clips.append(clip_path)
            except Exception as e:
                log("跳过分块 {}：{}".format(tif.name, e), 3)

        if not tmp_clips:
            log("警告：裁剪后无有效分块", 2)
            return False

        log("merge {} 个小块...".format(len(tmp_clips)), 2)
        tmp_mosaic = out_path.parent / ("_mosaic_" + out_path.name)
        src_files  = [rasterio.open(t) for t in tmp_clips]
        mosaic, out_trans = merge(src_files)
        meta = src_files[0].meta.copy()
        meta.update({
            "height": mosaic.shape[1], "width": mosaic.shape[2],
            "transform": out_trans, "dtype": "float32",
        })
        with rasterio.open(tmp_mosaic, "w", **meta) as dst:
            dst.write(mosaic.astype("float32"))
        for s in src_files:
            s.close()
        del mosaic

        return clip_and_resample(tmp_mosaic, city_gdf, out_path,
                                 reference_path=reference_path)

    finally:
        for p in tmp_clips:
            if p.exists():
                p.unlink()
        try:
            tmp_dir.rmdir()
        except Exception:
            pass
        tmp_m = out_path.parent / ("_mosaic_" + out_path.name)
        if tmp_m.exists():
            tmp_m.unlink()


def check_alignment(city_name, year):
    # type: (str, int) -> None
    city_dir = OUT / city_name / str(year)
    tifs     = sorted(city_dir.glob("*.tif"))
    if not tifs:
        return
    log("对齐检查 {} {}：".format(city_name, year), 1)
    shapes = []
    for tif in tifs:
        with rasterio.open(tif) as src:
            shapes.append((src.height, src.width))
            data = src.read(1).astype("float32")
            nd   = src.nodata
            if nd is not None:
                n = int(np.sum((data == nd) | np.isnan(data)))
            else:
                n = int(np.sum(np.isnan(data)))
            pct = n / (src.height * src.width) * 100
            log("{}: {}x{}  nodata={:.1f}%".format(
                tif.name, src.height, src.width, pct), 2)
    if len(set(shapes)) == 1:
        log("✓ 所有层 shape 一致 {}".format(shapes[0]), 2)
    else:
        log("✗ 警告：shape 不一致 {}".format(set(shapes)), 2)


def _point_distance_deg(gdf, point):
    # type: (gpd.GeoDataFrame, Point) -> np.ndarray
    try:
        pt_gdf = gpd.GeoDataFrame(geometry=[point], crs="EPSG:4326")
        gdf_m  = gdf.to_crs("EPSG:3857")
        pt_m   = pt_gdf.to_crs("EPSG:3857").geometry.iloc[0]
        dist_m = gdf_m.geometry.distance(pt_m)
        return (dist_m / 111111.0).values
    except Exception:
        return gdf.geometry.distance(point).values


# ============================================================
# 2. 城市边界（GUB_{year} → GUB_2015，两级回退）
# [NO-GADM-FALLBACK] 已移除 GADM 回退，避免内存溢出
# ============================================================

def get_city_boundary(year, city_name, city_point, fallback_year=None):
    # type: (int, str, Point, Optional[int]) -> Optional[gpd.GeoDataFrame]
    """
    两级回退：GUB_{year} → GUB_{fallback_year}

    [v1.8] 移除 GADM 省级回退，避免全量 355715 条记录加载到子进程内存。
    GUB 两级均失败则返回 None，调用方将该城市/年份标记为边界失败。
    """
    # 第一级：当年 GUB
    gdf = _get_gub_boundary(year, city_name, city_point)
    if gdf is not None:
        return gdf

    # 第二级（最终兜底）：fallback_year 的 GUB
    if fallback_year is not None and fallback_year != year:
        log("GUB_{} 未命中，尝试 {} 年 GUB 作为兜底...".format(year, fallback_year), 2)
        gdf_fb = _get_gub_boundary(fallback_year, city_name, city_point)
        if gdf_fb is not None:
            log("✓ {} 年 GUB 兜底命中 {}".format(fallback_year, city_name), 2)
            return gdf_fb

    log("✗ 两级回退（GUB_{}/GUB_{}）全部失败：{} {}".format(
        year, fallback_year or "N/A", city_name, year), 1)
    return None


def _get_gub_boundary(year, city_name, city_point):
    # type: (int, str, Point) -> Optional[gpd.GeoDataFrame]
    zip_path    = GUB_DIR / "GUB_Global_{}.zip".format(year)
    extract_dir = TEMP / "GUB_{}".format(year)
    if not zip_path.exists():
        return None
    if not extract_dir.exists():
        log("解压 GUB_{}...".format(year), 2)
        with zipfile.ZipFile(str(zip_path), "r") as z:
            z.extractall(str(extract_dir))
    shp = list(extract_dir.glob("*.shp"))
    if not shp:
        return None

    gub = gpd.read_file(str(shp[0]))
    gub = gub.set_crs("EPSG:4326") if gub.crs is None else gub.to_crs("EPSG:4326")

    match = gub[gub.geometry.contains(city_point)]
    if len(match) == 0:
        dist  = _point_distance_deg(gub, city_point)
        match = gub[dist < 0.5]

    if len(match) == 0:
        return None

    if len(match) > 1:
        dist  = _point_distance_deg(match, city_point)
        match = match.iloc[[dist.argmin()]]

    area = match["urbanArea"].values[0] if "urbanArea" in match.columns else "N/A"
    log("✓ GUB_{} 命中 {}  面积={}".format(year, city_name, area), 2)
    return match.iloc[[0]]


# ============================================================
# [v1.7] 边界写出辅助
# ============================================================
def _save_boundary_gpkg(city_name, year, gdf):
    # type: (str, int, gpd.GeoDataFrame) -> None
    try:
        out_path = get_city_dir(city_name, year) / "boundary.gpkg"
        if not out_path.exists():
            gdf.to_file(str(out_path), driver="GPKG")
    except Exception as e:
        log("  boundary.gpkg 写出失败（{}）".format(e), 2)


# ============================================================
# 3. LandScan 人口
# ============================================================
def process_landscan(year, city_name, city_gdf, reference_path=None):
    # type: (int, str, gpd.GeoDataFrame, Optional[Path]) -> None
    out_path = get_city_dir(city_name, year) / _out_name("population_100m.tif")
    if out_path.exists():
        log("已存在，跳过：{}".format(out_path.name), 2); return

    zip_path = LS_DIR / "landscan-global-{}-assets.zip".format(year)
    if not zip_path.exists():
        log("文件不存在：{}".format(zip_path.name), 2); return

    extract_dir = TEMP / "landscan_{}".format(year)
    tif_name    = "landscan-global-{}.tif".format(year)
    tif_path    = extract_dir / tif_name
    if not tif_path.exists():
        log("解压 LandScan {}...".format(year), 2)
        with zipfile.ZipFile(str(zip_path), "r") as z:
            z.extract(tif_name, str(extract_dir))

    if clip_and_resample(tif_path, city_gdf, out_path,
                         reference_path=reference_path):
        log("完成：{}".format(out_path.name), 2)


# ============================================================
# 4. 夜间灯光 NTL
# ============================================================
def _get_ntl_tif_path(year):
    # type: (int) -> Optional[Path]
    candidates = (
        [("{}_Version1".format(year),         "LongNTL_{}.tif".format(year)),
         ("{}_Version2".format(year),         "extend_vlike_{}.tif".format(year))]
        if year <= 2012 else
        [("{}_HasMask_Version1".format(year), "LongNTL_{}.tif".format(year)),
         ("{}_Version1".format(year),         "LongNTL_{}.tif".format(year)),
         ("{}_Version2".format(year),         "extend_vlike_{}.tif".format(year))]
    )
    for folder_name, tif_name in candidates:
        tif   = NTL_DIR / folder_name / tif_name
        zip_f = NTL_DIR / "{}.zip".format(folder_name)
        if tif.exists():
            return tif
        if zip_f.exists():
            log("解压 {}...".format(zip_f.name), 2)
            with zipfile.ZipFile(str(zip_f), "r") as z:
                z.extractall(str(NTL_DIR / folder_name))
            if tif.exists():
                return tif
    return None


def process_ntl(year, city_name, city_gdf):
    # type: (int, str, gpd.GeoDataFrame) -> None
    out_path = get_city_dir(city_name, year) / _out_name("ntl_100m.tif")
    if out_path.exists():
        log("已存在，跳过：{}".format(out_path.name), 2); return
    tif_path = _get_ntl_tif_path(year)
    if tif_path is None:
        log("NTL {} 文件未找到".format(year), 2); return
    if clip_and_resample(tif_path, city_gdf, out_path):
        log("完成：{}  ({})".format(out_path.name, tif_path.parent.name), 2)


# ============================================================
# 5. 水文（按城市局部 merge，避免全局 OOM）
# ============================================================
def _ensure_hydro_tar_extracted(tar_name, base):
    # type: (str, str) -> Path
    d      = HYDRO_DIR / base
    marker = d / ".extracted"
    if marker.exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    log("解压水文分块: {}".format(tar_name), 2)
    with zipfile.ZipFile(str(HYDRO_ZIP), "r") as z:
        tar_data = z.read(tar_name)
    with tarfile.open(fileobj=io.BytesIO(tar_data)) as t:
        t.extractall(str(d))
    marker.touch()
    return d


def _tif_bbox_intersects(tif_path, minx, miny, maxx, maxy):
    # type: (Path, float, float, float, float) -> bool
    try:
        with rasterio.open(tif_path) as src:
            b = src.bounds
            return not (b.right < minx or b.left > maxx or
                        b.top  < miny or b.bottom > maxy)
    except Exception:
        return False


def _get_hydro_tifs_for_city(city_gdf):
    # type: (gpd.GeoDataFrame) -> list
    bounds = city_gdf.to_crs("EPSG:4326").total_bounds
    minx = bounds[0] - 0.5; miny = bounds[1] - 0.5
    maxx = bounds[2] + 0.5; maxy = bounds[3] + 0.5

    with zipfile.ZipFile(str(HYDRO_ZIP), "r") as z:
        tar_files = [f for f in z.namelist() if f.endswith(".tar")]

    matched = []
    for tar_name in tar_files:
        base = tar_name.replace("g3wbm_", "").replace(".tar", "")
        try:
            lat_str, lon_str = base[:3], base[3:]
            lat = int(lat_str[1:]) * (1 if lat_str[0] == "n" else -1)
            lon = int(lon_str[1:]) * (1 if lon_str[0] == "e" else -1)
            if not (lon < maxx and lon + 30 > minx and
                    lat < maxy and lat + 30 > miny):
                continue
        except Exception:
            continue
        tar_dir = _ensure_hydro_tar_extracted(tar_name, base)
        for tif in tar_dir.rglob("*.tif"):
            if _tif_bbox_intersects(tif, minx, miny, maxx, maxy):
                matched.append(tif)
    return matched


def process_hydro(city_name, city_gdf, year, reference_path=None):
    # type: (str, gpd.GeoDataFrame, int, Optional[Path]) -> None
    out_path = get_city_dir(city_name, year) / _out_name("hydro_100m.tif")
    if out_path.exists():
        log("已存在，跳过：{}".format(out_path.name), 2); return

    tif_list = _get_hydro_tifs_for_city(city_gdf)
    if not tif_list:
        log("警告：未找到与 {} 相交的水文 tif".format(city_name), 2); return

    log("局部 mosaic {} 个水文 tif...".format(len(tif_list)), 2)
    tmp_mosaic = get_city_dir(city_name, year) / "_hydro_mosaic_tmp.tif"
    try:
        src_files         = [rasterio.open(str(t)) for t in tif_list]
        mosaic, out_trans = merge(src_files)
        meta = src_files[0].meta.copy()
        meta.update({
            "height": mosaic.shape[1], "width": mosaic.shape[2],
            "transform": out_trans, "dtype": "float32",
        })
        with rasterio.open(str(tmp_mosaic), "w", **meta) as dst:
            dst.write(mosaic.astype("float32"))
        for s in src_files:
            s.close()
        del mosaic
        if clip_and_resample(tmp_mosaic, city_gdf, out_path,
                             reference_path=reference_path):
            log("完成：{}".format(out_path.name), 2)
    finally:
        if tmp_mosaic.exists():
            tmp_mosaic.unlink()


# ============================================================
# 6. DEM（静态）：GEBCO 2025 GeoTIFF 分块 zip
# ============================================================

def _get_gebco_zip():
    # type: () -> Optional[Path]
    for z in GEBCO_ZIP_PRIORITY:
        if z.exists():
            log("使用 GEBCO zip：{}".format(z.name), 2)
            return z
    return None


def _get_gebco_tifs_for_city(city_gdf, gebco_zip):
    # type: (gpd.GeoDataFrame, Path) -> list
    bounds = city_gdf.to_crs("EPSG:4326").total_bounds
    city_minx = bounds[0] - 1.0
    city_miny = bounds[1] - 1.0
    city_maxx = bounds[2] + 1.0
    city_maxy = bounds[3] + 1.0

    matched   = []
    zip_label = gebco_zip.stem

    with zipfile.ZipFile(str(gebco_zip), "r") as z:
        all_entries = z.namelist()
        tif_entries = [e for e in all_entries
                       if e.lower().endswith(".tif") and not e.endswith("/")]

        if not tif_entries:
            log("★ 警告：GEBCO zip 内未找到 .tif 文件，请检查压缩包结构。", 2)
            log("  zip 内条目示例：{}".format(all_entries[:5]), 2)
            return matched

        log("GEBCO zip 共 {} 个 tif 分块，筛选与城市相交者...".format(
            len(tif_entries)), 2)

        for entry in tif_entries:
            fname = Path(entry).name.lower()
            tile_n = tile_s = tile_w = tile_e = None
            try:
                parts = fname.replace(".tif", "").split("_")
                for p in parts:
                    if p.startswith("n"):
                        tile_n = float(p[1:])
                    elif p.startswith("s"):
                        tile_s = float(p[1:])
                    elif p.startswith("w"):
                        tile_w = float(p[1:])
                    elif p.startswith("e"):
                        tile_e = float(p[1:])
            except Exception:
                pass

            if all(v is not None for v in [tile_n, tile_s, tile_w, tile_e]):
                if (tile_e < city_minx or tile_w > city_maxx or
                        tile_n < city_miny or tile_s > city_maxy):
                    continue

            out_dir   = GEBCO_TEMP / zip_label
            out_dir.mkdir(parents=True, exist_ok=True)
            tif_local = out_dir / Path(entry).name

            if not tif_local.exists():
                try:
                    data = z.read(entry)
                    tif_local.write_bytes(data)
                except Exception as ex:
                    log("解压 {} 失败：{}".format(entry, ex), 3)
                    continue

            if _tif_bbox_intersects(tif_local,
                                    city_minx, city_miny,
                                    city_maxx, city_maxy):
                matched.append(tif_local)

    log("筛选结果：{} 个 GEBCO 分块与城市相交".format(len(matched)), 2)
    return matched


def process_dem_static(city_name, city_gdf):
    # type: (str, gpd.GeoDataFrame) -> Optional[Path]
    out_path = get_static_dir(city_name) / _out_name("dem_100m.tif")
    if out_path.exists():
        log("已存在，跳过：static/{}".format(out_path.name), 2)
        return out_path

    gebco_zip = _get_gebco_zip()
    if gebco_zip is None:
        log("★ 错误：未找到任何 GEBCO zip 文件，请检查路径：", 2)
        for z in GEBCO_ZIP_PRIORITY:
            log("  {}".format(z), 2)
        return None

    tif_list = _get_gebco_tifs_for_city(city_gdf, gebco_zip)
    if not tif_list:
        log("★ 警告：未找到与 {} 相交的 GEBCO 分块，跳过 DEM。".format(city_name), 2)
        return None

    log("clip_first_then_mosaic {} 个 GEBCO 分块 → {}...".format(
        len(tif_list), out_path.name), 2)

    if clip_first_then_mosaic(tif_list, city_gdf, out_path):
        log("完成：static/{}".format(out_path.name), 2)
        return out_path

    log("★ DEM mosaic 失败：{}".format(city_name), 2)
    return None


def align_static_to_year(city_name, year, static_path, layer_name):
    # type: (str, int, Optional[Path], str) -> None
    if static_path is None or not Path(static_path).exists():
        return
    out_path = get_city_dir(city_name, year) / layer_name
    if out_path.exists():
        log("已存在，跳过：{}".format(layer_name), 2); return
    ref = get_city_dir(city_name, year) / _out_name("ntl_100m.tif")
    if not ref.exists():
        shutil.copy2(str(static_path), str(out_path))
        log("复制（无 NTL 参考）：{}".format(layer_name), 2); return
    if clip_and_resample(static_path, None, out_path, reference_path=ref):
        log("完成（对齐到 NTL）：{}".format(layer_name), 2)
    else:
        shutil.copy2(str(static_path), str(out_path))
        log("复制（对齐失败，直接复制）：{}".format(layer_name), 2)


# ============================================================
# 7. GHS 建筑面积(S) / 建筑体积(V)
# ============================================================
def _get_ghs_tif(zip_dir, prefix, year, temp_subdir):
    # type: (Path, str, int, Path) -> Optional[Path]
    candidates = list(zip_dir.glob("*E{}*.zip".format(year)))
    if not candidates:
        log("警告：未找到 {} {} 年 zip（{}）".format(prefix, year, zip_dir), 2)
        return None
    zip_path    = candidates[0]
    extract_dir = temp_subdir / "{}_{}".format(prefix, year)
    marker      = extract_dir / ".extracted"
    if not marker.exists():
        log("解压 {}...".format(zip_path.name), 2)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(str(zip_path), "r") as z:
            z.extractall(str(extract_dir))
        marker.touch()
    tifs = list(extract_dir.rglob("*.tif")) + list(extract_dir.rglob("*.TIF"))
    return tifs[0] if tifs else None


def process_ghs_s(city_name, city_gdf, year):
    # type: (str, gpd.GeoDataFrame, int) -> None
    out_path = get_city_dir(city_name, year) / _out_name("built_s_100m.tif")
    if out_path.exists():
        log("已存在，跳过：{}".format(out_path.name), 2); return
    ref      = get_city_dir(city_name, year) / _out_name("ntl_100m.tif")
    tif_path = _get_ghs_tif(GHS_S_DIR, "BUILT_S", year, GHS_S_TEMP)
    if tif_path is None:
        return

    tmp_path = get_city_dir(city_name, year) / "_built_s_raw.tif"
    if not clip_and_resample(tif_path, city_gdf, tmp_path,
                             reference_path=ref,
                             resampling=Resampling.average):
        return

    try:
        with rasterio.open(str(tmp_path)) as src:
            data = src.read(1).astype("float32")
            meta = src.meta.copy()

        if meta.get("nodata") is not None:
            data[data == float(meta["nodata"])] = np.nan

        data[data == 0.0] = np.nan

        meta.update({"dtype": "float32", "nodata": np.nan})
        with rasterio.open(str(out_path), "w", **meta) as dst:
            dst.write(data[np.newaxis, :, :])

        valid = int(np.sum(np.isfinite(data)))
        log("完成：{}（有效建筑像元 {}，零值已转 nodata）".format(
            out_path.name, valid), 2)
    except Exception as e:
        log("built_s 零值处理失败（{}），保留原始文件".format(e), 2)
        shutil.copy2(str(tmp_path), str(out_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def process_ghs_v(city_name, city_gdf, year):
    # type: (str, gpd.GeoDataFrame, int) -> None
    out_path = get_city_dir(city_name, year) / _out_name("built_v_100m.tif")
    if out_path.exists():
        log("已存在，跳过：{}".format(out_path.name), 2); return
    ref      = get_city_dir(city_name, year) / _out_name("ntl_100m.tif")
    tif_path = _get_ghs_tif(GHS_V_DIR, "BUILT_V", year, GHS_V_TEMP)
    if tif_path is None:
        return

    fixed_path = GHS_V_TEMP / "BUILT_V_{}_{}_{}_fixed.tif".format(
        city_name, year, tif_path.stem)
    if not fixed_path.exists():
        log("修复 GHS-V uint32 nodata（窗口读取）...", 2)
        try:
            with rasterio.open(tif_path) as src:
                city_in_src = city_gdf.to_crs(src.crs)
                minx, miny, maxx, maxy = city_in_src.total_bounds
                pad = abs(src.res[0]) * 20
                win = win_from_bounds(
                    minx - pad, miny - pad,
                    maxx + pad, maxy + pad,
                    src.transform
                )
                win = win.intersection(
                    rasterio.windows.Window(0, 0, src.width, src.height)
                )
                data = src.read(1, window=win).astype("float32")
                data[data >= 1e8] = np.nan
                if src.nodata is not None:
                    data[data == float(src.nodata)] = np.nan

                meta = src.meta.copy()
                meta.update({
                    "dtype": "float32", "nodata": np.nan,
                    "width":  int(win.width), "height": int(win.height),
                    "transform": src.window_transform(win),
                })
                with rasterio.open(fixed_path, "w", **meta) as dst:
                    dst.write(data[np.newaxis, :, :])
            log("修复完成，窗口大小 {}x{}".format(int(win.height), int(win.width)), 2)
        except Exception as e:
            log("修复失败：{}".format(e), 2)
            return

    if clip_and_resample(fixed_path, city_gdf, out_path, reference_path=ref):
        log("完成：{}".format(out_path.name), 2)


# ============================================================
# 8. 建筑高度（所有年份统一用 V/S 推算）
# ============================================================
def _compute_bh_from_vs(city_name, year):
    # type: (str, int) -> None
    out_path = get_city_dir(city_name, year) / _out_name("building_height_100m.tif")
    if out_path.exists():
        log("已存在，跳过：{} (推算)".format(out_path.name), 2); return

    s_path = get_city_dir(city_name, year) / _out_name("built_s_100m.tif")
    v_path = get_city_dir(city_name, year) / _out_name("built_v_100m.tif")
    if not s_path.exists() or not v_path.exists():
        log("跳过推算：built_s 或 built_v 缺失".format(year), 2); return

    try:
        with rasterio.open(str(s_path)) as s_src:
            S    = s_src.read(1).astype("float32")
            meta = s_src.meta.copy()
        with rasterio.open(str(v_path)) as v_src:
            V = v_src.read(1).astype("float32")

        S[S <= 0] = np.nan
        V[V <= 0] = np.nan

        with np.errstate(divide="ignore", invalid="ignore"):
            H = np.where(np.isfinite(S) & np.isfinite(V), V / S, np.nan)

        H[(H < 0.5) | (H > 500)] = np.nan

        meta.update({"dtype": "float32", "nodata": np.nan})
        with rasterio.open(str(out_path), "w", **meta) as dst:
            dst.write(H[np.newaxis, :, :])

        valid = int(np.sum(np.isfinite(H)))
        log("完成：{} (推算，有效像元 {})".format(out_path.name, valid), 2)

    except Exception as e:
        log("推算建筑高度失败：{}".format(e), 2)


# ============================================================
# 9. 主流程
# ============================================================
def process_one_city(city_name, city_point):
    # type: (str, Point) -> bool
    log("\n" + "=" * 55)
    log("城市：{}".format(city_name))
    log("=" * 55)

    # 代表边界：GUB_2020 → GUB_2015
    rep_gdf = get_city_boundary(2020, city_name, city_point, fallback_year=2015)
    if rep_gdf is None:
        log("✗ 代表边界获取失败（两级回退均无结果）：{}，跳过整个城市".format(city_name))
        return False

    log("[静态层]")
    dem_static = process_dem_static(city_name, rep_gdf)

    processed_years = []
    skipped_years   = []

    for year in TIME_POINTS:
        log("\n[年份 {}]".format(year))

        year_gdf = get_city_boundary(year, city_name, city_point,
                                     fallback_year=2015)
        if year_gdf is None:
            log("  ✗ {} 年边界两级回退全部失败，跳过该年份".format(year), 1)
            skipped_years.append(year)
            continue

        _save_boundary_gpkg(city_name, year, year_gdf)

        ntl_ref = get_city_dir(city_name, year) / _out_name("ntl_100m.tif")

        log("NTL...", 1)
        process_ntl(year, city_name, year_gdf)

        log("LandScan...", 1)
        process_landscan(year, city_name, year_gdf, reference_path=ntl_ref)

        log("水文...", 1)
        process_hydro(city_name, year_gdf, year, reference_path=ntl_ref)

        log("DEM 对齐...", 1)
        align_static_to_year(city_name, year,
                             dem_static, _out_name("dem_100m.tif"))

        log("GHS-S...", 1)
        process_ghs_s(city_name, year_gdf, year)

        log("GHS-V...", 1)
        process_ghs_v(city_name, year_gdf, year)

        log("建筑高度（V/S 推算）...", 1)
        _compute_bh_from_vs(city_name, year)

        check_alignment(city_name, year)
        processed_years.append(year)

    if skipped_years:
        log("  边界失败年份：{}".format(skipped_years), 1)
    if not processed_years:
        log("✗ {} 所有年份边界均失败，城市标记为失败".format(city_name))
        return False

    log("✓ {} 完成，成功年份：{}{}".format(
        city_name,
        processed_years,
        "  跳过年份：{}".format(skipped_years) if skipped_years else ""
    ))
    return True


def main():
    # type: () -> set
    print("=" * 60)
    print("城市栅格数据预处理 —— 合并版 v1.8（100m 分辨率）")
    print("TARGET_RES={}  DEM=GEBCO 2025  BH=V/S 推算".format(TARGET_RES))
    print("边界策略：GUB_{{year}} → GUB_2015（两级，已移除 GADM 回退）")
    print("边界失败：跳过该年份，不使用任何代理边界；")
    print("          代表边界失败或所有年份均失败 → 城市返回 False")
    print("=" * 60)

    failed_cities = set()   # type: set[str]

    for city_name, city_point in PILOT_CITIES.items():
        ok = process_one_city(city_name, city_point)
        if not ok:
            failed_cities.add(city_name)

    print("\n" + "=" * 60)
    if failed_cities:
        print("边界失败城市（{}）：{}".format(len(failed_cities), sorted(failed_cities)))
    else:
        print("所有城市处理完成，无边界失败城市。")

    print("\n输出结构汇总：")
    for city_name in PILOT_CITIES:
        if city_name in failed_cities:
            print("\n  {}/ → [边界失败，已跳过]".format(city_name))
            continue
        print("\n  {}/".format(city_name))
        static_dir = OUT / city_name / "static"
        if static_dir.exists():
            statics = [t.name for t in sorted(static_dir.glob("*.tif"))]
            print("    static/ → {}".format(statics))
        for year in TIME_POINTS:
            city_dir = OUT / city_name / str(year)
            tifs = [t.name for t in sorted(city_dir.glob("*.tif"))]
            print("    {}/   → {}".format(year, tifs if tifs else "空（边界失败）"))

    return failed_cities


if __name__ == "__main__":
    main()