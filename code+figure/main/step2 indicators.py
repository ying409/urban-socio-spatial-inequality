

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import geopandas as gpd
import rasterio
from shapely.geometry import Point

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────
OUT          = Path(r"F:\output")
TIME_POINTS  = [2000, 2005, 2010, 2015, 2020]
SLOPE_THRESH = 25.0
HYDRO_THRESH = 0.5
SOB_FACTOR   = 1.5
BASE_PAIRS   = 500
MIN_PAIRS    = 100
MAX_PAIRS    = 2000
REF_PIXELS   = 50
RANDOM_SEED  = 42


# ─────────────────────────────────────────────────────────
# 工具
# ─────────────────────────────────────────────────────────

def _log(msg: str, indent: int = 0) -> None:
    print("  " * indent + msg)

def _prog(step: str, done: bool = False) -> None:
    end = "\n" if done else ""
    sys.stdout.write(f"\r  {step}{end}")
    sys.stdout.flush()


def _horn_slope(dem: np.ndarray, res: float) -> np.ndarray:
    """Horn (1981) 坡度（度）。与原版逻辑完全一致。"""
    res_m = res * 111_111.0 if res < 1.0 else res
    d = np.nan_to_num(dem, nan=0.0)
    dz_dx = (np.roll(d, -1, axis=1) - np.roll(d, 1, axis=1)) / (2 * res_m)
    dz_dy = (np.roll(d, -1, axis=0) - np.roll(d, 1, axis=0)) / (2 * res_m)
    dz_dx[:, 0] = dz_dx[:, -1] = 0
    dz_dy[0, :] = dz_dy[-1, :] = 0
    slope = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))
    slope[~np.isfinite(dem)] = np.nan
    return slope.astype(np.float32)


# ─────────────────────────────────────────────────────────
# [OPT-1/3] 预计算：一次性读入所有栅格，建立像元归属表
# ─────────────────────────────────────────────────────────

def _load_rasters(city_dir: Path):

    hydro_path = city_dir / "hydro_100m.tif"
    dem_path   = city_dir / "dem_100m.tif"
    pop_path   = city_dir / "population_100m.tif"

    if not hydro_path.exists() or not dem_path.exists():
        _log("缺少 hydro 或 dem，SOB/非凸性填 NaN", 2)
        return None

    with rasterio.open(hydro_path) as src:
        hydro = src.read(1).astype("float32")
        nd = src.nodata
        if nd is not None:
            hydro[hydro == float(nd)] = np.nan
        tf  = src.transform
        crs = src.crs
        res = abs(tf.a)
        H, W = src.height, src.width

    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype("float32")
        nd  = src.nodata
        if nd is not None:
            dem[dem == float(nd)] = np.nan
        dem[~np.isfinite(dem)] = np.nan

    # 统一尺寸
    H = min(H, dem.shape[0]); W = min(W, dem.shape[1])
    hydro = hydro[:H, :W]; dem = dem[:H, :W]

    slope    = _horn_slope(dem, res)
    obstacle = (np.isfinite(hydro) & (hydro >= HYDRO_THRESH)) | \
               (np.isfinite(slope) & (slope >= SLOPE_THRESH))

    # 像元中心坐标（全图，向量化）
    col_idx = np.arange(W, dtype=np.float32)
    row_idx = np.arange(H, dtype=np.float32)
    # px_x[r,c] = 该像元中心的地理 X 坐标
    px_x = (tf.c + col_idx * tf.a + tf.a * 0.5).reshape(1, W).repeat(H, axis=0)
    px_y = (tf.f + row_idx * tf.e + tf.e * 0.5).reshape(H, 1).repeat(W, axis=1)

    # 人口
    pop_arr = None
    if pop_path.exists():
        with rasterio.open(pop_path) as src:
            p = src.read(1).astype("float32")
            nd = src.nodata
            if nd is not None:
                p[p == float(nd)] = np.nan
            p[~np.isfinite(p)] = 0.0
            pop_arr = p[:H, :W]

    return {
        "obstacle": obstacle,   # bool (H, W)
        "px_x":     px_x,       # float32 (H, W)
        "px_y":     px_y,       # float32 (H, W)
        "pop":      pop_arr,    # float32 (H, W) or None
        "tf": tf, "crs": crs,
        "res": res, "H": H, "W": W,
    }


def _build_pixel_index(miu: gpd.GeoDataFrame, raster: dict) -> dict:

    from rasterio.features import rasterize as rio_rasterize

    tf  = raster["tf"]
    H   = raster["H"]
    W   = raster["W"]
    crs = raster["crs"]

    if str(miu.crs) != str(crs):
        miu_r = miu.to_crs(crs)
    else:
        miu_r = miu

    id_col = np.arange(1, len(miu_r) + 1, dtype=np.int32)
    shapes = [
        (geom, int(uid))
        for geom, uid in zip(miu_r.geometry, id_col)
        if geom is not None and not geom.is_empty
    ]
    id_grid = rio_rasterize(
        shapes,
        out_shape=(H, W),
        transform=tf,
        fill=0,
        dtype=np.int32,
        all_touched=False,
    )

    pixel_map: dict[int, tuple] = {}
    for uid in range(1, len(miu_r) + 1):
        rs, cs = np.where(id_grid == uid)
        pixel_map[uid] = (rs.astype(np.int32), cs.astype(np.int32))

    return pixel_map   # key 与 id_col 对应（即 miu.iloc[key-1]）


def _pop_centroid_fast(
    rows: np.ndarray,
    cols: np.ndarray,
    raster: dict,
) -> tuple[float, float]:

    xs = raster["px_x"][rows, cols]
    ys = raster["px_y"][rows, cols]

    if raster["pop"] is not None:
        w = raster["pop"][rows, cols]
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        total = w.sum()
        if total > 0:
            return float(np.average(xs, weights=w)), float(np.average(ys, weights=w))

    return float(xs.mean()), float(ys.mean())


# ─────────────────────────────────────────────────────────
# [OPT-1] SOB（纯数组，像元圆 + 数组查表）
# ─────────────────────────────────────────────────────────

def _compute_sob_fast(
    rows: np.ndarray,
    cols: np.ndarray,
    cx: float,
    cy: float,
    area_m2: float,
    raster: dict,
) -> tuple[float, float]:

    r_m = float(np.sqrt(SOB_FACTOR * area_m2 / np.pi))
    res  = raster["res"]
    res_m = res * 111_111.0 if res < 1.0 else res

    # 缓冲半径换算为像元数（向上取整 +1 保证不遗漏）
    r_pix = int(np.ceil(r_m / res_m)) + 1

    # 重心的像元行列
    tf = raster["tf"]
    cr = int((cy - tf.f) / tf.e)
    cc = int((cx - tf.c) / tf.a)

    H = raster["H"]; W = raster["W"]

    # 候选像元范围（bbox 裁剪到图幅内）
    r0 = max(0, cr - r_pix); r1 = min(H, cr + r_pix + 1)
    c0 = max(0, cc - r_pix); c1 = min(W, cc + r_pix + 1)

    if r0 >= r1 or c0 >= c1:
        return np.nan, r_m

    # 候选像元的地理坐标
    sub_x = raster["px_x"][r0:r1, c0:c1]
    sub_y = raster["px_y"][r0:r1, c0:c1]

    # 欧式距离（地理度时近似，等积 CRS 时精确）
    # 地理坐标下用度距离 * 111111 近似米距离
    if res < 1.0:
        dx = (sub_x - cx) * 111_111.0 * np.cos(np.radians(cy))
        dy = (sub_y - cy) * 111_111.0
    else:
        dx = sub_x - cx
        dy = sub_y - cy

    dist = np.sqrt(dx**2 + dy**2)
    in_circle = dist <= r_m

    n_total = int(in_circle.sum())
    if n_total == 0:
        return np.nan, r_m

    obs_sub  = raster["obstacle"][r0:r1, c0:c1]
    n_obs    = int(obs_sub[in_circle].sum())
    return n_obs / n_total, r_m


# ─────────────────────────────────────────────────────────
# [OPT-2] 非凸性（完全向量化，无 Python 循环）
# ─────────────────────────────────────────────────────────

def _compute_nonconvexity_fast(
    rows: np.ndarray,
    cols: np.ndarray,
    raster: dict,
    rng: np.random.Generator,
    n_sample_pts: int = 20,
) -> tuple[float, int, int]:

    N_pix = len(rows)
    if N_pix < 2:
        return np.nan, 0, 0

    # 自适应点对数
    n_pairs = int(BASE_PAIRS * np.sqrt(max(N_pix, 1) / REF_PIXELS))
    n_pairs = int(np.clip(n_pairs, MIN_PAIRS, MAX_PAIRS))

   
    actual = min(n_pairs, N_pix // 2)
    if actual < 1:
        return np.nan, 0, 0

    idx_a = rng.integers(0, N_pix, size=actual)
    idx_b = rng.integers(0, N_pix, size=actual)
    # 避免 a==b
    same = idx_a == idx_b
    if same.any():
        idx_b[same] = (idx_b[same] + 1) % N_pix

    tf = raster["tf"]
    px_x = raster["px_x"]
    px_y = raster["px_y"]
    H    = raster["H"]
    W    = raster["W"]

    # 端点地理坐标 (actual,)
    ax = px_x[rows[idx_a], cols[idx_a]]
    ay = px_y[rows[idx_a], cols[idx_a]]
    bx = px_x[rows[idx_b], cols[idx_b]]
    by = px_y[rows[idx_b], cols[idx_b]]

    # 沿线插值坐标 (actual, n_sample_pts)
    t  = np.linspace(0.0, 1.0, n_sample_pts, dtype=np.float32)
    # 广播：(actual,1) × (1,n_sample_pts)
    sx = ax[:, None] + t[None, :] * (bx - ax)[:, None]   # (actual, n_sample_pts)
    sy = ay[:, None] + t[None, :] * (by - ay)[:, None]

    # 地理坐标 → 栅格行列（向量化取整）
    s_col = ((sx - tf.c) / tf.a).astype(np.int32)
    s_row = ((sy - tf.f) / tf.e).astype(np.int32)

    # 裁剪到合法范围
    s_col = np.clip(s_col, 0, W - 1)
    s_row = np.clip(s_row, 0, H - 1)

    # 数组索引查障碍值 (actual, n_sample_pts)
    obs_vals = raster["obstacle"][s_row, s_col]   # bool array

    # 每对点对：沿线任意点为障碍 → blocked
    blocked_per_pair = obs_vals.any(axis=1)        # (actual,)
    n_blocked = int(blocked_per_pair.sum())

    ratio = n_blocked / actual if actual > 0 else np.nan
    return ratio, actual, n_blocked


# ─────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────

def process_city_year(region: str, year: int, out_root: Path) -> bool:
    city_dir = out_root / region / str(year)
    miu_gpkg = city_dir / "miu" / "miu_units.gpkg"

    if not miu_gpkg.exists():
        _log(f"[{region} {year}] MIU 文件不存在，跳过")
        return False

    out_gpkg = city_dir / "miu" / "miu_indicators.gpkg"
    t0 = time.time()
    _log(f"\n[{region}  {year}]")

    # 1. 读取 MIU
    _prog("读取 MIU 单元...")
    miu: gpd.GeoDataFrame = gpd.read_file(miu_gpkg)
    N = len(miu)
    _prog(f"读取完成，{N} 个单元", done=True)

    # 2. 一次性读入所有栅格（[OPT-1/3] 核心：消除后续所有 I/O）
    _prog("读入障碍/人口栅格（全图一次性）...")
    raster = _load_rasters(city_dir)
    if raster is not None:
        _prog(f"栅格读入完成  shape={raster['H']}×{raster['W']}", done=True)

        # 3. 建立像元归属表（[OPT-2] 核心：MIU → 像元集合）
        _prog("建立像元归属表（栅格化 MIU）...")
        pixel_map = _build_pixel_index(miu, raster)
        _prog(f"归属表完成，{len(pixel_map)} 个有效单元", done=True)

        # 4. 计算单元面积（等积投影）
        is_geo = miu.crs and miu.crs.is_geographic
        if is_geo:
            areas_m2 = miu.to_crs("EPSG:6933").geometry.area.values
        else:
            areas_m2 = miu.geometry.area.values

        rng = np.random.default_rng(RANDOM_SEED)
        sob_vals     = np.full(N, np.nan)
        nonconv_vals = np.full(N, np.nan)
        buf_r_vals   = np.full(N, np.nan)
        n_pairs_vals = np.zeros(N, dtype=int)
        blocked_vals = np.zeros(N, dtype=int)

        # 5. 逐单元（纯数组操作，无 I/O，无 shapely）
        t_loop = time.time()
        for i in range(N):
            if i % max(1, N // 20) == 0:
                elapsed = time.time() - t_loop
                eta = elapsed / max(i, 1) * (N - i)
                sys.stdout.write(
                    f"\r  [{i+1:4d}/{N}] 计算指标  "
                    f"已用 {elapsed:.0f}s  预计剩余 {eta:.0f}s  "
                )
                sys.stdout.flush()

            uid  = i + 1   # pixel_map 从 1 开始
            pmap = pixel_map.get(uid)

            if pmap is None or len(pmap[0]) == 0:
                continue   # 该单元无像元（非常小，被裁剪掉）

            rows_i, cols_i = pmap

            # 人口加权重心
            cx, cy = _pop_centroid_fast(rows_i, cols_i, raster)

            # SOB
            sob, r_m = _compute_sob_fast(
                rows_i, cols_i, cx, cy, areas_m2[i], raster
            )
            sob_vals[i]   = sob
            buf_r_vals[i] = r_m

            # 非凸性
            nc, npairs, nblocked = _compute_nonconvexity_fast(
                rows_i, cols_i, raster, rng
            )
            nonconv_vals[i] = nc
            n_pairs_vals[i] = npairs
            blocked_vals[i] = nblocked

        sys.stdout.write(f"\r  指标计算完成  {time.time()-t_loop:.1f}s\n")
        sys.stdout.flush()

        miu["sob"]               = sob_vals
        miu["nonconvexity"]      = nonconv_vals
        miu["sob_buffer_r"]      = buf_r_vals
        miu["nonconvex_n_pairs"] = n_pairs_vals
        miu["nonconvex_blocked"] = blocked_vals

    else:
        miu["sob"]               = np.nan
        miu["nonconvexity"]      = np.nan
        miu["sob_buffer_r"]      = np.nan
        miu["nonconvex_n_pairs"] = 0
        miu["nonconvex_blocked"] = 0

    # 6. 确认属性字段存在
    for col in ["bldg_h", "built_s", "pop", "airspace_h", "airspace_vol"]:
        if col not in miu.columns:
            miu[col] = np.nan

    miu["region"] = region
    miu["year"]   = year

    # 7. 保存
    _prog("保存指标文件...")
    miu.to_file(out_gpkg, driver="GPKG")
    _prog(f"已保存 → {out_gpkg}  总耗时 {time.time()-t0:.1f}s", done=True)

    # 快速统计
    for col in ["sob", "nonconvexity", "bldg_h", "built_s", "pop", "airspace_h"]:
        if col in miu.columns:
            vals = miu[col].dropna()
            if len(vals) > 0:
                _log(
                    f"  {col:15s}  mean={vals.mean():.3f}  "
                    f"min={vals.min():.3f}  max={vals.max():.3f}",
                    1
                )
    return True


def process_city(region: str, out_root: Path = OUT) -> None:
    for year in TIME_POINTS:
        process_city_year(region, year, out_root)


# ─────────────────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────────────────

def main():
    regions = sorted([
        p.name for p in OUT.iterdir()
        if p.is_dir()
        and (p / str(TIME_POINTS[0]) / "miu" / "miu_units.gpkg").exists()
    ])
    if not regions:
        _log("未找到任何 MIU 输出目录，请先运行 step1_dec_miu.py")
        return

    print("=" * 65)
    print("MIU 指标计算  step2_indicators.py  v2（向量化优化版）")
    print("=" * 65)
    print(f"城市：{regions}")
    print(f"年份：{TIME_POINTS}")
    print(f"SLOPE_THRESH={SLOPE_THRESH}°  SOB_FACTOR={SOB_FACTOR}")
    print(f"BASE_PAIRS={BASE_PAIRS}  MIN={MIN_PAIRS}  MAX={MAX_PAIRS}\n")

    t_all = time.time()
    for region in regions:
        process_city(region, OUT)

    print(f"\n全部完成  总耗时 {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()