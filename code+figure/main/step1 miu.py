

from __future__ import annotations

import gc
import sys
import time
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box as sbox
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import IncrementalPCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import (
    uniform_filter, binary_dilation, binary_opening, sobel, gaussian_filter
)
import pandas as pd

warnings.filterwarnings("ignore")


# ================================================================
# CONFIG
# ================================================================
OUT         = Path(r"F:\output")
GLOBAL_DIR  = OUT / "global"
TIME_POINTS = [2000, 2005, 2010, 2015, 2020]
REGIONS     = ["Hong_Kong", "Beijing", "New_York", "Lagos"]

# 栅格图层定义
LAYER_DEFS = [
    ("built_s_100m.tif",         "built_s", True),
    ("built_v_100m.tif",         "built_v", True),
    ("building_height_100m.tif", "bldg_h",  True),
    ("population_100m.tif",      "pop",     True),
    ("hydro_100m.tif",           "hydro",   False),
    ("dem_100m.tif",             "dem",     False),
    ("ntl_100m.tif",             "ntl",     False),
]
FEATURE_COLS = [col for _, col, _ in LAYER_DEFS]

DERIVED_COLS = [
    "intensity_ratio",
    "pop_density",
    "ntl_ratio",
    "slope",
    "built_s_mean3",
    "built_s_std3",
    "bldg_h_mean3",
    "bldg_h_std3",
    "built_s_mean5",
    "ntl_mean5",
    "built_s_mean11",
    "ntl_mean11",
]
ALL_FEATURE_COLS = FEATURE_COLS + DERIVED_COLS   # 19 维

# memmap 文件路径（存在 global 目录，约 18-20 GB）
MMAP_PATH      = GLOBAL_DIR / "all_feat.mmap"
MMAP_META_PATH = GLOBAL_DIR / "all_feat_meta.pkl"

# 梯度边缘掩膜参数
EDGE_SIGMA        = 1.0
EDGE_THRESHOLD_P  = 82
EDGE_LAYERS       = ["built_s", "bldg_h", "ntl"]

# 形态学预平滑参数
MORPH_OPEN_SIZE   = 3

# 其他参数
PCA_N_COMPONENTS    = 8
K_RANGE             = list(range(5, 21))
SILHOUETTE_PER_CITY = 5_000
RARE_TYPE_THRESHOLD = 3
KM_N_INIT           = 10
KM_MAX_ITER         = 300
MIN_UNIT_AREA_KM2   = 0.05
MIN_PIXELS_FLOOR    = 6
FORCE_RERUN         = False

# [OPT-3] batch 大小按阶段分别调优（原统一 200_000）
BATCH_SCALER = 500_000   # Scaler partial_fit：纯统计累积，大 batch 无风险
BATCH_PCA    = 300_000   # IncrementalPCA：内部做 SVD，适中
BATCH_KM     = 500_000   # KMeans partial_fit：矩阵乘法，越大越快

# [OPT-4] KMeans mini-batch 大小：8192 → 32768，收敛更快
KM_BATCH = 32768

# [OPT-1] GC 频率：每处理 N 个城市触发一次完整 GC
GC_EVERY_N = 5

# [OPT-5] 预扫描线程数
PRESCAN_WORKERS = 8


# ================================================================
# 工具
# ================================================================

def _log(msg: str, indent: int = 0) -> None:
    print("  " * indent + msg)

def _prog(msg: str, done: bool = False) -> None:
    end = "\n" if done else ""
    sys.stdout.write(f"\r  {msg}{end}")
    sys.stdout.flush()

def _pixel_area_km2(transform, crs) -> float:
    res   = abs(transform.a)
    res_m = res * 111_111.0 if (crs and crs.is_geographic) else res
    return (res_m ** 2) / 1e6

def _city_dir(region: str, year: int) -> Path:

    return OUT / region / str(year)


_city_dir_func = _city_dir  # 默认指向原始实现，pipeline 可替换


# ================================================================
# 梯度边缘掩膜
# ================================================================

def build_edge_mask(
    bands: dict,
    threshold_pct: float = EDGE_THRESHOLD_P,
    sigma: float = EDGE_SIGMA,
    layers: list = EDGE_LAYERS,
) -> np.ndarray:
    edge_sum = np.zeros(next(iter(bands.values())).shape, dtype=np.float32)

    for col in layers:
        arr = bands.get(col)
        if arr is None:
            continue
        valid = np.isfinite(arr)
        if not valid.any():
            continue

        filled   = np.where(valid, arr, 0.0)
        smoothed = gaussian_filter(filled.astype(np.float64), sigma=sigma)

        gx  = sobel(smoothed, axis=1)
        gy  = sobel(smoothed, axis=0)
        mag = np.sqrt(gx**2 + gy**2).astype(np.float32)

        vmax = mag.max()
        if vmax > 0:
            mag /= vmax
        edge_sum += mag

    valid_mask  = np.isfinite(bands.get("built_s", edge_sum))
    finite_vals = edge_sum[valid_mask]
    if len(finite_vals) == 0:
        return np.zeros(edge_sum.shape, dtype=bool)

    thresh = np.percentile(finite_vals, threshold_pct)
    edge   = edge_sum > thresh

    _log(f"梯度边缘掩膜：{int(edge.sum())} 像元为边界 "
         f"（{edge.sum()/edge.size*100:.1f}%，阈值百分位={threshold_pct}）", 3)
    return edge


# ================================================================
# 特征工程
# ================================================================

def _safe_ratio(a, b, eps=1e-3):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(b) & (b > eps), a / b,
                        np.nan).astype(np.float32)

def _slope_from_dem(dem: np.ndarray, res_m: float) -> np.ndarray:
    dem_f = np.where(np.isfinite(dem), dem, 0.0)
    dx    = sobel(dem_f, axis=1) / (8.0 * res_m)
    dy    = sobel(dem_f, axis=0) / (8.0 * res_m)
    sl    = np.degrees(np.arctan(np.sqrt(dx**2 + dy**2)))
    sl[~np.isfinite(dem)] = np.nan
    return sl.astype(np.float32)

def _neighbor_stats(arr: np.ndarray, size: int = 3):
    valid  = np.isfinite(arr)
    filled = np.where(valid, arr, 0.0)
    mean_a = uniform_filter(filled,    size=size, mode="reflect").astype(np.float32)
    std_a  = np.sqrt(np.maximum(
        uniform_filter(filled**2, size=size, mode="reflect") - mean_a**2, 0
    )).astype(np.float32)
    mean_a[~valid] = np.nan
    std_a[~valid]  = np.nan
    return mean_a, std_a

def compute_derived_features(bands: dict, transform, crs) -> dict:
    res   = abs(transform.a)
    res_m = res * 111_111.0 if (crs and crs.is_geographic) else res
    d = {}

    d["intensity_ratio"] = _safe_ratio(bands["built_v"], bands["built_s"])
    d["pop_density"]     = _safe_ratio(bands["pop"],     bands["built_s"])
    d["ntl_ratio"]       = _safe_ratio(bands["ntl"],     bands["built_s"])

    d["slope"] = (
        _slope_from_dem(bands["dem"], res_m)
        if np.isfinite(bands["dem"]).any()
        else np.full_like(bands["dem"], np.nan)
    )

    d["built_s_mean3"], d["built_s_std3"] = _neighbor_stats(bands["built_s"], 3)
    d["bldg_h_mean3"],  d["bldg_h_std3"]  = _neighbor_stats(bands["bldg_h"],  3)
    d["built_s_mean5"], _ = _neighbor_stats(bands["built_s"], 5)
    d["ntl_mean5"],     _ = _neighbor_stats(bands["ntl"],     5)
    d["built_s_mean11"], _ = _neighbor_stats(bands["built_s"], 11)
    d["ntl_mean11"],     _ = _neighbor_stats(bands["ntl"],     11)

    return d


# ================================================================
# Stage 1：读取特征（原函数，未修改）
# ================================================================

def read_features(city_dir: Path) -> Optional[dict]:
    ref_path = city_dir / "built_s_100m.tif"
    if not ref_path.exists():
        return None

    with rasterio.open(ref_path) as src:
        tf  = src.transform
        crs = src.crs
        H, W = src.height, src.width
        ref_meta = src.meta.copy()  # ← 新增：保存参考元数据

    bands: dict[str, np.ndarray] = {}
    for fname, col, required in LAYER_DEFS:
        path = city_dir / fname
        if not path.exists():
            if required:
                return None
            bands[col] = np.full((H, W), np.nan, dtype="float32")
            continue
        with rasterio.open(path) as src:
            arr = src.read(1).astype("float32")
            nd  = src.nodata
            if nd is not None:
                arr[arr == float(nd)] = np.nan
            arr[~np.isfinite(arr)] = np.nan

            # ← 新增：如果形状不一致，reproject 对齐到参考栅格
            if arr.shape != (H, W):
                from rasterio.warp import reproject, Resampling
                aligned = np.full((H, W), np.nan, dtype="float32")
                reproject(
                    source=arr,
                    destination=aligned,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=tf,
                    dst_crs=crs,
                    resampling=Resampling.bilinear,
                    src_nodata=np.nan,
                    dst_nodata=np.nan,
                )
                arr = aligned

        bands[col] = arr

    valid = np.isfinite(bands["built_s"])
    if int(valid.sum()) < 20:
        return None

    derived  = compute_derived_features(bands, tf, crs)
    r_idx, c_idx = np.where(valid)

    feat_cols = []
    for col in FEATURE_COLS:
        feat_cols.append(np.nan_to_num(bands[col][valid], nan=0.0).astype(np.float32))
    for col in DERIVED_COLS:
        feat_cols.append(np.nan_to_num(derived[col][valid], nan=0.0).astype(np.float32))

    del derived
    for col in list(bands.keys()):
        if col not in EDGE_LAYERS:
            del bands[col]

    feat = np.column_stack(feat_cols).astype(np.float32)
    del feat_cols

    return {
        "rows": r_idx.astype(np.int32),
        "cols": c_idx.astype(np.int32),
        "feat": feat,
        "bands": bands,
        "transform": tf,
        "crs": crs,
        "H": H, "W": W,
        "pixel_km2": _pixel_area_km2(tf, crs),
    }


# ================================================================
# [OPT-6] 轻量波段读取
# ================================================================

def _read_edge_bands(city_dir: Path) -> Optional[dict]:
    ref_path = city_dir / "built_s_100m.tif"
    if not ref_path.exists():
        return None

    bands: dict[str, np.ndarray] = {}
    for fname, col, _ in LAYER_DEFS:
        if col not in EDGE_LAYERS:
            continue
        path = city_dir / fname
        if not path.exists():
            continue
        with rasterio.open(path) as src:
            arr = src.read(1).astype("float32")
            nd  = src.nodata
            if nd is not None:
                arr[arr == float(nd)] = np.nan
            arr[~np.isfinite(arr)] = np.nan
        bands[col] = arr

    if not bands:
        return None
    return bands


# ================================================================
# Stage 2-3：Scaler + PCA（原函数，未修改）
# ================================================================

def fit_global_scaler_pca(all_feat: np.ndarray):
    _prog("fit StandardScaler...")
    scaler = StandardScaler()
    batch  = 100_000
    for i in range(0, len(all_feat), batch):
        scaler.partial_fit(all_feat[i:i+batch])
    _prog("StandardScaler 完成", done=True)

    _prog("fit IncrementalPCA...")
    pca = IncrementalPCA(n_components=PCA_N_COMPONENTS)
    for i in range(0, len(all_feat), batch):
        pca.partial_fit(scaler.transform(all_feat[i:i+batch]))
    vr = pca.explained_variance_ratio_
    _prog(f"PCA 完成  解释方差={vr.sum():.3f}  各维={[f'{v:.3f}' for v in vr]}",
          done=True)
    return scaler, pca

def transform_features(feat: np.ndarray, scaler, pca) -> np.ndarray:
    batch = 100_000
    parts = []
    for i in range(0, len(feat), batch):
        parts.append(pca.transform(scaler.transform(feat[i:i+batch])))
    return np.vstack(parts).astype(np.float32)


# ================================================================
# Stage 4：K 搜索（原函数，未修改）
# ================================================================

def _stratified_sample(all_data, all_pca, per_city):
    rng = np.random.default_rng(42)
    offset, idx_list = 0, []
    for region in REGIONS:
        for year in TIME_POINTS:
            key = (region, year)
            if key not in all_data:
                continue
            N      = len(all_data[key]["rows"])
            chosen = rng.choice(N, min(per_city, N), replace=False) + offset
            idx_list.append(chosen)
            offset += N
    return all_pca[np.concatenate(idx_list)]

def search_best_k(all_data, all_pca, k_range) -> int:
    sample = _stratified_sample(all_data, all_pca, SILHOUETTE_PER_CITY)
    _log(f"K 搜索：{k_range[0]}~{k_range[-1]}，采样 {len(sample):,} 像元")
    results = []
    for k in k_range:
        t0 = time.time()
        km = MiniBatchKMeans(n_clusters=k, random_state=42,
                             n_init=3, batch_size=KM_BATCH, max_iter=100)
        sc = silhouette_score(sample, km.fit_predict(sample),
                              sample_size=min(10_000, len(sample)))
        _log(f"  K={k:2d}  轮廓系数={sc:.4f}  ({time.time()-t0:.1f}s)", 1)
        results.append({"k": k, "silhouette": sc})
    df     = pd.DataFrame(results)
    best_k = int(df.loc[df["silhouette"].idxmax(), "k"])
    _log(f"最优 K = {best_k}")
    df.to_csv(GLOBAL_DIR / "k_search.csv", index=False)
    return best_k

def _search_best_k_from_sample(sample: np.ndarray, k_range: list) -> int:
    _log(f"K 搜索：{k_range[0]}~{k_range[-1]}，采样 {len(sample):,} 像元")
    results = []
    for k in k_range:
        t0 = time.time()
        km = MiniBatchKMeans(n_clusters=k, random_state=42,
                             n_init=3, batch_size=KM_BATCH, max_iter=100)
        sc = silhouette_score(sample, km.fit_predict(sample),
                              sample_size=min(10_000, len(sample)))
        _log(f"  K={k:2d}  轮廓系数={sc:.4f}  ({time.time()-t0:.1f}s)", 1)
        results.append({"k": k, "silhouette": sc})
    df     = pd.DataFrame(results)
    best_k = int(df.loc[df["silhouette"].idxmax(), "k"])
    _log(f"最优 K = {best_k}")
    df.to_csv(GLOBAL_DIR / "k_search.csv", index=False)
    return best_k


# ================================================================
# Stage 5：KMeans（原函数，未修改）
# ================================================================

def fit_global_kmeans(all_pca: np.ndarray, k: int) -> MiniBatchKMeans:
    _prog(f"MiniBatchKMeans（K={k}）...")
    t0 = time.time()
    km = MiniBatchKMeans(n_clusters=k, random_state=42,
                         n_init=KM_N_INIT, batch_size=KM_BATCH,
                         max_iter=KM_MAX_ITER, verbose=0)
    km.fit(all_pca)
    _prog(f"完成  {time.time()-t0:.1f}s  inertia={km.inertia_:.2e}", done=True)
    return km


# ================================================================
# Stage 6a
# ================================================================

def merge_rare_types(cluster_labels: np.ndarray,
                     pca_feat: np.ndarray,
                     km: MiniBatchKMeans,
                     threshold: int = RARE_TYPE_THRESHOLD) -> np.ndarray:
    labels  = cluster_labels.copy()
    centers = km.cluster_centers_

    for _ in range(20):
        uniq, cnts = np.unique(labels, return_counts=True)
        rare_mask   = cnts < threshold
        normal_mask = ~rare_mask
        rare   = uniq[rare_mask]
        normal = uniq[normal_mask]

        if len(rare) == 0 or len(normal) == 0:
            break

        rare_centers   = centers[rare]
        normal_centers = centers[normal]
        dists    = np.linalg.norm(
            rare_centers[:, None, :] - normal_centers[None, :, :], axis=2
        )
        best_idx = np.argmin(dists, axis=1)
        best_map = dict(zip(rare.tolist(), normal[best_idx].tolist()))

        conditions = [labels == r for r in rare]
        choices    = [best_map[r]  for r in rare]
        if conditions:
            labels = np.select(conditions, choices, default=labels).astype(np.int32)

    return labels


# ================================================================
# Stage 6b
# ================================================================

def smooth_cluster_map(rows: np.ndarray, cols: np.ndarray,
                       cluster_labels: np.ndarray,
                       H: int, W: int,
                       open_size: int = MORPH_OPEN_SIZE) -> np.ndarray:
    struct = np.ones((open_size, open_size), dtype=bool)
    grid   = np.full((H, W), -1, dtype=np.int32)
    grid[rows, cols] = cluster_labels

    result = cluster_labels.copy()
    for cls in np.unique(cluster_labels):
        mask   = grid == cls
        opened = binary_opening(mask, structure=struct)
        removed = mask & ~opened
        if removed.any():
            r_rm, c_rm = np.where(removed)
            rev = np.full((H, W), -1, dtype=np.int32)
            rev[rows, cols] = np.arange(len(rows), dtype=np.int32)
            px_idx  = rev[r_rm, c_rm]
            valid_px = px_idx[px_idx >= 0]
            if len(valid_px) > 0:
                result[valid_px] = -1

    neg_mask = result == -1
    if neg_mask.any():
        neg_pos = np.where(neg_mask)[0]
        neg_r   = rows[neg_pos]
        neg_c   = cols[neg_pos]
        label_grid = np.full((H, W), -1, dtype=np.int32)
        label_grid[rows, cols] = result

        for i, (pr, pc) in enumerate(zip(neg_r.tolist(), neg_c.tolist())):
            nbr_labels = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr2 = pr + dr; nc2 = pc + dc
                    if 0 <= nr2 < H and 0 <= nc2 < W:
                        lbl = label_grid[nr2, nc2]
                        if lbl >= 0:
                            nbr_labels.append(lbl)
            if nbr_labels:
                vals, cnts2 = np.unique(nbr_labels, return_counts=True)
                result[neg_pos[i]] = int(vals[np.argmax(cnts2)])
            else:
                result[neg_pos[i]] = cluster_labels[neg_pos[i]]

    n_changed = int((result != cluster_labels).sum())
    if n_changed > 0:
        _log(f"形态学预平滑：重分配 {n_changed} 个噪声像元", 3)
    return result


def build_adjacency_coo(rows: np.ndarray, cols: np.ndarray):
    N     = len(rows)
    r_max = int(rows.max()) + 2
    c_max = int(cols.max()) + 2
    grid  = np.full((r_max, c_max), -1, dtype=np.int32)
    grid[rows, cols] = np.arange(N, dtype=np.int32)
    src_list, dst_list = [], []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr = np.clip(rows + dr, 0, r_max - 1)
            nc = np.clip(cols + dc, 0, c_max - 1)
            nb = grid[nr, nc]
            ok = nb >= 0
            i_ = np.where(ok)[0].astype(np.int32)
            j_ = nb[ok]; up = i_ < j_
            src_list.append(i_[up]); dst_list.append(j_[up])
    if not src_list:
        return np.array([], np.int32), np.array([], np.int32)
    return np.concatenate(src_list), np.concatenate(dst_list)


def spatial_connect_labels(
    rows: np.ndarray,
    cols: np.ndarray,
    cluster_labels: np.ndarray,
    edge_mask: Optional[np.ndarray] = None,
    floor: int = MIN_PIXELS_FLOOR,
) -> np.ndarray:
    N     = len(rows)
    r_max = int(rows.max()) + 2
    c_max = int(cols.max()) + 2
    grid  = np.full((r_max, c_max), -1, dtype=np.int32)
    grid[rows, cols] = np.arange(N, dtype=np.int32)

    src_list, dst_list = [], []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr = np.clip(rows + dr, 0, r_max - 1)
            nc = np.clip(cols + dc, 0, c_max - 1)
            nb = grid[nr, nc]
            ok = (nb >= 0) & (cluster_labels[nb] == cluster_labels)

            if edge_mask is not None:
                ok = ok & ~edge_mask[
                    np.clip(rows + dr, 0, edge_mask.shape[0] - 1),
                    np.clip(cols + dc, 0, edge_mask.shape[1] - 1),
                ]

            i_ = np.where(ok)[0].astype(np.int32)
            j_ = nb[ok]; up = i_ < j_
            src_list.append(i_[up]); dst_list.append(j_[up])

    if not src_list:
        return np.arange(N, dtype=np.int32)

    src  = np.concatenate(src_list)
    dst  = np.concatenate(dst_list)
    data = np.ones(len(src) * 2, dtype=np.int8)
    g    = csr_matrix(
        (data, (np.concatenate([src, dst]), np.concatenate([dst, src]))),
        shape=(N, N)
    )
    n_comp, comp_labels = connected_components(g, directed=False)
    edge_info = "（梯度边缘约束）" if edge_mask is not None else "（无约束）"
    _log(f"连通分量{edge_info}：{n_comp} 个", 3)

    src_all, dst_all = build_adjacency_coo(rows, cols)
    if len(src_all) == 0:
        return comp_labels.astype(np.int32)

    g_all = csr_matrix(
        (np.ones(len(src_all) * 2, dtype=np.int8),
         (np.concatenate([src_all, dst_all]),
          np.concatenate([dst_all, src_all]))),
        shape=(N, N)
    )
    labels = comp_labels.copy()
    for _ in range(200):
        uniq2, cnts2 = np.unique(labels, return_counts=True)
        small = uniq2[cnts2 < floor]
        if len(small) == 0:
            break
        size_of = dict(zip(uniq2.tolist(), cnts2.tolist()))
        merged_any = False
        for lb in small[np.argsort(cnts2[cnts2 < floor])].tolist():
            if size_of.get(lb, floor) >= floor:
                continue
            px = np.where(labels == lb)[0]
            _, nb_c = g_all[px, :].nonzero()
            ext = labels[nb_c]; ext = ext[ext != lb]
            if len(ext) == 0:
                continue
            eu   = np.unique(ext)
            best = int(eu[np.argmax([(ext == e).sum() for e in eu])])
            labels[labels == lb] = best
            size_of[best] = size_of.get(best, 0) + size_of.pop(lb, 0)
            merged_any = True
        if not merged_any:
            break

    _, labels = np.unique(labels, return_inverse=True)
    return labels.astype(np.int32)


# ================================================================
# Stage 6c：Dissolve → MIU（原函数，未修改）
# ================================================================

def dissolve_to_miu(rows, cols, feat_raw, cluster_labels,
                    spatial_labels, transform, crs, pixel_km2):
    uniq = np.unique(spatial_labels)
    K    = len(uniq)
    lu   = {lb: i for i, lb in enumerate(uniq.tolist())}
    idx  = np.array([lu[lb] for lb in spatial_labels.tolist()], np.int32)

    attr_means = np.zeros((K, feat_raw.shape[1]), np.float32)
    counts     = np.zeros(K, np.int64)
    np.add.at(attr_means, idx, feat_raw)
    np.add.at(counts,     idx, 1)
    attr_means /= np.maximum(counts[:, None], 1)

    cluster_mode = np.zeros(K, np.int32)
    for i, lb in enumerate(uniq):
        mask = spatial_labels == lb
        v, c = np.unique(cluster_labels[mask], return_counts=True)
        cluster_mode[i] = int(v[np.argmax(c)])

    res = abs(transform.a)
    xs  = transform.c + cols * transform.a
    ys  = transform.f + rows * transform.e
    pixel_geoms = [sbox(x, y + transform.e, x + res, y)
                   for x, y in zip(xs.tolist(), ys.tolist())]

    gdf_px = gpd.GeoDataFrame(
        {"miu_id": spatial_labels, "geometry": pixel_geoms}, crs=crs
    )
    miu = gdf_px.dissolve(by="miu_id").reset_index()

    for j, col in enumerate(ALL_FEATURE_COLS):
        miu[col] = attr_means[:, j]
    miu["n_pixels"]     = counts
    miu["cluster_type"] = cluster_mode
    miu["area_km2"]     = counts * pixel_km2

    if "bldg_h" in miu.columns:
        miu["airspace_h"]   = (120.0 - miu["bldg_h"]).clip(lower=0)
        miu["airspace_vol"] = (
            miu["airspace_h"] * miu["area_km2"]
            * (1 - miu["built_s"].clip(0, 1))
        )

    min_pixels = max(MIN_PIXELS_FLOOR,
                     int(np.ceil(MIN_UNIT_AREA_KM2 / pixel_km2)))
    if (miu["n_pixels"] < min_pixels).any():
        n_small = int((miu["n_pixels"] < min_pixels).sum())
        _log(f"面积后处理：{n_small} 个小单元（<{min_pixels}像元）", 3)
        miu = _merge_small_units(miu, min_pixels, pixel_km2)

    return miu


def _merge_small_units(miu: gpd.GeoDataFrame,
                       min_pixels: int,
                       pixel_km2: float) -> gpd.GeoDataFrame:
    from shapely.strtree import STRtree

    miu = miu.copy().reset_index(drop=True)

    for _round in range(200):
        small_pos = np.where(miu["n_pixels"].values < min_pixels)[0].tolist()
        if not small_pos:
            break

        geoms = miu["geometry"].values.copy()
        tree  = STRtree(geoms)
        small_sorted = sorted(small_pos, key=lambda i: miu.iloc[i]["n_pixels"])
        absorbed: set[int] = set()
        merged_any = False

        for si in small_sorted:
            if si in absorbed:
                continue
            if miu.iloc[si]["n_pixels"] >= min_pixels:
                continue

            geom     = geoms[si]
            raw_locs = list(tree.query(geom))
            cands    = [
                c for c in raw_locs
                if c != si and c not in absorbed
                and (geoms[c].touches(geom) or geoms[c].intersects(geom))
            ]

            if not cands:
                others = [c for c in range(len(geoms))
                          if c != si and c not in absorbed]
                if not others:
                    continue
                dists = [geoms[c].distance(geom) for c in others]
                cands = [others[int(np.argmin(dists))]]

            best_pos = max(cands, key=lambda c: miu.iloc[c]["n_pixels"])

            w_si    = int(miu.iloc[si]["n_pixels"])
            w_bp    = int(miu.iloc[best_pos]["n_pixels"])
            total_w = w_si + w_bp

            for col in ALL_FEATURE_COLS:
                if col in miu.columns:
                    v_si = float(miu.iloc[si][col])
                    v_bp = float(miu.iloc[best_pos][col])
                    miu.at[miu.index[best_pos], col] = (
                        v_si * w_si + v_bp * w_bp
                    ) / (total_w + 1e-9)

            merged_geom = geom.union(geoms[best_pos])
            miu.at[miu.index[best_pos], "geometry"] = merged_geom
            miu.at[miu.index[best_pos], "n_pixels"] = total_w
            miu.at[miu.index[best_pos], "area_km2"] = total_w * pixel_km2
            geoms[best_pos] = merged_geom
            absorbed.add(si)
            merged_any = True

        if not merged_any:
            break

        labels_to_drop = [miu.index[i] for i in sorted(absorbed)]
        miu = miu.drop(index=labels_to_drop).reset_index(drop=True)

    _log(f"小单元合并完成，剩余 {len(miu)} 个单元", 3)
    return miu


# ================================================================
# 主流程  [v4.8.1 修复版]
# ================================================================

def main():
    # [FIX-CITYDIR] 使用模块级 _city_dir_func，支持 pipeline monkey-patch
    global _city_dir_func

    GLOBAL_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print("=" * 65)
    print("MIU 生成 v4.8.1  ——  性能优化版")
    print("=" * 65)
    print(f"城市：{REGIONS}")
    print(f"年份：{TIME_POINTS}")
    print(f"总特征维度：{len(ALL_FEATURE_COLS)}  PCA：{PCA_N_COMPONENTS} 维")
    print(f"memmap 路径：{MMAP_PATH}")
    print(f"[OPT] batch: Scaler={BATCH_SCALER:,}  PCA={BATCH_PCA:,}  KM={BATCH_KM:,}")
    print(f"[OPT] KM_BATCH={KM_BATCH}  GC_EVERY_N={GC_EVERY_N}  PRESCAN_WORKERS={PRESCAN_WORKERS}")
    print()

    scaler_path = GLOBAL_DIR / "scaler.pkl"
    pca_path    = GLOBAL_DIR / "pca.pkl"
    k_csv       = GLOBAL_DIR / "k_search.csv"
    km_path     = GLOBAL_DIR / "kmeans.pkl"

    # ------------------------------------------------------------------
    # [v4.8 OPT-5 + FIX-CITYDIR] Pass 1-a：并行预扫描统计总像元数
    #   使用 _city_dir_func 而非硬编码的 _city_dir，
    #   确保 pipeline.py 的 monkey-patch 能够生效。
    # ------------------------------------------------------------------
    need_mmap = FORCE_RERUN or not MMAP_PATH.exists() or not MMAP_META_PATH.exists()

    if need_mmap:
        _log("=" * 50)
        _log("Pass 1-a：并行预扫描统计总像元数...")
        _log("=" * 50)

        # [FIX-CITYDIR] 捕获当前 _city_dir_func 快照供线程使用
        _cdf = _city_dir_func

        def _prescan_one(args):
            region, year = args
            city_dir = _cdf(region, year)  # [FIX] 使用模块变量而非硬编码函数
            ref = city_dir / "built_s_100m.tif"
            if not ref.exists():
                return (region, year), 0
            try:
                with rasterio.open(ref) as src:
                    arr = src.read(1).astype("float32")
                    nd  = src.nodata
                    if nd is not None:
                        arr[arr == float(nd)] = np.nan
                    n = int(np.isfinite(arr).sum())
                return (region, year), n
            except Exception:
                return (region, year), 0

        pairs = [(r, y) for r in REGIONS for y in TIME_POINTS]
        with ThreadPoolExecutor(max_workers=PRESCAN_WORKERS) as ex:
            prescan_results = list(ex.map(_prescan_one, pairs))

        city_pixel_counts = {k: v for k, v in prescan_results if v >= 20}

        total_pixels = sum(city_pixel_counts.values())
        n_dims       = len(ALL_FEATURE_COLS)
        _log(f"共 {len(city_pixel_counts)} 个城市×年份，"
             f"总像元 {total_pixels:,}，"
             f"memmap 大小 ≈ {total_pixels * n_dims * 4 / 1024**3:.1f} GB")

        if total_pixels == 0:
            _log("✗ 预扫描结果为 0 个像元，请检查路径配置和输出目录。")
            _log(f"  当前 REGIONS={REGIONS}")
            _log(f"  示例路径：{_cdf(REGIONS[0], TIME_POINTS[0]) if REGIONS else '(空)'}")
            return

        _log(f"创建 memmap 文件：{MMAP_PATH}")
        all_feat_mmap = np.memmap(
            str(MMAP_PATH), dtype="float32", mode="w+",
            shape=(total_pixels, n_dims)
        )

        _log("\nPass 1-b：逐城市读取特征 → 写入 memmap")
        _log("=" * 50)

        city_meta: dict[tuple, dict] = {}
        offset = 0
        city_index = 0

        for region in REGIONS:
            for year in TIME_POINTS:
                key = (region, year)
                if key not in city_pixel_counts:
                    continue
                city_dir = _city_dir_func(region, year)  # [FIX]
                _prog(f"Pass1  {region} {year}...")

                data = read_features(city_dir)
                if data is None:
                    _prog(f"Pass1  {region} {year}  读取失败，跳过", done=True)
                    continue

                feat = data["feat"]
                N    = len(feat)

                all_feat_mmap[offset: offset + N] = feat

                city_meta[key] = {
                    "offset":    offset,
                    "n_pixels":  N,
                    "rows":      data["rows"],
                    "cols":      data["cols"],
                    "transform": data["transform"],
                    "crs":       data["crs"],
                    "H":         data["H"],
                    "W":         data["W"],
                    "pixel_km2": data["pixel_km2"],
                }
                offset += N
                city_index += 1

                del data, feat

                if city_index % GC_EVERY_N == 0:
                    gc.collect()

                _prog(f"Pass1  {region} {year}  {N:,} 像元  offset={offset:,}", done=True)

        all_feat_mmap.flush()
        _log(f"\nPass 1 完成，实际写入 {offset:,} 像元")

        mmap_meta = {"city_meta": city_meta, "total_pixels": offset,
                     "n_dims": n_dims}
        pickle.dump(mmap_meta, open(str(MMAP_META_PATH), "wb"))
        _log(f"memmap meta 已保存 → {MMAP_META_PATH}")

    else:
        _log("加载已有 memmap 文件和 meta")
        mmap_meta     = pickle.load(open(str(MMAP_META_PATH), "rb"))
        city_meta     = mmap_meta["city_meta"]
        total_pixels  = mmap_meta["total_pixels"]
        n_dims        = mmap_meta["n_dims"]
        _log(f"  共 {len(city_meta)} 个城市×年份，{total_pixels:,} 像元")

        all_feat_mmap = np.memmap(
            str(MMAP_PATH), dtype="float32", mode="r",
            shape=(total_pixels, n_dims)
        )

    if not city_meta:
        _log("✗ 无有效城市数据，退出"); return

    # ------------------------------------------------------------------
    # Pass 2-a：Scaler + PCA
    # ------------------------------------------------------------------
    if not scaler_path.exists() or FORCE_RERUN:
        _log("\n" + "=" * 50)
        _log(f"Pass 2-a：增量 fit StandardScaler（batch={BATCH_SCALER:,}）")
        _log("=" * 50)
        scaler = StandardScaler()
        t0 = time.time()
        for i in range(0, total_pixels, BATCH_SCALER):
            chunk = np.array(all_feat_mmap[i: i + BATCH_SCALER])
            scaler.partial_fit(chunk)
            _prog(f"  Scaler  {min(i+BATCH_SCALER, total_pixels):,}/{total_pixels:,} 像元")
        _prog(f"Scaler 完成  {time.time()-t0:.1f}s", done=True)
        pickle.dump(scaler, open(str(scaler_path), "wb"))

        _log(f"Pass 2-b：增量 fit IncrementalPCA（batch={BATCH_PCA:,}）")
        pca = IncrementalPCA(n_components=PCA_N_COMPONENTS)
        t0 = time.time()
        for i in range(0, total_pixels, BATCH_PCA):
            chunk = np.array(all_feat_mmap[i: i + BATCH_PCA])
            pca.partial_fit(scaler.transform(chunk))
            _prog(f"  PCA  {min(i+BATCH_PCA, total_pixels):,}/{total_pixels:,} 像元")
        vr = pca.explained_variance_ratio_
        _prog(f"PCA 完成  {time.time()-t0:.1f}s  "
              f"解释方差={vr.sum():.3f}", done=True)
        pickle.dump(pca, open(str(pca_path), "wb"))

    else:
        _log("加载已有 Scaler + PCA")
        scaler = pickle.load(open(str(scaler_path), "rb"))
        pca    = pickle.load(open(str(pca_path),    "rb"))

    # ------------------------------------------------------------------
    # K 搜索
    # ------------------------------------------------------------------
    _log("\n" + "=" * 50)
    _log("Stage 4：K 搜索（memmap 随机采样）")
    _log("=" * 50)

    if not k_csv.exists() or FORCE_RERUN:
        rng        = np.random.default_rng(42)
        sample_idx = rng.choice(total_pixels,
                                min(SILHOUETTE_PER_CITY * len(city_meta),
                                    total_pixels),
                                replace=False)
        sample_idx.sort()
        sample_raw = np.array(all_feat_mmap[sample_idx])
        sample_pca = pca.transform(scaler.transform(sample_raw)).astype(np.float32)
        del sample_raw, sample_idx

        best_k = _search_best_k_from_sample(sample_pca, K_RANGE)
        del sample_pca
    else:
        df_k   = pd.read_csv(k_csv)
        best_k = int(df_k.loc[df_k["silhouette"].idxmax(), "k"])
        _log(f"加载已有结果，最优 K = {best_k}")

    # ------------------------------------------------------------------
    # Stage 5：KMeans
    # ------------------------------------------------------------------
    _log("\n" + "=" * 50)
    _log(f"Stage 5：增量 fit MiniBatchKMeans（K={best_k}，batch={BATCH_KM:,}）")
    _log("=" * 50)

    if not km_path.exists() or FORCE_RERUN:
        km = MiniBatchKMeans(n_clusters=best_k, random_state=42,
                             n_init=KM_N_INIT, batch_size=KM_BATCH,
                             max_iter=KM_MAX_ITER, verbose=0)
        t0 = time.time()
        for i in range(0, total_pixels, BATCH_KM):
            chunk     = np.array(all_feat_mmap[i: i + BATCH_KM])
            pca_chunk = pca.transform(scaler.transform(chunk)).astype(np.float32)
            km.partial_fit(pca_chunk)
            _prog(f"  KMeans  {min(i+BATCH_KM, total_pixels):,}/{total_pixels:,} 像元")
        _prog(f"KMeans 完成  {time.time()-t0:.1f}s  "
              f"inertia={km.inertia_:.2e}", done=True)
        pickle.dump(km, open(str(km_path), "wb"))
    else:
        _log("加载已有 KMeans")
        km = pickle.load(open(str(km_path), "rb"))

    # ------------------------------------------------------------------
    # Stage 6：逐城市生成 MIU
    # ------------------------------------------------------------------
    _log("\n" + "=" * 50)
    _log("Stage 6：逐城市 × 年份生成 MIU（memmap 切片 + 轻量 bands 读取）")
    _log("=" * 50)

    done_count = 0
    total      = len(city_meta)

    for region in REGIONS:
        for year in TIME_POINTS:
            key = (region, year)
            if key not in city_meta:
                continue

            done_count += 1
            meta     = city_meta[key]
            offset_s = meta["offset"]
            offset_e = offset_s + meta["n_pixels"]
            city_dir = _city_dir_func(region, year)  # [FIX]
            out_dir  = city_dir / "miu"
            out_dir.mkdir(parents=True, exist_ok=True)
            gpkg = out_dir / "miu_units.gpkg"

            print(f"\n[{done_count}/{total}] {region}  {year}")

            if gpkg.exists() and not FORCE_RERUN:
                _log("已存在，跳过", 2); continue
            if FORCE_RERUN and gpkg.exists():
                import shutil
                shutil.rmtree(out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)

            feat = np.array(all_feat_mmap[offset_s: offset_e])

            _prog("读取 edge bands（built_s / bldg_h / ntl）...")
            bands = _read_edge_bands(city_dir)
            if bands is None:
                _log(f"✗ {region} {year} edge bands 读取失败，跳过", 2)
                del feat
                continue
            rows      = meta["rows"]
            cols      = meta["cols"]
            tf        = meta["transform"]
            crs       = meta["crs"]
            H, W      = meta["H"], meta["W"]
            pixel_km2 = meta["pixel_km2"]
            _prog("edge bands 读取完成", done=True)

            _prog("transform + predict...")
            pca_feat = transform_features(feat, scaler, pca)
            cluster  = km.predict(pca_feat).astype(np.int32)
            _prog(f"完成  {len(np.unique(cluster))} 个初始聚类类别", done=True)

            ub = len(np.unique(cluster))
            cluster = merge_rare_types(cluster, pca_feat, km)
            ua = len(np.unique(cluster))
            if ua < ub:
                _log(f"稀少类别合并：{ub} → {ua} 类", 2)

            _prog("[预处理] 形态学平滑...")
            cluster = smooth_cluster_map(rows, cols, cluster, H, W)
            _prog("[预处理] 形态学平滑完成", done=True)

            _prog("[预处理] 梯度边缘掩膜...")
            edge_mask = build_edge_mask(bands)
            _prog("[预处理] 梯度边缘掩膜完成", done=True)

            _prog(f"[1/3] 空间连通（{len(rows):,} 像元）")
            t1 = time.time()
            spatial_labels = spatial_connect_labels(
                rows, cols, cluster, edge_mask=edge_mask
            )
            n_miu = len(np.unique(spatial_labels))
            _prog(f"[1/3] 完成  {time.time()-t1:.1f}s  → {n_miu} 候选单元",
                  done=True)

            _prog("[2/3] 构建 MIU 多边形")
            t2  = time.time()
            miu = dissolve_to_miu(
                rows, cols, feat, cluster, spatial_labels,
                tf, crs, pixel_km2
            )
            a = miu["area_km2"]
            _prog(f"[2/3] 完成  {time.time()-t2:.1f}s  {len(miu)} 单元  "
                  f"面积km²: min={a.min():.3f} med={a.median():.3f} "
                  f"max={a.max():.3f}", done=True)

            _prog("[3/3] 保存")
            miu["region"]           = region
            miu["year"]             = year
            miu["edge_constrained"] = True

            try:
                if miu.crs and not miu.crs.equals("EPSG:4326"):
                    miu = miu.to_crs(epsg=4326)
            except Exception:
                pass

            miu.to_file(gpkg, driver="GPKG")
            miu.to_file(out_dir / "miu_units.geojson", driver="GeoJSON")
            miu.drop(columns="geometry").describe().to_csv(
                out_dir / "miu_stats.csv"
            )
            _prog(f"[3/3] 已保存 → {out_dir}", done=True)

            ct = miu["cluster_type"].value_counts().sort_index()
            _log(f"聚类类别分布：{dict(ct)}", 2)

            del feat, pca_feat, cluster, bands, edge_mask, spatial_labels, miu
            if done_count % GC_EVERY_N == 0:
                gc.collect()

    elapsed = time.time() - t_all
    print(f"\n全部完成  {elapsed:.0f}s（{elapsed/60:.1f}min）")


if __name__ == "__main__":
    main()