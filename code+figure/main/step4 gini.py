from __future__ import annotations
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

OUT         = Path(r"F:\output")
RESULT_DIR  = OUT / "_segregation"
TIME_POINTS = [2000, 2005, 2010, 2015, 2020]
GSI_COLS    = ["GSI_2d", "GSI_3d"]
EXCLUDE_DIRS = {"_segregation", "global", "temp", "Global", "Temp", "_failed"}


# ============================================================
# 基础指标函数
# ============================================================

def gini(arr: np.ndarray) -> float:
    a = arr[np.isfinite(arr)]
    if len(a) < 2 or a.sum() == 0:
        return np.nan
    a = np.sort(a)
    n = len(a)
    idx = np.arange(1, n + 1)
    return float((2 * (idx * a).sum() / (n * a.sum())) - (n + 1) / n)


def theil_t(arr: np.ndarray) -> float:
    a = arr[np.isfinite(arr) & (arr > 0)]
    if len(a) < 2:
        return np.nan
    mu = a.mean()
    return float(np.mean((a / mu) * np.log(a / mu)))


def cv(arr: np.ndarray) -> float:
    a = arr[np.isfinite(arr)]
    if len(a) < 2 or a.mean() == 0:
        return np.nan
    return float(a.std() / a.mean())


# ============================================================
# 城市元数据管理（OUT / country / city 三层结构）
# ============================================================

class CityMetadata:

    def __init__(self):
        self._cache: dict[str, dict] = {}
        self._city_path_cache: dict[str, Path] = {}

    def find_city_path(self, city_name: str) -> Path | None:
        """查找 OUT / <country> / <city> 目录。"""
        if city_name in self._city_path_cache:
            return self._city_path_cache[city_name]

        for country_dir in OUT.iterdir():
            if not country_dir.is_dir() or country_dir.name in EXCLUDE_DIRS:
                continue
            city_path = country_dir / city_name
            if city_path.exists() and city_path.is_dir():
                self._city_path_cache[city_name] = city_path
                return city_path

        return None

    def read_metadata(self, city_name: str) -> dict:
        """读取 city.json；缺失时从目录名推断 country。"""
        if city_name in self._cache:
            return self._cache[city_name]

        city_path = self.find_city_path(city_name)
        if city_path:
            json_path = city_path / "city.json"
            if json_path.exists():
                try:
                    meta = json.loads(json_path.read_text(encoding="utf-8"))
                    if meta.get("country"):
                        self._cache[city_name] = meta
                        return meta
                except Exception:
                    pass
            # city.json 缺失：从目录层级推断
            meta = {
                "name":      city_name,
                "country":   city_path.parent.name,
                "continent": "Unknown",
            }
            self._cache[city_name] = meta
            return meta

        default = {"name": city_name, "country": "Unknown", "continent": "Unknown"}
        self._cache[city_name] = default
        return default

    def get_all_cities(
        self,
        target_cities: set[str] | None = None,
    ) -> list[tuple[str, str, str]]:

        cities: list[tuple[str, str, str]] = []
        seen: set[str] = set()

        def _has_data(city_path: Path) -> bool:
            return (city_path / "city.json").exists() or any(
                (city_path / str(y)).exists() for y in TIME_POINTS
            )

        for country_dir in sorted(OUT.iterdir()):
            if not country_dir.is_dir() or country_dir.name in EXCLUDE_DIRS:
                continue
            for city_path in sorted(country_dir.iterdir()):
                if not city_path.is_dir() or city_path.name in seen:
                    continue
                # [FIX-STEP4] 如果指定了目标城市集合，跳过不在其中的城市
                if target_cities is not None and city_path.name not in target_cities:
                    continue
                if not _has_data(city_path):
                    continue
                # 直接从已知路径读 city.json，不走 find_city_path 反查，避免重复全目录扫描
                json_path = city_path / "city.json"
                if json_path.exists():
                    try:
                        meta = json.loads(json_path.read_text(encoding="utf-8"))
                        self._cache[city_path.name] = meta
                        self._city_path_cache[city_path.name] = city_path
                        continent = meta.get("continent", "Unknown")
                        country   = meta.get("country", country_dir.name)
                    except Exception:
                        continent = "Unknown"
                        country   = country_dir.name
                else:
                    continent = "Unknown"
                    country   = country_dir.name
                cities.append((city_path.name, country, continent))
                seen.add(city_path.name)

        return sorted(cities)


# ============================================================
# 单城市单年份分析
# ============================================================

def analyze_city_year(metadata: CityMetadata, city_name: str, year: int,
                      country: str, continent: str) -> dict | None:
    city_path = metadata.find_city_path(city_name)
    if city_path is None:
        return None

    gpkg = city_path / str(year) / "miu" / "miu_gsi.gpkg"
    try:
        gpkg_exists = gpkg.exists()
    except (OSError, FileNotFoundError):
        gpkg_exists = False
    if not gpkg_exists:
        return None

    try:
        miu = gpd.read_file(gpkg)
        miu = miu[miu.geometry.notna()].copy()
        if len(miu) < 3:
            return None

        row: dict = {
            "region":    city_name,
            "country":   country,
            "continent": continent,
            "year":      year,
        }
        for col in GSI_COLS:
            if col in miu.columns:
                vals = miu[col].values.astype(float)
                tag  = col.replace("GSI_", "")
                row[f"gini_{tag}"]  = gini(vals)
                row[f"theil_{tag}"] = theil_t(vals)
                row[f"cv_{tag}"]    = cv(vals)
        return row

    except Exception as e:
        print(f"    错误读取 {city_name} {year}: {e}")
        return None


# ============================================================
# 输出函数
# ============================================================

def save_results(df: pd.DataFrame, result_dir: Path) -> None:
    result_dir.mkdir(parents=True, exist_ok=True)
    sort_cols = ["continent", "country", "region", "year"]

    # 按大洲分 Sheet
    by_continent_path = result_dir / "gsi_by_continent.xlsx"
    with pd.ExcelWriter(by_continent_path, engine="openpyxl") as writer:
        df.sort_values(sort_cols).to_excel(
            writer, sheet_name="All_Cities", index=False)
        for continent, grp in df.groupby("continent"):
            grp.sort_values(["country", "region", "year"]).to_excel(
                writer, sheet_name=str(continent)[:31], index=False)
    print(f"  OK 按大洲分 Sheet -> {by_continent_path}")

    # 按国家分 Sheet
    by_country_path = result_dir / "gsi_by_country.xlsx"
    with pd.ExcelWriter(by_country_path, engine="openpyxl") as writer:
        df.sort_values(sort_cols).to_excel(
            writer, sheet_name="All_Cities", index=False)
        for country, grp in df.groupby("country"):
            grp.sort_values(["region", "year"]).to_excel(
                writer, sheet_name=str(country)[:31], index=False)
    print(f"  OK 按国家分 Sheet -> {by_country_path}")

    # 全球总表
    global_path = result_dir / "gsi_summary.xlsx"
    df.sort_values(sort_cols).to_excel(global_path, index=False)
    print(f"  OK 全球总表 -> {global_path}")

    # 每个城市单独 Excel
    cities_dir = result_dir / "cities"
    cities_dir.mkdir(parents=True, exist_ok=True)
    for region in df["region"].unique():
        sub = df[df["region"] == region].sort_values("year")
        sub.to_excel(cities_dir / f"{region}_gsi.xlsx", index=False)
    print(f"  OK 城市单独 Excel -> {cities_dir}/")


def plot_timeseries(df: pd.DataFrame, plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "gini_2d":  "Gini Coefficient (2D GSI)",
        "gini_3d":  "Gini Coefficient (3D GSI)",
        "theil_2d": "Theil Index (2D GSI)",
        "theil_3d": "Theil Index (3D GSI)",
    }

    for col, label in metrics.items():
        if col not in df.columns:
            continue

        # 全球图（按大洲分组）
        fig, ax = plt.subplots(figsize=(12, 6))
        for continent, grp in df.groupby("continent"):
            avg = grp.groupby("year")[col].mean().reset_index()
            ax.plot(avg["year"], avg[col], marker="o",
                    label=continent, linewidth=2)
        ax.set_title(f"Global - {label}", fontsize=14)
        ax.set_xlabel("Year", fontsize=12)
        ax.set_ylabel(col, fontsize=12)
        ax.legend(fontsize=8, ncol=2, loc="best")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(plots_dir / f"global_{col}.png", dpi=150)
        plt.close(fig)

        # 按大洲分图
        for continent, grp in df.groupby("continent"):
            safe = str(continent).replace(" ", "_").replace("/", "-")
            cont_dir = plots_dir / "continents" / safe
            cont_dir.mkdir(parents=True, exist_ok=True)
            fig, ax = plt.subplots(figsize=(10, 5))
            for region, reg_grp in grp.groupby("region"):
                reg_grp = reg_grp.sort_values("year")
                ax.plot(reg_grp["year"], reg_grp[col],
                        marker="o", label=region, alpha=0.7)
            ax.set_title(f"{continent} - {label}", fontsize=12)
            ax.set_xlabel("Year")
            ax.set_ylabel(col)
            ax.legend(fontsize=7, ncol=2)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(cont_dir / f"{col}.png", dpi=150)
            plt.close(fig)

    print(f"  OK 时序图 -> {plots_dir}/")


# ============================================================
# 主函数
# ============================================================

def main(target_cities: set[str] | None = None) -> None:
    """
    target_cities: 由 pipeline.py 传入的城市名集合，只处理这些城市。
                   为 None 时扫描全量输出目录（直接运行脚本时的默认行为）。
    """
    print("=" * 60)
    print("Step 4: 社会空间分异分析 v3.5")
    print("目录结构：country / city / year /")
    if target_cities is not None:
        print(f"过滤模式：仅处理 {len(target_cities)} 个指定城市")
    print("=" * 60)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    metadata   = CityMetadata()
    # [FIX-STEP4] 传入 target_cities，get_all_cities 内部过滤
    all_cities = metadata.get_all_cities(target_cities=target_cities)

    print(f"\n发现 {len(all_cities)} 个城市:")
    for city, country, continent in all_cities:
        print(f"  - {city} ({country}) [{continent}]")

    if not all_cities:
        print("未发现任何城市数据，退出")
        return

    # 读取已有结果，避免重复计算
    global_path = RESULT_DIR / "gsi_summary.xlsx"
    processed_cities: set[str] = set()
    df_existing = pd.DataFrame()

    if global_path.exists():
        try:
            df_existing = pd.read_excel(global_path)
            # [FIX-STEP4] 已有结果中只保留与本次目标城市相关的行，
            #             避免旧数据干扰增量判断逻辑
            if target_cities is not None:
                df_existing_target = df_existing[
                    df_existing["region"].isin(target_cities)
                ]
                processed_cities = set(df_existing_target["region"].unique())
            else:
                processed_cities = set(df_existing["region"].unique())
            print(f"\n已有 {len(processed_cities)} 个城市的结果（本次目标范围内）")
        except Exception as e:
            print(f"读取已有结果失败: {e}")

    new_cities = [(c, ct, cn) for c, ct, cn in all_cities
                  if c not in processed_cities]

    if not new_cities:
        print("\n所有城市已处理，更新输出...")
        # 输出时合并全量历史数据（非目标城市的历史结果也保留）
        df_out = df_existing if not df_existing.empty else pd.DataFrame()
        if not df_out.empty:
            save_results(df_out, RESULT_DIR)
            plot_timeseries(df_out, RESULT_DIR / "plots")
        return

    print(f"\n处理 {len(new_cities)} 个新城市...")
    rows = []
    for city_name, country, continent in new_cities:
        print(f"\n  {city_name} ({country}) [{continent}]:")
        for year in TIME_POINTS:
            print(f"    {year}...", end=" ")
            row = analyze_city_year(metadata, city_name, year, country, continent)
            if row:
                rows.append(row)
                print(f"OK (Gini 2D: {row.get('gini_2d', float('nan')):.4f})")
            else:
                print("X  无数据")

    df_new = pd.DataFrame(rows)
    if df_new.empty:
        print("\n新城市无有效数据")
        return

    # 合并：旧的全量历史结果 + 本次新增结果
    df_final = (
        pd.concat([df_existing, df_new], ignore_index=True)
        if not df_existing.empty else df_new
    )
    df_final = df_final.sort_values(
        ["continent", "country", "region", "year"]
    ).reset_index(drop=True)

    print("\n" + "=" * 60)
    print("输出统计:")
    print(f"  总城市数: {df_final['region'].nunique()}")
    print(f"  总记录数: {len(df_final)}")
    print("\n  按大洲统计:")
    print(df_final.groupby("continent")["region"].nunique().to_string())
    print("\n  按国家统计:")
    print(df_final.groupby("country")["region"].nunique().to_string())

    print("\n保存结果...")
    save_results(df_final, RESULT_DIR)
    plot_timeseries(df_final, RESULT_DIR / "plots")

    print("\n" + "=" * 60)
    print("数据预览 (前10行):")
    preview_cols = ["continent", "country", "region", "year",
                    "gini_2d", "gini_3d"]
    print(df_final[[c for c in preview_cols if c in df_final.columns]]
          .head(10).to_string(index=False))

    print(f"\nStep 4 完成")
    print(f"  输出目录: {RESULT_DIR}")
    print(f"  全球总表: {RESULT_DIR / 'gsi_summary.xlsx'}")
    print(f"  按国家分表: {RESULT_DIR / 'gsi_by_country.xlsx'}")
    print(f"  按大洲分表: {RESULT_DIR / 'gsi_by_continent.xlsx'}")
    print(f"  时序图: {RESULT_DIR / 'plots'}/")


if __name__ == "__main__":
    # 直接运行时不传 target_cities，全量扫描（与旧版行为一致）
    main()