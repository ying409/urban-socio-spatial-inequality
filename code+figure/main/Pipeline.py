from __future__ import annotations


import argparse
import importlib.util
import json
import logging
import sys
import time
import traceback
import unicodedata
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from shapely.geometry import Point

OUT          = Path(r"F:\output")
SCRIPT_DIR   = Path(__file__).parent
TIME_POINTS  = [2000, 2005, 2010, 2015, 2020]
EXCLUDE_DIRS = {"_segregation", "global", "temp", "Global", "Temp", "_failed"}

_PROXIES = {
    "http":  "http://127.0.0.1:7897",
    "https": "http://127.0.0.1:7897",
}
_HEADERS = {"User-Agent": "nature_cities_pipeline/3.5"}

GADM_ZIP  = Path(r"F:\全球数据集\全球行政边界\gadm_410-gdb.zip")

_GADM_LAYER_COUNTRY = "ADM_0"
_GADM_LAYER_CITY    = "ADM_2"

LOG_FILE            = OUT / "_pipeline_log.txt"
FAILED_CSV          = OUT / "_failed_geocode.csv"
BOUNDARY_FAILED_CSV = OUT / "_failed_boundary.csv"

OUT.mkdir(parents=True, exist_ok=True)

_GADM_TEMP = OUT / "temp" / "gadm"
_GADM_TEMP.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)
log = logging.getLogger("pipeline")


# ================================================================
# [SANITIZE-DIR] 目录名特殊字符清理
# ================================================================

def _sanitize_dirname(name: str) -> str:
    _REPLACEMENTS = {
        'à': 'a', 'á': 'a', 'â': 'a', 'ã': 'a', 'ä': 'a', 'å': 'a', 'æ': 'ae',
        'ç': 'c',
        'è': 'e', 'é': 'e', 'ê': 'e', 'ë': 'e',
        'ì': 'i', 'í': 'i', 'î': 'i', 'ï': 'i',
        'ð': 'd',
        'ñ': 'n',
        'ò': 'o', 'ó': 'o', 'ô': 'o', 'õ': 'o', 'ö': 'o', 'ø': 'o',
        'ù': 'u', 'ú': 'u', 'û': 'u', 'ü': 'u',
        'ý': 'y', 'ÿ': 'y',
        'þ': 'th', 'ß': 'ss',
        'ă': 'a', 'ą': 'a',
        'ć': 'c', 'č': 'c',
        'ď': 'd',
        'ě': 'e', 'ę': 'e',
        'ğ': 'g',
        'ı': 'i',
        'ĺ': 'l', 'ľ': 'l', 'ł': 'l',
        'ń': 'n', 'ň': 'n',
        'ő': 'o',
        'ř': 'r',
        'ś': 's', 'š': 's', 'ş': 's',
        'ť': 't',
        'ű': 'u', 'ů': 'u',
        'ź': 'z', 'ż': 'z', 'ž': 'z',
        'À': 'A', 'Á': 'A', 'Â': 'A', 'Ã': 'A', 'Ä': 'A', 'Å': 'A', 'Æ': 'AE',
        'Ç': 'C',
        'È': 'E', 'É': 'E', 'Ê': 'E', 'Ë': 'E',
        'Ì': 'I', 'Í': 'I', 'Î': 'I', 'Ï': 'I',
        'Ð': 'D',
        'Ñ': 'N',
        'Ò': 'O', 'Ó': 'O', 'Ô': 'O', 'Õ': 'O', 'Ö': 'O', 'Ø': 'O',
        'Ù': 'U', 'Ú': 'U', 'Û': 'U', 'Ü': 'U',
        'Ý': 'Y',
        'Þ': 'TH',
        'Ă': 'A', 'Ą': 'A',
        'Ć': 'C', 'Č': 'C',
        'Ď': 'D',
        'Ě': 'E', 'Ę': 'E',
        'Ğ': 'G',
        'İ': 'I',
        'Ĺ': 'L', 'Ľ': 'L', 'Ł': 'L',
        'Ń': 'N', 'Ň': 'N',
        'Ő': 'O',
        'Ř': 'R',
        'Ś': 'S', 'Š': 'S', 'Ş': 'S',
        'Ť': 'T',
        'Ű': 'U', 'Ů': 'U',
        'Ź': 'Z', 'Ż': 'Z', 'Ž': 'Z',
    }
    for src, dst in _REPLACEMENTS.items():
        name = name.replace(src, dst)
    for ch in r'\/:*?"<>|':
        name = name.replace(ch, "_")
    return name


# ================================================================


def _normalize_str(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.lower().strip()


# ================================================================
# [OPT-10] 边界失败城市：改用 frozenset
# ================================================================

_BOUNDARY_FAILED_CITIES: frozenset[str] = frozenset()


def _load_boundary_failed() -> frozenset[str]:
    global _BOUNDARY_FAILED_CITIES
    if not BOUNDARY_FAILED_CSV.exists():
        return _BOUNDARY_FAILED_CITIES
    try:
        df = pd.read_csv(BOUNDARY_FAILED_CSV)
        _BOUNDARY_FAILED_CITIES = frozenset(
            df["city"].dropna().astype(str).tolist()
        )
    except Exception as e:
        log.warning(f"读取边界失败表出错：{e}")
    return _BOUNDARY_FAILED_CITIES


def _record_boundary_failure(city: str, reason: str) -> None:
    global _BOUNDARY_FAILED_CITIES
    mutable = set(_BOUNDARY_FAILED_CITIES)
    mutable.add(city)
    _BOUNDARY_FAILED_CITIES = frozenset(mutable)

    row = {
        "city":      city,
        "reason":    reason,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if BOUNDARY_FAILED_CSV.exists():
        df = pd.read_csv(BOUNDARY_FAILED_CSV)
        df = df[df["city"] != city]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(BOUNDARY_FAILED_CSV, index=False, encoding="utf-8")
    log.warning(f"  [边界失败] {city} → {reason}，已记录，后续步骤将跳过")


def _filter_boundary_failed(
        city_list: list[tuple[str, Point, str]]
) -> list[tuple[str, Point, str]]:
    if not _BOUNDARY_FAILED_CITIES:
        return city_list
    filtered = [(n, pt, c) for n, pt, c in city_list
                if n not in _BOUNDARY_FAILED_CITIES]
    skipped = len(city_list) - len(filtered)
    if skipped:
        log.warning(
            f"  ⚠ 过滤掉 {skipped} 个边界失败城市，"
            f"剩余 {len(filtered)} 个城市参与本步骤"
        )
    return filtered


# ================================================================
# 大洲 → ISO2 列表映射
# ================================================================
_CONTINENT_MAP = {
    "DZ":"Africa","AO":"Africa","BJ":"Africa","BW":"Africa","BF":"Africa",
    "BI":"Africa","CM":"Africa","CF":"Africa","TD":"Africa","CD":"Africa",
    "CI":"Africa","DJ":"Africa","EG":"Africa","ER":"Africa","SZ":"Africa",
    "ET":"Africa","GA":"Africa","GM":"Africa","GH":"Africa","GN":"Africa",
    "GW":"Africa","KE":"Africa","LS":"Africa","LR":"Africa","LY":"Africa",
    "MG":"Africa","MW":"Africa","ML":"Africa","MR":"Africa","MA":"Africa",
    "MZ":"Africa","NA":"Africa","NE":"Africa","NG":"Africa","RW":"Africa",
    "SN":"Africa","SL":"Africa","SO":"Africa","ZA":"Africa","SS":"Africa",
    "SD":"Africa","TZ":"Africa","TG":"Africa","TN":"Africa","UG":"Africa",
    "ZM":"Africa","ZW":"Africa",
    "AF":"Asia","AM":"Asia","AZ":"Asia","BH":"Asia","BD":"Asia","BT":"Asia",
    "BN":"Asia","KH":"Asia","CN":"Asia","GE":"Asia","IN":"Asia","ID":"Asia",
    "IR":"Asia","IQ":"Asia","IL":"Asia","JP":"Asia","JO":"Asia","KZ":"Asia",
    "KW":"Asia","KG":"Asia","LA":"Asia","LB":"Asia","MY":"Asia","MV":"Asia",
    "MN":"Asia","MM":"Asia","NP":"Asia","KP":"Asia","OM":"Asia","PK":"Asia",
    "PS":"Asia","PH":"Asia","QA":"Asia","SA":"Asia","SG":"Asia","KR":"Asia",
    "LK":"Asia","SY":"Asia","TW":"Asia","TJ":"Asia","TH":"Asia","TL":"Asia",
    "TR":"Asia","TM":"Asia","AE":"Asia","UZ":"Asia","VN":"Asia","YE":"Asia",
    "AL":"Europe","AD":"Europe","AT":"Europe","BY":"Europe","BE":"Europe",
    "BA":"Europe","BG":"Europe","HR":"Europe","CZ":"Europe","DK":"Europe",
    "EE":"Europe","FI":"Europe","FR":"Europe","DE":"Europe","GR":"Europe",
    "HU":"Europe","IS":"Europe","IE":"Europe","IT":"Europe","LV":"Europe",
    "LI":"Europe","LT":"Europe","LU":"Europe","MT":"Europe","MD":"Europe",
    "MC":"Europe","ME":"Europe","NL":"Europe","MK":"Europe","NO":"Europe",
    "PL":"Europe","PT":"Europe","RO":"Europe","RU":"Europe","RS":"Europe",
    "SK":"Europe","SI":"Europe","ES":"Europe","SE":"Europe","CH":"Europe",
    "UA":"Europe","GB":"Europe",
    "AG":"North_America","BS":"North_America","BB":"North_America",
    "BZ":"North_America","CA":"North_America","CR":"North_America",
    "CU":"North_America","DO":"North_America","SV":"North_America",
    "GT":"North_America","HT":"North_America","HN":"North_America",
    "JM":"North_America","MX":"North_America","NI":"North_America",
    "PA":"North_America","TT":"North_America","US":"North_America",
    "AR":"South_America","BO":"South_America","BR":"South_America",
    "CL":"South_America","CO":"South_America","EC":"South_America",
    "GY":"South_America","PY":"South_America","PE":"South_America",
    "SR":"South_America","UY":"South_America","VE":"South_America",
    "AU":"Oceania","FJ":"Oceania","KI":"Oceania","MH":"Oceania",
    "FM":"Oceania","NR":"Oceania","NZ":"Oceania","PW":"Oceania",
    "PG":"Oceania","WS":"Oceania","SB":"Oceania","TO":"Oceania",
    "TV":"Oceania","VU":"Oceania",
}

_CONTINENT_ISO2: dict[str, list[str]] = {
    "africa": [
        "DZ","AO","BJ","BW","BF","BI","CM","CF","TD","CD","CI","DJ","EG",
        "ER","SZ","ET","GA","GM","GH","GN","GW","KE","LS","LR","LY","MG",
        "MW","ML","MR","MA","MZ","NA","NE","NG","RW","SN","SL","SO","ZA",
        "SS","SD","TZ","TG","TN","UG","ZM","ZW",
    ],
    "asia": [
        "AF","AM","AZ","BH","BD","BT","BN","KH","CN","GE","IN","ID","IR",
        "IQ","IL","JP","JO","KZ","KW","KG","LA","LB","MY","MV","MN","MM",
        "NP","KP","OM","PK","PS","PH","QA","SA","SG","KR","LK","SY","TW",
        "TJ","TH","TL","TR","TM","AE","UZ","VN","YE",
    ],
    "europe": [
        "AL","AD","AT","BY","BE","BA","BG","HR","CZ","DK","EE","FI","FR",
        "DE","GR","HU","IS","IE","IT","LV","LI","LT","LU","MT","MD","MC",
        "ME","NL","MK","NO","PL","PT","RO","RU","RS","SK","SI","ES","SE",
        "CH","UA","GB",
    ],
    "north_america": [
        "AG","BS","BB","BZ","CA","CR","CU","DO","SV","GT","HT","HN","JM",
        "MX","NI","PA","TT","US",
    ],
    "south_america": [
        "AR","BO","BR","CL","CO","EC","GY","PY","PE","SR","UY","VE",
    ],
    "oceania": [
        "AU","FJ","KI","MH","FM","NR","NZ","PW","PG","WS","SB","TO","TV","VU",
    ],
}

def _iso2_to_continent(iso2: str) -> str:
    return _CONTINENT_MAP.get(iso2.upper(), "Unknown")


# ================================================================
# 失败记录工具
# ================================================================

def _record_failure(city: str, reason: str, step: str = "geocode") -> None:
    row = {"city": city, "reason": reason, "step": step,
           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    if FAILED_CSV.exists():
        df = pd.read_csv(FAILED_CSV)
        df = df[df["city"] != city]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(FAILED_CSV, index=False, encoding="utf-8")
    log.warning(f"  [失败记录] {city} → {reason}")


def load_manual_corrections() -> dict[str, dict]:
    if not FAILED_CSV.exists():
        return {}
    df = pd.read_csv(FAILED_CSV)
    corrections = {}
    for _, row in df.iterrows():
        if pd.notna(row.get("lon")) and pd.notna(row.get("lat")):
            corrections[str(row["city"])] = {
                "lon":     float(row["lon"]),
                "lat":     float(row["lat"]),
                "country": str(row.get("country", "")),
                "iso2":    str(row.get("iso2",    "")),
            }
    return corrections


# ================================================================
# 目录结构
# ================================================================

def _city_path(country: str, city: str, year: int | None = None) -> Path:
    c = _sanitize_dirname(country.replace(" ", "_")) if country else "Unknown"
    n = _sanitize_dirname(city.replace(" ", "_"))
    if year is None:
        return OUT / c / n
    return OUT / c / n / str(year)


def _city_json_path(country: str, city: str) -> Path:
    return _city_path(country, city) / "city.json"


# ================================================================
# 地理编码
# ================================================================

def _geocode_city(city_name: str) -> Point:
    import requests
    query  = city_name.replace("_", " ")
    url    = "https://nominatim.openstreetmap.org/search"
    params = {"q": query, "format": "json", "limit": 1}
    resp   = requests.get(url, params=params, proxies=_PROXIES,
                          headers=_HEADERS, timeout=15)
    resp.raise_for_status()
    results = resp.json()
    if not results:
        raise ValueError(f"无法解析城市坐标：'{query}'")
    return Point(float(results[0]["lon"]), float(results[0]["lat"]))


def _reverse_geocode_meta(lon: float, lat: float) -> dict:
    try:
        import requests
        url    = "https://nominatim.openstreetmap.org/reverse"
        params = {"lat": lat, "lon": lon, "format": "json", "accept-language": "en"}
        resp   = requests.get(url, params=params, proxies=_PROXIES,
                              headers=_HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        addr = data.get("address", {})
        iso2 = addr.get("country_code", "").upper()
        return {
            "country":   addr.get("country", ""),
            "iso2":      iso2,
            "continent": _iso2_to_continent(iso2),
            "city_geo":  (addr.get("city") or addr.get("town")
                          or addr.get("municipality") or ""),
        }
    except Exception as e:
        log.warning(f"反查地理信息失败：{e}")
    return {"country": "", "iso2": "", "continent": "Unknown", "city_geo": ""}


def _country_name_to_iso2(country_name: str) -> str | None:
    try:
        import pycountry
        results = pycountry.countries.search_fuzzy(country_name)
        if results:
            return results[0].alpha_2
    except Exception as e:
        log.warning(f"pycountry 解析失败：{e}")
    return None


# ================================================================
# GADM 本地数据库
# ================================================================

_gadm_adm0_cache: dict[str, str] | None = None
_gadm_adm2_cache = None


def _ensure_gadm_extracted() -> Path:
    marker = _GADM_TEMP / ".extracted"
    if marker.exists():
        gdbs = list(_GADM_TEMP.rglob("*.gdb"))
        if gdbs:
            return gdbs[0]

    if not GADM_ZIP.exists():
        raise FileNotFoundError(
            f"GADM zip 不存在，请检查路径：{GADM_ZIP}"
        )

    log.info(f"解压 GADM gdb（首次，约需 1-3 min）：{GADM_ZIP.name}")
    with zipfile.ZipFile(str(GADM_ZIP), "r") as z:
        z.extractall(str(_GADM_TEMP))
    marker.touch()

    gdbs = list(_GADM_TEMP.rglob("*.gdb"))
    if not gdbs:
        raise FileNotFoundError(
            f"解压后未找到 .gdb 文件，请检查 zip 内容：{GADM_ZIP}"
        )
    log.info(f"GADM gdb 路径：{gdbs[0]}")
    return gdbs[0]


def _iso3_to_iso2(iso3: str) -> str | None:
    try:
        import pycountry
        c = pycountry.countries.get(alpha_3=iso3.upper())
        return c.alpha_2 if c else None
    except Exception:
        return None


def _iso2_to_iso3(iso2: str) -> str | None:
    try:
        import pycountry
        c = pycountry.countries.get(alpha_2=iso2.upper())
        return c.alpha_3 if c else None
    except Exception:
        return None


def _load_gadm_adm0() -> dict[str, str]:
    global _gadm_adm0_cache
    if _gadm_adm0_cache is not None:
        return _gadm_adm0_cache

    import geopandas as gpd
    gdb = _ensure_gadm_extracted()
    log.info("读取 GADM 数据库（国家层）...")

    gdf = gpd.read_file(str(gdb), layer="gadm")
    adm0 = gdf.drop_duplicates(subset=["GID_0"])

    _gadm_adm0_cache = {}
    for _, row in adm0.iterrows():
        iso3 = str(row.get("GID_0", "")).strip().upper()
        name = str(row.get("NAME_0", "")).strip()
        if not iso3 or not name:
            continue
        _gadm_adm0_cache[iso3] = name
        iso2 = _iso3_to_iso2(iso3)
        if iso2:
            _gadm_adm0_cache[iso2.upper()] = name

    log.info(f"ADM_0 加载完成，共 {len(adm0)} 个国家")
    return _gadm_adm0_cache


# ================================================================
# [OPT-7] 按国家分批读取 ADM2
# ================================================================

def _load_gadm_adm2_country(iso3: str):
    import geopandas as gpd
    gdb = _ensure_gadm_extracted()
    iso3 = iso3.upper().strip()

    gdf = gpd.read_file(
        str(gdb),
        layer="gadm",
        where=f"GID_0 = '{iso3}'"
    )

    if gdf.empty:
        return gdf

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    gdf["GID_0"] = gdf["GID_0"].str.upper().str.strip()
    return gdf[gdf["GID_2"].notna() & (gdf["GID_2"] != "")]


def _load_gadm_adm2_all():
    log.warning(
        "_load_gadm_adm2_all() 已弃用（v3.5），"
        "请改用 _load_gadm_adm2_country(iso3) 按需加载以节省内存。"
    )
    import geopandas as gpd
    gdb = _ensure_gadm_extracted()
    log.info("读取 GADM 数据库（全量，兼容模式，首次较慢）...")
    gdf = gpd.read_file(str(gdb), layer="gadm")
    gdf = gdf[gdf["GID_2"].notna() & (gdf["GID_2"] != "")]
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")
    gdf["GID_0"] = gdf["GID_0"].str.upper().str.strip()
    return gdf


def _get_cities_from_gadm(iso2: str, country_name: str) -> list[tuple[str, Point]]:
    iso2 = iso2.upper()
    iso3 = _iso2_to_iso3(iso2)
    if not iso3:
        return []

    log.info(f"  读取 GADM ADM2（{country_name} / {iso3}）...")
    df_country = _load_gadm_adm2_country(iso3)

    if not df_country.empty:
        results = []
        for _, row in df_country.iterrows():
            city_name = row.get("NAME_2")
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            centroid = geom.centroid
            pt = centroid if geom.contains(centroid) else geom.representative_point()
            if city_name and pt:
                results.append((city_name, pt))
        if results:
            return results

    log.warning(f"  {country_name} 无 ADM_2 记录，回退到 ADM_1")
    import geopandas as gpd
    gdb = _ensure_gadm_extracted()
    gdf1 = gpd.read_file(
        str(gdb),
        layer="gadm",
        where=f"GID_0 = '{iso3.upper()}'"
    )
    gdf1 = gdf1[
        gdf1["GID_1"].notna() & (gdf1["GID_1"] != "") &
        (gdf1["GID_2"].isna() | (gdf1["GID_2"] == ""))
    ]
    results = []
    for _, row in gdf1.iterrows():
        city_name = row.get("NAME_1")
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        centroid = geom.centroid
        pt = centroid if geom.contains(centroid) else geom.representative_point()
        if city_name and pt:
            results.append((city_name, pt))
    return results


def _get_country_cities(country_name: str,
                         min_population: int = 0
                         ) -> list[tuple[str, Point]]:
    iso2 = _country_name_to_iso2(country_name)
    if not iso2:
        _record_failure(country_name, "pycountry 无法解析国家名", "country_lookup")
        log.error(f"  无法解析国家 ISO2：'{country_name}'，已记录到失败表")
        return []

    results = _get_cities_from_gadm(iso2, country_name)
    if not results:
        _record_failure(country_name,
                        f"GADM ADM_2 未找到 GID_0 对应记录（ISO2={iso2}）",
                        "gadm_lookup")
    return results


def _get_continent_cities(continent_name: str,
                           min_population: int = 50_000
                           ) -> list[tuple[str, Point]]:
    key = continent_name.lower().replace(" ", "_")
    iso2_list = _CONTINENT_ISO2.get(key)
    if not iso2_list:
        log.error(
            f"未知大洲：'{continent_name}'。"
            f"可选：Africa/Asia/Europe/North_America/South_America/Oceania"
        )
        return []

    log.info(f"大洲 {continent_name}：{len(iso2_list)} 个国家（GADM ADM_2，按需加载）")

    adm0_dict = _load_gadm_adm0()

    all_results: dict[str, Point] = {}
    for iso2 in iso2_list:
        country_name_log = adm0_dict.get(iso2.upper(), iso2)
        cities = _get_cities_from_gadm(iso2, country_name_log)
        for name, pt in cities:
            all_results.setdefault(name, pt)

    log.info(f"大洲 {continent_name} 共 {len(all_results)} 个城市（去重后）")
    return list(all_results.items())


# ================================================================
# ================================================================

def _city_list_from_args(args) -> list[tuple[str, Point, str]]:
    corrections = load_manual_corrections()
    all_cities: dict[str, tuple[Point, str]] = {}

    if getattr(args, "cities", None):
        for entry in [e.strip() for e in args.cities.split(";") if e.strip()]:
            parts = [p.strip() for p in entry.split(",")]
            name  = parts[0]
            if len(parts) >= 3:
                try:
                    lon, lat     = float(parts[1]), float(parts[2])
                    country_hint = parts[3] if len(parts) >= 4 else ""
                    all_cities[name] = (Point(lon, lat), country_hint)
                    log.info(f"  {name}：手动坐标 ({lon}, {lat})")
                except ValueError:
                    log.error(f"  {name}：坐标格式错误，跳过")
            else:
                if name in corrections:
                    c = corrections[name]
                    all_cities[name] = (Point(c["lon"], c["lat"]),
                                        c.get("country", ""))
                    log.info(f"  {name}：从手工补录表读取坐标")
                else:
                    try:
                        pt = _geocode_city(name)
                        all_cities[name] = (pt, "")
                        log.info(f"  {name} → ({pt.x:.4f}, {pt.y:.4f})")
                        time.sleep(0.4)
                    except Exception as e:
                        _record_failure(name, str(e), "geocode_city")
                        log.error(f"  {name}：{e}，已记录")

    min_pop = getattr(args, "min_population", 0)
    if getattr(args, "country", None):
        for country in [c.strip() for c in args.country.split(";") if c.strip()]:
            log.info(f"枚举国家城市（GADM ADM_2）：{country}")
            for name, pt in _get_country_cities(country, min_pop):
                all_cities.setdefault(name, (pt, country))

    if getattr(args, "continent", None):
        for continent in [c.strip() for c in args.continent.split(";") if c.strip()]:
            log.info(f"枚举大洲城市（GADM ADM_2）：{continent}")
            for name, pt in _get_continent_cities(continent, max(min_pop, 0)):
                all_cities.setdefault(name, (pt, ""))

    min_pop = getattr(args, "min_population", 0)
    if min_pop > 0:
        pop_csv = OUT / "city_population_patched.csv"
        if pop_csv.exists():
            df_pop = pd.read_csv(pop_csv)

            # [FIX-NORMALIZE] 对人口表的 city/country 做 unicode 标准化
            df_pop["_city_norm"]    = df_pop["city"].apply(_normalize_str)
            df_pop["_country_norm"] = df_pop["country"].apply(_normalize_str)

            mask = (
                (df_pop["pop_2000"] >= min_pop) |
                (df_pop["pop_2005"] >= min_pop) |
                (df_pop["pop_2010"] >= min_pop) |
                (df_pop["pop_2015"] >= min_pop) |
                (df_pop["pop_2020"] >= min_pop)
            )
            df_q = df_pop[mask]

            # qualified 集合：(标准化城市名, 标准化国家名)
            qualified = set(
                zip(df_q["_city_norm"].tolist(),
                    df_q["_country_norm"].tolist())
            )
            pop_countries_norm = set(df_pop["_country_norm"].tolist())
            current_countries_norm = {
                _normalize_str(v[1]) for v in all_cities.values()
                if v[1]
            }
            missing_countries_norm = current_countries_norm - pop_countries_norm
            if missing_countries_norm:
                log.warning(
                    f"以下国家在人口表中无任何记录，跳过人口筛选直接保留所有城市："
                    f"{missing_countries_norm}"
                )

            before = len(all_cities)
            all_cities = {
                k: v for k, v in all_cities.items()
                if (
                    # 该城市通过标准化匹配找到了对应的人口记录
                    (_normalize_str(k), _normalize_str(v[1])) in qualified
                    # 或者该城市所属国家在人口表中完全没有记录（直接保留）
                    or _normalize_str(v[1]) in missing_countries_norm
                    # 或者 country_hint 为空（无法判断国家，保守保留）
                    or not v[1]
                )
            }
            after = len(all_cities)
            log.info(
                f"人口筛选（任意年份>={min_pop:,}）：{before} → {after} 个城市"
                f"（过滤掉 {before - after} 个）"
            )
        else:
            log.warning("未找到 city_population.csv，跳过人口筛选")

    no_scope_specified = (
        not getattr(args, "cities",    None) and
        not getattr(args, "country",   None) and
        not getattr(args, "continent", None)
    )
    if not all_cities and no_scope_specified:
        log.info("未指定城市/国家/大洲，扫描输出目录...")
        _scan_existing_dirs(all_cities, corrections)

    return [(name, pt, country) for name, (pt, country) in all_cities.items()]


def _scan_existing_dirs(dest: dict, corrections: dict) -> None:
    for p in sorted(OUT.iterdir()):
        if not p.is_dir() or p.name in EXCLUDE_DIRS:
            continue
        for cp in sorted(p.iterdir()):
            if not cp.is_dir():
                continue
            json_path = cp / "city.json"
            if json_path.exists():
                try:
                    meta = json.loads(json_path.read_text(encoding="utf-8"))
                    dest[cp.name] = (Point(meta["lon"], meta["lat"]),
                                     meta.get("country", p.name))
                    continue
                except Exception:
                    pass
            if cp.name in corrections:
                c = corrections[cp.name]
                dest[cp.name] = (Point(c["lon"], c["lat"]),
                                 c.get("country", p.name))
            else:
                try:
                    pt = _geocode_city(cp.name)
                    dest[cp.name] = (pt, p.name)
                    time.sleep(0.4)
                except Exception as e:
                    _record_failure(cp.name, str(e), "scan_geocode")

        json_path = p / "city.json"
        if json_path.exists():
            try:
                meta = json.loads(json_path.read_text(encoding="utf-8"))
                dest.setdefault(p.name, (Point(meta["lon"], meta["lat"]),
                                         meta.get("country", "")))
            except Exception:
                pass


# ================================================================
# 城市元数据保存
# ================================================================

def _save_city_json(city_name: str, pt: Point, country_hint: str = "") -> dict:
    corrections = load_manual_corrections()

    if city_name in corrections:
        c = corrections[city_name]
        country   = c.get("country", country_hint)
        iso2      = c.get("iso2",    "")
        continent = _iso2_to_continent(iso2) if iso2 else "Unknown"
        meta = {
            "name":      city_name,
            "lon":       c["lon"],
            "lat":       c["lat"],
            "country":   country,
            "iso2":      iso2,
            "continent": continent,
            "city_geo":  city_name,
            "source":    "manual_correction",
        }
        _write_city_json(city_name, country, meta)
        return meta

    if country_hint:
        jp = _city_json_path(country_hint, city_name)
        if jp.exists():
            try:
                meta = json.loads(jp.read_text(encoding="utf-8"))
                if meta.get("country"):
                    return meta
            except Exception:
                pass

    log.info(f"  反查 {city_name} 国家/大洲（Nominatim）...")
    try:
        geo = _reverse_geocode_meta(pt.x, pt.y)
        time.sleep(0.5)
    except Exception as e:
        _record_failure(city_name, f"reverse_geocode: {e}", "reverse_geocode")
        geo = {"country": country_hint, "iso2": "", "continent": "Unknown",
               "city_geo": city_name}

    country = geo.get("country", "") or country_hint or "Unknown"
    meta = {
        "name":      city_name,
        "lon":       pt.x,
        "lat":       pt.y,
        "country":   country,
        "iso2":      geo.get("iso2",      ""),
        "continent": geo.get("continent", "Unknown"),
        "city_geo":  geo.get("city_geo",  city_name),
    }

    if not country or country == "Unknown":
        _record_failure(city_name,
                        "反查国家失败，已使用 Unknown 目录，请手工填写 country 列",
                        "reverse_geocode")

    _write_city_json(city_name, country, meta)
    log.info(f"  {city_name} → 国家={meta['country']}  大洲={meta['continent']}")
    return meta


def _save_city_json_from_gadm(city_name: str, pt: Point,
                               country_hint: str,
                               iso2_hint: str = "") -> dict:
    if country_hint:
        jp = _city_json_path(country_hint, city_name)
        if jp.exists():
            try:
                meta = json.loads(jp.read_text(encoding="utf-8"))
                if meta.get("country"):
                    return meta
            except Exception:
                pass

    iso2      = iso2_hint.upper() if iso2_hint else ""
    continent = _iso2_to_continent(iso2) if iso2 else "Unknown"
    country   = country_hint or "Unknown"

    meta = {
        "name":      city_name,
        "lon":       pt.x,
        "lat":       pt.y,
        "country":   country,
        "iso2":      iso2,
        "continent": continent,
        "city_geo":  city_name,
        "source":    "gadm",
    }
    _write_city_json(city_name, country, meta)
    return meta


def _write_city_json(city_name: str, country: str, meta: dict) -> None:
    city_dir = _city_path(country or "Unknown", city_name)
    city_dir.mkdir(parents=True, exist_ok=True)
    jp = city_dir / "city.json"
    jp.write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                  encoding="utf-8")


# ================================================================
# 步骤完成检查
# ================================================================

def _get_city_country(city_name: str) -> str:
    for country_dir in OUT.iterdir():
        if not country_dir.is_dir() or country_dir.name in EXCLUDE_DIRS:
            continue
        jp = country_dir / city_name / "city.json"
        if jp.exists():
            try:
                return json.loads(jp.read_text(encoding="utf-8")).get(
                    "country", country_dir.name)
            except Exception:
                return country_dir.name
    return "Unknown"


def _miu_dir(city_name: str, year: int, country: str = "") -> Path:
    if not country:
        country = _get_city_country(city_name)
    return _city_path(country, city_name, year) / "miu"


def _step0_done(n, y, country=""):
    return (_miu_dir(n, y, country).parent / "ntl_100m.tif").exists()

def _step1_done(n, y, country=""):
    return (_miu_dir(n, y, country) / "miu_units.gpkg").exists()

def _step2_done(n, y, country=""):
    return (_miu_dir(n, y, country) / "miu_indicators.gpkg").exists()

def _step3_done(n, y, country=""):
    p = _miu_dir(n, y, country) / "miu_gsi.gpkg"
    if not p.exists():
        return False
    try:
        import geopandas as gpd
        return "GSI_2d" in gpd.read_file(p, rows=1).columns.tolist()
    except Exception:
        return False

def _step31_done(n, y, country=""):
    p = _miu_dir(n, y, country) / "miu_gsi.gpkg"
    if not p.exists():
        return False
    try:
        import geopandas as gpd
        return "score_ew_2d" in gpd.read_file(p, rows=1).columns.tolist()
    except Exception:
        return False

def _step4_done(city_list):
    ep = OUT / "_segregation" / "gsi_summary.xlsx"
    if not ep.exists():
        return False
    try:
        df = pd.read_excel(ep)
        return set(n for n, _, _ in city_list).issubset(
            set(df["region"].unique()))
    except Exception:
        return False


# ================================================================
# 模块加载
# ================================================================

def _load_module(script_name):
    path = SCRIPT_DIR / script_name
    if not path.exists():
        raise FileNotFoundError(f"脚本不存在：{path}")
    spec   = importlib.util.spec_from_file_location(script_name.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ================================================================
# 边界结果检查
# ================================================================

_BOUNDARY_LEVELS = ("GUB_2020", "GADM_ADM1", "GUB_2015")
_BOUNDARY_FINAL_FALLBACK = "GUB_2015"


def _check_boundary_result(city_dir: Path) -> tuple[bool, str]:
    missing_years = []
    for year in TIME_POINTS:
        boundary_file = city_dir / str(year) / "boundary.gpkg"
        if not boundary_file.exists() or boundary_file.stat().st_size == 0:
            missing_years.append(year)

    if len(missing_years) == len(TIME_POINTS):
        return False, (
            f"所有年份（{TIME_POINTS}）均无有效边界文件，"
            f"GUB_2020/GADM_ADM1/GUB_2015 三层回退全部失败"
        )
    if missing_years:
        log.warning(
            f"    部分年份边界缺失（{missing_years}），"
            f"其余年份正常，不标记为边界失败"
        )
    return True, ""


# ================================================================
# [OPT-9] ProcessPool worker 初始化函数
# ================================================================

def _worker_initializer():
    try:
        import rasterio       # noqa: F401
        import geopandas      # noqa: F401
        import numpy          # noqa: F401
        import shapely        # noqa: F401
    except ImportError:
        pass


# ================================================================
# 各 Step 执行函数
# ================================================================

def _run_step0_one(n, pt, country, force):
    try:
        if not force and all(_step0_done(n, y, country) for y in TIME_POINTS):
            return n, "skip", ""

        mod = _load_module(Path("step0 data.py"))

        city_root = OUT / _sanitize_dirname(country.replace(" ", "_")) / _sanitize_dirname(n.replace(" ", "_"))
        city_root.mkdir(parents=True, exist_ok=True)
        mod.OUT  = city_root.parent
        mod.TEMP = OUT / "temp"
        mod.TEMP.mkdir(parents=True, exist_ok=True)

        mod.PILOT_CITIES = {n: pt}

        failed_set = mod.main()

        if isinstance(failed_set, set) and n in failed_set:
            return n, "boundary_fail", (
                f"{n}：step0 process_one_city() 返回 False，"
                f"代表边界或全部年份三级回退（GUB_{{year}}/GADM/GUB_2015）均失败"
            )

        if failed_set is None:
            ok, reason = _check_boundary_result(city_root)
            if not ok:
                return n, "boundary_fail", reason

        return n, "ok", ""
    except Exception:
        return n, "fail", traceback.format_exc()


def run_step0(city_list, workers, force):
    log.info("="*60); log.info("STEP 0：数据预处理"); log.info("="*60)
    t0 = time.time(); ok = fail = skip = boundary_fail = 0

    city_list = _filter_boundary_failed(city_list)

    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_worker_initializer) as ex:
        futs = {ex.submit(_run_step0_one, n, pt, country, force): n
                for n, pt, country in city_list}
        for fut in as_completed(futs):
            n, s, e = fut.result()
            if s == "ok":
                ok += 1
                log.info(f"  ✓ {n}")
            elif s == "skip":
                skip += 1
                log.info(f"  → {n} 已完成，跳过")
            elif s == "boundary_fail":
                boundary_fail += 1
                _record_boundary_failure(n, e)
            else:
                fail += 1
                log.error(f"  ✗ {n}:\n{e}")

    log.info(
        f"Step 0 完成  {time.time()-t0:.0f}s  "
        f"成功={ok}  跳过={skip}  失败={fail}  边界失败={boundary_fail}\n"
    )
    if boundary_fail:
        log.warning(
            f"  ⚠ {boundary_fail} 个城市边界彻底失败，"
            f"已写入 {BOUNDARY_FAILED_CSV}，后续步骤将自动跳过"
        )


def run_step1(city_list, force):
    log.info("="*60); log.info("STEP 1：MIU 生成"); log.info("="*60)
    t0 = time.time()

    city_list = _filter_boundary_failed(city_list)
    if not city_list:
        log.warning("  所有城市均为边界失败，Step 1 跳过"); return

    if not force and all(
            _step1_done(n, y, c)
            for n, _, c in city_list for y in TIME_POINTS):
        log.info("  → 已全部生成，跳过 Step 1"); return
    try:
        mod = _load_module(Path("step1 miu.py"))
        mod.REGIONS     = [n for n, _, _ in city_list]
        mod.TIME_POINTS = TIME_POINTS
        country_map = {n: c for n, _, c in city_list}
        def _patched_city_dir(region, year):
            country = country_map.get(region, "Unknown")
            return _city_path(country, region, year)
        mod._city_dir = _patched_city_dir
        mod._city_dir_func = _patched_city_dir
        mod.main()
        log.info(f"Step 1 完成  {time.time()-t0:.0f}s\n")
    except Exception:
        log.error(f"Step 1 失败:\n{traceback.format_exc()}")


def _run_step2_one(n, country, force):
    try:
        mod = _load_module(Path("step2 indicators.py"))
        mod.OUT         = OUT
        mod.TIME_POINTS = TIME_POINTS
        any_done = False
        for y in TIME_POINTS:
            if not force and _step2_done(n, y, country):
                any_done = True; continue
            city_year_dir = _city_path(country, n, y)
            mod.process_city_year(n, y, city_year_dir.parent.parent)
        return n, "skip" if (any_done and not force) else "ok", ""
    except Exception:
        return n, "fail", traceback.format_exc()


def run_step2(city_list, workers, force):
    log.info("="*60); log.info("STEP 2：MIU 指标计算"); log.info("="*60)
    t0 = time.time(); ok = fail = skip = 0

    city_list = _filter_boundary_failed(city_list)
    if not city_list:
        log.warning("  所有城市均为边界失败，Step 2 跳过"); return

    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_worker_initializer) as ex:
        futs = {ex.submit(_run_step2_one, n, country, force): n
                for n, _, country in city_list}
        for fut in as_completed(futs):
            n, s, e = fut.result()
            if s == "ok":     ok   += 1; log.info(f"  ✓ {n}")
            elif s == "skip": skip += 1; log.info(f"  → {n} 已完成，跳过")
            else:             fail += 1; log.error(f"  ✗ {n}:\n{e}")
    log.info(f"Step 2 完成  {time.time()-t0:.0f}s  "
             f"成功={ok}  跳过={skip}  失败={fail}\n")


def _run_step3_one(n, y, country, force):
    try:
        if not force and _step3_done(n, y, country):
            return n, y, "skip", ""
        mod = _load_module(Path("step3 rca gsi.py"))
        mod.OUT = OUT
        ok = mod.process_city_year_gsi(
            n, y, _city_path(country, n, y).parent.parent)
        return n, y, "ok" if ok else "skip", ""
    except Exception:
        return n, y, "fail", traceback.format_exc()


def run_step3(city_list, workers, force):
    log.info("="*60); log.info("STEP 3：GSI 评分"); log.info("="*60)
    t0 = time.time(); ok = fail = skip = 0

    city_list = _filter_boundary_failed(city_list)
    if not city_list:
        log.warning("  所有城市均为边界失败，Step 3 跳过"); return

    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_worker_initializer) as ex:
        futs = {ex.submit(_run_step3_one, n, y, country, force): (n, y)
                for n, _, country in city_list for y in TIME_POINTS}
        for fut in as_completed(futs):
            n, y, s, e = fut.result()
            if s == "ok":     ok   += 1; log.info(f"  ✓ {n} {y}")
            elif s == "skip": skip += 1
            else:             fail += 1; log.error(f"  ✗ {n} {y}:\n{e}")
    log.info(f"Step 3 完成  {time.time()-t0:.0f}s  "
             f"成功={ok}  跳过={skip}  失败={fail}\n")


def _run_step31_one(n, y, country, force):
    try:
        if not force and _step31_done(n, y, country):
            return n, y, "skip", ""
        mod = _load_module(Path("step3-1 robustness.py"))
        mod.OUT = OUT
        mod.process_city_year_robust(
            n, y, _city_path(country, n, y).parent.parent)
        return n, y, "ok", ""
    except Exception:
        return n, y, "fail", traceback.format_exc()


def run_step31(city_list, workers, force):
    log.info("="*60); log.info("STEP 3-1：稳健性检验"); log.info("="*60)
    t0 = time.time(); ok = fail = skip = 0

    city_list = _filter_boundary_failed(city_list)
    if not city_list:
        log.warning("  所有城市均为边界失败，Step 3-1 跳过"); return

    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_worker_initializer) as ex:
        futs = {ex.submit(_run_step31_one, n, y, country, force): (n, y)
                for n, _, country in city_list for y in TIME_POINTS}
        for fut in as_completed(futs):
            n, y, s, e = fut.result()
            if s == "ok":     ok   += 1; log.info(f"  ✓ {n} {y}")
            elif s == "skip": skip += 1
            else:             fail += 1; log.error(f"  ✗ {n} {y}:\n{e}")
    log.info(f"Step 3-1 完成  {time.time()-t0:.0f}s  "
             f"成功={ok}  跳过={skip}  失败={fail}\n")


def run_step4(city_list, force):
    log.info("="*60); log.info("STEP 4：社会空间分异分析"); log.info("="*60)
    t0 = time.time()

    city_list = _filter_boundary_failed(city_list)
    if not city_list:
        log.warning("  所有城市均为边界失败，Step 4 跳过"); return

    if not force and _step4_done(city_list):
        log.info("  → 汇总 Excel 已包含所有当前城市，跳过 Step 4"); return
    try:
        mod = _load_module(Path("step4 gini.py"))
        mod.OUT         = OUT
        mod.TIME_POINTS = TIME_POINTS
        target_cities = {n for n, _, _ in city_list}
        mod.main(target_cities=target_cities)
        log.info(f"Step 4 完成  {time.time()-t0:.0f}s\n")
    except Exception:
        log.error(f"Step 4 失败:\n{traceback.format_exc()}")


# ================================================================
# [OPT-8] preflight_check：_step_done 并发化
# ================================================================

def preflight_check(city_list):
    log.info("="*60); log.info("预检：数据完整性扫描"); log.info("="*60)

    boundary_failed_in_list = [
        n for n, _, _ in city_list if n in _BOUNDARY_FAILED_CITIES
    ]
    if boundary_failed_in_list:
        log.warning(
            f"  ⚠ 以下 {len(boundary_failed_in_list)} 个城市已标记为边界失败，"
            f"不纳入预检：{boundary_failed_in_list}"
        )
    city_list = _filter_boundary_failed(city_list)

    def _check_one(args):
        n, country, year = args
        return {
            "city":    n,
            "country": country,
            "year":    year,
            "step0":   "✓" if _step0_done(n, year, country)  else "✗",
            "step1":   "✓" if _step1_done(n, year, country)  else "✗",
            "step2":   "✓" if _step2_done(n, year, country)  else "✗",
            "step3":   "✓" if _step3_done(n, year, country)  else "✗",
            "step31":  "✓" if _step31_done(n, year, country) else "✗",
        }

    tasks = [(n, c, y) for n, _, c in city_list for y in TIME_POINTS]
    with ThreadPoolExecutor(max_workers=16) as ex:
        records = list(ex.map(_check_one, tasks))

    df = pd.DataFrame(records)
    print(df.pivot_table(
        index=["country", "city"], columns="year",
        values=["step0", "step1", "step2", "step3", "step31"],
        aggfunc="first").to_string())
    for step in ["step0", "step1", "step2", "step3", "step31"]:
        missing = df[df[step] == "✗"][["country", "city", "year"]]
        if not missing.empty:
            log.warning(f"  {step} 缺失 {len(missing)} 个")
        else:
            log.info(f"  {step} 全部完成 ✓")
    df.to_csv(OUT / "_preflight_check.csv", index=False)
    log.info(f"预检结果 → {OUT / '_preflight_check.csv'}\n")

    if FAILED_CSV.exists():
        fail_df = pd.read_csv(FAILED_CSV)
        if len(fail_df) > 0:
            log.warning(f"  ⚠ 地理失败记录：{len(fail_df)} 条 → {FAILED_CSV}")
            log.warning(f"    请在该文件中手工填写 lon/lat/country/iso2 后重跑")

    if BOUNDARY_FAILED_CSV.exists():
        bf_df = pd.read_csv(BOUNDARY_FAILED_CSV)
        if len(bf_df) > 0:
            log.warning(
                f"  ⚠ 边界失败城市：{len(bf_df)} 个 → {BOUNDARY_FAILED_CSV}\n"
                f"    这些城市已永久跳过后续步骤，如需重跑请手动删除对应行后加 --force"
            )


# ================================================================
# 参数解析
# ================================================================

def parse_args():
    p = argparse.ArgumentParser(description="全流程调度器 pipeline.py v3.5")
    p.add_argument("--steps",          default="0,1,2,3,31,4")
    p.add_argument("--workers",        type=int, default=4)
    p.add_argument("--force",          action="store_true")
    p.add_argument("--check",          action="store_true")
    p.add_argument("--cities",         default=None,
                   help="城市列表，格式：'城市名[,lon,lat[,国家]]'，分号分隔")
    p.add_argument("--country",        default=None,
                   help="国家名（英文），分号分隔，从 GADM ADM_2 拉取该国所有城市")
    p.add_argument("--continent",      default=None,
                   help="大洲名，分号分隔，从 GADM ADM_2 拉取该大洲所有城市")
    p.add_argument("--min_population", type=int, default=0,
                   help="最小人口过滤（任意年份满足即入选）")
    return p.parse_args()


# ================================================================
# 主入口
# ================================================================

def main():
    args    = parse_args()
    steps   = [s.strip() for s in args.steps.split(",")]
    workers = max(1, args.workers)
    force   = args.force

    log.info("="*60)
    log.info("全流程调度器  pipeline.py  v3.5")
    log.info(f"年份：{TIME_POINTS}")
    log.info(f"步骤：{steps}  并行：{workers}  强制重跑：{force}")
    log.info(f"城市数据源：GADM 本地数据库（{GADM_ZIP.name}）")
    log.info("="*60)

    _load_boundary_failed()
    if _BOUNDARY_FAILED_CITIES:
        log.warning(
            f"已从 {BOUNDARY_FAILED_CSV.name} 加载 "
            f"{len(_BOUNDARY_FAILED_CITIES)} 个历史边界失败城市，将在各步骤中跳过"
        )

    log.info("解析城市列表...")
    cities = _city_list_from_args(args)
    if not cities:
        log.error("城市列表为空！"); sys.exit(1)
    log.info(f"共 {len(cities)} 个城市（含待过滤的边界失败城市）")

    log.info("写入城市元数据...")
    adm0_dict = {}
    try:
        adm0_dict = _load_gadm_adm0()
    except Exception as e:
        log.warning(f"GADM ADM_0 加载失败（{e}），将回退到 Nominatim 反查")

    finalized: list[tuple[str, Point, str]] = []
    for name, pt, country_hint in cities:
        if country_hint and country_hint not in ("", "Unknown"):
            iso2 = _country_name_to_iso2(country_hint) or ""
            meta = _save_city_json_from_gadm(name, pt, country_hint, iso2)
        else:
            meta = _save_city_json(name, pt, country_hint)

        country = meta.get("country", "") or country_hint or "Unknown"
        finalized.append((name, pt, country.replace(" ", "_")))

    log.info(f"城市列表（前 20）：{[n for n, _, _ in finalized[:20]]}"
             f"{'...' if len(finalized) > 20 else ''}")

    t_global = time.time()
    if args.check:
        preflight_check(finalized); return

    if "0"  in steps: run_step0(finalized, workers, force)
    if "1"  in steps: run_step1(finalized, force)
    if "2"  in steps: run_step2(finalized, workers, force)
    if "3"  in steps: run_step3(finalized, workers, force)
    if "31" in steps: run_step31(finalized, workers, force)
    if "4"  in steps: run_step4(finalized, force)

    elapsed = time.time() - t_global
    log.info("="*60)
    log.info(f"全流程完成  总耗时 {elapsed:.0f}s（{elapsed/60:.1f} min）")
    log.info(f"日志文件 → {LOG_FILE}")

    if FAILED_CSV.exists():
        fail_df = pd.read_csv(FAILED_CSV)
        if len(fail_df) > 0:
            log.warning(f"地理失败记录（{len(fail_df)} 条）→ {FAILED_CSV}")
            log.warning("请手工填写 lon/lat/country/iso2 列后重跑受影响步骤")

    if BOUNDARY_FAILED_CSV.exists():
        bf_df = pd.read_csv(BOUNDARY_FAILED_CSV)
        if len(bf_df) > 0:
            log.warning(
                f"边界失败城市（{len(bf_df)} 个）→ {BOUNDARY_FAILED_CSV}\n"
                f"  这些城市三层回退（GUB_2020/GADM_ADM1/GUB_2015）全部失败，"
                f"已永久跳过后续步骤。\n"
                f"  如需强制重跑，请手动删除 {BOUNDARY_FAILED_CSV.name} "
                f"中对应行后再次执行。"
            )
    log.info("="*60)


if __name__ == "__main__":
    main()