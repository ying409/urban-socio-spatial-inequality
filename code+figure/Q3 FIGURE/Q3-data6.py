
import pandas as pd
from pathlib import Path

POP_FILE   = Path(r"F:\output\city_population_patched.csv")
PANEL_FILE = Path(r"F:\Q3-output\panel_data.csv")
BACKUP     = PANEL_FILE.parent / "panel_data_backup.csv"

# ── 1.  ───────────────────────────────────────────────
print("读取 panel_data.csv ...")
panel = pd.read_csv(PANEL_FILE, encoding="utf-8-sig")
print(f"  行数：{len(panel)}  列：{list(panel.columns)}")

print("\n读取 city_population_patched.csv ...")
pop_wide = pd.read_csv(POP_FILE, encoding="utf-8-sig")
print(f"  行数：{len(pop_wide)}  列：{list(pop_wide.columns)}")

# ── 2. ──────
year_cols = [c for c in pop_wide.columns if c.startswith("pop_20")]
print(f"\n检测到年份列：{year_cols}")

pop_long = pop_wide.melt(
    id_vars=["city"],
    value_vars=year_cols,
    var_name="year_str",
    value_name="pop_total"
)
pop_long["year"] = pop_long["year_str"].str.extract(r"(\d{4})").astype(int)
pop_long = pop_long[["city", "year", "pop_total"]].copy()
print(f"长格式：{len(pop_long)} 行")
print(pop_long.head(10).to_string(index=False))

# ── 3.  ─────────────────────────────────────────
panel.to_csv(BACKUP, index=False, encoding="utf-8-sig")
print(f"\n✅ 已备份原始面板 → {BACKUP}")

# ── 4. 如果已有 pop_total 列，先删除（避免重复合并）──────────
if "pop_total" in panel.columns:
    panel = panel.drop(columns=["pop_total"])
    print("  已删除旧 pop_total 列，重新合并")

# ── 5. 合并 ──────────────────────────────────────────────────
panel["year"] = pd.to_numeric(panel["year"], errors="coerce")
pop_long["year"] = pop_long["year"].astype(int)

before = len(panel)
panel = panel.merge(pop_long, on=["city", "year"], how="left")
print(f"\n合并后行数：{len(panel)}（应与合并前 {before} 相同）")

# ── 6. 覆盖率报告 ─────────────────────────────────────────────
total    = len(panel)
filled   = panel["pop_total"].notna().sum()
rate     = filled / total * 100
print(f"\npop_total 非空率：{filled}/{total}  ({rate:.1f}%)")

print("\n按年份覆盖率：")
for yr, grp in panel.groupby("year"):
    r = grp["pop_total"].notna().mean() * 100
    flag = "✓" if r > 50 else ("⚠" if r > 0 else "❌")
    print(f"  {flag}  {yr}  {r:.1f}%  "
          f"均值={grp['pop_total'].mean():,.0f}")

# ── 7. 未匹配城市提示 ─────────────────────────────────────────
panel_cities = set(panel["city"].unique())
pop_cities   = set(pop_wide["city"].unique())
unmatched    = panel_cities - pop_cities
if unmatched:
    print(f"\n⚠ panel 中有 {len(unmatched)} 个城市在人口文件中未找到（前20个）：")
    for c in sorted(unmatched)[:20]:
        print(f"    {c}")
else:
    print("\n✅ 所有 panel 城市均在人口文件中找到匹配")

# ── 8. 保存 ──────────────────────────────────────────────────
panel.to_csv(PANEL_FILE, index=False, encoding="utf-8-sig")
print(f"\n✅ 已保存合并后面板 → {PANEL_FILE}")
print(f"   列：{list(panel.columns)}")