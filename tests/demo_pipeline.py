"""Сквозной прогон скила на симулированных «грязных» данных: python tests/demo_pipeline.py

Сценарий: 40 регионов, 300 дней дневной выручки из транзакций; есть «киты», недолёт данных
в двух регионах, регион-гигант, группа регионов с расходящимся трендом, пригород рядом
с крупным городом. Тест holdback 4 недели, истинный lift +6% в тестовых регионах.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "skills/geo-test-marketing/scripts"))
import geo_tools as gt  # noqa: E402

t0 = time.time()
rng = np.random.default_rng(2026)
G, T, TEST = 40, 300, 28
geos = [f"R{j:02d}" for j in range(G)]
size = np.exp(rng.normal(0, 0.8, G)) * 60
size[0] = 60 * 25                      # регион-гигант
lat = rng.uniform(45, 60, G)
lon = rng.uniform(30, 90, G)
lat[1], lon[1] = lat[2] + 0.2, lon[2] + 0.2   # пригород рядом с городом
t = np.arange(T)
season = 1 + 0.12 * np.sin(2 * np.pi * t / 7) + 0.1 * np.sin(2 * np.pi * t / 365)
common = np.zeros(T)
for i in range(1, T):
    common[i] = 0.7 * common[i - 1] + rng.normal(0, 0.04)
geo_ar = np.zeros((T, G))
for i in range(1, T):
    geo_ar[i] = 0.5 * geo_ar[i - 1] + rng.normal(0, 0.06, G)
drift = np.zeros(G)
drift[30:36] = -0.35                   # кластер с падающим трендом
lam = size[None, :] * season[:, None] * np.exp(common[:, None] + geo_ar + drift[None, :] * t[:, None] / T)

# назначение и эффект делаем ПОСЛЕ дизайна, поэтому сначала только история
start = pd.Timestamp("2026-01-01")
dates = pd.date_range(start, periods=T)


def make_transactions(lam, treat=None, effect=0.0):
    rows = []
    for d in range(len(lam)):
        n = rng.poisson(lam[d])
        if treat is not None and d >= T - TEST:
            n = rng.poisson(lam[d] * np.where(treat, 1 + effect, 1))
        for j in range(G):
            if n[j] == 0:
                continue
            v = rng.lognormal(3.5, 0.9, n[j])
            whales = rng.random(n[j]) < 0.002
            v[whales] *= rng.uniform(30, 100, whales.sum())
            rows.append(pd.DataFrame({"date": dates[d], "geo": geos[j],
                                      "user": rng.integers(0, 10**9, n[j]), "revenue": v}))
    return pd.concat(rows, ignore_index=True)


print("== 0. Данные и аудит")
tx = make_transactions(lam[: T - TEST])          # история до теста
# недолёт данных: R05 — 4 дня, R12 — 2 дня (теряется 80% транзакций)
for g, a, b in (("R05", 100, 104), ("R12", 180, 182)):
    m = (tx.geo == g) & tx.date.between(dates[a], dates[b - 1])
    tx = tx.drop(tx[m].sample(frac=0.8, random_state=1).index)
cands = gt.metric_candidates_from_transactions(tx, "date", "geo", "user", "revenue")
rev = cands["revenue"]
dq = gt.panel_quality_report(rev)
print("недолёты:", [(g["geo"], g["start"], g["days"]) for g in dq["gaps"]])
print("всплесков:", len(dq["spikes"]), "| дат-выбросов:", dq["outlier_dates"][:5])

print("\n== 1. Метрика")
rep = gt.metric_noise_report({k: cands[k] for k in ("revenue", "revenue_capped", "orders", "payers", "p50", "log_revenue")},
                             test_len=TEST, n_splits=150)
print(rep[["metric", "additive", "cv_daily", "geo_noise", "mde_proxy"]].round(4).to_string(index=False))
h = gt.metric_history_shift(rev, window=TEST)
print("изменение окна к окну, 5–95%:", {k: round(v, 3) for k, v in h["window_change_quantiles"].items()},
      "| недельная амплитуда:", round(h["weekday_amplitude"], 3))

print("\n== 2. География")
sp = gt.spillover_clusters(geos, lat, lon, radius_km=60, volume=np.nansum(rev.values, 0))
print(sp["advice"], {k: v for k, v in sp["clusters"].items() if len(v) > 1})
clean, log = gt.clean_panel(rev, gaps=dq["gaps"], impute="share")
clean = gt.merge_geos(clean, sp["mapping"])
capped, _ = gt.clean_panel(cands["revenue_capped"], gaps=dq["gaps"], impute="share")
capped = gt.merge_geos(capped, sp["mapping"])
print("лог очистки:", log)

print("\n== 3. Динамика регионов")
cl = gt.cluster_geos(capped, seed=1)
print("k =", cl["k"]); print(cl["clusters"].round(3).to_string(index=False))
fl = gt.flag_geos(cl["profile"])
print("флаги:", fl["flags"])
print("доля объёма под флагами:", {k: round(v, 3) for k, v in fl["volume_share_flagged"].items()})

print("\n== 4. Дизайн")
dominant = [g for g, f in fl["flags"].items() if "dominant" in f]
drop = fl["drop_candidates"]
strata = cl["labels"]
base_law = gt.assign_random(0.5, control_only=dominant)
strat_law = gt.assign_stratified(strata, 0.5, control_only=dominant)
reduced = capped.drop_geos(drop)
variants = [
    {"label": "TBR, случайно", "law": base_law, "method": "tbr"},
    {"label": "TBR, страты", "law": strat_law, "method": "tbr"},
    {"label": "SDID, страты", "law": strat_law, "method": "sdid", "n_draws": 15},
    {"label": "TBR, страты, без флагнутых, выручка с ограничением", "law": strat_law, "method": "tbr", "panel": reduced},
    {"label": "TBR, страты, выручка с ограничением", "law": strat_law, "method": "tbr", "panel": capped},
    {"label": "TBR, страты, 6 недель", "law": strat_law, "method": "tbr", "test_len": 42},
]
opt = gt.design_options(variants, clean, test_len=TEST, n_draws=40, n_windows=5, cost_per_incremental=1 / 3)
print(opt[["label", "geos", "treat_volume_share", "mde", "mde_abs", "aa_bias", "budget"]].round(3).to_string(index=False))
print("смещение A/A по окнам — предупреждение:", opt.loc[opt.warning.notna(), "label"].tolist())
ch = gt.choose_assignment(reduced, strat_law, test_len=TEST, n_candidates=300, seed=3)
print("назначено в тест:", len(ch["treat_geos"]), "| доля объёма", round(ch["treat_volume_share"], 3), "| порог R²", round(ch["r2_threshold"], 3))

print("\n== 5. Тест и lift (истинный lift +6%)")
units = {u: [g for g in geos if sp["mapping"].get(g, g) == u] for u in clean.geos}
treat_raw = np.isin(geos, sum((units[u] for u in ch["treat_geos"]), []))
tx_all = make_transactions(lam, treat=treat_raw, effect=0.06)
# недолёт в тестовом периоде в одном контрольном регионе
cg = [g for g in geos if not treat_raw[geos.index(g)] and g not in dominant and g not in drop and g in clean.geos][3]
m = (tx_all.geo == cg) & tx_all.date.between(dates[T - 10], dates[T - 8])
tx_all = tx_all.drop(tx_all[m].sample(frac=0.9, random_state=2).index)
c_all = gt.metric_candidates_from_transactions(tx_all, "date", "geo", "user", "revenue")
p_all = gt.merge_geos(c_all["revenue_capped"], sp["mapping"]).drop_geos(drop)
cap_all, _ = gt.clean_panel(p_all, gaps=[g for g in gt.panel_quality_report(p_all)["gaps"]
                                          if np.datetime64(g["end"]) < np.datetime64(dates[T - TEST].date())], impute="share")
ts, te = str(dates[T - TEST].date()), str(dates[-1].date())
r = gt.analyze_geo_test(cap_all, ch["treat_geos"], ch["law"], ts, te, n_perm=300)
print("lift:", round(r["estimate"]["lift"], 4), "| 90% ДИ:", tuple(round(x, 4) for x in r["randomization"]["ci_lift"]),
      "| p:", round(r["randomization"]["p_value"], 3))
print("плацебо во времени: lift", round(r["time_placebo"]["lift"], 4), "p =", round(r["time_placebo"]["p_value"], 3), "смещение окон", round(r["time_placebo"]["placebo_bias"], 4), "ДИ", tuple(round(x, 4) for x in r["time_placebo"]["ci_lift"]))
print("недолёты в тесте:", r["data_quality_test"]["gaps_in_test_control"][:2])
print("предупреждения:", r["warnings"])
bad = [str(d) for d in pd.date_range(r["data_quality_test"]["gaps_in_test_control"][0]["start"],
                                      r["data_quality_test"]["gaps_in_test_control"][0]["end"]).date] \
    if r["data_quality_test"]["gaps_in_test_control"] else []
r2 = gt.analyze_geo_test(cap_all, ch["treat_geos"], ch["law"], ts, te, n_perm=300, exclude_dates=bad)
print("без дат сбоя: lift", round(r2["estimate"]["lift"], 4), "ДИ", tuple(round(x, 4) for x in r2["randomization"]["ci_lift"]))
print("leave-one-out, разброс lift:", round(r2["leave_one_out"].lift.min(), 4), "…", round(r2["leave_one_out"].lift.max(), 4))
print(f"\n{time.time() - t0:.0f} с")
