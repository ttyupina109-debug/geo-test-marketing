"""Сквозной прогон скила на симулированных «грязных» данных: python tests/demo_pipeline.py

Сценарий: 40 регионов, 300 дней дневной выручки из транзакций; есть «киты», недолёт данных
в двух регионах, регион-гигант, группа регионов с расходящимся трендом, пригород рядом
с крупным городом. Тест holdback 4 недели, истинный lift +6% в тестовых регионах.
Дизайн и анализ — Meridian GeoX (pip install meridian-geox), альтернативы и проверки — скил.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "skills/geo-test-marketing/scripts"))
import geo_tools as gt  # noqa: E402
import geox_tools as gx  # noqa: E402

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
            # пул клиентов региона ~ 40 дней спроса: часть заказов — повторные
            rows.append(pd.DataFrame({"date": dates[d], "geo": geos[j],
                                      "user": j * 10**7 + rng.integers(0, int(40 * size[j]) + 1, n[j]), "revenue": v}))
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
rw = gt.repeat_window_report(tx, "date", "geo", "user", windows=(7, 14, 30, 60), horizon=90, test_len=TEST)
print("повторы новых клиентов:", {k: round(v, 3) for k, v in rw["repeat_within"].items()}, "|", rw["note"])
for kind in ("calendar", "cohort"):
    print(kind, "→", gt.maturity_plan(dates[T - TEST], dates[-1], window_days=rw["recommended_window"], data_lag_days=2,
                                     cooldown_days=14, metric=kind)["note"])
rep = gt.metric_noise_report({k: cands[k] for k in ("revenue", "revenue_capped", "orders", "payers", "p50",
                                                    "log_revenue", "repeat_orders", "repeat_buyers")},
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

print("\n== 4. Дизайн (GeoX + альтернативы)")
dominant = [g for g, f in fl["flags"].items() if "dominant" in f]
drop = fl["drop_candidates"]
strat_law = gt.assign_stratified(cl["labels"], 0.3, control_only=dominant)
reduced = capped.drop_geos(drop)
variants = [
    {"label": "GeoX, страты, все гео", "panel": capped, "control_only": dominant},
    {"label": "GeoX, страты, без флагнутых", "control_only": dominant},
    {"label": "GeoX, случайно, без флагнутых", "rule": "random", "control_only": dominant},
    {"label": "GeoX, страты, без флагнутых, 6 недель", "control_only": dominant, "test_len": 42},
    {"label": "GeoX, страты, без флагнутых, сырая выручка", "panel": clean.drop_geos(drop), "control_only": dominant},
    {"label": "DiD, страты, без флагнутых", "method": "did", "law": strat_law},
    {"label": "SDID, страты, без флагнутых", "method": "sdid", "law": strat_law, "n_draws": 15},
]
opt = gx.design_options(variants, reduced, test_len=TEST, n_draws=40, n_windows=5, cost_per_incremental=1 / 3,
                        output_count=3)
print(opt[["label", "geos", "treat_geos", "treat_volume_share", "mde", "aa_p", "aa_bias", "budget"]].round(3).to_string(index=False))
best = gx.geox_design(reduced, TEST, control_only=dominant, output_count=3, cost_per_incremental=1 / 3)
treat_units = best["treat_geos"]
print("предупреждения:", dict(zip(opt.label[opt.warning.notna()], opt.warning[opt.warning.notna()])))
print("GeoX: в тесте", len(treat_units), "гео:", treat_units)

print("\n== 5. Тест и lift (истинный lift +6%)")
units = {u: [g for g in geos if sp["mapping"].get(g, g) == u] for u in clean.geos}
treat_raw = np.isin(geos, sum((units[u] for u in treat_units), []))
tx_all = make_transactions(lam, treat=treat_raw, effect=0.06)
# недолёт в тестовом периоде в одном контрольном регионе
cg = [g for g in geos if not treat_raw[geos.index(g)] and g not in dominant and g not in drop and g in clean.geos][3]
m = (tx_all.geo == cg) & tx_all.date.between(dates[T - 10], dates[T - 8])
tx_all = tx_all.drop(tx_all[m].sample(frac=0.9, random_state=2).index)
c_all = gt.metric_candidates_from_transactions(tx_all, "date", "geo", "user", "revenue")
p_all = gt.merge_geos(c_all["revenue_capped"], sp["mapping"]).drop_geos(drop)
gaps_all = gt.panel_quality_report(p_all)["gaps"]
cap_all, _ = gt.clean_panel(p_all, gaps=[g for g in gaps_all if np.datetime64(g["end"]) < np.datetime64(dates[T - TEST].date())],
                            impute="share")
ts, te = str(dates[T - TEST].date()), str(dates[-1].date())
bad = [str(d.date()) for g in gaps_all if np.datetime64(g["start"]) >= np.datetime64(ts)
       for d in pd.date_range(g["start"], g["end"])]
print("даты сбоя в тесте (исключаем во всех гео):", bad)
res = gx.geox_analyze(cap_all, best["best"], ts, te, exclude_dates=bad)
print(f"GeoX lift {res['percent_lift']:+.2%} (90% ДИ {res['percent_lift_ci'][0]:+.2%}…{res['percent_lift_ci'][1]:+.2%}), "
      f"p = {res['p_value']:.3f}")
# плацебо-метрика: категория, которую реклама не продвигала (тот же спрос, без эффекта)
tx_pl = make_transactions(lam)
pl = gt.metric_candidates_from_transactions(tx_pl, "date", "geo", "user", "revenue")["orders"]
pl = gt.merge_geos(pl, sp["mapping"]).drop_geos(drop)
v = gx.validity_checks(cap_all, best["best"], ts, te, main=res, exclude_dates=bad, n_perm=300,
                       placebo_panels={"заказы другой категории": pl})
pd.set_option("display.max_colwidth", 70)
print(v["summary"][["check", "result", "status"]].to_string(index=False))
print("решение:", gx.decision_rule(res, v, breakeven_lift=0.03))
rep_all = gt.merge_geos(c_all["repeat_orders"], sp["mapping"]).drop_geos(drop)
rr = gx.geox_analyze(rep_all, best["best"], ts, te, exclude_dates=bad)
print(f"повторные заказы (GeoX): lift {rr['percent_lift']:+.2%} "
      f"({rr['percent_lift_ci'][0]:+.2%}…{rr['percent_lift_ci'][1]:+.2%}) — в календарной метрике эффект на повторы "
      "клиентов из теста ещё не созрел")
print(f"\n{time.time() - t0:.0f} с")
