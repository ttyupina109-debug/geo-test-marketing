"""Проверка geo_tools.py и geox_tools.py: сверка со scipy/pandas, симуляции с известным ответом, мост к Meridian GeoX.

Запуск:  pip install -r requirements.txt
         pytest -q tests/            (или: python tests/test_geo_tools.py — печатает сводку)
"""
import json
import math
import sys
from pathlib import Path

import os
import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "skills/geo-test-marketing/scripts"))
sys.path.insert(0, str(HERE))
import geo_tools as gt  # noqa: E402
from sim import simulate_panel  # noqa: E402

RESULTS = []


def report(name, ok, detail):
    RESULTS.append((name, ok, detail))
    assert ok, f"{name}: {detail}"


def _split(T, n_post):
    post = np.arange(T) >= T - n_post
    return ~post, post


def _inject(p, treat, post, delta):
    q = p.copy()
    q.values[np.ix_(post, treat)] *= 1 + delta
    return q


# ======================================================================
# Сверка с библиотеками и эталонами
# ======================================================================

def test_trimmed_match_vs_scipy_yuen():
    """Trimmed Match при Δspend = 1: оценка = усечённое среднее (scipy.trim_mean), p-value = тест Юэна."""
    rng = np.random.default_rng(2)
    dy = np.concatenate([rng.normal(3, 5, 28), [60, -45]])
    r = gt.trimmed_match(dy, np.ones(30), trim_rate=0.1, conf=0.9)
    tm = stats.trim_mean(dy, 0.1)
    # тест Юэна: двухвыборочный scipy с постоянной второй выборкой даёт одновыборочный тест
    yuen = stats.ttest_ind(dy, np.zeros(30), trim=0.1)
    m, se, h = gt._trimmed_stats(dy, 0.1)
    ok = abs(r["estimate"] - tm) < 1e-9 and abs(m / se - yuen.statistic) < 1e-9
    # граница интервала: t-статистика равна критическому значению
    crit = stats.t.ppf(0.95, h - 1)
    m_lo, se_lo, _ = gt._trimmed_stats(dy - r["ci"][0], 0.1)
    ok = ok and abs(m_lo / se_lo - crit) < 1e-6
    report("Trimmed Match = scipy trim_mean и тест Юэна", ok, f"{r['estimate']:.4f} vs {tm:.4f}; t {m / se:.4f} vs {yuen.statistic:.4f}")


def test_trimmed_match_zero_trim_is_ratio():
    """Без усечения оценка iROAS = ΣΔy / ΣΔx (известное свойство Trimmed Match)."""
    rng = np.random.default_rng(3)
    dx = rng.uniform(50, 200, 20)
    dy = 2.5 * dx + rng.normal(0, 40, 20)
    r = gt.trimmed_match(dy, dx, trim_rate=0.0)
    report("Trimmed Match без усечения = ΣΔy/ΣΔx", abs(r["estimate"] - dy.sum() / dx.sum()) < 1e-9,
           f"{r['estimate']:.6f} vs {dy.sum() / dx.sum():.6f}")


def test_synthetic_control_vs_slsqp():
    """Веса синтетического контроля: точное восстановление и не хуже scipy SLSQP по целевой функции."""
    rng = np.random.default_rng(4)
    X = rng.lognormal(0, 0.3, (80, 12)) * 100
    w_true = np.zeros(12)
    w_true[[1, 4, 7]] = [0.5, 0.3, 0.2]
    w, _ = gt.synthetic_control_weights(X, X @ w_true)
    y = X @ w_true + rng.normal(0, 5, 80)
    w2, _ = gt.synthetic_control_weights(X, y)
    f = lambda v: ((X @ v - y) ** 2).sum()
    sl = optimize.minimize(f, np.full(12, 1 / 12), method="SLSQP", bounds=[(0, 1)] * 12,
                           constraints={"type": "eq", "fun": lambda v: v.sum() - 1}, options={"ftol": 1e-14, "maxiter": 1000})
    ok = np.abs(w - w_true).max() < 1e-3 and f(w2) <= sl.fun * (1 + 1e-6) and abs(w2.sum() - 1) < 1e-9 and w2.min() >= 0
    report("Синтетический контроль = SLSQP", ok, f"max|w−w*| {np.abs(w - w_true).max():.1e}; цель {f(w2):.2f} vs {sl.fun:.2f}")


def test_mde_formula_matches_geox():
    """MDE = (z_{0,95} + z_{0,8}) × SE при α = 0,1 (формула GeoX)."""
    m = gt.mde_from_se(100.0, alpha=0.1, power=0.8)
    report("MDE = (z + z)·SE", abs(m - (stats.norm.ppf(0.95) + stats.norm.ppf(0.8)) * 100) < 1e-9, f"{m:.3f}")


def test_meridian_calibration_inputs():
    r = gt.meridian_calibration_inputs(2.0, (1.0, 3.0), 5000, "2026-09-01", "2026-09-28", conf=0.9)
    ok = r["ok"] and abs(r["standard_errors"] - 2.0 / (2 * stats.norm.ppf(0.95))) < 1e-12
    ok = ok and not gt.meridian_calibration_inputs(0.8, (-0.2, 1.6), 5000, "2026-09-01", "2026-09-28")["ok"]
    report("Входы калибровки Meridian (SE из интервала, отказ при ROI ≤ 0)", ok, f"SE {r['standard_errors']:.3f}")


# ======================================================================
# Симуляции: калибровка выводов
# ======================================================================

def _rt_sim(method, delta, n, law_fn, G=30, T=150, n_post=28, n_perm=199, seed0=0):
    rej = cover = 0
    lifts = []
    for s in range(n):
        p = simulate_panel(G=G, T=T, seed=1000 + seed0 + s)
        law = law_fn(p)
        treat = law.draw(p.geos, np.random.default_rng(50_000 + seed0 + s))
        pre, post = _split(T, n_post)
        p = _inject(p, treat, post, delta)
        r = gt.randomization_test(p, p.geos[treat], law, pre, post, method, n_perm=n_perm, seed=s)
        rej += r["p_value"] < 0.1
        cover += r["ci_lift"][0] <= delta <= r["ci_lift"][1]
        lifts.append(r["lift"])
    return rej / n, cover / n, float(np.mean(lifts))


def test_randomization_aa_did():
    rej, cov, _ = _rt_sim("did", 0.0, 300, lambda p: gt.assign_random(0.5))
    report("Рандомизационный тест DiD: A/A, α = 10%", 0.065 <= rej <= 0.14 and cov >= 0.85,
           f"ложных находок {rej:.1%}, покрытие 90% ДИ {cov:.1%} (300 A/A)")


def test_randomization_effect_did():
    rej, cov, m = _rt_sim("did", 0.05, 200, lambda p: gt.assign_random(0.5), seed0=7)
    report("DiD: эффект +5% — несмещённость, мощность, покрытие", abs(m - 0.05) < 0.005 and rej > 0.7 and 0.85 <= cov <= 0.95,
           f"средний lift {m:.2%}, мощность {rej:.0%}, покрытие {cov:.1%}")


def test_randomization_aa_sdid():
    rej, _, _ = _rt_sim("sdid", 0.0, 100, lambda p: gt.assign_random(0.5), G=14, T=90, n_perm=19, seed0=3)
    report("Рандомизационный тест SDID: A/A, α = 10%", rej <= 0.17, f"ложных находок {rej:.1%} (100 A/A)")


def test_rerandomization_valid():
    """Выбор назначения по порогу R² (ререндомизация) + тот же фильтр в плацебо → α соблюдается."""
    rej = 0
    n = 120
    for s in range(n):
        p = simulate_panel(G=30, T=150, seed=3000 + s)
        pre, post = _split(150, 28)
        hist = p.subset(end=str(p.dates[pre][-1]))
        ch = gt.choose_assignment(hist, gt.assign_random(0.5), test_len=28, n_candidates=200, accept_top=0.2, seed=s)
        r = gt.randomization_test(p, ch["treat_geos"], ch["law"], pre, post, "did", n_perm=99, seed=s, lift_grid=[0.0])
        rej += r["p_value"] < 0.1
    report("Ререндомизация по R²: A/A с тем же фильтром", rej / n <= 0.16, f"ложных находок {rej / n:.1%} ({n} A/A)")


def test_trimmed_match_coverage_with_outlier_pair():
    """Парный дизайн: lift +5%, в каждом тесте одна пара с локальным всплеском ×3 в тестовом гео."""
    cover = 0
    est_tm, est_did = [], []
    n = 120
    for s in range(n):
        p = simulate_panel(G=30, T=120, seed=5000 + s)
        pr = gt.make_pairs(p)
        law = gt.AssignmentLaw(rule="pairs", pairs=pr["pairs"])
        treat = law.draw(p.geos, np.random.default_rng(s))
        pre, post = _split(120, 28)
        p = _inject(p, treat, post, 0.05)
        j = np.where(treat)[0][s % treat.sum()]
        p.values[post, j] *= 3.0  # аномалия, не связанная с тестом
        pa = np.array([pr["pairs"].get(g, -1) for g in p.geos])
        r = gt.estimate_effect(p.values, treat, law.control_mask(p.geos, treat), pre, post, "tm", pairs=pa)
        est_tm.append(r["lift"])
        cover += r["tm"]["ci"][0] <= 0.05 <= r["tm"]["ci"][1]
        est_did.append(gt.estimate_effect(p.values, treat, law.control_mask(p.geos, treat), pre, post, "did")["lift"])
    med_tm, med_did = np.median(est_tm), np.median(est_did)
    report("Trimmed Match устойчив к аномальной паре", abs(med_tm - 0.05) < 0.02 and med_did > 0.1 and cover / n >= 0.8,
           f"медиана lift TM {med_tm:.1%} vs DiD {med_did:.1%} (истина 5%); покрытие 90% ДИ TM {cover / n:.0%}")


def test_simulate_design_power_matches():
    """MDE из simulate_design: на свежих данных с эффектом = MDE мощность ≈ 80%."""
    p = simulate_panel(G=40, T=200, seed=11)
    d = gt.simulate_design(p, gt.assign_random(0.5), "did", test_len=28, n_windows=5, n_draws=60,
                           effects=(0.0,), alpha=0.1, power=0.8, seed=1)
    mde = d["mde"]
    hits = 0
    n = 150
    for s in range(n):
        q = simulate_panel(G=40, T=200, seed=7000 + s)
        treat = gt.assign_random(0.5).draw(q.geos, np.random.default_rng(s))
        pre, post = _split(200, 28)
        q = _inject(q, treat, post, mde)
        r = gt.estimate_effect(q.values, treat, ~treat, pre, post, "did")
        hits += abs(r["lift"]) > stats.norm.ppf(0.95) * d["se"]
    report("MDE из истории даёт обещанную мощность", 0.65 <= hits / n <= 0.93,
           f"MDE {mde:.2%}, мощность на новых данных {hits / n:.0%} (план 80%)")


def test_sdid_handles_level_shift():
    """Тестовые гео с другим уровнем и общим трендом: SDID и DiD восстанавливают эффект."""
    rng = np.random.default_rng(12)
    T, G = 120, 20
    trend = np.linspace(100, 160, T)
    Y = trend[:, None] * rng.uniform(0.8, 1.2, G) + rng.normal(0, 2, (T, G))
    treat = np.zeros(G, bool)
    treat[:6] = True
    Y[:, treat] += 40
    pre, post = _split(T, 20)
    true = 0.08 * Y[np.ix_(post, treat)].sum()
    Y[np.ix_(post, treat)] *= 1.08
    r_sdid = gt.estimate_effect(Y, treat, ~treat, pre, post, "sdid")
    r_did = gt.estimate_effect(Y, treat, ~treat, pre, post, "did")
    ok = abs(r_sdid["effect"] / true - 1) < 0.1 and abs(r_did["effect"] / true - 1) > abs(r_sdid["effect"] / true - 1)
    report("SDID при разных уровнях и общем тренде (DiD в долях смещён)", ok,
           f"SDID {r_sdid['effect'] / true:.3f}, DiD {r_did['effect'] / true:.3f} от истинного эффекта")


def test_time_placebo_calibration():
    rej = 0
    n = 150
    for s in range(n):
        p = simulate_panel(G=20, T=365, seed=9000 + s)
        treat = gt.assign_random(0.5).draw(p.geos, np.random.default_rng(s))
        pre, post = _split(365, 14)
        r = gt.time_placebo_test(p, p.geos[treat], p.geos[~treat], pre, post, "did", step=7)
        rej += r["p_value"] < 0.1
    report("Плацебо во времени: A/A", 0.04 <= rej / n <= 0.17, f"ложных находок {rej / n:.1%} ({n} A/A, год истории)")


# ======================================================================
# Данные: недолёты, выбросы, очистка
# ======================================================================

def _dirty_panel():
    p = simulate_panel(G=30, T=150, seed=21)
    truth = p.values.copy()
    Y = p.values
    Y[60:63, 3] *= 0.2          # недолёт данных гео g03 на 3 дня
    Y[90, 7] *= 6               # крупный заказ в g07
    Y[100, 11] = np.nan         # пропуск
    Y[120, :] *= 0.4            # общий провал (праздник / сбой выгрузки)
    Y[:, 29] = np.where(np.arange(150) % 3 == 0, Y[:, 29], 0)  # гео почти без отклика
    return p, truth


def test_quality_report_finds_planted_problems():
    p, _ = _dirty_panel()
    dq = gt.panel_quality_report(p)
    gap = [g for g in dq["gaps"] if g["geo"] == "g03"]
    ok = bool(gap) and gap[0]["start"] == str(p.dates[60]) and gap[0]["days"] == 3
    ok = ok and any(s["geo"] == "g07" and s["date"] == str(p.dates[90]) for s in dq["spikes"])
    ok = ok and "g11" in dq["missing_by_geo"] and str(p.dates[120]) in dq["outlier_dates"]
    ok = ok and "g29" in dq["low_response_geos"]
    ok = ok and not any(g["start"] == str(p.dates[120]) for g in dq["gaps"])  # общий провал ≠ недолёт гео
    report("Аудит данных: недолёт, всплеск, пропуск, общий провал, гео без отклика", ok,
           f"недолёт {gap[:1]}, всплесков {len(dq['spikes'])}, дат-выбросов {dq['outlier_dates']}")


def test_clean_panel_impute_and_cap():
    p, truth = _dirty_panel()
    dq = gt.panel_quality_report(p)
    c, log = gt.clean_panel(p, gaps=dq["gaps"], impute="share", cap_spikes=True, drop_dates=[p.dates[120]])
    err_gap = np.abs(c.values[60:63, 3] / truth[60:63, 3] - 1).max()
    err_nan = abs(c.values[100, 11] / truth[100, 11] - 1)
    capped = c.values[90, 7] < 3 * truth[90, 7]
    ok = err_gap < 0.3 and err_nan < 0.3 and capped and np.isnan(c.values[120]).all() and log["imputed_cells"] >= 4
    report("Очистка: восстановление недолётов по доле гео, ограничение всплеска", ok,
           f"ошибка восстановления {err_gap:.0%}/{err_nan:.0%}, всплеск ограничен: {capped}, лог {log}")


def test_cleaning_improves_power():
    """Всплески в истории раздувают MDE; ограничение всплесков возвращает мощность."""
    p = simulate_panel(G=30, T=180, seed=31)
    rng = np.random.default_rng(1)
    for _ in range(25):
        p.values[rng.integers(180), rng.integers(30)] *= rng.uniform(4, 8)
    d_raw = gt.simulate_design(p, gt.assign_random(0.5), "did", test_len=28, n_draws=40, effects=(0.0,), seed=2)
    c, _ = gt.clean_panel(p, cap_spikes=True)
    d_cl = gt.simulate_design(c, gt.assign_random(0.5), "did", test_len=28, n_draws=40, effects=(0.0,), seed=2)
    report("Очистка выбросов снижает MDE", d_cl["mde"] < 0.8 * d_raw["mde"], f"MDE {d_raw['mde']:.2%} → {d_cl['mde']:.2%}")


def test_analysis_flags_gap_in_test():
    p = simulate_panel(G=30, T=150, seed=41)
    law = gt.assign_random(0.5)
    treat = law.draw(p.geos, np.random.default_rng(3))
    pre, post = _split(150, 28)
    p = _inject(p, treat, post, 0.08)
    j = np.where(treat)[0][0]
    p.values[130:133, j] *= 0.1
    r = gt.analyze_geo_test(p, p.geos[treat], law, p.dates[122], p.dates[149], n_perm=199)
    flagged = bool(r["data_quality_test"]["gaps_in_test_treat"]) and any("Недолёты" in w for w in r["warnings"])
    r2 = gt.analyze_geo_test(p, p.geos[treat], law, p.dates[122], p.dates[149], n_perm=199,
                             exclude_dates=p.dates[130:133], assignment_verified=True)
    lo, hi = r2["randomization"]["ci_lift"]
    report("Анализ: недолёт в тесте найден, после исключения дат lift ≈ истине", flagged and lo <= 0.08 <= hi,
           f"lift до {r['estimate']['lift']:.1%}, после {r2['estimate']['lift']:.1%} (ДИ {lo:.1%}…{hi:.1%}, истина 8%)")


# ======================================================================
# Метрика, география, динамика
# ======================================================================

def _transactions(seed=0, days=120, geos=12, whales=True):
    rng = np.random.default_rng(seed)
    rows = []
    d0 = pd.Timestamp("2026-01-01")
    for d in range(days):
        for g in range(geos):
            n = rng.poisson(40 + 5 * g)
            users = rng.integers(0, 5000, n)
            v = rng.lognormal(3, 0.8, n)
            if whales and rng.random() < 0.03:
                v[0] *= 200
            for u, x in zip(users, v):
                rows.append((d0 + pd.Timedelta(days=d), f"r{g}", f"u{g}_{u}", x))
    return pd.DataFrame(rows, columns=["date", "geo", "user", "revenue"])


def test_metric_candidates_values():
    df = _transactions(days=20, geos=3, whales=False)
    act = df.groupby(["date", "geo"]).size().mul(10).rename("active").reset_index()
    c = gt.metric_candidates_from_transactions(df, "date", "geo", "user", "revenue", active=act, thresholds=(50,))
    sub = df[(df.date == df.date.min()) & (df.geo == "r1")]
    per_user = sub.groupby("user").revenue.sum()
    j = list(c["revenue"].geos).index("r1")
    ok = abs(c["p75"].values[0, j] - per_user.quantile(0.75)) < 1e-9
    ok = ok and abs(c["revenue"].values[0, j] - sub.revenue.sum()) < 1e-6
    ok = ok and abs(c["share_payers"].values[0, j] - per_user.size / (len(sub) * 10)) < 1e-12
    ok = ok and abs(c["share_over_50"].values[0, j] - (per_user > 50).sum() / (len(sub) * 10)) < 1e-12
    ok = ok and np.nanmax(c["revenue_capped"].values) <= np.nanmax(c["revenue"].values)
    report("Метрики-кандидаты: перцентили, доли, выручка = прямой расчёт pandas", ok,
           f"p75 {c['p75'].values[0, j]:.3f} vs {per_user.quantile(0.75):.3f}")


def test_noise_report_prefers_robust_metric_with_whales():
    df = _transactions(seed=5, days=150, geos=16, whales=True)
    c = gt.metric_candidates_from_transactions(df, "date", "geo", "user", "revenue")
    rep = gt.metric_noise_report({k: c[k] for k in ("revenue", "revenue_capped", "payers", "p50")}, test_len=28, n_splits=150)
    mde = dict(zip(rep.metric, rep.mde_proxy))
    ok = mde["revenue_capped"] < 0.7 * mde["revenue"] and mde["payers"] < mde["revenue"]
    report("Шумность метрик: ограниченная выручка и число платящих тише сырой выручки при «китах»", ok,
           ", ".join(f"{k} {v:.1%}" for k, v in mde.items()))


def test_history_shift():
    p = simulate_panel(G=10, T=400, seed=51, weekly=0.2)
    h = gt.metric_history_shift(p, window=28)
    ok = h["weekday_amplitude"] > 0.25 and "yoy_last_window" in h and h["window_change_quantiles"][0.05] < 0
    report("История метрики: недельный профиль, YoY, изменения окон", ok,
           f"амплитуда недели {h['weekday_amplitude']:.0%}, 90% изменений окон {h['window_change_quantiles'][0.05]:+.1%}…{h['window_change_quantiles'][0.95]:+.1%}")


def test_spillover_clusters():
    geos = ["msk", "mo", "spb", "lo", "kzn", "ekb"]
    lat = [55.75, 55.6, 59.94, 59.7, 55.79, 56.84]
    lon = [37.62, 37.9, 30.31, 30.0, 49.12, 60.6]
    flows = np.zeros((6, 6))
    flows[4, 5] = 0.07  # Казань получает 7% заказов из Екатеринбурга
    r = gt.spillover_clusters(geos, lat, lon, radius_km=60, flows=flows, volume=[50, 10, 20, 5, 8, 7])
    m = r["mapping"]
    ok = m["msk"] == m["mo"] and m["spb"] == m["lo"] and m["kzn"] == m["ekb"] and m["msk"] != m["spb"]
    ok = ok and r["n_units"] == 3 and any(v > 0.3 for v in r["big_clusters"].values())
    report("Перетекания: близкие гео и сильные потоки склеены", ok, f"{r['clusters']}")


def test_merge_geos():
    p = simulate_panel(G=4, T=30, seed=1)
    m = gt.merge_geos(p, {"g00": "A", "g01": "A"})
    report("Укрупнение гео суммирует ряды", np.allclose(m.values[:, list(m.geos).index("A")], p.values[:, :2].sum(1)),
           f"{list(m.geos)}")


def test_cluster_and_flags():
    """Две группы гео с противоположными трендами + шумное гео + доминирующее гео."""
    p = simulate_panel(G=24, T=180, seed=61, geo_noise=0.05)
    t = np.arange(180) / 180
    grp = np.arange(24) < 12
    p.values[:, grp] *= (1 + 0.6 * t)[:, None]
    p.values[:, ~grp] *= (1 - 0.3 * t)[:, None]
    rng = np.random.default_rng(0)
    p.values[:, 5] *= np.exp(rng.normal(0, 0.6, 180))   # шумное
    p.values[:, 20] *= 40                                 # доминирующее
    cl = gt.cluster_geos(p, k=2, features=("trend_rel", "corr_rest"), shape_components=0)
    lab = np.array([cl["labels"][g] for g in p.geos])
    purity = max(np.mean(lab[grp] == lab[grp][0]) + np.mean(lab[~grp] != lab[grp][0]), 0) / 2
    fl = gt.flag_geos(gt.geo_profile(p))
    # g05 на фоне двух расходящихся групп может получить «divergent», а не «noisy»: важно, что он в кандидатах
    ok = purity >= 0.9 and "g05" in fl["drop_candidates"] and "dominant" in fl["flags"].get("g20", [])
    ok = ok and "g20" not in fl["drop_candidates"]
    report("Кластеры по динамике и флаги (шумное, доминирующее)", ok,
           f"чистота кластеров {purity:.0%}; флаги {dict(list(fl['flags'].items())[:4])}")


def test_pairs_and_stratified_law():
    p = simulate_panel(G=21, T=100, seed=71)
    pr = gt.make_pairs(p)
    law = gt.AssignmentLaw(rule="pairs", pairs=pr["pairs"])
    t = law.draw(p.geos, np.random.default_rng(0))
    strata = {g: i % 3 for i, g in enumerate(p.geos)}
    ts = gt.assign_stratified(strata, 0.5).draw(p.geos, np.random.default_rng(1))
    per = [ts[[i for i, g in enumerate(p.geos) if strata[g] == k]].sum() for k in range(3)]
    ok = pr["n_pairs"] == 10 and len(pr["unpaired"]) == 1 and t.sum() == 10 and max(per) - min(per) <= 1
    report("Пары (Trimmed Match) и стратифицированное назначение", ok, f"пар {pr['n_pairs']}, в тесте по стратам {per}")


def test_bad_inputs():
    errs = 0
    try:
        gt.GeoPanel.from_long(pd.DataFrame({"d": ["2026-01-01"] * 2, "g": ["a", "a"], "v": [1, 2]}), "d", "g", "v")
    except ValueError:
        errs += 1
    try:
        gt.metric_candidates_from_transactions(pd.DataFrame({"d": ["2026-01-01"], "g": ["a"], "u": [1], "v": [np.nan]}),
                                               "d", "g", "u", "v")
    except ValueError:
        errs += 1
    try:
        gt.trimmed_match([1, 2, 3], [1, 0, 1])
    except ValueError:
        errs += 1
    try:
        gt.simulate_design(simulate_panel(G=6, T=40), gt.assign_random(0.5), test_len=28)
    except ValueError:
        errs += 1
    report("Понятные ошибки на плохих данных (дубли, NaN, Δspend ≤ 0, короткая история)", errs == 4, f"{errs}/4")


def test_weekly_panel():
    p = simulate_panel(G=3, T=28, seed=1, start="2026-01-05")
    p.values[3, 0] = np.nan
    w = p.to_weekly()
    ok = w.T == 4 and np.isnan(w.values[0, 0]) and abs(w.values[1, 1] - p.values[7:14, 1].sum()) < 1e-9
    report("Дни → недели: неделя с пропуском = NaN", ok, f"{w}")


def test_spillover_check_detects_leak():
    p = simulate_panel(G=30, T=150, seed=81)
    treat = np.zeros(30, bool)
    treat[:10] = True
    pre, post = _split(150, 28)
    p = _inject(p, treat, post, 0.10)
    near = p.geos[10:15]
    p.values[np.ix_(post, np.arange(10, 15))] *= 1.06  # часть эффекта утекла в соседей
    r = gt.spillover_check(p, p.geos[treat], p.geos[~treat], near, pre, post)
    report("Проверка перетекания: соседний контроль «вырос»", r["near_control_vs_far"] > 0.03 and r["lift_vs_far"] > r["lift_vs_near"],
           f"lift против далёких {r['lift_vs_far']:.1%}, против близких {r['lift_vs_near']:.1%}, соседи vs далёкие {r['near_control_vs_far']:+.1%}")


# ======================================================================
# Повторные заказы и окно созревания
# ======================================================================

def _repeat_tx(n_users=6000, days=300, p_repeat=0.5, mean_gap=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    d0 = pd.Timestamp("2026-01-01")
    for u in range(n_users):
        g = f"r{u % 10}"
        t = float(rng.integers(0, days))
        while t < days:
            rows.append((d0 + pd.Timedelta(days=int(t)), g, u, rng.lognormal(3, 1)))
            if rng.random() > p_repeat:
                break
            t += 1 + rng.exponential(mean_gap)
    return pd.DataFrame(rows, columns=["date", "geo", "user", "revenue"])


def test_repeat_metrics_direct():
    """Новые и повторные заказы и когортная доля повторных = прямой расчёт по пользователям."""
    tx = _repeat_tx(n_users=2000, days=200, seed=1)
    c = gt.metric_candidates_from_transactions(tx, "date", "geo", "user", "revenue", lookback_days=60)
    co = gt.cohort_repeat_panels(tx, "date", "geo", "user", windows=(30,), lookback_days=60)
    # прямой расчёт для одного гео и дня
    ud = tx.groupby(["user", "date", "geo"]).size().rename("k").reset_index().sort_values(["user", "date"])
    ud["prev"] = ud.groupby("user").date.shift(1)
    ud["next"] = ud.groupby("user").date.shift(-1)
    day = pd.Timestamp("2026-04-15")
    sub = ud[(ud.date == day) & (ud.geo == "r3")]
    rep = sub[(sub.date - sub.prev).dt.days <= 60]
    new = sub[~sub.index.isin(rep.index)]
    j = list(c["orders"].geos).index("r3")
    i = list(c["orders"].dates).index(np.datetime64(day.date()))
    ok = c["repeat_orders"].values[i, j] == rep.k.sum() and c["new_customers"].values[i, j] == len(new)
    allud = ud[["user", "date", "k"]]
    nb = sum(((allud.user == u) & (allud.date > day) & (allud.date <= day + pd.Timedelta(days=30))).any()
             for u in new.user)
    ok = ok and co["repeat_buyers_30d"].values[i, j] == nb and co["cohort_size"].values[i, j] == len(new)
    # цензура слева и незрелые когорты — NaN, а не 0
    ok = ok and np.isnan(c["repeat_orders"].values[0]).all() and np.isnan(co["repeat_buyers_30d"].values[-1]).all()
    ok = ok and not np.isnan(co["repeat_buyers_30d"].values[-31]).all()
    report("Повторные заказы и когорты = прямой расчёт; незрелые и цензурированные даты = NaN", ok,
           f"повторных заказов {c['repeat_orders'].values[i, j]:.0f}, новых {len(new)}, повторивших за 30 дн. {nb}")


def test_repeat_window_report_known():
    """Время до повтора ~ экспонента: доля повторивших за W совпадает с теорией, окно подобрано."""
    tx = _repeat_tx(n_users=8000, days=360, p_repeat=0.5, mean_gap=20, seed=2)
    r = gt.repeat_window_report(tx, "date", "geo", "user", windows=(7, 14, 30, 60, 90), horizon=90, lookback_days=60)
    theory = {W: 0.5 * (1 - math.exp(-(W - 1) / 20)) for W in (14, 30)}
    ok = all(abs(r["repeat_within"][W] - theory[W]) < 0.03 for W in theory) and r["recommended_window"] == 30
    plan = gt.maturity_plan("2026-09-01", "2026-09-28", r["recommended_window"], data_lag_days=2, metric="cohort")
    ok = ok and plan["result_ready"] == "2026-10-30"
    report("Окно повторов: доли = теория, рекомендация и дата готовности", ok,
           f"за 14 дн. {r['repeat_within'][14]:.1%} (теория {theory[14]:.1%}), за 30 дн. {r['repeat_within'][30]:.1%} "
           f"(теория {theory[30]:.1%}); окно {r['recommended_window']} дн.; итог {plan['result_ready']}")


# ======================================================================
# Проверки валидности (без GeoX)
# ======================================================================

def test_pretrend_test():
    rej = 0
    n = 200
    for s in range(n):
        p = simulate_panel(G=20, T=180, seed=12000 + s)
        t = gt.assign_random(0.5).draw(p.geos, np.random.default_rng(s))
        pre = np.arange(180) < 152
        rej += gt.pretrend_test(p, p.geos[t], p.geos[~t], pre)["p_value"] < 0.1
    p = simulate_panel(G=20, T=180, seed=1)
    t = np.arange(20) < 10
    p.values[:, t] *= np.exp(0.002 * np.arange(180))[:, None]  # тест растёт быстрее: +5,8% за 28 дней
    r = gt.pretrend_test(p, p.geos[t], p.geos[~t], np.arange(180) < 152)
    ok = rej / n <= 0.15 and r["p_value"] < 0.01 and abs(r["drift_per_test"] - math.expm1(0.002 * 28)) < 0.01
    report("Пре-тренды (перестановки): A/A и заложенное расхождение", ok,
           f"ложных находок {rej / n:.1%}; расхождение {r['drift_per_test']:+.2%} за 28 дн., p = {r['p_value']:.1e}")


def test_fake_launch_detects_divergence():
    p = simulate_panel(G=20, T=200, seed=2)
    t = np.arange(20) < 10
    clean = gt.fake_launch_test(p, p.geos[t], p.geos[~t], p.dates[172], 28)
    p.values[:, t] *= np.exp(0.003 * np.arange(200))[:, None]
    bad = gt.fake_launch_test(p, p.geos[t], p.geos[~t], p.dates[172], 28)
    ok = clean.lift.abs().max() < 0.04 and (bad.lift > 0.04).all()
    report("Фейковый запуск: ≈ 0 на чистых данных, ловит расходящиеся тренды", ok,
           f"чистые {clean.lift.round(3).tolist()}, с трендом {bad.lift.round(3).tolist()}")


# ======================================================================
# Meridian GeoX: мост, дизайн, анализ, проверки валидности
# ======================================================================

def _geox():
    """GeoX или None (проверки пропускаются). В CI (REQUIRE_GEOX=1) отсутствие GeoX — ошибка, а не пропуск."""
    try:
        import geox_tools as gx  # noqa: F401
    except Exception:  # noqa: BLE001
        gx = None
    if (gx is None or not gx.HAS_GEOX) and os.environ.get("REQUIRE_GEOX") == "1":
        raise RuntimeError("REQUIRE_GEOX=1, но meridian-geox не импортируется")
    return gx if gx is not None and gx.HAS_GEOX else None


def test_geox_frame_and_constraints():
    gx = _geox()
    if gx is None:
        RESULTS.append(("GeoX: данные и ограничения дизайна", True, "пропущено: meridian-geox не установлен"))
        return
    p = simulate_panel(G=24, T=150, seed=3)
    p.values[40, 5] = np.nan
    df, removed = gx.to_geox_frame(p)
    r = gx.geox_design(p, 21, control_only=["g00", "g01"], exclude=["g02"], max_treat_volume=0.3, output_count=3,
                       cost_per_incremental=0.5)
    vol = np.nansum(p.values, 0)
    share = vol[p.mask(r["treat_geos"])].sum() / vol[~p.mask(["g02"])].sum()
    ok = removed == [str(p.dates[40])] and len(df) == (p.T - 1) * p.G
    ok = ok and not {"g00", "g01", "g02"} & set(r["treat_geos"]) and "g02" in r["excluded_geos"] and share <= 0.31
    report("GeoX: данные без пропусков, ограничения дизайна соблюдены", ok,
           f"исключена дата {removed}, тест {len(r['treat_geos'])} гео ({share:.0%} объёма), MDE {r['metrics'].mde.iloc[0]:.2%}")


def test_conversion_lag_window():
    lag = np.random.default_rng(1).exponential(3.0, 5000)      # средняя задержка 3 дня
    r = gt.conversion_lag_window(lag)
    theory = -3.0 * math.log(0.1)                                # 90%-квантиль экспоненты = 6,9 дн.
    ok = r["post_window_days"] == math.ceil(theory) and r["test_days"] == 14 and abs(r["lag_quantiles"][0.9] - theory) < 0.3
    long = gt.conversion_lag_window(np.random.default_rng(2).exponential(12.0, 5000), purchase_cycle_days=21)
    ok = ok and long["test_days"] % 7 == 0 and long["test_days"] >= long["post_window_days"]
    report("Срок теста и окно после него по задержке конверсий", ok,
           f"90% за {r['lag_quantiles'][0.9]:.1f} дн. (теория {theory:.1f}): тест {r['test_days']} + окно {r['post_window_days']}; "
           f"длинный цикл: тест {long['test_days']} + окно {long['post_window_days']}")


def test_reconvergence_and_per_geo():
    p = simulate_panel(G=24, T=200, seed=9, geo_noise=0.05)
    t = np.arange(24) < 8
    days = np.arange(200)
    eff = np.where((days >= 150) & (days < 178), 0.10, 0.0)
    eff = np.where(days >= 178, 0.10 * np.exp(-(days - 177) / 4.0), eff)    # перенос эффекта, затухает ~4 дня
    q = gt.GeoPanel(p.dates, p.geos, p.values.copy(), "revenue")
    q.values[:, t] *= (1 + eff)[:, None]
    r = gt.reconvergence_check(q, q.geos[t], q.geos[~t], q.dates[150], q.dates[177])
    r0 = gt.reconvergence_check(p, p.geos[t], p.geos[~t], p.dates[150], p.dates[177])
    q2 = gt.GeoPanel(p.dates, p.geos, p.values.copy(), "revenue")
    post = (days >= 150) & (days < 178)
    q2.values[np.ix_(post, np.where(t)[0][:4])] *= 1.12               # половина тестовых гео +12%, остальные 0
    pg = gt.per_geo_effects(q2, q2.geos[t], q2.geos[~t], days < 150, post)
    hi = pg.set_index("geo").loc[list(q2.geos[t][:4]), "lift"]
    lo = pg.set_index("geo").loc[list(q2.geos[t][4:]), "lift"]
    ok = r["days_to_reconverge"] is not None and 3 <= r["days_to_reconverge"] <= 18 and abs(r["gap_in_test"] - 0.10) < 0.03
    ok = ok and (r0["days_to_reconverge"] or 0) <= 7 and hi.min() > lo.max() and not r0["effect_persists"]
    q3 = gt.GeoPanel(p.dates, p.geos, p.values.copy(), "revenue")
    q3.values[:, t] *= (1 + np.where(days >= 150, np.where(days < 178, 0.10, 0.08), 0.0))[:, None]  # +8% держится
    r3 = gt.reconvergence_check(q3, q3.geos[t], q3.geos[~t], q3.dates[150], q3.dates[177])
    ok = ok and r3["effect_persists"] and r3["days_to_reconverge"] is None
    report("Схождение групп после теста (ROPE) и эффект по гео", ok,
           f"с переносом: сошлись через {r['days_to_reconverge']} дн., разрыв в тесте {r['gap_in_test']:+.1%}; "
           f"без эффекта: {r0['days_to_reconverge']} дн.; остаточный +8% (на фоне дрейфа −2%): {r3['post_effect']:+.1%} "
           f"({r3['post_effect_ci'][0]:+.1%}…{r3['post_effect_ci'][1]:+.1%}), не сошлись; по гео: {hi.min():+.1%}…{hi.max():+.1%} против {lo.min():+.1%}…{lo.max():+.1%}")


def test_click_leakage():
    import geox_tools as gx
    p = simulate_panel(G=10, T=7, seed=1)
    clicks = gt.GeoPanel(p.dates, p.geos, np.zeros((7, 10)), "clicks")
    clicks.values[:, :3] = 100.0
    clicks.values[:, 5] = 4.0                                        # 4 клика в день из контрольного гео
    ok_ = gx.click_leakage_check(clicks, p.geos[:3])
    clicks.values[:, 6] = 30.0
    bad = gx.click_leakage_check(clicks, p.geos[:3])
    ok = ok_["ok"] and not bad["ok"] and abs(bad["outside_share"] - 34 / 334) < 1e-9 and list(bad["top_outside"])[0] == "g06"
    report("Утечка кликов тестовой кампании в другие регионы", ok,
           f"{ok_['outside_share']:.1%} — норма, {bad['outside_share']:.1%} — флаг")


def test_holm_and_verdict_rules():
    import geox_tools as gx
    adj = gx._holm([0.01, 0.04, 0.03])
    rows = [gx._row("Фейковый запуск a", "", None, "", p=0.01, material=True),
            gx._row("Плацебо-метрика b", "", None, "", p=0.04, material=True),
            gx._row("c", "", None, "", p=0.03, material=False),
            gx._row("Фейковый запуск d", "", None, "", p=0.6, material=True, ci=(-0.08, 0.12), margin=0.03)]
    gx._holm_status(rows, 0.1)
    ok = np.allclose(adj, [0.03, 0.06, 0.06]) and [r["status"] for r in rows] == ["flag", "flag", "watch", "watch"]
    v = gx._verdict(rows, {"percent_lift_ci": (0.01, 0.05)}, {})
    soft = gx._verdict(rows[1:], {"percent_lift_ci": (0.01, 0.05)}, {})
    ok = ok and v["result"] == "не доверять без разбора" and soft["result"] == "осторожно"
    report("Поправка Холма, слабые проверки и два уровня флагов", ok,
           f"Холм {np.round(adj, 3).tolist()}; фейк с флагом → «{v['result']}», только плацебо-метрика → «{soft['result']}»; "
           "незначимый фейк с широким интервалом → watch")


def test_decision_rule():
    import geox_tools as gx
    m = {"percent_lift_ci": (0.03, 0.09), "iroas_ci": (1.5, 4.0)}
    cases = {
        "окупается": gx.decision_rule(m, breakeven_lift=0.02)["outcome"],
        "iroas не определена": gx.decision_rule(m, target_iroas=2.0)["outcome"],
        "без окупаемости": gx.decision_rule(m)["outcome"],
        "не окупается при эффекте": gx.decision_rule(m, breakeven_lift=0.12)["outcome"],
        "0…+2% при окупаемости 5%": gx.decision_rule({"percent_lift_ci": (-0.01, 0.02)}, breakeven_lift=0.05)["outcome"],
        "нет ответа": gx.decision_rule({"percent_lift_ci": (-0.02, 0.05)}, breakeven_lift=0.01)["outcome"],
        "go-dark": gx.decision_rule({"percent_lift_ci": (-0.08, -0.03)}, breakeven_lift=0.02, experiment="go_dark")["outcome"],
        "флаги": gx.decision_rule(m, {"verdict": "не доверять без разбора"})["outcome"],
        "осторожно": gx.decision_rule(m, {"verdict": "осторожно"}, breakeven_lift=0.02)["outcome"]}
    exp = {"окупается": "эффект есть и окупается", "iroas не определена": "эффект есть, окупаемость не определена",
           "без окупаемости": "эффект есть; окупаемость не оценивалась",
           "не окупается при эффекте": "эффект есть, но не окупается",
           "0…+2% при окупаемости 5%": "не окупается: даже верхняя", "нет ответа": "нет ответа",
           "go-dark": "эффект есть и окупается", "флаги": "проверки не пройдены", "осторожно": "осторожно — эффект есть и окупается"}
    ok = all(cases[k].startswith(v) for k, v in exp.items()) and "исключены" in cases["нет ответа"]
    report("Правило решения: обе границы против окупаемости, без окупаемости «окупается» не говорит", ok,
           "; ".join(f"{k}: {v}" for k, v in cases.items()))


def test_data_tail_and_spend_plan():
    import geox_tools as gx
    p = simulate_panel(G=20, T=120, seed=7)
    t, c = p.geos[:10], p.geos[10:]
    good = gx.data_tail_check(p, t, c, p.dates[-1])
    q = gt.GeoPanel(p.dates, p.geos, p.values.copy(), "revenue")
    q.values[-2:, 10:] *= 0.5                              # контроль за 2 последних дня догружен наполовину
    bad = gx.data_tail_check(q, t, c, q.dates[-1])
    q.values[-1, 3] = np.nan                               # день с пропуском пропускается, а не даёт 0
    skip = gx.data_tail_check(q, t, c, q.dates[-1])
    spend = gt.GeoPanel(p.dates, p.geos, np.zeros((120, 20)), "spend")
    spend.values[90:, :10] = 100.0
    fine = gx.spend_plan_check(spend, t, c, p.dates[90], p.dates[-1])
    spend.values[90:, 10:15] = 30.0                        # реклама «протекла» в 5 контрольных гео: 150 из 1000
    leak = gx.spend_plan_check(spend, t, c, p.dates[90], p.dates[-1])
    ok = good["ok"] and not bad["ok"] and bad["ratio_control"] < 0.85 and skip["ratio_treat"] > 0.85
    ok = ok and fine["ok"] and not leak["ok"] and abs(leak["leak"] - 0.15) < 1e-9
    report("Хвост данных и утечка расходов в контроль", ok,
           f"хвост: норма {good['ratio_control']:.0%}, недогруз {bad['ratio_control']:.0%}; утечка {leak['leak']:.0%}")


def test_geox_sparse_and_broken_data():
    """Новый регион (полгода без данных), пропуски у исключённого гео, нет гео в данных, незрелая метрика."""
    gx = _geox()
    if gx is None:
        RESULTS.append(("GeoX: новые регионы и сломанные данные", True, "пропущено: meridian-geox не установлен"))
        return
    p = simulate_panel(G=24, T=200, seed=8)
    p.values[:100, 7] = np.nan                            # регион открылся на 100-й день
    p.values[[30, 60, 90], 9] = np.nan                    # у исключённого гео дыры в выгрузке
    hist = p.subset(end=str(p.dates[171]))
    r = gx.geox_design(hist, 28, exclude=["g09"], output_count=3)
    ok = "g07" in r["sparse_excluded"] and "g07" not in r["treat_geos"] + r["control_geos"]
    ok = ok and len(r["dates_removed_for_missing"]) == 0 and "g09" in r["excluded_geos"]
    errs = []
    for bad in ("geo", "immature", "short"):
        q = gt.GeoPanel(p.dates, p.geos, p.values.copy(), "repeat_share_30d")
        if bad == "geo":
            q = q.drop_geos([r["treat_geos"][0]])
        elif bad == "immature":
            q.values[-12:, :] = np.nan                    # когорты последних 12 дней ещё не созрели
        else:
            q = q.subset(end=str(p.dates[190]))
        try:
            gx.geox_analyze(q, r["best"], p.dates[172], p.dates[199])
            errs.append(f"{bad}: нет ошибки")
        except ValueError as ex:
            errs.append(f"{bad}: {str(ex)[:40]}")
    ok = ok and all("нет ошибки" not in e for e in errs)
    a = gx.geox_analyze(gt.GeoPanel(p.dates, p.geos, np.nan_to_num(p.values), "orders"), r["best"], p.dates[172], p.dates[199])
    ok = ok and a["kpi"] == "conversions" and "iroas" not in a
    report("GeoX: новые регионы и сломанные данные — понятные решения и ошибки", ok,
           f"исключён разреженный {r['sparse_excluded']}; убрано дат {len(r['dates_removed_for_missing'])}; " + "; ".join(errs))


def test_geox_analysis_and_checks():
    """GeoX находит заложенный lift +6%; проверки валидности зелёные; плацебо-метрика с «эффектом» — флаг."""
    gx = _geox()
    if gx is None:
        RESULTS.append(("GeoX: анализ и проверки валидности", True, "пропущено: meridian-geox не установлен"))
        return
    import tempfile
    p = simulate_panel(G=30, T=200, seed=4)
    hist = p.subset(end=str(p.dates[171]))
    r = gx.geox_design(hist, 28, output_count=3)
    with tempfile.TemporaryDirectory() as tmp:
        gx.save_design(r["best"], Path(tmp) / "design.json")
        design = gx.load_design(Path(tmp) / "design.json")
    t = p.mask(r["treat_geos"])
    post = np.arange(200) >= 172
    q = _inject(p, t, post, 0.06)
    placebo = simulate_panel(G=30, T=200, seed=5)
    placebo.values[np.ix_(post, t)] *= 1.08          # «плацебо»-метрика тоже выросла → подозрительно
    v = gx.validity_checks(q, design, p.dates[172], p.dates[199], placebo_panels={"другая категория": placebo},
                           n_perm=99)
    m = v["main"]
    aa = gx.geox_analyze(p, design, p.dates[172], p.dates[199])   # те же данные без эффекта
    summ = v["summary"].set_index("check")
    fakes = [f for f in v["fake_launch"] if "lift" in f]
    # GeoX-оценка = эффект + «A/A-смещение» этого дизайна на этих данных: разность должна дать 6%.
    # Сами интервалы GeoX узкие (A/A тут −1,2% с интервалом без нуля, ср. issue #28), поэтому
    # проверяем не попадание в CI GeoX, а разность с A/A и покрытие консервативным плацебо по регионам.
    rt = v["placebo_geo"]
    ok = abs(m["percent_lift"] - aa["percent_lift"] - 0.06) < 0.012 and m["p_value"] < 0.1
    ok = ok and rt["ci_lift"][0] <= 0.06 <= rt["ci_lift"][1]
    ok = ok and summ.loc["Плацебо-метрика «другая категория»", "status"] == "flag"
    ok = ok and len(fakes) >= 2 and all(abs(f["lift"]) < 0.03 for f in fakes)
    # плацебо-метрика — ослабляющий флаг: вывод «осторожно», решение только обратимое
    ok = ok and summ.index[0] == "ВЕРДИКТ" and summ.loc["ВЕРДИКТ", "result"] == "осторожно"
    ok = ok and gx.decision_rule(m, v, breakeven_lift=0.02)["outcome"].startswith("осторожно")
    report("GeoX: lift найден, фейковые запуски малы, плацебо-метрика с эффектом помечена", ok,
           f"lift {m['percent_lift']:+.2%} ({m['percent_lift_ci'][0]:+.2%}…{m['percent_lift_ci'][1]:+.2%}), "
           f"A/A {aa['percent_lift']:+.2%}, плацебо по регионам {rt['ci_lift'][0]:+.2%}…{rt['ci_lift'][1]:+.2%}; "
           f"фейки {[round(f['lift'], 4) for f in fakes]}; флаги: {summ.index[summ.status == 'flag'].tolist()}")


def test_geox_spike_false_lift():
    """Эффекта нет, но в тестовом регионе один день с «китом» ×15: GeoX видит +9%, проверки должны это поймать."""
    gx = _geox()
    if gx is None:
        RESULTS.append(("GeoX: всплеск без эффекта ловится", True, "пропущено: meridian-geox не установлен"))
        return
    p = simulate_panel(G=30, T=200, seed=4)
    r = gx.geox_design(p.subset(end=str(p.dates[171])), 28, output_count=3)
    t = p.mask(r["treat_geos"])
    q = gt.GeoPanel(p.dates, p.geos, p.values.copy(), "revenue")
    q.values[185, np.where(t)[0][0]] *= 15
    v = gx.validity_checks(q, r["best"], p.dates[172], p.dates[199], n_perm=49, alt_methods=("did",))
    summ = v["summary"].set_index("check")
    spike = summ.index[summ.index.str.startswith("Всплески")]
    d = gx.decision_rule(v["main"], v)
    ok = len(spike) == 1 and summ.loc[spike[0], "status"] == "flag" and v["verdict"] == "не доверять без разбора"
    ok = ok and d["outcome"].startswith("проверки не пройдены")
    report("GeoX: ложный lift от одного всплеска ловится проверками", ok,
           f"GeoX {v['main']['percent_lift']:+.2%}; {summ.loc[spike[0], 'result'] if len(spike) else 'нет строки'}; "
           f"решение: {d['outcome']}")


def test_geox_seasonal_check():
    """Год истории: A/A на прошлогоднем окне. Чистые данные — ok; если у тестовых гео в прошлогоднем
    пике был свой всплеск (+15%), проверка должна сказать «в этот сезон дизайн ненадёжен»."""
    gx = _geox()
    if gx is None:
        RESULTS.append(("GeoX: проверка на прошлогоднем пике", True, "пропущено: meridian-geox не установлен"))
        return
    p = simulate_panel(G=24, T=480, seed=10)
    r = gx.geox_design(p.subset(end=str(p.dates[451])), 28, output_count=3)
    clean = gx.seasonal_aa_check(p, r["best"], p.dates[452], p.dates[479])
    q = gt.GeoPanel(p.dates, p.geos, p.values.copy(), "revenue")
    q.values[np.ix_(np.arange(452 - 364, 480 - 364), np.where(p.mask(r["treat_geos"]))[0])] *= 1.15
    peak = gx.seasonal_aa_check(q, r["best"], p.dates[452], p.dates[479])
    ok = clean["ok"] is True and peak["ok"] is False and abs(peak["lift"] - 0.15) < 0.05
    report("GeoX: проверка дизайна на прошлогоднем окне (сезон)", ok,
           f"чистые: lift {clean['lift']:+.2%}, p = {clean['p_value']:.2f}; локальный пик: lift {peak['lift']:+.2%}, "
           f"p = {peak['p_value']:.3f}")


def test_geox_design_options_mixed():
    gx = _geox()
    if gx is None:
        RESULTS.append(("GeoX: таблица вариантов дизайна", True, "пропущено: meridian-geox не установлен"))
        return
    p = simulate_panel(G=30, T=170, seed=6)
    tab = gx.design_options([{"label": "GeoX страты"}, {"label": "GeoX случайно", "rule": "random"},
                             {"label": "SDID", "method": "sdid", "law": gt.assign_random(0.3), "n_draws": 10},
                             {"label": "DiD", "method": "did", "law": gt.assign_random(0.3)}],
                            p, test_len=28, cost_per_incremental=0.5, output_count=2)
    ok = len(tab) == 4 and tab.mde.notna().all() and (tab.mde > 0).all() and tab.budget.notna().all()
    report("GeoX и альтернативы в одной таблице вариантов", ok,
           "; ".join(f"{a}: MDE {b:.2%}" for a, b in zip(tab.label, tab.mde)))


def test_ingestion_preserves_missing_and_calendar_edges():
    data = pd.DataFrame({"date": ["2026-01-03", "2026-01-03", "2026-01-04", "2026-01-04"],
                         "geo": ["t", "c", "t", "c"], "value": [np.nan, 0, 10, 10]})
    panel = gt.GeoPanel.from_long(data, "date", "geo", "value")
    assert np.isnan(panel.values[0, panel.geo_index(["t"])[0]])
    assert panel.values[0, panel.geo_index(["c"])[0]] == 0
    cov = gt.analysis_coverage(panel, ["t", "c"], "2026-01-03", "2026-01-05")
    assert cov["used_dates"] == ["2026-01-04"]
    assert cov["missing_dates"] == ["2026-01-03", "2026-01-05"]
    report("Импорт сохраняет пропуск; видны отсутствующие даты в конце", True, str(cov["missing_dates"]))


def test_spend_uses_kpi_dates_and_flags_missing_spend():
    dates = pd.date_range("2026-01-01", periods=12).to_numpy()
    y = np.full((12, 2), 10.0)
    y[9:, 0] = [np.nan, 20, 20]
    panel = gt.GeoPanel(dates, ["t", "c"], y, meta={"outcome_type": "revenue"})
    values = np.column_stack([np.zeros(12), [10] * 9 + [90, 10, 10]])
    spend = gt.GeoPanel(dates, ["c", "t"], values)
    args = (panel, ["t"], gt.assign_random(), dates[9], dates[-1])
    result = gt.analyze_geo_test(*args, spend=spend, experiment="holdback", n_perm=9)
    assert result["incremental_spend"] == 20 and result["iroas"] == 1
    assert not result["coverage"]["complete"]
    spend.values[-1, 1] = np.nan
    result = gt.analyze_geo_test(*args, spend=spend, experiment="holdback", n_perm=9)
    assert "spend_error" in result and "iroas" not in result
    report("Расход и эффект используют одни даты", True, str(result["spend_error"]))


def test_rerandomization_rejects_revised_history():
    p = simulate_panel(G=10, T=110)
    history = p.subset(end=p.dates[89])
    draw = gt.choose_assignment(history, gt.assign_random(), test_len=20, n_candidates=40)
    p.values[0, 0] += 10
    result = gt.analyze_geo_test(p, draw["treat_geos"], draw["law"], p.dates[90], p.dates[-1],
                                 assignment_verified=True, n_perm=9)
    assert "Предпериод назначения изменился" in result["randomization"]["error"]
    assert np.isfinite(result["estimate"]["effect"])
    report("Ревизия истории блокирует рандомизационный вывод и оставляет оценку", True, result["randomization"]["error"])


def test_messy_exports_and_degenerate_inputs():
    """Грязные выгрузки (цикл 4): часовой пояс, недельные данные из дневных, коды регионов числами,
    нулевой контроль, пропуск в тестовом гео при рандомизации, интервал SDID."""
    import geox_tools as gx
    tz = pd.DataFrame({"date": pd.to_datetime(["2026-03-02 01:00", "2026-03-03 01:00"]).tz_localize("Europe/Moscow"),
                       "geo": [77.0, 77.0], "v": [1.0, 2.0]})
    p_tz = gt.GeoPanel.from_long(tz, "date", "geo", "v")
    d = pd.DataFrame({"date": pd.date_range("2026-03-04", "2026-03-24"), "geo": "a", "v": 1.0})
    w = gt.GeoPanel.from_long(d, "date", "geo", "v", freq="W")
    ok = [str(x) for x in p_tz.dates] == ["2026-03-02", "2026-03-03"] and list(p_tz.geos) == ["77"]
    ok = ok and np.isnan(w.values[0, 0]) and np.isnan(w.values[-1, 0]) and w.values[1, 0] == 7
    ok = ok and w.meta["freq"] == "W" and np.array_equal(w.to_weekly().values, w.values, equal_nan=True)
    dup = pd.DataFrame({"date": ["2026-03-02", "2026-03-02"], "geo": ["a", "a"], "v": [10, 10]})
    try:
        gt.GeoPanel.from_long(dup, "date", "geo", "v", freq="W")
        ok = False
    except ValueError:
        pass
    clicks = gt.GeoPanel(pd.date_range("2026-03-02", periods=3), ["0", "1", "2"], np.full((3, 3), 10.0))
    ok = ok and abs(gx.click_leakage_check(clicks, [0, 1])["outside_share"] - 1 / 3) < 1e-9
    p = simulate_panel(G=12, T=80, seed=3)
    t = np.arange(12) < 4
    pre, post = np.arange(80) < 60, np.arange(80) >= 60
    Y0 = p.values.copy()
    Y0[:, ~t] = 0.0
    try:
        gt.estimate_effect(Y0, t, ~t, pre, post, "sc")
        ok = False
    except ValueError:
        pass
    law = gt.assign_random(share=4 / 12)
    q = p.copy()
    q.values[70, 0] = np.nan                       # пропуск в реально тестовом гео в тесте
    a, b, _, _ = gt._stat_parts(q.values, t, ~t, pre, post, "did", t, None)
    Yd = q.values.copy()
    Yd[np.ix_(post, t)] /= 1.2
    exact = gt.estimate_effect(Yd, t, ~t, pre, post, "did")["effect"]
    ok = ok and abs((a + b / 1.2) - exact) < 1e-6 * max(1, abs(exact))
    rs = gt.randomization_test(p, p.geos[t], law, pre, post, "sdid", n_perm=19)
    ok = ok and np.isnan(rs["ci_lift"][0]) and "SDID" in rs["warning"]
    report("Грязные выгрузки и вырожденные входы", ok,
           "часовой пояс без сдвига дня; неполные недели — NaN; 77.0 → «77»; id регионов числами; "
           "нулевой контроль — ошибка; пропуск в тестовом гео не ломает рандомизацию; интервал SDID не строится")


if __name__ == "__main__":
    import time
    t0 = time.time()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
        except AssertionError:
            failed += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            RESULTS.append((fn.__name__, False, f"ошибка: {e!r}"))
    for name, ok, detail in RESULTS:
        print(("OK  " if ok else "FAIL") + f"  {name}: {detail}")
    print(f"\n{len(RESULTS) - failed if failed <= len(RESULTS) else 0} из {len(RESULTS)} проверок прошли, {time.time() - t0:.0f} с")
    sys.exit(1 if failed else 0)
