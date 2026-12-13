"""Мост к Meridian GeoX (google/meridian-geox, Apache 2.0): дизайн и анализ гео-теста методом TBR
делает сама библиотека, этот модуль готовит данные, собирает варианты и проверки валидности.

Установка:  pip install meridian-geox        (Python ≥ 3.10; тянет jax)
Импорт:
    import sys; sys.path.append("<путь к скилу>/scripts")
    from geo_tools import *
    from geox_tools import *

Функции:
- to_geox_frame          GeoPanel → таблица GeoX (date, location, conversions[, spend]); даты с пропуском
                         исключаются во всех гео и возвращаются списком
- geox_quality           проверки данных GeoX (выбросы дат, гео без отклика, пропуски, дубли)
- geox_design            run_design с ограничениями скила (всегда в контроле, вне теста, бюджет, доля объёма)
- design_options         таблица вариантов: дизайны GeoX и альтернативные методы скила (DiD, SC, SDID, TM)
- save_design / load_design
- geox_analyze           analyze: lift, интервал, p-value, iCPD/iROAS, кумулятивный эффект
- validity_checks        набор проверок: фейковый запуск, плацебо по регионам и во времени, плацебо-метрика,
                         пре-тренды, чувствительность к предпериоду и исключённым датам, другие методы,
                         leave-one-out, перетекания, недолёты данных в тесте
- meridian_calibration   код калибровки Meridian через CalibrationBuilder.with_meridian_geox_experiment_result
"""

from __future__ import annotations

import datetime as dt
import inspect
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

import geo_tools as gt

try:  # библиотека тяжёлая; без неё работают этапы 1–3 и альтернативные методы
    import meridian_geox as geox
    HAS_GEOX = True
except Exception:  # noqa: BLE001
    geox = None
    HAS_GEOX = False

__all__ = ["HAS_GEOX", "to_geox_frame", "geox_quality", "geox_design", "design_options", "save_design",
           "load_design", "geox_analyze", "validity_checks", "meridian_calibration", "law_from_geox_design"]

_EXP = {"holdback": "HOLDBACK", "go_dark": "GO_DARK", "heavy_up": "HEAVY_UP"}
_RULE = {"random": "RANDOM", "stratified": "STRATIFIED_SAMPLING"}


def _need():
    if not HAS_GEOX:
        raise ImportError("Нужна библиотека Meridian GeoX: pip install meridian-geox (Python ≥ 3.10).")


def to_geox_frame(panel: gt.GeoPanel, spend: gt.GeoPanel | None = None) -> tuple[pd.DataFrame, list[str]]:
    """GeoPanel → длинная таблица для GeoX. GeoX не принимает пропуски: дата, где пропущено хоть одно
    гео, убирается во всех гео (правило скила: даты сбоя исключаются целиком). Возвращает (df, removed_dates)."""
    Y = panel.values
    ok = ~np.isnan(Y).any(1)
    if spend is not None:
        if not (np.array_equal(spend.dates, panel.dates) and np.array_equal(spend.geos, panel.geos)):
            raise ValueError("Панель расходов должна совпадать с панелью метрики по датам и гео.")
        ok &= ~np.isnan(spend.values).any(1)
        if np.nanmin(spend.values) < 0:
            raise ValueError("Отрицательный расход: GeoX его не примет.")
    removed = [str(d) for d in panel.dates[~ok]]
    T, G = int(ok.sum()), panel.G
    df = pd.DataFrame({"date": np.repeat(pd.to_datetime(panel.dates[ok]), G),
                       "location": np.tile(panel.geos.astype(str), T),
                       "conversions": Y[ok].ravel().astype(float)})
    if spend is not None:
        df["spend"] = spend.values[ok].ravel().astype(float)
    return df, removed


def geox_quality(panel: gt.GeoPanel, spend: gt.GeoPanel | None = None, analysis: bool = False) -> dict:
    """Проверки данных GeoX: превышение 500 гео, > 30% пропущенных дней, дубли, гео с расходом и без
    отклика, даты-выбросы (LOO-регрессия по времени, IQR × 3), > 50% нулей. Дополняет panel_quality_report:
    GeoX не ищет недолёты данных отдельного гео."""
    _need()
    df, removed = to_geox_frame(panel, spend)
    cfg = geox.QualityCheckConfig()
    r = (geox.check_analysis_data_quality if analysis else geox.check_design_data_quality)(df, cfg)
    return {"metrics": r.quality_metrics, "outlier_geos": sorted(r.outlier_geos),
            "outlier_dates": sorted(str(pd.Timestamp(d).date()) for d in r.outlier_dates),
            "dates_removed_for_missing": removed}


def geox_design(panel: gt.GeoPanel, test_days: int = 28, experiment: str = "holdback", rule: str = "stratified",
                control_only: Sequence[str] = (), exclude: Sequence[str] = (), exclude_dates: Sequence = (),
                max_treat_volume: float | None = 0.3, budget: float | None = None, budget_pct: float | None = None,
                cost_per_incremental: float = 1.0, alpha: float = 0.1, power: float = 0.8, two_sided: bool = True,
                cells: int = 1, output_count: int = 10, num_strata: int = 4, seed: int = 42,
                spend: gt.GeoPanel | None = None, exclude_geos_no_response: bool = True,
                exclude_outlier_dates: bool = True, **advanced) -> dict:
    """Дизайн гео-теста в Meridian GeoX (TBR) с ограничениями из этапов 2–3 скила.

    experiment: holdback | go_dark | heavy_up (go_dark/heavy_up требуют spend и budget_pct).
    rule: stratified (по умолчанию в GeoX) | random. control_only → included_control_geos,
    exclude → excluded_geos (буферы, аномальные), max_treat_volume → max_conversions_percent.
    cost_per_incremental = 1 / целевой iROAS. advanced — параметры DesignConfig (n_candidates и др.).
    Возвращает: design_set, metrics (таблица GeoX), best (первый дизайн), treat_geos, control_geos.
    """
    _need()
    df, removed = to_geox_frame(panel, spend)
    exp_type = getattr(geox.ExperimentType, _EXP[experiment])
    cfg = geox.DesignConfig(
        experiment_duration=dt.timedelta(days=int(test_days)), experiment_types=exp_type,
        methodology=geox.Methodology.TBR, geo_assignment_rule=getattr(geox.GeoAssignmentRule, _RULE[rule]),
        cell_count=cells, alpha=alpha, power=power,
        test_type=geox.TestType.TWO_SIDED if two_sided else geox.TestType.ONE_SIDED,
        design_output_count=output_count, cost_per_incremental_conversion=cost_per_incremental,
        num_strata=num_strata, seed=seed, **advanced)
    bud = None
    if budget is not None or budget_pct is not None:
        bud = geox.Budget(budget=budget, budget_pct=budget_pct)
    cons = geox.Constraints(included_control_geos=set(map(str, control_only)), excluded_geos=set(map(str, exclude)),
                            excluded_dates={pd.Timestamp(d) for d in exclude_dates}, budget_constraint=bud,
                            max_conversions_percent=max_treat_volume)
    qc = geox.QualityCheckConfig(exclude_geos_no_response=exclude_geos_no_response,
                                 exclude_outlier_dates=exclude_outlier_dates)
    ds = geox.run_design(df, cfg, cons, qc)
    m = ds.design_metrics.reset_index(drop=True)
    best = ds.designs[m.design_id.iloc[0]]
    cell = next(iter(best.designs))
    return {"design_set": ds, "metrics": m, "best": best,
            "treat_geos": sorted(best.designs[cell].treatment_geos), "control_geos": sorted(best.control_geos),
            "excluded_geos": sorted(best.excluded_geos),
            "excluded_dates": sorted(str(pd.Timestamp(d).date()) for d in best.excluded_dates),
            "dates_removed_for_missing": removed}


def save_design(design, path: str | Path) -> None:
    """Сохранить дизайн GeoX в JSON до запуска (анализ — только по этому файлу: повторный run_design
    может выбрать другие гео)."""
    Path(path).write_text(design.export_to_json())


def load_design(path: str | Path):
    _need()
    return geox.Design.load_from_json(Path(path).read_text())


_SIM_KEYS = frozenset(inspect.signature(gt.simulate_design).parameters) - {"panel", "law", "method", "test_len",
                                                                           "cost_per_incremental"}
_SHARED_KEYS = frozenset({"alpha", "power", "seed"})


def design_options(variants: Sequence[Mapping], panel: gt.GeoPanel | None = None, test_len: int = 28,
                   cost_per_incremental: float | None = None, **sim_kw) -> pd.DataFrame:
    """Таблица вариантов дизайна, отсортированная по MDE.

    Каждый вариант — dict: label, method ("geox" — TBR в Meridian GeoX; "did" | "sc" | "sdid" | "tm" —
    альтернативы скила), panel (по умолчанию общий), test_len и:
    - для geox — любые аргументы geox_design (rule, experiment, control_only, exclude, budget…);
    - для альтернатив — law (AssignmentLaw) и аргументы simulate_design.
    Общие **kw раздаются по адресу: аргументы simulate_design — альтернативам, остальные — GeoX.
    MDE GeoX — его плацебо-оценка; MDE альтернатив — симуляция на истории (simulate_design).
    Оба — относительный lift при α = 10% и мощности 80%.
    """
    rows = []
    for v in variants:
        p = v.get("panel", panel)
        tl = v.get("test_len", test_len)
        method = v.get("method", "geox")
        try:
            if method == "geox":
                kw = {k: x for k, x in sim_kw.items() if k not in _SIM_KEYS or k in _SHARED_KEYS}
                kw.update({k: x for k, x in v.items() if k not in ("label", "panel", "method", "test_len")})
                if cost_per_incremental is not None:
                    kw.setdefault("cost_per_incremental", cost_per_incremental)
                r = geox_design(p, test_days=tl, **kw)
                m = r["metrics"].iloc[0]
                rows.append({"label": v.get("label", ""), "method": "GeoX " + str(m.design_methodology),
                             "test_len": tl, "geos": p.G, "treat_geos": int(m.treatment_geo_count),
                             "treat_volume_share": float(m.treatment_conversions_pct) / 100, "mde": float(m.mde),
                             "mde_abs_per_day": float(m.mde_abs), "r2": float(m.r2), "aa_p": float(m["p_value (AA)"]),
                             "budget": float(m.budget), "design": r["best"], "warning": None})
            else:
                kw = {k: x for k, x in sim_kw.items() if k in _SIM_KEYS}
                kw.update({k: v[k] for k in v if k in _SIM_KEYS})
                r = gt.simulate_design(p, v["law"], method, test_len=tl, cost_per_incremental=cost_per_incremental, **kw)
                rows.append({"label": v.get("label", ""), "method": method, "test_len": tl, "geos": p.G,
                             "treat_volume_share": r["treat_volume_share"], "mde": r["mde"],
                             "mde_abs_per_day": r["mde_abs"] / tl, "aa_bias": r["aa_bias"],
                             "budget": r.get("budget"), "design": None, "warning": r.get("warning")})
        except (ValueError, ImportError) as ex:
            rows.append({"label": v.get("label", ""), "method": method, "warning": str(ex)})
    return pd.DataFrame(rows).sort_values("mde", na_position="last").reset_index(drop=True)


def geox_analyze(panel: gt.GeoPanel, design, test_start, test_end, pretest_end=None, exclude_dates: Sequence = (),
                 spend: gt.GeoPanel | None = None, alpha: float | None = None, two_sided: bool | None = None,
                 exclude_outlier_dates: bool = False, cell: str | None = None) -> dict:
    """Анализ теста в Meridian GeoX. exclude_dates — даты сбоя (во всех гео). Даты с пропусками
    исключаются автоматически (to_geox_frame). По умолчанию GeoX сам не выкидывает даты-выбросы
    в анализе (exclude_outlier_dates=False), чтобы решение об исключении принимал человек.
    Возвращает lift (абсолютный), percent_lift, интервалы, p-value, iCPD (если есть spend), iROAS = 1/iCPD,
    кумулятивный эффект и сам объект AnalysisResult (нужен для калибровки Meridian)."""
    _need()
    cell = cell or next(iter(design.designs))
    all_treatment = {g for arm in design.designs.values() for g in arm.treatment_geos}
    geos = sorted(all_treatment | set(design.control_geos))
    panel = panel.subset(geos=geos, end=test_end)
    if spend is not None:
        spend = gt.GeoPanel(panel.dates, panel.geos,
                            spend.to_frame().reindex(index=pd.to_datetime(panel.dates),
                                                     columns=panel.geos).to_numpy(), spend.name, spend.meta)
    design_exclusions = list(design.excluded_dates)
    df, removed = to_geox_frame(panel, spend)
    coverage = gt.analysis_coverage(panel, geos, test_start, test_end,
                                    list(exclude_dates) + design_exclusions)
    coverage["missing_spend_dates"] = (
        gt.analysis_coverage(spend, geos, test_start, test_end,
                             list(exclude_dates) + design_exclusions)["missing_dates"]
        if spend is not None else [])
    if coverage["missing_spend_dates"]:
        coverage["complete"] = False
        missing_spend = set(coverage["missing_spend_dates"])
        coverage["used_dates"] = [d for d in coverage["used_dates"] if d not in missing_spend]
    if not coverage["used_dates"]:
        raise ValueError("Нет полных дат теста по метрике и расходам.")
    kw = {}
    if alpha is not None:
        kw["alpha"] = alpha
    if two_sided is not None:
        kw["test_type"] = geox.TestType.TWO_SIDED if two_sided else geox.TestType.ONE_SIDED
    if pretest_end is not None:
        kw["pretest_end_date"] = pd.Timestamp(pretest_end)
    excl = {pd.Timestamp(d) for d in list(exclude_dates) + removed}
    cfg = geox.AnalysisConfig(design=design, analysis_start_date=pd.Timestamp(test_start),
                              analysis_end_date=pd.Timestamp(test_end), excluded_dates=excl, **kw)
    qc = geox.QualityCheckConfig(exclude_geos_no_response=False, exclude_outlier_dates=exclude_outlier_dates)
    res = geox.analyze(df, cfg, qc)
    library_excluded = {str(pd.Timestamp(d).date()) for d in res.excluded_dates}
    newly_excluded = sorted(library_excluded.intersection(coverage["used_dates"]))
    if newly_excluded:
        coverage["used_dates"] = [d for d in coverage["used_dates"] if d not in library_excluded]
        coverage["excluded_dates"] = sorted(set(coverage["excluded_dates"]).union(newly_excluded))
        coverage["complete"] = False
    m = res.results[cell]
    out = {"lift": m.lift.point_estimate, "lift_ci": (m.lift.lower_bound, m.lift.upper_bound),
           "percent_lift": m.percent_lift.point_estimate,
           "percent_lift_ci": (m.percent_lift.lower_bound, m.percent_lift.upper_bound),
           "p_value": m.percent_lift.p_value, "sd": m.percent_lift.standard_deviation,
           "cumulative": m.cumulative_lift, "counterfactual": m.counterfactual_conversions,
           "excluded_dates": sorted(str(pd.Timestamp(d).date()) for d in res.excluded_dates),
           "coverage": coverage, "cell": cell, "result": res}
    if m.icpd is not None and panel.meta.get("additive") is not False:
        out["icpd"] = m.icpd.point_estimate
        out["icpd_ci"] = (m.icpd.lower_bound, m.icpd.upper_bound)
        if panel.meta.get("outcome_type") == "revenue" and np.isfinite(m.icpd.point_estimate) and m.icpd.point_estimate:
            out["iroas"] = 1.0 / m.icpd.point_estimate
            lo, hi = out["icpd_ci"]
            if lo is not None and hi is not None and np.isfinite([lo, hi]).all() and lo * hi > 0:
                out["iroas_ci"] = (1.0 / hi, 1.0 / lo)
    return out


def law_from_geox_design(design, panel: gt.GeoPanel) -> gt.AssignmentLaw:
    """Закон назначения скила, близкий к дизайну GeoX: та же доля тестовых гео среди доступных, те же
    «всегда в контроле» и исключённые. Этот закон не воспроизводит отбор GeoX и применяется
    только для описательного плацебо. Формальный вывод требует фактического закона назначения."""
    cell = next(iter(design.designs))
    treat = set(design.designs[cell].treatment_geos)
    cons = design.constraints
    ctrl_only = set(cons.included_control_geos) if cons is not None else set()
    excluded = set(design.excluded_geos)
    elig = [g for g in panel.geos if g not in ctrl_only and g not in excluded]
    return gt.AssignmentLaw(rule="random", share=len(treat & set(elig)) / max(1, len(elig)),
                            control_only=sorted(ctrl_only), exclude=sorted(excluded))


def _row(name, value, ok, note):
    return {"check": name, "result": value, "status": "ok" if ok else ("flag" if ok is False else "info"), "note": note}


def validity_checks(panel: gt.GeoPanel, design, test_start, test_end, main: dict | None = None,
                    spend: gt.GeoPanel | None = None, exclude_dates: Sequence = (),
                    placebo_panels: Mapping[str, gt.GeoPanel] | None = None, near_control: Sequence[str] = (),
                    fake_shifts: Sequence[int] | None = None, pre_lengths: Sequence[int] | None = None,
                    alt_methods: Sequence[str] = ("did", "sdid"), n_perm: int = 300, alpha: float = 0.1,
                    seed: int = 0, delivery_audit: Mapping | None = None) -> dict:
    """Проверки валидности результата GeoX. Каждая отвечает на вопрос «можно ли верить эффекту».

    1. Фейковый запуск (GeoX на данных ДО теста, окно той же длины, сдвинутое назад на fake_shifts дней):
       эффекта быть не должно. Значимый «эффект» → дизайн ловит шум, интервалы занижены.
    2. Плацебо по регионам (DiD, приближённый закон law_from_geox_design):
       описательное сравнение со случайными назначениями без воспроизведения отбора GeoX.
    3. Плацебо во времени (те же гео, прошлые окна, DiD): эффект против обычных расхождений этих гео.
    4. Плацебо-метрика (placebo_panels): метрика, на которую воздействие влиять не должно (другая
       категория, органический трафик, регион вне таргетинга). Значимый эффект → дело не в рекламе.
    5. Пре-тренды: расходятся ли тест и контроль до запуска (наклон log-отношения, перестановочный p по случайным разбиениям).
    6. Чувствительность к длине предпериода (GeoX с укороченной историей) и к исключённым датам.
    7. Другие методы (DiD, SDID скила): совпадает ли знак и порядок эффекта.
    8. Leave-one-out (DiD): не держится ли эффект на одном регионе.
    9. Перетекания (если задан near_control) и недолёты данных в тесте по группам.
    Возвращает подробности и таблицу summary (check, result, status ok/flag/info, note).
    """
    ts, te = pd.Timestamp(test_start), pd.Timestamp(test_end)
    test_len = (te - ts).days + 1
    cell = (main or {}).get("cell") or next(iter(design.designs))
    treat_geos = sorted(design.designs[cell].treatment_geos)
    control_geos = sorted(design.control_geos)
    main = main or geox_analyze(panel, design, ts, te, exclude_dates=exclude_dates, spend=spend, alpha=alpha)
    rows = [_row("Основной результат GeoX", f"lift {main['percent_lift']:+.2%} "
                 f"({main['percent_lift_ci'][0]:+.2%}…{main['percent_lift_ci'][1]:+.2%}), p = {main['p_value']:.3f}", None,
                 "интервал GeoX")]
    out: dict = {"main": main}
    coverage = main.get("coverage")
    if coverage is not None:
        rows.append(_row("Покрытие планового тестового периода",
                         f"{len(coverage['used_dates'])} из {coverage['expected_dates']}",
                         coverage["complete"], "при пропусках показать даты, группы и статус догрузки"))
    out["ad_delivery"] = delivery_audit if delivery_audit is not None else {"status": "unverified"}
    delivery_status = out["ad_delivery"]["status"]
    rows.append(_row("Сопоставимость рекламной доставки", delivery_status,
                     True if delivery_status == "ok" else (False if delivery_status in ("flag", "incomplete") else None),
                     "сверить микс, факт расходов, охват и настройки по группам"))
    p = panel
    effective_exclusions = sorted(set(map(str, exclude_dates)) | set(main.get("excluded_dates", [])))
    if effective_exclusions:
        p, _ = gt.clean_panel(panel, drop_dates=effective_exclusions)
    pre = p.date_mask(None, ts - pd.Timedelta(days=1))
    post = p.date_mask(ts, te)

    # 1. фейковый запуск
    fake_shifts = fake_shifts or (test_len, 2 * test_len)
    fakes = []
    hist = p.subset(end=str((ts - pd.Timedelta(days=1)).date()))
    for sh in fake_shifts:
        fs = ts - pd.Timedelta(days=sh)
        fe = fs + pd.Timedelta(days=test_len - 1)
        if (fs - pd.Timestamp(str(hist.dates[0]))).days < 2 * test_len:
            continue
        try:
            r = geox_analyze(hist, design, fs, fe, pretest_end=fs - pd.Timedelta(days=1), cell=cell)
            fakes.append({"start": str(fs.date()), "lift": r["percent_lift"], "ci": r["percent_lift_ci"],
                          "p_value": r["p_value"]})
        except Exception as ex:  # noqa: BLE001
            fakes.append({"start": str(fs.date()), "error": str(ex)[:200]})
    out["fake_launch"] = fakes
    for f in fakes:
        if "p_value" in f:
            rows.append(_row(f"Фейковый запуск {f['start']}", f"lift {f['lift']:+.2%}, p = {f['p_value']:.3f}",
                             f["p_value"] >= alpha, "эффекта быть не должно"))

    # 2. плацебо по регионам
    law = law_from_geox_design(design, p)
    try:
        if cell != next(iter(design.designs)):
            raise ValueError("Описательное плацебо рассчитано только для первой ячейки дизайна.")
        rt = gt.randomization_test(p, treat_geos, law, pre, post, "did", n_perm=n_perm, seed=seed)
        out["placebo_geo"] = rt
        rows.append(_row("Плацебо по регионам (DiD, случайные назначения)",
                         f"lift {rt['lift']:+.2%} ({rt['ci_lift'][0]:+.2%}…{rt['ci_lift'][1]:+.2%}), p = {rt['p_value']:.3f}",
                         None, "описательное плацебо; фактический отбор GeoX не воспроизведён"))
    except ValueError as ex:
        out["placebo_geo"] = {"error": str(ex)}

    # 3. плацебо во времени
    def diagnostic(check):
        try:
            return check()
        except ValueError as ex:
            return {"error": str(ex)}

    tp = diagnostic(lambda: gt.time_placebo_test(p, treat_geos, control_geos, pre, post, "did"))
    out["placebo_time"] = {k: v for k, v in tp.items() if k != "placebo_lifts"}
    if "p_value" in tp:
        rows.append(_row("Плацебо во времени (DiD, прошлые окна)", f"p = {tp['p_value']:.3f}, окон {tp['n_windows']}",
                         None, "эффект против обычных расхождений этих гео"))

    # 4. плацебо-метрика
    out["placebo_metrics"] = {}
    for name, pp in (placebo_panels or {}).items():
        try:
            r = geox_analyze(pp, design, ts, te, exclude_dates=exclude_dates, cell=cell)
            out["placebo_metrics"][name] = {"lift": r["percent_lift"], "ci": r["percent_lift_ci"], "p_value": r["p_value"]}
            rows.append(_row(f"Плацебо-метрика «{name}»", f"lift {r['percent_lift']:+.2%}, p = {r['p_value']:.3f}",
                             r["p_value"] >= alpha, "воздействие не должно её менять"))
        except Exception as ex:  # noqa: BLE001
            out["placebo_metrics"][name] = {"error": str(ex)[:200]}

    # 5. пре-тренды
    pt = diagnostic(lambda: gt.pretrend_test(p, treat_geos, control_geos, pre, test_len=test_len))
    out["pretrend"] = pt
    if "error" not in pt:
        rows.append(_row("Пре-тренды теста и контроля",
                         f"расхождение {pt['drift_per_test']:+.2%}, описательное p = {pt['p_value']:.3f}",
                         None, "сравнить величину дрейфа с заранее заданным бизнес-порогом"))

    # 6. чувствительность к предпериоду и исключённым датам
    first = pd.Timestamp(str(p.dates[0]))
    avail = (ts - first).days
    pre_lengths = pre_lengths or sorted({max(3 * test_len, avail // 2), avail})
    sens = []
    for L in pre_lengths:
        if L > avail or L < 3 * test_len:
            continue
        sub = panel.subset(start=str((ts - pd.Timedelta(days=L)).date()))
        try:
            r = geox_analyze(sub, design, ts, te, exclude_dates=exclude_dates, cell=cell)
            sens.append({"pre_days": L, "lift": r["percent_lift"], "ci": r["percent_lift_ci"]})
        except Exception as ex:  # noqa: BLE001
            sens.append({"pre_days": L, "error": str(ex)[:200]})
    out["pre_length_sensitivity"] = sens
    ls = [s["lift"] for s in sens if "lift" in s]
    if ls:
        rows.append(_row("Чувствительность к длине предпериода", "lift " + ", ".join(f"{x:+.2%}" for x in ls),
                         (max(ls) - min(ls)) < max(abs(main["percent_lift"]), 0.01), "оценка не должна прыгать"))
    if len(exclude_dates):
        try:
            r = geox_analyze(panel, design, ts, te, spend=spend, cell=cell)
            out["with_excluded_dates"] = r["percent_lift"]
            rows.append(_row("С датами сбоя (без исключения)", f"lift {r['percent_lift']:+.2%}", None,
                             "показать рядом с основным"))
        except Exception as ex:  # диагностический прогон может завершиться внутри GeoX
            out["with_excluded_dates"] = {"error": str(ex)[:200]}

    # 7. другие методы
    ctrl = p.mask(control_geos)
    trt = p.mask(treat_geos)
    alts = {}
    for mth in alt_methods:
        try:
            alts[mth] = gt.estimate_effect(p.values, trt, ctrl, pre, post, mth)["lift"]
        except ValueError as ex:
            alts[mth] = str(ex)
    out["alt_methods"] = alts
    num = [x for x in alts.values() if isinstance(x, float)]
    if num:
        same_sign = all(np.sign(x) == np.sign(main["percent_lift"]) for x in num)
        rows.append(_row("Другие методы (" + ", ".join(alts) + ")", ", ".join(f"{k} {v:+.2%}" for k, v in alts.items()
                                                                              if isinstance(v, float)),
                         same_sign, "знак и порядок должны совпадать с GeoX"))

    # 8. leave-one-out
    loo = diagnostic(lambda: gt.leave_one_out(p, treat_geos, control_geos, pre, post, "did", top=5))
    out["leave_one_out"] = loo
    if isinstance(loo, pd.DataFrame) and len(loo):
        rows.append(_row("Leave-one-out (DiD, крупнейшие гео)", f"lift от {loo.lift.min():+.2%} до {loo.lift.max():+.2%}",
                         bool((np.sign(loo.lift) == np.sign(main["percent_lift"])).all()), "эффект не на одном регионе"))

    # 9. перетекания и недолёты
    if len(near_control):
        sc = diagnostic(lambda: gt.spillover_check(p, treat_geos, control_geos, near_control, pre, post, "did"))
        out["spillover"] = sc
        if "error" not in sc:
            rows.append(_row("Перетекания в соседние регионы", f"соседи vs далёкие {sc['near_control_vs_far']:+.2%}",
                             None, sc["note"]))
    dq = gt.panel_quality_report(panel.subset(end=str(te.date())))
    gaps = [g for g in dq["gaps"] if pd.Timestamp(g["end"]) >= ts]
    gt_, gc_ = [g for g in gaps if g["geo"] in treat_geos], [g for g in gaps if g["geo"] in control_geos]
    out["gaps_in_test"] = {"treat": gt_, "control": gc_}
    rows.append(_row("Недолёты данных в тесте", f"в тесте {len(gt_)}, в контроле {len(gc_)}", not (gt_ or gc_),
                     "исключить даты во всех гео и показать с ними и без"))
    for name, result in out.items():
        if isinstance(result, dict) and "error" in result:
            rows.append(_row(name, result["error"], None, "проверка недоступна"))
    out["summary"] = pd.DataFrame(rows)
    return out


def meridian_calibration(channel: str, kpi_type: str = "revenue") -> str:
    """Код калибровки Meridian результатом GeoX (holdback / go-dark, одна ячейка, нужен spend в анализе)."""
    return f'''from meridian.model.calibration.prior_builder import CalibrationBuilder
builder = CalibrationBuilder(input_data)            # InputData модели Meridian
builder.with_meridian_geox_experiment_result(
    channel_name="{channel}",
    geox_results=main["result"],                    # AnalysisResult из geox_analyze
    experiment_kpi_types="{kpi_type}")             # "revenue" или "non-revenue"
roi_priors = builder.build()
# Meridian откажет, если эффект значимо отрицательный или без валидной ошибки; heavy-up как средний ROI не подходит.'''
