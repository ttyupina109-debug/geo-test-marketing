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

__all__ = ["HAS_GEOX", "to_geox_frame", "sparse_geos", "geox_quality", "geox_design", "design_options", "save_design",
           "load_design", "geox_analyze", "geox_ratio_analyze", "validity_checks", "data_tail_check", "spend_plan_check", "seasonal_aa_check", "click_leakage_check",
           "meridian_calibration", "law_from_geox_design", "decision_rule"]

_EXP = {"holdback": "HOLDBACK", "go_dark": "GO_DARK", "heavy_up": "HEAVY_UP"}
_RULE = {"random": "RANDOM", "stratified": "STRATIFIED_SAMPLING"}


def _need():
    if not HAS_GEOX:
        raise ImportError("Нужна библиотека Meridian GeoX: pip install meridian-geox (Python ≥ 3.10).")


def to_geox_frame(panel: gt.GeoPanel, spend: gt.GeoPanel | None = None,
                  geos: Sequence[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """GeoPanel → длинная таблица для GeoX. GeoX не принимает пропуски: дата, где пропущено хоть одно
    из гео `geos` (по умолчанию все), убирается во всех гео (правило скила: даты сбоя исключаются целиком).
    Пропуски гео вне `geos` (исключённых из дизайна) даты не убирают: эти гео идут в таблицу с нулями
    на месте пропусков и в расчёт не входят. Возвращает (df, removed_dates)."""
    use = np.ones(panel.G, bool) if geos is None else np.isin(panel.geos, list(map(str, geos)))
    Y = panel.values.copy()
    ok = ~np.isnan(Y[:, use]).any(1)
    Y[:, ~use] = np.nan_to_num(Y[:, ~use])
    if spend is not None:
        if not (np.array_equal(spend.dates, panel.dates) and np.array_equal(spend.geos, panel.geos)):
            raise ValueError("Панель расходов должна совпадать с панелью метрики по датам и гео.")
        ok &= ~np.isnan(spend.values[:, use]).any(1)
        if np.nanmin(spend.values) < 0:
            raise ValueError("Отрицательный расход: GeoX его не примет.")
    removed = [str(d) for d in panel.dates[~ok]]
    T, G = int(ok.sum()), panel.G
    df = pd.DataFrame({"date": np.repeat(pd.to_datetime(panel.dates[ok]), G),
                       "location": np.tile(panel.geos.astype(str), T),
                       "conversions": Y[ok].ravel().astype(float)})
    if spend is not None:
        df["spend"] = np.nan_to_num(spend.values[ok]).ravel().astype(float)
    return df, removed


def sparse_geos(panel: gt.GeoPanel, max_missing: float = 0.1) -> dict:
    """Гео, у которых пропущено больше max_missing дат (новые регионы, открытые посреди истории,
    закрытые, долго без выгрузки). Если их оставить, to_geox_frame выкинет эти даты во ВСЕХ гео:
    один регион, открытый полгода назад, срежет полгода истории. Возвращает {гео: доля пропусков}."""
    miss = np.isnan(panel.values).mean(0)
    return {str(g): float(m) for g, m in zip(panel.geos, miss) if m > max_missing}


def _check_additive(panel: gt.GeoPanel, allow: bool) -> None:
    if panel.meta.get("additive") is False and not allow:
        raise ValueError(f"Метрика «{panel.name}» неаддитивна (доля, перцентиль, средний чек): GeoX складывает "
                         "метрику по регионам, и сумма долей смысла не имеет. Анализируйте числитель и знаменатель "
                         "(например repeat_buyers_30d и cohort_size) — geox_ratio_analyze — или передайте "
                         "allow_nonadditive=True, если понимаете последствия.")


def _design_geos(design) -> tuple[list[str], list[str]]:
    cell = next(iter(design.designs))
    return sorted(design.designs[cell].treatment_geos), sorted(design.control_geos)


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
                exclude_outlier_dates: bool = True, max_missing: float | None = 0.1,
                allow_nonadditive: bool = False, **advanced) -> dict:
    """Дизайн гео-теста в Meridian GeoX (TBR) с ограничениями из этапов 2–3 скила.

    max_missing: гео с долей пропущенных дат больше этой (sparse_geos) исключаются из дизайна, а не
    срезают историю всем (None — не исключать). Список — в sparse_excluded.

    experiment: holdback | go_dark | heavy_up (go_dark/heavy_up требуют spend и budget_pct).
    rule: stratified (по умолчанию в GeoX) | random. control_only → included_control_geos,
    exclude → excluded_geos (буферы, аномальные), max_treat_volume → max_conversions_percent.
    cost_per_incremental = 1 / целевой iROAS. advanced — параметры DesignConfig (n_candidates и др.).
    Возвращает: design_set, metrics (таблица GeoX), best (первый дизайн), treat_geos, control_geos.
    """
    _need()
    _check_additive(panel, allow_nonadditive)
    sparse = sparse_geos(panel, max_missing) if max_missing is not None else {}
    sparse = {g: m for g, m in sparse.items() if g not in set(map(str, control_only))}
    exclude = sorted(set(map(str, exclude)) | set(sparse))
    df, removed = to_geox_frame(panel, spend, geos=[g for g in panel.geos if g not in set(exclude)])
    if len(removed) > 0.2 * panel.T:
        raise ValueError(f"Из-за пропусков убрано {len(removed)} из {panel.T} дат. Восстановите недолёты истории "
                         "(clean_panel, impute='share') или исключите гео с пропусками.")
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
    cons = geox.Constraints(included_control_geos=set(map(str, control_only)), excluded_geos=set(exclude),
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
            "treat_geos_by_cell": {c: sorted(arm.treatment_geos) for c, arm in best.designs.items()},
            "design_data_end": str(panel.dates[-1]),
            "excluded_geos": sorted(best.excluded_geos),
            "excluded_dates": sorted(str(pd.Timestamp(d).date()) for d in best.excluded_dates),
            "dates_removed_for_missing": removed, "sparse_excluded": sparse,
            "excluded_by_user": sorted(set(map(str, exclude)) - set(sparse))}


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
    effect_at_mde_total — эффект размера MDE в единицах метрики за весь тест: для holdback/heavy-up —
    сколько дополнительной выручки (заказов) должен дать тест, чтобы его увидеть; для go-dark — сколько
    вы потеряете за тест, если эффект рекламы равен MDE (цена эксперимента).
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
                             "budget": float(m.budget), "effect_at_mde_total": float(m.mde_abs) * tl,
                             "design": r["best"], "warning": None})
            else:
                kw = {k: x for k, x in sim_kw.items() if k in _SIM_KEYS}
                kw.update({k: v[k] for k in v if k in _SIM_KEYS})
                r = gt.simulate_design(p, v["law"], method, test_len=tl, cost_per_incremental=cost_per_incremental, **kw)
                rows.append({"label": v.get("label", ""), "method": method, "test_len": tl, "geos": p.G,
                             "treat_volume_share": r["treat_volume_share"], "mde": r["mde"],
                             "mde_abs_per_day": r["mde_abs"] / tl, "effect_at_mde_total": r["mde_abs"],
                             "aa_bias": r["aa_bias"],
                             "budget": r.get("budget"), "design": None, "warning": r.get("warning")})
        except (ValueError, ImportError) as ex:
            rows.append({"label": v.get("label", ""), "method": method, "warning": str(ex)})
    return pd.DataFrame(rows).sort_values("mde", na_position="last").reset_index(drop=True)


def geox_analyze(panel: gt.GeoPanel, design, test_start, test_end, pretest_end=None, exclude_dates: Sequence = (),
                 spend: gt.GeoPanel | None = None, alpha: float | None = None, two_sided: bool | None = None,
                 exclude_outlier_dates: bool = False, cell: str | None = None, kpi: str | None = None,
                 max_test_days_lost: float = 0.25, allow_nonadditive: bool = False) -> dict:
    """Анализ теста в Meridian GeoX. exclude_dates — даты сбоя (во всех гео). Даты с пропусками
    исключаются автоматически (to_geox_frame). По умолчанию GeoX сам не выкидывает даты-выбросы
    в анализе (exclude_outlier_dates=False), чтобы решение об исключении принимал человек.
    Возвращает lift (абсолютный), percent_lift, интервалы, p-value, iCPD (если есть spend), iROAS = 1/iCPD,
    кумулятивный эффект и сам объект AnalysisResult (нужен для калибровки Meridian).

    kpi: "revenue" (iROAS = 1 / iCPD) или "conversions" (заказы, клиенты: iROAS не считается, есть
    cost_per_incremental = iCPD). По умолчанию — meta['outcome_type'] панели, иначе "conversions".
    Расход нужен только в окне теста: пропуски расхода в предпериоде не вырезают даты метрики (ошибка).
    Пропуски проверяются только по гео дизайна. Если из окна теста ушло > max_test_days_lost дней
    (сбой, метрика не созрела — когортные NaN), анализ останавливается с понятной ошибкой.
    lift — эффект за проанализированные дни. lift_total_scaled (с интервалом) — сценарий «эффект в
    исключённые дни был таким же»; для дней разгона автостратегии он завышен, решение — по lift."""
    _need()
    _check_additive(panel, allow_nonadditive)
    cell = cell or next(iter(design.designs))
    if cell not in design.designs:
        raise ValueError(f"Нет ячейки {cell!r}; в дизайне: {list(design.designs)}.")
    all_treatment = {g for arm in design.designs.values() for g in arm.treatment_geos}
    geos = sorted(all_treatment | set(design.control_geos))
    missing_geos = sorted(set(geos) - set(map(str, panel.geos)))
    if missing_geos:
        raise ValueError(f"В данных нет гео дизайна: {missing_geos}. Проверьте выгрузку (переименование, "
                         "нет данных по региону); без них анализ по этому дизайну невозможен.")
    ts_, te_ = pd.Timestamp(test_start), pd.Timestamp(test_end)
    if pd.Timestamp(str(panel.dates[-1])) < te_:
        raise ValueError(f"Данные заканчиваются {panel.dates[-1]}, а тест — {te_.date()}: дождитесь выгрузки "
                         "или укажите test_end по последнему полному дню.")
    panel = panel.subset(geos=geos, end=test_end)
    if spend is not None:
        spend = gt.GeoPanel(panel.dates, panel.geos,
                            spend.to_frame().reindex(index=pd.to_datetime(panel.dates),
                                                     columns=panel.geos).to_numpy(), spend.name, spend.meta)
    design_exclusions = list(design.excluded_dates)
    if spend is not None:
        gi = panel.mask(geos)
        kpi_ok = ~np.isnan(panel.values[:, gi]).any(1)
        spend_gap = kpi_ok & np.isnan(spend.values[:, gi]).any(1) & (panel.dates < np.datetime64(ts_.date(), "D"))
        if spend_gap.any():
            raise ValueError(f"Расход пропущен на {int(spend_gap.sum())} датах предпериода "
                             f"({[str(d) for d in panel.dates[spend_gap][:3]]}…), где метрика есть. GeoX вырезал бы "
                             "эти даты из истории метрики. Догрузите расход, заполните нулями, если рекламы "
                             "действительно не было, или анализируйте без spend и считайте iROAS отдельно.")
    df, removed = to_geox_frame(panel, spend, geos=geos)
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
    in_test = panel.date_mask(ts_, te_)
    n_test = int(in_test.sum())
    lost = set(removed) | {str(pd.Timestamp(d).date()) for d in exclude_dates}
    lost_test = sorted(str(d) for d in panel.dates[in_test] if str(d) in lost)
    if n_test and len(lost_test) > max_test_days_lost * n_test:
        raise ValueError(f"Из {n_test} дней теста без данных или исключено {len(lost_test)} ({lost_test[:5]}…). "
                         "Если метрика когортная/повторная — она ещё не созрела (maturity_plan); если сбой — "
                         "дождитесь перевыгрузки.")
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
           "test_days": n_test, "test_days_analyzed": n_test - len(lost_test), "test_days_lost": lost_test,
           "coverage": coverage, "cell": cell, "result": res}
    if lost_test and n_test > len(lost_test):
        k = n_test / (n_test - len(lost_test))
        out["lift_total_scaled"] = out["lift"] * k
        if out.get("lift_ci") is not None and None not in out["lift_ci"]:
            out["lift_total_scaled_ci"] = (out["lift_ci"][0] * k, out["lift_ci"][1] * k)
    kpi = kpi or panel.meta.get("outcome_type")
    if kpi is None:
        kpi = "conversions"
        out.setdefault("warnings", []).append(
            "Тип метрики не задан: iROAS не считается. Для денежной метрики передайте kpi='revenue' "
            "(или meta['outcome_type']='revenue'); по имени панели тип не угадывается.")
    out["kpi"] = kpi
    if m.icpd is not None and panel.meta.get("additive") is not False:
        out["icpd"] = m.icpd.point_estimate
        out["icpd_ci"] = (m.icpd.lower_bound, m.icpd.upper_bound)
        out["cost_per_incremental"] = m.icpd.point_estimate
        if kpi == "revenue" and np.isfinite(m.icpd.point_estimate) and m.icpd.point_estimate:
            out["iroas"] = 1.0 / m.icpd.point_estimate
            lo, hi = out["icpd_ci"]
            if lo is not None and hi is not None and np.isfinite([lo, hi]).all() and lo * hi > 0:
                out["iroas_ci"] = (1.0 / hi, 1.0 / lo)
    return out


def geox_ratio_analyze(numerator: gt.GeoPanel, denominator: gt.GeoPanel, design, test_start, test_end,
                       exclude_dates: Sequence = (), **kw) -> dict:
    """Метрика-отношение (доля повторивших = повторившие / когорта, конверсия = заказы / сессии) через
    GeoX: числитель и знаменатель — отдельными аддитивными анализами НА ОДНИХ И ТЕХ ЖЕ датах (даты,
    пропущенные хоть в одной панели, исключаются в обеих: незрелые когорты пусты в числителе, но не в
    знаменателе). lift доли = (1 + lift числ.) / (1 + lift знам.) − 1 — точечная оценка; интервала
    GeoX не даёт, ориентир — интервалы числителя и знаменателя. Не считайте DiD на панели долей: доли
    по регионам не складываются.
    Ловушка состава: реклама привела больше новых клиентов (знаменатель вырос) — доля может упасть,
    хотя повторивших стало больше. Поэтому решение — по числителю, доля — как пояснение."""
    geos = sorted({g for arm in design.designs.values() for g in arm.treatment_geos} | set(design.control_geos))
    miss = set()
    for pnl in (numerator, denominator):
        sub = pnl.subset(geos=[g for g in geos if g in set(pnl.geos)])
        miss |= {str(d) for d in sub.dates[np.isnan(sub.values).any(1)]}
    excl = sorted(set(map(lambda d: str(pd.Timestamp(d).date()), exclude_dates)) | miss)
    n = geox_analyze(numerator, design, test_start, test_end, exclude_dates=excl, **kw)
    d = geox_analyze(denominator, design, test_start, test_end, exclude_dates=excl, **kw)
    if n["coverage"]["used_dates"] != d["coverage"]["used_dates"]:
        raise ValueError("Числитель и знаменатель проанализированы на разных датах: сверьте исключения GeoX.")
    share = (1 + n["percent_lift"]) / (1 + d["percent_lift"]) - 1
    note = ("доля упала, хотя числитель вырос: эффект состава (пришло больше «слабых» клиентов)"
            if share < 0 < n["percent_lift"] else "")
    return {"numerator": n, "denominator": d, "share_lift": share, "note": note,
            "dates_used": len(n["coverage"]["used_dates"])}


def law_from_geox_design(design, panel: gt.GeoPanel, cell: str | None = None) -> gt.AssignmentLaw:
    """Закон назначения скила, близкий к дизайну GeoX: та же доля тестовых гео среди доступных, те же
    «всегда в контроле» и исключённые. Этот закон не воспроизводит отбор GeoX и применяется
    только для описательного плацебо. Формальный вывод требует фактического закона назначения."""
    cell = cell or next(iter(design.designs))
    treat = set(design.designs[cell].treatment_geos)
    cons = design.constraints
    ctrl_only = set(cons.included_control_geos) if cons is not None else set()
    other_cells = {g for c, arm in design.designs.items() if c != cell for g in arm.treatment_geos}
    excluded = set(design.excluded_geos) | other_cells   # чужие тестовые гео не контроль и не плацебо
    elig = [g for g in panel.geos if g not in ctrl_only and g not in excluded]
    return gt.AssignmentLaw(rule="random", share=len(treat & set(elig)) / max(1, len(elig)),
                            control_only=sorted(ctrl_only), exclude=sorted(excluded))


def _row(name, value, ok, note, p=None, material=None, ci=None, margin=None):
    """ok: True → ok, False → flag, None → info. Если задан p, статус решается позже поправкой Холма
    по всем проверкам с p-value (_holm_status): флаг — только при значимости после поправки и
    существенном размере (material)."""
    st = "ok" if ok else ("flag" if ok is False else "info")
    weak = bool(ci is not None and margin is not None and None not in ci and (ci[0] < -margin or ci[1] > margin))
    return {"check": name, "result": value, "status": st, "note": note, "_p": p, "_material": material,
            "_weak": weak}


def _holm(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def _holm_status(rows: list, alpha: float) -> None:
    idx = [i for i, r in enumerate(rows) if r["_p"] is not None]
    if not idx:
        return
    adj = _holm([rows[i]["_p"] for i in idx])
    for i, a in zip(idx, adj):
        r = rows[i]
        r["p_holm"] = float(a)
        if a < alpha and r["_material"]:
            r["status"] = "flag"
        elif r["_p"] < alpha:
            r["status"] = "watch"
            r["note"] += " (значимо только без поправки на число проверок или эффект мал)"
        elif r.get("_weak"):
            r["status"] = "watch"
            r["note"] += " (незначимо, но интервал не исключает смещение больше порога: проверка слабая)"
        else:
            r["status"] = "ok"


# Флаги, которые ломают вывод (данные, доставка, фон до запуска), и флаги, которые его ослабляют.
BLOCKING_CHECKS = ("Покрытие", "Сопоставимость рекламной доставки", "Недолёты", "Всплески", "Хвост данных",
                   "Выполнение плана", "Фейковый запуск")


def _verdict(rows: list, main: dict, out: dict) -> dict:
    flags = [r["check"] for r in rows if r["status"] == "flag"]
    blocking = [f for f in flags if f.startswith(BLOCKING_CHECKS)]
    soft = [f for f in flags if f not in blocking]
    watch = [r["check"] for r in rows if r["status"] == "watch"]
    lo, hi = main["percent_lift_ci"]
    pg = out.get("placebo_geo", {})
    cons_zero = "ci_lift" in pg and pg["ci_lift"][0] <= 0 <= pg["ci_lift"][1]
    if blocking:
        v, why = "не доверять без разбора", "блокирующие флаги: " + "; ".join(blocking)
    elif soft:
        v, why = "осторожно", "ослабляющие флаги: " + "; ".join(soft)
    elif (lo > 0 or hi < 0) and cons_zero:
        v, why = "осторожно", "интервал GeoX без нуля, а описательное плацебо по регионам включает 0"
    elif watch:
        v, why = "можно опираться, с замечаниями", "насторожиться: " + "; ".join(watch)
    else:
        v, why = "можно опираться", "проверки без флагов"
    return {"check": "ВЕРДИКТ", "result": v, "status": "info", "note": why, "_p": None, "_material": None, "_weak": False}


def validity_checks(panel: gt.GeoPanel, design, test_start, test_end, main: dict | None = None,
                    spend: gt.GeoPanel | None = None, exclude_dates: Sequence = (),
                    placebo_panels: Mapping[str, gt.GeoPanel] | None = None, near_control: Sequence[str] = (),
                    fake_shifts: Sequence[int] | None = None, pre_lengths: Sequence[int] | None = None,
                    alt_methods: Sequence[str] = ("did", "sdid"), n_perm: int = 300, alpha: float = 0.1,
                    seed: int = 0, delivery_audit: Mapping | None = None, margin: float | None = None,
                    design_data_end=None) -> dict:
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
    10. Хвост данных (недогруженные последние дни) и, если есть spend, выполнение плана расходов.
    Статусы: ok, flag, watch (насторожиться), info. Проверки с p-value (фейковые запуски, плацебо-метрики,
    пре-тренды) идут с поправкой Холма на их число: флаг — только если значимо после поправки и размер
    существенный (≥ 25% от эффекта, не меньше 0,5 п.п.). Иначе при десятке проверок «что-нибудь
    покраснеет» почти всегда. Первая строка — ВЕРДИКТ: «можно опираться» (с замечаниями,
    если есть watch), «осторожно» (интервал GeoX без нуля, а консервативный с нулём), «не доверять без разбора»
    (есть flag). Возвращает подробности и таблицу summary.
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
    # порог «существенного» смещения: заранее заданный бизнес-порог (окупаемость или MDE), не от результата —
    # иначе смещённо большой эффект сам себе поднимает планку
    mat = margin if margin is not None else max(0.25 * abs(main["percent_lift"]), 0.005)
    if margin is None:
        rows.append(_row("Порог существенности", f"{mat:.2%} (от эффекта)", None,
                         "не задан margin: порог взят от результата — задайте окупаемость или MDE из дизайна"))
    coverage = main.get("coverage")
    if coverage is not None:
        rows.append(_row("Покрытие планового тестового периода",
                         f"{len(coverage['used_dates'])} из {coverage['expected_dates']}",
                         not coverage["missing_dates"],
                         "исключённые даты — в отчёт; флаг только за пропуски без объяснения: показать даты, группы и статус догрузки"))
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
    if fake_shifts is None:
        fake_shifts = [test_len, 2 * test_len]
        if (ts - pd.Timestamp(str(p.dates[0]))).days >= 364 + 3 * test_len + 1:
            fake_shifts.append(364)        # то же окно год назад: сезонность, пики (52 недели — те же дни недели)
    fakes = []
    hist = p.subset(end=str((ts - pd.Timedelta(days=1)).date()))
    for sh in fake_shifts:
        fs = ts - pd.Timedelta(days=sh)
        fe = fs + pd.Timedelta(days=test_len - 1)
        if (fs - pd.Timestamp(str(hist.dates[0]))).days < 2 * test_len:
            continue
        try:
            r = geox_analyze(hist, design, fs, fe, pretest_end=fs - pd.Timedelta(days=1), cell=cell)
            fakes.append({"start": str(fs.date()), "shift": int(sh), "lift": r["percent_lift"],
                          "ci": r["percent_lift_ci"], "p_value": r["p_value"]})
        except Exception as ex:  # noqa: BLE001
            fakes.append({"start": str(fs.date()), "error": str(ex)[:200]})
    out["fake_launch"] = fakes
    for f in fakes:
        if "p_value" in f:
            label = " (год назад, сезон)" if f.get("shift") == 364 else ""
            fe_ = pd.Timestamp(f["start"]) + pd.Timedelta(days=test_len - 1)
            in_sample = design_data_end is None or fe_ <= pd.Timestamp(design_data_end)
            f["in_sample"] = bool(in_sample)
            note = "эффекта быть не должно"
            if in_sample:
                note += ("; окно внутри данных отбора дизайна — «ок» тут слабое свидетельство "
                         "(дизайн подобран под эту историю), флаг — сильное")
            rows.append(_row(f"Фейковый запуск {f['start']}{label}", f"lift {f['lift']:+.2%}, p = {f['p_value']:.3f}",
                             None, note, p=f["p_value"], material=abs(f["lift"]) >= mat,
                             ci=f["ci"], margin=mat))

    # 2. плацебо по регионам
    law = law_from_geox_design(design, p, cell)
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
                             None, "воздействие не должно её менять", p=r["p_value"],
                             material=abs(r["percent_lift"]) >= mat, ci=r["percent_lift_ci"], margin=mat))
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

    pg = gt.per_geo_effects(p, treat_geos, control_geos, pre, post, "did")
    out["per_geo"] = pg
    if len(pg) >= 3:
        q10, q90 = np.quantile(pg.lift, [0.1, 0.9])
        opp = float(pg.volume_share_in_test[np.sign(pg.lift) != np.sign(main["percent_lift"])].sum())
        rows.append(_row("Разброс эффекта по тестовым гео (DiD по одному гео)",
                         f"10–90%: {q10:+.1%}…{q90:+.1%}; объём гео с обратным знаком {opp:.0%}", None,
                         "большой разброс — переносить на другие регионы осторожно; одно гео-выброс — проверить событие"))

    # 9. перетекания и недолёты
    if len(near_control):
        sc = diagnostic(lambda: gt.spillover_check(p, treat_geos, control_geos, near_control, pre, post, "did"))
        out["spillover"] = sc
        if "error" not in sc:
            rows.append(_row("Перетекания в соседние регионы", f"соседи vs далёкие {sc['near_control_vs_far']:+.2%}",
                             None, sc["note"]))
    dq = gt.panel_quality_report(panel.subset(end=str(te.date())))
    excl = {str(pd.Timestamp(d).date()) for d in exclude_dates} | set(main.get("test_days_lost", []))

    def _open(g):  # недолёт, не закрытый исключёнными датами
        days = pd.date_range(max(pd.Timestamp(g["start"]), ts), pd.Timestamp(g["end"]))
        return [str(d.date()) for d in days if str(d.date()) not in excl]
    gaps = [g for g in dq["gaps"] if pd.Timestamp(g["end"]) >= ts and _open(g)]
    gt_, gc_ = [g for g in gaps if g["geo"] in treat_geos], [g for g in gaps if g["geo"] in control_geos]
    out["gaps_in_test"] = {"treat": gt_, "control": gc_}
    rows.append(_row("Недолёты данных в тесте (не исключённые)", f"в тесте {len(gt_)}, в контроле {len(gc_)}",
                     not (gt_ or gc_), "исключить даты во всех гео (exclude_dates) и показать с ними и без"))
    sp_test = [x for x in dq["spikes"] if pd.Timestamp(x["date"]) >= ts and x["date"] not in excl
               and x["geo"] in set(treat_geos) | set(control_geos)]
    out["spikes_in_test"] = sp_test
    if sp_test:
        excess = sum(x["value"] - x.get("expected", 0.0) for x in sp_test if x["geo"] in treat_geos)
        tot = float(np.nansum(p.values[np.ix_(post, p.mask(treat_geos))]))
        share = excess / tot if tot > 0 else float("nan")
        rows.append(_row("Всплески в тесте (крупные заказы, боты, локальные акции)",
                         f"в тесте {sum(x['geo'] in treat_geos for x in sp_test)}, в контроле "
                         f"{sum(x['geo'] in control_geos for x in sp_test)}; избыток в тесте ≈ {share:+.1%} метрики",
                         not (abs(share) >= 0.5 * abs(main["percent_lift"]) and share == share),
                         "если избыток сравним с эффектом — метрика с ограничением (revenue_capped) или "
                         "cap_spikes по правилу из дизайна, показать с ними и без"))
    tail = data_tail_check(p, treat_geos, control_geos, te)
    out["data_tail"] = tail
    if "ratio_treat" in tail:
        rows.append(_row("Хвост данных (поздняя выгрузка последних дней)",
                         f"последние {tail['days']} дн. к обычному уровню: тест {tail['ratio_treat']:.0%}, "
                         f"контроль {tail['ratio_control']:.0%}", tail["ok"], tail["note"]))
    if spend is not None:
        sp = spend_plan_check(spend, treat_geos, control_geos, ts, te)
        out["spend_plan"] = sp
        rows.append(_row("Выполнение плана расходов", sp["result"], sp["ok"], sp["note"]))
    for name, result in list(out.items()):
        if isinstance(result, dict) and "error" in result:
            rows.append(_row(name, result["error"], None, "проверка недоступна"))
    _holm_status(rows, alpha)
    rows.insert(0, _verdict(rows, main, out))
    out["verdict"] = rows[0]["result"]
    out["summary"] = pd.DataFrame(rows).drop(columns=["_p", "_material", "_weak"])
    return out


def data_tail_check(panel: gt.GeoPanel, treat_geos: Sequence[str], control_geos: Sequence[str], end,
                    days: int = 3, weeks: int = 4, min_ratio: float = 0.85) -> dict:
    """Не догружены ли последние дни (частая проблема: данные за вчера и позавчера приходят частично).
    Для каждой группы: сумма за последние `days` дней / медиана тех же дней недели за прошлые `weeks`
    недель. Если обе группы недогружены одинаково, TBR почти не смещается, но абсолютный эффект занижен;
    если по-разному — ложный эффект. Даты с пропусками (исключённые) пропускаются. Флаг, если хоть одна
    группа < min_ratio (рост теста от рекламы флагом не считается)."""
    e = np.datetime64(pd.Timestamp(end).date(), "D")
    both = panel.mask(list(treat_geos) + list(control_geos))
    complete = ~np.isnan(panel.values[:, both]).any(1)
    idx = np.where((panel.dates <= e) & complete)[0]
    step = 1 if panel.meta.get("freq") == "W" else 7          # «тот же день недели» на недельных данных
    if len(idx) < days or idx[-days] < step * weeks:
        return {"note": "мало истории для проверки"}
    last = idx[-days:]
    res = {"days": days}
    for name, geos in (("treat", treat_geos), ("control", control_geos)):
        y = panel.values[:, panel.mask(geos)].sum(1)          # NaN, если в дне есть пропуск
        ref = np.array([[y[i - step * w] for w in range(1, weeks + 1)] for i in last])
        res[f"ratio_{name}"] = float(y[last].sum() / max(np.nansum(np.nanmedian(ref, 1)), 1e-12))
    rt, rc = res["ratio_treat"], res["ratio_control"]
    res["ok"] = bool(min(rt, rc) >= min_ratio)
    res["note"] = ("последние дни в норме" if res["ok"] else
                   "последние дни недогружены: дождитесь перевыгрузки или сократите test_end (сезонный спад тоже "
                   "даёт провал — сверьте с прошлым годом)")
    return res


def seasonal_aa_check(panel: gt.GeoPanel, design, test_start, test_end, weeks_back: int = 52,
                      alpha: float = 0.1, min_effect: float = 0.01) -> dict:
    """Дизайн на прошлогоднем окне теста (A/A): если тест попадает в пик (распродажи, Новый год),
    отношения регионов в пике могут ломаться. GeoX советует: A/A-p < α или R² < 0,8 на прошлогоднем
    пике — в пик не тестировать (heavy-up или go-dim вместо go-dark, либо другое окно).
    Сдвиг 52 недели сохраняет дни недели."""
    sh = pd.Timedelta(weeks=weeks_back)
    fs, fe = pd.Timestamp(test_start) - sh, pd.Timestamp(test_end) - sh
    if (fs - pd.Timestamp(str(panel.dates[0]))).days < 3 * ((fe - fs).days + 1):
        return {"ok": None, "note": "истории меньше года плюс предпериод — проверку на прошлогоднем окне сделать нельзя"}
    hist = panel.subset(end=str(fe.date()))
    r = geox_analyze(hist, design, fs, fe, pretest_end=fs - pd.Timedelta(days=1))
    ok = bool(r["p_value"] >= alpha or abs(r["percent_lift"]) < min_effect)   # значимо И заметно → флаг
    return {"ok": ok, "window": (str(fs.date()), str(fe.date())), "lift": r["percent_lift"], "ci": r["percent_lift_ci"],
            "p_value": r["p_value"],
            "note": ("на прошлогоднем окне эффекта нет — сезон дизайн не ломает" if ok else
                     "на прошлогоднем окне «эффект» без рекламы: в этот сезон дизайн ненадёжен")}


def click_leakage_check(clicks: gt.GeoPanel, treat_geos: Sequence[str], max_share: float = 0.05) -> dict:
    """Утечка показов по гео в первые дни теста: clicks — клики (или показы) ТЕСТОВОЙ кампании по
    регионам из отчёта кабинета. Директ таргетирует по широким сигналам (командировки, интерес к
    другому городу), поэтому часть кликов приходит из нетестовых регионов. > max_share — сузить
    таргетинг, добавить регионы-исключения, проверить настройки, учесть в интерпретации."""
    treat_geos = [gt._geo_str(g) for g in treat_geos]
    tot = float(np.nansum(clicks.values))
    inside = float(np.nansum(clicks.values[:, clicks.mask([g for g in treat_geos if g in set(clicks.geos)])]))
    share = 1 - inside / tot if tot > 0 else float("nan")
    by_geo = pd.Series(np.nansum(clicks.values, 0), index=clicks.geos)
    outside = by_geo[~by_geo.index.isin(list(treat_geos))].sort_values(ascending=False)
    return {"outside_share": share, "ok": bool(share <= max_share), "top_outside": outside.head(5).to_dict(),
            "note": (f"вне тестовых регионов {share:.1%} кликов" + ("" if share <= max_share else
                     ": утечка — исправить таргетинг до того, как копить данные"))}


def spend_plan_check(spend: gt.GeoPanel, treat_geos: Sequence[str], control_geos: Sequence[str], test_start,
                     test_end, max_leak: float = 0.1) -> dict:
    """Выполнение плана расходов: изменение среднего дневного расхода тест vs предпериод по группам.
    Утечка — когда контроль меняет расход больше чем на max_leak от изменения в тесте (таргетинг по гео
    неточен, другая кампания). Утечка в холдбэке занижает lift и iROAS."""
    post = spend.date_mask(test_start, test_end)
    pre = spend.date_mask(None, pd.Timestamp(test_start) - pd.Timedelta(days=1))
    d = {}
    for name, geos in (("treat", treat_geos), ("control", control_geos)):
        y = np.nansum(spend.values[:, spend.mask(geos)], 1)
        d[name] = float(np.nanmean(y[post]) - (np.nanmean(y[pre]) if pre.any() else 0.0))
    leak = abs(d["control"]) / max(abs(d["treat"]), 1e-12)
    ok = leak <= max_leak and abs(d["treat"]) > 0
    note = ("расход изменился только в тесте" if ok else
            "в тесте расход не изменился — воздействия не было" if abs(d["treat"]) == 0 else
            f"контроль изменил расход на {leak:.0%} от изменения в тесте: утечка или другая кампания")
    return {"delta_treat_per_day": d["treat"], "delta_control_per_day": d["control"], "leak": leak, "ok": ok,
            "result": f"Δрасход/день: тест {d['treat']:+,.0f}, контроль {d['control']:+,.0f}", "note": note}


def decision_rule(main: dict, checks: dict | None = None, breakeven_lift: float | None = None,
                  target_iroas: float | None = None, experiment: str = "holdback") -> dict:
    """Исход по таблице решений дизайна. Порядок: сначала данные и проверки, потом интервал против
    окупаемости — и нижняя, и верхняя граница.

    Окупаемость задаётся явно: breakeven_lift (lift, при котором доп. маржа = доп. расходу) или
    target_iroas (= 1 / маржинальность; для маркетплейса — 1 / take rate). Без неё правило не скажет
    «окупается», только «эффект есть».
    - нижняя граница ≥ окупаемости → «эффект есть и окупается»;
    - верхняя граница < окупаемости → «не окупается даже в лучшем случае» (если и верхняя < 0 — вред);
    - нижняя > 0, верхняя ≥ окупаемости → «эффект есть, окупаемость не определена»;
    - интервал с нулём, верхняя ≥ окупаемости → «нет ответа»; эффекты выше верхней границы исключены.
    Для go-dark эффект выключения отрицательный: знак разворачивается (польза рекламы = −lift).
    Вердикт «не доверять без разбора» → вывода нет; «осторожно» → исход понижается до «только
    обратимое решение (раскатка с холдаутом) или повтор»: описательное плацебо по регионам не даёт
    гарантированного интервала, поэтому решение по нему не принимается."""
    sign = -1.0 if experiment == "go_dark" else 1.0
    lo, hi = sorted(sign * x for x in main["percent_lift_ci"])
    basis = "интервал GeoX"
    verdict = (checks or {}).get("verdict")
    if verdict == "не доверять без разбора":
        return {"outcome": "проверки не пройдены: вывода нет", "basis": "validity_checks",
                "next": "разобрать блокирующие флаги (references/validity.md), исправить данные или дизайн"}
    be, unit = breakeven_lift, "lift"
    if target_iroas is not None and main.get("iroas_ci"):
        lo, hi = main["iroas_ci"]
        be, unit, basis = target_iroas, "iROAS", "интервал iROAS GeoX"
    zero = 0.0
    if be is None:
        if lo > zero:
            out = "эффект есть; окупаемость не оценивалась (задайте breakeven_lift или target_iroas)"
        elif hi < zero:
            out = "вред или ошибка плана: проверить выполнение и данные"
        else:
            out = f"нет ответа: эффект не отличим от нуля; эффекты выше {hi:+.1%} исключены"
    elif lo >= be:
        out = "эффект есть и окупается"
    elif hi < zero and unit == "lift":
        out = "вред или ошибка плана: проверить выполнение и данные"
    elif hi < be:
        out = ("эффект есть, но не окупается даже в лучшем случае" if lo > zero
               else "не окупается: даже верхняя граница ниже окупаемости")
    elif lo > zero:
        out = "эффект есть, окупаемость не определена: удлинить тест или решать по марже с риском"
    else:
        out = (f"нет ответа: эффект не отличим от нуля, окупаемость возможна; эффекты выше "
               f"{hi:+.1%}{'' if unit == 'lift' else ' iROAS'} исключены — удлинить или повторить тест")
    res = {"outcome": out, "basis": basis, "interval": (lo, hi), "breakeven": be, "unit": unit,
           "excluded_above": hi}
    if verdict == "осторожно":
        res["outcome"] = "осторожно — " + out + "; решение только обратимое (раскатка с холдаутом 1–3 регионов) или повтор"
        res["note"] = (checks or {}).get("summary", pd.DataFrame()).iloc[0]["note"] if "summary" in (checks or {}) else ""
    return res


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
