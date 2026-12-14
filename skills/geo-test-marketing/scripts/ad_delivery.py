"""Аудит фактической рекламной доставки в гео-эксперименте."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def _distance(left: pd.Series, right: pd.Series) -> float:
    """Полная вариация между долями: какая доля объёма должна перераспределиться."""
    if left.sum() <= 0 or right.sum() <= 0:
        return float("nan")
    left, right = (left / left.sum()).align(right / right.sum(), fill_value=0)
    return float((left - right).abs().sum() / 2)


def audit_ad_delivery(
    delivery: pd.DataFrame, treat_geos: Sequence[str], control_geos: Sequence[str],
    pre: tuple, *, test: tuple | None = None, dimensions: Sequence[str],
    focus_column: str, focus_values: Sequence[str], mix_tolerance: float,
    spend_rel_tolerance: float, unit_cost_rel_tolerance: float,
    planned_daily_spend: Mapping[str, float] | None = None,
    spend_abs_tolerance: float = 0.0, max_off_impressions_per_day: float = 0.0,
    totals: pd.DataFrame | None = None,
) -> dict:
    """В строке выгрузки: date, geo, spend, impressions, clicks и срезы dimensions.

    Зерно должно быть непересекающимся. totals — независимые контрольные итоги
    date × geo по тем же трём метрикам, включая явно подтверждённые нули.
    planned_daily_spend — средний расход в день по тестируемой рекламе, для
    каждой из групп {"treat": ..., "control": ...}; ноль означает выключение.
    Все расходы должны быть в одной валюте, даты — в одном часовом поясе.
    """
    names = ("spend", "impressions", "clicks")
    dims = list(dict.fromkeys(dimensions))
    if not dims or focus_column not in dims or not len(focus_values):
        raise ValueError("Задайте измерения и значения, определяющие тестируемую рекламу.")
    tolerances = (mix_tolerance, spend_rel_tolerance, unit_cost_rel_tolerance, spend_abs_tolerance,
                  max_off_impressions_per_day)
    if not all(np.isfinite(v) and v >= 0 for v in tolerances) or mix_tolerance > 1:
        raise ValueError("Пороги должны быть конечными и неотрицательными, mix_tolerance ≤ 1.")
    groups = {"treat": set(map(str, treat_geos)), "control": set(map(str, control_geos))}
    if not all(groups.values()) or groups["treat"] & groups["control"]:
        raise ValueError("Нужны две непустые непересекающиеся группы.")
    geo_to_arm = {geo: arm for arm, geos in groups.items() for geo in geos}
    pre_days = pd.date_range(*pre, freq="D")
    test_days = pd.date_range(*test, freq="D") if test is not None else pd.DatetimeIndex([])
    if pre_days.empty or (test is not None and (test_days.empty or pre_days[-1] >= test_days[0])):
        raise ValueError("Нужен непустой предпериод и отдельный, более поздний тестовый период.")
    expected = pd.MultiIndex.from_product(
        [pre_days.union(test_days), sorted(geo_to_arm)], names=["date", "geo"])

    def load(frame, keys):
        data = frame.loc[:, [*keys, *names]].copy()
        if data[keys].isna().any().any():
            raise ValueError("Пустые ключи в рекламной выгрузке.")
        data["date"] = pd.to_datetime(data["date"])
        if getattr(data["date"].dt, "tz", None) is not None:   # местное время выгрузки, без сдвига в UTC
            data["date"] = data["date"].dt.tz_localize(None)
        data["date"] = data["date"].dt.normalize()
        for key in keys[1:]:
            data[key] = data[key].astype(str)
        data = data[data.date.isin(expected.levels[0]) & data.geo.isin(geo_to_arm)].copy()
        data[list(names)] = data[list(names)].apply(pd.to_numeric)
        values = data[list(names)].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or data.duplicated(keys).any():
            raise ValueError("Дубли, пропуски или отрицательные объёмы в рекламной выгрузке.")
        return data

    d = load(delivery, ["date", "geo", *dims])
    daily = d.groupby(["date", "geo"])[list(names)].sum().reindex(expected)
    missing = daily[daily.isna().any(axis=1)].index.tolist()
    mismatches = []
    if totals is not None:
        truth = load(totals, ["date", "geo"]).set_index(["date", "geo"]).reindex(expected)
        same_spend = np.isclose(daily.spend, truth.spend, atol=0.01, rtol=0)
        same_counts = (daily[["impressions", "clicks"]] == truth[["impressions", "clicks"]]).all(axis=1)
        mismatches = truth.index[~(same_spend & same_counts)].tolist()

    rows = []

    def check(name, value, limit, *, error=None):
        status = "unavailable" if not np.isfinite(value) else ("flag" if abs(value) > limit else "ok")
        rows.append({"check": name, "value": value, "limit": limit, "status": status, "note": error})

    if missing or mismatches:
        return {"status": "incomplete", "missing_geo_dates": missing, "unreconciled_geo_dates": mismatches,
                "summary": pd.DataFrame(), "daily_spend": daily["spend"]}

    d["arm"] = d.geo.map(geo_to_arm)
    d["phase"] = np.where(d.date.isin(pre_days), "pre", "test")
    d["scope"] = np.where(d[focus_column].isin(set(map(str, focus_values))), "focus", "other")
    focus = d[d.scope == "focus"]
    other = d[d.scope == "other"]
    phases = ("pre", "test") if test is not None else ("pre",)

    def slice_delivery(frame, phase, arm):
        return frame[(frame.phase == phase) & (frame.arm == arm)]

    def compare_mix(label, left, right, dimensions):
        for key in dimensions:
            for metric in ("spend", "impressions"):
                series = [f.groupby(key)[metric].sum() for f in (left, right)]
                check(f"{label} / {key} / {metric}", _distance(*series), mix_tolerance)

    def compare_costs(label, left, right):
        for label_rate, denominator in (("CPM", "impressions"), ("CPC", "clicks")):
            rates = [f.spend.sum() / f[denominator].sum() if f[denominator].sum() > 0 else np.nan
                     for f in (left, right)]
            a, b = rates
            delta = (a - b) / max(a, b) if np.isfinite([a, b]).all() and max(a, b) > 0 else np.nan
            check(f"{label} / {label_rate}", delta, unit_cost_rel_tolerance)

    for scope, frame in (("focus", focus), ("other", other)):
        for phase in phases:
            left, right = (slice_delivery(frame, phase, arm) for arm in groups)
            # При запланированном отключении сравнение микса между активной и выключенной группой отсутствует.
            off_plan = phase == "test" and scope == "focus" and planned_daily_spend is not None and any(
                planned_daily_spend.get(arm) == 0 for arm in groups)
            if frame.spend.sum() > 0 and not off_plan:
                compare_mix(f"{phase} / {scope} / treat vs control", left, right, dims)
                compare_costs(f"{phase} / {scope} / treat vs control", left, right)
        if test is not None and frame.spend.sum() > 0:
            for arm in groups:
                base, live = (slice_delivery(frame, phase, arm) for phase in phases)
                if scope == "focus" and planned_daily_spend is not None and planned_daily_spend.get(arm) == 0:
                    continue
                if scope == "focus" and base.spend.sum() == 0:
                    continue  # новая кампания: доводим план запуска по расходу, истории микса ещё нет
                compare_mix(f"{arm} / {scope} / pre vs test", live, base, ["geo", *dims])
                compare_costs(f"{arm} / {scope} / pre vs test", live, base)

    if test is not None:
        for arm in groups:
            actual = slice_delivery(focus, "test", arm).spend.sum() / len(test_days)
            target = planned_daily_spend.get(arm) if planned_daily_spend is not None else None
            if target is None:
                check(f"{arm} / focus / spend vs plan", np.nan, np.nan, error="Нет плана расходов")
            else:
                if not np.isfinite(target) or target < 0:
                    raise ValueError("План расходов должен быть конечным и неотрицательным.")
                check(f"{arm} / focus / spend vs plan", actual - target,
                      max(spend_abs_tolerance, target * spend_rel_tolerance))
                if target == 0:
                    impressions = slice_delivery(focus, "test", arm).impressions.sum() / len(test_days)
                    check(f"{arm} / focus / impressions while off", impressions, max_off_impressions_per_day)
        if other.spend.sum() > 0:
            t0, c0, t1, c1 = (slice_delivery(other, phase, arm).spend.sum()
                              for phase in phases for arm in groups)
            gap = t1 / c1 / (t0 / c0) - 1 if min(t0, c0, c1) > 0 else np.nan
            check("other / drift in treat-to-control spend ratio", gap, spend_rel_tolerance)

    summary = pd.DataFrame(rows, columns=["check", "value", "limit", "status", "note"])
    if summary.status.eq("flag").any():
        status = "flag"
    elif totals is None or summary.empty or summary.status.eq("unavailable").any():
        status = "unverified"
    else:
        status = "ok"
    return {"status": status, "missing_geo_dates": missing, "unreconciled_geo_dates": mismatches,
            "summary": summary, "daily_spend": daily["spend"],
            "settings_verified": False,
            "note": "Для причинной трактовки отдельно сверьте изменения настроек и сопутствующие инициативы."}
