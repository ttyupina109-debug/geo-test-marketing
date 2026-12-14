"""Расчёты для скила geo-test-marketing: всё, кроме самого TBR.

Основной метод дизайна и анализа — TBR из библиотеки Meridian GeoX; мост к ней в geox_tools.py.
Здесь: данные и их очистка, метрики (в том числе повторные заказы с окном созревания),
география, динамика регионов, альтернативные методы (DiD, синтетический контроль, SDID,
Trimmed Match) и проверки валидности (плацебо во времени и по регионам и др.).

Импорт:
    import sys; sys.path.append("<путь к скилу>/scripts")
    from geo_tools import *
    from geox_tools import *      # нужен pip install meridian-geox

Зависимости: numpy, scipy, pandas.

Соглашения:
- Данные — панель «дата × гео» (`GeoPanel`): строки — даты (дни или недели), столбцы — гео.
  Пропуск — NaN, а не 0: функции не заполняют пропуски молча.
- Назначение — булева маска гео в тесте (`treat`), для парного дизайна ещё номера пар (`pairs`).
- Эффект = факт в тестовых гео − контрфакт (что было бы без воздействия) за тестовый период.
  lift = эффект / контрфакт. iROAS = эффект / дополнительный расход.
- Все функции возвращают dict (или GeoPanel); интервалы — кортежи (low, high).
- По умолчанию α = 0,10 и двусторонний тест, как в Meridian GeoX и GeoLift.

Этапы скила и функции:
  0. Данные:     GeoPanel, panel_quality_report, clean_panel
  1. Метрика:    metric_candidates_from_transactions, cohort_repeat_panels, repeat_window_report,
                 metric_noise_report, metric_history_shift, maturity_plan
  2. География:  spillover_clusters, merge_geos
  3. Динамика:   geo_profile, cluster_geos, flag_geos
  4. Дизайн:     (GeoX: geox_tools.geox_design, design_options); альтернативы: AssignmentLaw,
                 make_pairs, estimate_effect, trimmed_match, simulate_design, choose_assignment
  5. Lift:       (GeoX: geox_tools.geox_analyze, validity_checks); альтернативы: analyze_geo_test,
                 randomization_test, time_placebo_test, fake_launch_test, pretrend_test,
                 leave_one_out, spillover_check, incremental_spend, meridian_calibration_inputs

Проверка формул: tests/test_geo_tools.py (сверка со scipy/pandas, симуляции с известным ответом, проверки GeoX).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "panel_cols", "GeoPanel",
    # 0. данные
    "panel_quality_report", "clean_panel", "analysis_coverage",
    # 1. метрика
    "metric_candidates_from_transactions", "cohort_repeat_panels", "repeat_window_report", "maturity_plan",
    "metric_noise_report", "metric_history_shift",
    # 2. география
    "haversine_km", "spillover_clusters", "merge_geos",
    # 3. динамика
    "geo_profile", "cluster_geos", "flag_geos",
    # 4. дизайн
    "AssignmentLaw", "assign_random", "assign_stratified", "make_pairs",
    "synthetic_control_weights", "estimate_effect", "trimmed_match",
    "simulate_design", "choose_assignment", "mde_from_se",
    # 5. анализ
    "analyze_geo_test", "randomization_test", "time_placebo_test", "leave_one_out", "per_geo_effects", "conversion_lag_window", "reconvergence_check",
    "spillover_check", "incremental_spend", "pretrend_test", "fake_launch_test", "meridian_calibration_inputs",
]

METHODS = ("did", "sc", "sdid", "tm")  # TBR — через Meridian GeoX (geox_tools.py)


# ======================================================================
# 0. Панель данных
# ======================================================================

def _geo_str(g) -> str:
    """Код гео как строка: 77 и 77.0 → "77" (коды регионов из Excel часто приходят числами)."""
    if isinstance(g, (float, np.floating)) and np.isfinite(g) and float(g).is_integer():
        return str(int(g))
    return str(g)


def _naive_local_dates(col) -> pd.Series:
    """Даты без часового пояса в местном времени выгрузки: 2026-03-02 01:00+03:00 → 2026-03-02.
    Иначе numpy переводит в UTC и дата съезжает на день назад."""
    s = pd.Series(col)
    if not pd.api.types.is_datetime64_any_dtype(s):
        s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_localize(None)
    return s.dt.normalize()


class GeoPanel:
    """Панель «дата × гео».

    values: массив T × G (float, NaN = нет данных). dates: T дат (дни или недели). geos: G названий.
    Создание из длинной таблицы: GeoPanel.from_long(df, "date", "geo", "revenue").
    """

    def __init__(self, dates, geos, values, name: str = "metric", meta: dict | None = None):
        self.dates = np.asarray(dates, dtype="datetime64[D]").ravel()
        self.geos = np.asarray([_geo_str(g) for g in geos])
        self.values = np.array(values, dtype=float)
        self.name = name
        self.meta = dict(meta or {})
        self.values[~np.isfinite(self.values)] = np.nan
        if np.isnat(self.dates).any():
            raise ValueError("Панель содержит пустые даты.")
        if self.values.shape != (len(self.dates), len(self.geos)):
            raise ValueError(f"values должен быть {len(self.dates)} × {len(self.geos)}, а он {self.values.shape}.")
        if len(np.unique(self.geos)) != len(self.geos):
            raise ValueError("Названия гео повторяются.")
        if len(np.unique(self.dates)) != len(self.dates):
            raise ValueError("Даты повторяются.")
        if np.any(np.diff(self.dates).astype(int) <= 0):
            order = np.argsort(self.dates)
            self.dates, self.values = self.dates[order], self.values[order]
        if "freq" not in self.meta and len(self.dates) >= 2:
            steps = np.unique(np.diff(self.dates).astype(int))
            self.meta["freq"] = "W" if set(steps.tolist()) <= {7, 14, 21, 28} and 7 in steps else "D"

    # --- создание ---
    @classmethod
    def from_long(cls, df: pd.DataFrame, date: str, geo: str, value: str,
                  duplicates: str = "error", freq: str = "D", name: str | None = None) -> "GeoPanel":
        """Длинная таблица (дата, гео, значение) → панель.

        duplicates: "error" (по умолчанию — дубль строки обычно ошибка выгрузки), "sum", "mean".
        freq: "D" (дни) или "W" (недели, дата = понедельник). Пропущенные даты становятся NaN.
        Пустые значения не превращаются в 0: решите это явно до вызова.
        """
        if freq not in ("D", "W") or duplicates not in ("error", "sum", "mean"):
            raise ValueError("freq: D | W; duplicates: error | sum | mean.")
        d = df[[date, geo, value]].copy()
        if d.empty or d[[date, geo]].isna().any().any():
            raise ValueError("Нужна непустая таблица без пустых ключей даты и гео.")
        d[date] = _naive_local_dates(d[date])
        d[geo] = d[geo].map(_geo_str)
        d[value] = pd.to_numeric(d[value]).replace([np.inf, -np.inf], np.nan)
        dup = d.duplicated([date, geo]).sum()
        if freq == "W" and d[date].dt.day_of_week.nunique() > 1:
            # дневные (или смешанные) данные → недели: неполные крайние недели становятся NaN, а не «провалом»
            daily = cls.from_long(df.assign(**{date: d[date], geo: d[geo]}), date, geo, value,
                                  duplicates=duplicates, freq="D", name=name)
            return daily.to_weekly()
        if freq == "W":
            d[date] = d[date] - pd.to_timedelta(d[date].dt.day_of_week, unit="D")
        if dup and duplicates == "error":
            raise ValueError(f"{dup} повторов (дата, гео). Если это части дня — duplicates='sum'; если дубли "
                             "выгрузки — удалите их; иначе выясните причину.")
        grouped = d.groupby([date, geo], observed=True)[value]
        values = grouped.mean() if duplicates == "mean" else grouped.sum(min_count=1)
        wide = values.unstack(geo)
        step = "7D" if freq == "W" else "D"
        full = pd.date_range(wide.index.min(), wide.index.max(), freq=step)
        wide = wide.reindex(full)
        p = cls(wide.index.values, wide.columns.astype(str), wide.to_numpy(dtype=float, na_value=np.nan), name or value)
        p.meta["duplicates_merged"] = int(dup) if duplicates != "error" else 0
        p.meta["freq"] = freq
        return p

    # --- удобства ---
    @property
    def T(self) -> int:
        return len(self.dates)

    @property
    def G(self) -> int:
        return len(self.geos)

    def geo_index(self, geos: Sequence[str]) -> np.ndarray:
        pos = {g: i for i, g in enumerate(self.geos)}
        missing = [g for g in geos if str(g) not in pos]
        if missing:
            raise KeyError(f"Нет таких гео: {missing[:5]}")
        return np.array([pos[str(g)] for g in geos], dtype=int)

    def mask(self, geos: Sequence[str]) -> np.ndarray:
        m = np.zeros(self.G, bool)
        m[self.geo_index(list(geos))] = True
        return m

    def date_mask(self, start=None, end=None) -> np.ndarray:
        m = np.ones(self.T, bool)
        if start is not None:
            m &= self.dates >= np.datetime64(start, "D")
        if end is not None:
            m &= self.dates <= np.datetime64(end, "D")
        return m

    def subset(self, geos: Sequence[str] | None = None, start=None, end=None) -> "GeoPanel":
        gi = np.arange(self.G) if geos is None else self.geo_index(list(geos))
        dm = self.date_mask(start, end)
        return GeoPanel(self.dates[dm], self.geos[gi], self.values[np.ix_(dm, gi)], self.name, self.meta)

    def drop_geos(self, geos: Sequence[str]) -> "GeoPanel":
        keep = [g for g in self.geos if g not in set(map(str, geos))]
        return self.subset(keep)

    def total(self) -> np.ndarray:
        """Сумма по гео (NaN, если хоть одно гео за дату пропущено)."""
        return self.values.sum(axis=1)

    def to_weekly(self) -> "GeoPanel":
        """Дни → недели (понедельник). Неполная неделя или неделя с пропуском → NaN.
        Панель, уже недельная, возвращается копией."""
        if self.meta.get("freq") == "W":
            return self.copy()
        df = pd.DataFrame(self.values, index=pd.to_datetime(self.dates), columns=self.geos)
        wk = df.index - pd.to_timedelta(df.index.day_of_week, unit="D")
        s = df.groupby(wk).sum(min_count=1)
        cnt = df.notna().groupby(wk).sum()
        s = s.where(cnt == 7)
        p = GeoPanel(s.index.values, self.geos, s.to_numpy(), self.name, self.meta)
        p.meta["freq"] = "W"
        return p

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.values, index=pd.to_datetime(self.dates), columns=self.geos)

    def copy(self) -> "GeoPanel":
        return GeoPanel(self.dates.copy(), self.geos.copy(), self.values.copy(), self.name, dict(self.meta))

    def __repr__(self) -> str:
        return (f"GeoPanel({self.name!r}: {self.T} дат {self.dates[0]}…{self.dates[-1]}, {self.G} гео, "
                f"пропусков {int(np.isnan(self.values).sum())})")


def _complete_rows(Y: np.ndarray) -> np.ndarray:
    return ~np.isnan(Y).any(axis=1)


def analysis_coverage(panel: GeoPanel, geos: Sequence[str], test_start, test_end,
                      exclude_dates: Sequence = ()) -> dict:
    """Покрытие планового календаря, включая даты за пределами выгрузки."""
    start, end = np.datetime64(test_start, "D"), np.datetime64(test_end, "D")
    if np.isnat(start) or np.isnat(end) or end < start:
        raise ValueError("Укажите корректные даты начала и конца теста.")
    expected = pd.date_range(str(start), str(end), freq="W-MON" if panel.meta.get("freq") == "W" else "D")
    if expected.empty or not len(geos):
        raise ValueError("В плановом периоде нет дат или не заданы гео.")
    frame = panel.to_frame().reindex(expected)[list(map(str, geos))]
    excluded = expected.isin(pd.to_datetime(list(exclude_dates)))
    missing = frame.isna() & ~excluded[:, None]
    used = ~excluded & ~missing.any(axis=1).to_numpy()
    return {
        "expected_dates": len(expected),
        "used_dates": [str(d.date()) for d in expected[used]],
        "excluded_dates": [str(d.date()) for d in expected[excluded]],
        "missing_dates": [str(d.date()) for d in expected[missing.any(axis=1)]],
        "missing_by_geo": {g: int(n) for g, n in missing.sum().items() if n},
        "complete": bool(used.all()),
    }


def _robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    if not np.isfinite(mad) or mad < 1e-12:
        sd = np.nanstd(x)
        mad = sd if sd > 1e-12 else 1.0
    return (x - med) / mad


def _expected_by_share(Y: np.ndarray, window: int = 28) -> np.ndarray:
    """Ожидаемое значение гео в день: (доля гео, скользящая медиана) × (сумма остальных гео за день).

    Общие для всех гео колебания (выходные, распродажи) сокращаются, остаётся то, что
    отличает гео от остальных: недолёт данных, выброс, локальное событие.
    """
    T, G = Y.shape
    tot = np.nansum(Y, axis=1, keepdims=True)
    others = tot - np.nan_to_num(Y)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = Y / others
    exp = np.full_like(Y, np.nan)
    half = window // 2
    for t in range(T):
        lo, hi = max(0, t - half), min(T, t + half + 1)
        med = np.nanmedian(np.where(np.isfinite(ratio[lo:hi]), ratio[lo:hi], np.nan), axis=0)
        exp[t] = med * others[t]
    return exp


def panel_quality_report(panel: GeoPanel, drop_ratio: float = 0.5, spike_ratio: float = 2.0,
                         z: float = 4.0, iqr_mult: float = 3.0, max_zero_share: float = 0.5,
                         window: int = 28) -> dict:
    """Аудит панели до дизайна и до анализа: пропуски, нули, выбросы дат, недолёты и всплески по гео.

    Что ищет:
    - missing: пропуски (NaN) по гео и даты, где нет данных ни по одному гео;
    - zero_share: доля нулей по гео (> max_zero_share — гео почти без отклика, GeoX его исключает);
    - outlier_dates: даты, где сумма по всем гео выпадает из тренда и недельного профиля
      (остаток > Q3 + iqr_mult·IQR, как в Meridian GeoX). Обычно праздники, сбой выгрузки, акция;
    - gaps («недолёты»): гео-дни, где значение < drop_ratio × ожидаемого по доле гео и робастный
      z < −z. Подряд идущие дни склеены в интервалы. Типичная причина — данные гео пришли не полностью;
    - spikes: гео-дни > spike_ratio × ожидаемого и z > z (крупный заказ, бот, локальная акция).

    Флаг — повод проверить источник, а не автоматическое удаление. Решения — в clean_panel.
    """
    Y = panel.values
    T, G = Y.shape
    nan = np.isnan(Y)
    out: dict = {"n_dates": T, "n_geos": G, "duplicates_merged": panel.meta.get("duplicates_merged", 0)}
    out["missing_by_geo"] = {g: int(n) for g, n in zip(panel.geos, nan.sum(0)) if n}
    out["dates_without_data"] = [str(d) for d, a in zip(panel.dates, nan.all(1)) if a]
    zero_share = np.nanmean(np.where(nan, np.nan, Y == 0), axis=0)
    out["zero_share_by_geo"] = {g: float(s) for g, s in zip(panel.geos, zero_share) if s > 0}
    out["low_response_geos"] = [g for g, s in zip(panel.geos, zero_share) if s > max_zero_share]
    neg = np.nansum(Y < 0)
    out["negative_values"] = int(neg)

    # даты-выбросы по сумме (тренд + день недели)
    tot = np.nansum(Y, axis=1)
    ok = ~nan.all(1)
    t_idx = np.arange(T, dtype=float)
    outlier_dates: list[str] = []
    if ok.sum() >= 14:
        coef = np.polyfit(t_idx[ok], tot[ok], 1)
        resid = tot - np.polyval(coef, t_idx)
        if panel.meta.get("freq", "D") == "D":
            dow = (panel.dates.astype("datetime64[D]").view("int64") - 4) % 7
            for k in range(7):
                sel = ok & (dow == k)
                if sel.any():
                    resid[sel] -= np.median(resid[sel])
        gaps = np.abs(resid[ok])
        q1, q3 = np.percentile(gaps, [25, 75])
        cut = q3 + iqr_mult * (q3 - q1)
        outlier_dates = [str(d) for d, r, o in zip(panel.dates, np.abs(resid), ok) if o and r > cut]
    out["outlier_dates"] = outlier_dates

    # недолёты и всплески по гео
    exp = _expected_by_share(Y, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = Y / exp
        lr = np.log(np.where((Y > 0) & (exp > 0), Y / exp, np.nan))
    zz = np.full_like(Y, np.nan)
    for j in range(G):
        col = lr[:, j]
        if np.isfinite(col).sum() >= 10:
            zz[:, j] = _robust_z(col)
    # нулевые значения при большом ожидаемом — тоже недолёт
    big = exp > np.nanmedian(exp, axis=0) * 0.5
    drop = ((r < drop_ratio) & ((zz < -z) | ((Y == 0) & big))) & ~nan
    spike = (r > spike_ratio) & (zz > z) & ~nan
    gaps_list = []
    for j in range(G):
        idx = np.where(drop[:, j])[0]
        if len(idx) == 0:
            continue
        runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        for run in runs:
            lost = float(np.nansum(exp[run, j] - Y[run, j]))
            gaps_list.append({"geo": panel.geos[j], "start": str(panel.dates[run[0]]),
                              "end": str(panel.dates[run[-1]]), "days": len(run),
                              "lost_estimate": lost, "min_ratio": float(np.nanmin(r[run, j]))})
    out["gaps"] = gaps_list
    out["spikes"] = [{"geo": panel.geos[j], "date": str(panel.dates[t]), "value": float(Y[t, j]),
                      "expected": float(exp[t, j]), "ratio": float(r[t, j])}
                     for t, j in zip(*np.where(spike))]
    # даты, где недолёт сразу во многих гео — скорее общий сбой выгрузки
    many = drop.sum(1)
    out["dates_with_many_gaps"] = [str(d) for d, n in zip(panel.dates, many) if n >= max(3, 0.2 * G)]

    advice = []
    if out["missing_by_geo"]:
        advice.append(f"Пропуски в {len(out['missing_by_geo'])} гео. Не заполняйте нулями: выясните, нет "
                      "данных или не было продаж. Для дизайна можно восстановить по доле гео (clean_panel, "
                      "impute='share'); для анализа — исключить эти даты во всех гео.")
    if out["low_response_geos"]:
        advice.append(f"Гео почти без отклика (> {max_zero_share:.0%} нулей): {out['low_response_geos'][:10]}. "
                      "Объедините с соседями или исключите.")
    if outlier_dates:
        advice.append(f"Даты-выбросы по сумме: {outlier_dates[:10]}. Проверьте праздники, акции, сбои. "
                      "Исключать — во всех гео сразу (clean_panel, drop_dates).")
    if gaps_list:
        advice.append(f"Недолёты данных: {len(gaps_list)} интервалов в {len({g['geo'] for g in gaps_list})} гео. "
                      "Это разрыв в данных конкретного гео, а не поведение покупателей. Для дизайна — "
                      "восстановить по доле (impute='share') или исключить даты; в тестовом периоде — "
                      "проверить, не сидят ли недолёты только в одной группе.")
    if out["spikes"]:
        advice.append(f"Всплески: {len(out['spikes'])} гео-дней. Крупный заказ или бот в одном гео двигает "
                      "оценку сильнее, чем весь эффект. Ограничьте (clean_panel, cap_spikes=True) или выберите "
                      "метрику, устойчивую к выбросам (перцентиль, доля платящих).")
    if out["dates_with_many_gaps"]:
        advice.append(f"Даты с недолётом сразу во многих гео: {out['dates_with_many_gaps'][:10]} — похоже на "
                      "сбой выгрузки; исключите эти даты целиком.")
    if neg:
        advice.append(f"{neg} отрицательных значений (возвраты?). Решите, считаем ли выручку за вычетом возвратов.")
    if not advice:
        advice.append("Явных проблем с данными не найдено.")
    out["advice"] = advice
    return out


def clean_panel(panel: GeoPanel, drop_dates: Sequence = (), drop_geos: Sequence[str] = (),
                impute: str | None = None, cap_spikes: bool = False, spike_ratio: float = 2.0,
                gaps: Sequence[Mapping] | None = None, z: float = 4.0, window: int = 28) -> tuple[GeoPanel, dict]:
    """Очистка панели с логом каждого решения.

    drop_dates — даты, исключаемые во ВСЕХ гео (NaN; методы такие даты пропускают).
    drop_geos — гео, исключаемые целиком.
    impute="share" — пропуски и недолёты (`gaps` из panel_quality_report) заменяются ожиданием
      «доля гео × сумма остальных». Годится для дизайна и оценки мощности. В анализе теста
      надёжнее исключить даты сбоя во всех гео, чем восстанавливать тестовые гео моделью.
    cap_spikes — гео-дни выше spike_ratio × ожидания (с робастным z > z) ограничиваются
      значением spike_ratio × ожидание.
    """
    p = panel.copy()
    log: dict = {"dropped_geos": [], "dropped_dates": [], "imputed_cells": 0, "capped_cells": 0}
    if drop_geos:
        p = p.drop_geos(drop_geos)
        log["dropped_geos"] = list(map(str, drop_geos))
    Y = p.values
    if gaps:
        for g in gaps:
            if g["geo"] in set(log["dropped_geos"]):
                continue
            j = p.geo_index([g["geo"]])[0]
            m = p.date_mask(g["start"], g["end"])
            Y[m, j] = np.nan
    if cap_spikes:
        exp = _expected_by_share(Y, window)
        with np.errstate(invalid="ignore", divide="ignore"):
            lr = np.log(np.where((Y > 0) & (exp > 0), Y / exp, np.nan))
        for j in range(p.G):
            if np.isfinite(lr[:, j]).sum() < 10:
                continue
            zz = _robust_z(lr[:, j])
            sel = (Y[:, j] > spike_ratio * exp[:, j]) & (zz > z)
            Y[sel, j] = spike_ratio * exp[sel, j]
            log["capped_cells"] += int(sel.sum())
    if impute == "share":
        nanmask = np.isnan(Y)
        all_nan = nanmask.all(1)
        exp = _expected_by_share(Y, window)
        fill = nanmask & ~all_nan[:, None] & np.isfinite(exp)
        Y[fill] = exp[fill]
        log["imputed_cells"] = int(fill.sum())
    elif impute is not None:
        raise ValueError("impute: None или 'share'.")
    if len(drop_dates):
        dd = np.asarray(drop_dates, dtype="datetime64[D]")
        m = np.isin(p.dates, dd)
        Y[m] = np.nan
        log["dropped_dates"] = [str(x) for x in p.dates[m]]
    p.values = Y
    log["remaining_missing"] = int(np.isnan(Y).sum())
    return p, log


# ======================================================================
# 1. Целевая метрика: кандидаты, шумность, историческая изменчивость
# ======================================================================

def metric_candidates_from_transactions(df: pd.DataFrame, date: str, geo: str, user: str, value: str,
                                        active: pd.DataFrame | None = None,
                                        thresholds: Sequence[float] = (),
                                        percentiles: Sequence[float] = (50, 75, 90),
                                        cap_quantile: float = 0.99, min_payers: int = 20,
                                        lookback_days: int | None = 90) -> dict:
    """Из транзакций (дата, гео, пользователь, сумма; одна строка = один заказ) строит панели метрик-кандидатов.

    active — необязательная таблица (date, geo, active_users): знаменатель для долей платящих.
    Кандидаты:
    - revenue: сумма выручки (аддитивная: из неё считается iROAS);
    - revenue_capped: выручка, где сумма пользователя за день ограничена квантилем cap_quantile
      (порог по всем данным; крупные заказы перестают решать исход);
    - log_revenue: сумма log(1 + выручка пользователя за день) — сжимает хвост;
    - orders, payers: число заказов и уникальных платящих;
    - revenue_per_payer: средний чек на платящего;
    - p50/p75/p90: перцентили выручки платящего за день в гео (медиана не чувствительна к выбросам,
      но эффект в ней — про «типичного» покупателя, а не про деньги);
    - share_payers (если есть active): доля платящих среди активных;
    - share_over_X: доля платящих с выручкой > X (среди активных, если есть active, иначе среди платящих).

    - new_customers, repeat_orders, repeat_buyers (если lookback_days задан): новые покупатели (нет
      заказа за lookback_days до этого дня), повторные заказы (у пользователя был заказ в более ранний
      день в пределах lookback_days), уникальные повторные покупатели. Первые lookback_days истории —
      NaN: там нельзя отличить нового покупателя от старого (цензура слева). Это «календарные»
      метрики: считаются по дню заказа и созревают сразу; повторные покупки новых клиентов из теста
      случатся позже — для них cohort_repeat_panels и окно созревания (repeat_window_report).

    Неаддитивные метрики (перцентили, доли, средние) дают lift в %, но не iROAS: учтите это при выборе.
    """
    d = df[[date, geo, user, value]].copy()
    if d[value].isna().any():
        raise ValueError("В суммах есть пропуски: решите явно, это 0 или потерянная транзакция.")
    d[date] = pd.to_datetime(d[date]).dt.normalize()
    ud = d.groupby([date, geo, user], as_index=False)[value].sum()
    cap = float(np.quantile(ud[value], cap_quantile))
    ud["capped"] = np.minimum(ud[value], cap)
    ud["logv"] = np.log1p(np.maximum(ud[value], 0))
    payers = ud[ud[value] > 0]
    g = payers.groupby([date, geo])
    agg = pd.DataFrame({
        "revenue": ud.groupby([date, geo])[value].sum(),
        "revenue_capped": ud.groupby([date, geo])["capped"].sum(),
        "log_revenue": ud.groupby([date, geo])["logv"].sum(),
        "orders": d.groupby([date, geo]).size(),
        "payers": g.size(),
    })
    agg["revenue_per_payer"] = agg["revenue"] / agg["payers"]
    for q in percentiles:
        agg[f"p{int(q)}"] = g[value].quantile(q / 100)
    if active is not None:
        a = active.copy()
        a[date] = pd.to_datetime(a[date]).dt.normalize()
        a = a.set_index([date, geo]).iloc[:, 0]
        agg = agg.reindex(agg.index.union(a.index))
        agg["active"] = a
        agg["share_payers"] = agg["payers"].fillna(0) / agg["active"]
    for x in thresholds:
        cnt = payers[payers[value] > x].groupby([date, geo]).size()
        den = agg["active"] if active is not None else agg["payers"]
        agg[f"share_over_{x:g}"] = cnt.reindex(agg.index).fillna(0) / den
    agg = agg.reset_index()
    out: dict = {}
    meta_add = {"revenue": True, "revenue_capped": True, "log_revenue": True, "orders": True, "payers": True}
    for col in agg.columns:
        if col in (date, geo, "active"):
            continue
        p = GeoPanel.from_long(agg, date, geo, col)
        p.values = p.values.copy()
        if col in ("revenue", "revenue_capped", "log_revenue", "orders", "payers"):
            # нет транзакций за гео-день = 0 (а не пропуск), если в этот день данные вообще есть
            have_day = ~np.isnan(p.values).all(1)
            p.values[have_day] = np.nan_to_num(p.values[have_day])
        p.meta["additive"] = meta_add.get(col, False)
        if col == "revenue":
            p.meta["outcome_type"] = "revenue"
        out[col] = p
    if lookback_days is not None:
        rep = _repeat_flags(d, date, geo, user, lookback_days)
        start = d[date].min() + pd.Timedelta(days=lookback_days)
        for name, col, how in (("new_customers", "is_new", "users"), ("repeat_orders", "is_repeat", "orders"),
                               ("repeat_buyers", "is_repeat", "users")):
            sub = rep[rep[col]]
            ser = (sub.groupby([date, geo])["n_orders"].sum() if how == "orders"
                   else sub.groupby([date, geo]).size()).rename(name).reset_index()
            p = GeoPanel.from_long(ser, date, geo, name) if len(ser) else None
            base = out["orders"]
            vals = np.zeros_like(base.values)
            if p is not None:
                pos = {g: j for j, g in enumerate(p.geos)}
                dpos = {dd: i for i, dd in enumerate(p.dates)}
                for i, dd in enumerate(base.dates):
                    if dd in dpos:
                        for j, g in enumerate(base.geos):
                            if g in pos:
                                vals[i, j] = np.nan_to_num(p.values[dpos[dd], pos[g]])
            vals[np.isnan(base.values)] = np.nan
            vals[base.dates < np.datetime64(start.date(), "D")] = np.nan
            q = GeoPanel(base.dates, base.geos, vals, name)
            q.meta["additive"] = True
            q.meta["censored_until"] = str(start.date())
            out[name] = q
    payer_counts = out["payers"].values
    out["_info"] = {"cap_value": cap, "median_payers_per_geo_day": float(np.nanmedian(payer_counts)),
                    "warning": (f"Медиана платящих на гео-день {np.nanmedian(payer_counts):.0f} < {min_payers}: "
                                "перцентили и средние по гео-дню будут шумными; агрегируйте до недель или "
                                "укрупните гео." if np.nanmedian(payer_counts) < min_payers else None)}
    return out


def _repeat_flags(d: pd.DataFrame, date: str, geo: str, user: str, lookback_days: int | None) -> pd.DataFrame:
    """Пользователь-день: число заказов, предыдущий и следующий день заказа, новый/повторный."""
    ud = d.groupby([user, date, geo]).size().rename("n_orders").reset_index()
    # если в один день заказы в разных гео — гео дня = гео первого заказа (по порядку строк)
    ud = ud.sort_values([user, date]).drop_duplicates([user, date], keep="first") \
        .merge(d.groupby([user, date]).size().rename("n_day").reset_index(), on=[user, date])
    ud["n_orders"] = ud["n_day"]
    ud = ud.drop(columns="n_day").sort_values([user, date]).reset_index(drop=True)
    g = ud.groupby(user)[date]
    ud["prev_day"] = g.shift(1)
    ud["next_day"] = g.shift(-1)
    gap = (ud[date] - ud["prev_day"]).dt.days
    lb = np.inf if lookback_days is None else lookback_days
    ud["is_repeat"] = gap.notna() & (gap <= lb)
    ud["is_new"] = ~ud["is_repeat"]
    return ud


def cohort_repeat_panels(df: pd.DataFrame, date: str, geo: str, user: str, windows: Sequence[int] = (30,),
                         cutoff=None, lookback_days: int = 90) -> dict:
    """Повторные покупки новых клиентов по когортам «дата первого заказа × гео».

    Для когорты дня d (новые покупатели: нет заказа за lookback_days до d) и окна W:
    - cohort_size — новых покупателей;
    - repeat_buyers_Wd — сколько из них сделали ещё заказ в (d, d + W] (в любом гео);
    - repeat_orders_Wd — сколько заказов они сделали в (d, d + W];
    - repeat_share_Wd — доля повторно купивших (неаддитивна).
    Созревание: когорта дня d готова, только если d + W ≤ cutoff (по умолчанию — последняя дата
    данных); незрелые даты — NaN, а не «нет повторов». Первые lookback_days истории — NaN (цензура).
    Ловушка: реклама меняет и число, и состав новых клиентов — доля повторных может упасть просто
    потому, что пришли «случайные» покупатели. Главной лучше брать аддитивный repeat_buyers_Wd
    (повторные покупатели из когорт теста), а долю — как пояснение.
    """
    d = df[[date, geo, user]].copy()
    d[date] = pd.to_datetime(d[date]).dt.normalize()
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else d[date].max()
    ud = _repeat_flags(d, date, geo, user, lookback_days)
    start = d[date].min() + pd.Timedelta(days=lookback_days)
    coh = ud[ud.is_new].copy()
    # все пользователь-дни для подсчёта заказов в окне
    allud = ud[[user, date, "n_orders"]].rename(columns={date: "od", "n_orders": "k"})
    m = coh[[user, date, geo]].merge(allud, on=user)
    m["lag"] = (m["od"] - m[date]).dt.days
    out: dict = {}
    dates = pd.date_range(d[date].min(), d[date].max())
    geos = sorted(d[geo].astype(str).unique())
    size = coh.groupby([date, geo]).size().unstack().reindex(index=dates, columns=geos).fillna(0)
    size.columns = size.columns.astype(str)
    censor = dates < start
    sz = size.to_numpy(float).copy()
    sz[censor] = np.nan
    out["cohort_size"] = GeoPanel(dates.values, geos, sz, "cohort_size", {"additive": True})
    info = {"censored_until": str(start.date()), "cutoff": str(cutoff.date())}
    for W in windows:
        win = m[(m.lag > 0) & (m.lag <= W)]
        buyers = win.drop_duplicates([user, date]).groupby([date, geo]).size().unstack()
        orders = win.groupby([date, geo])["k"].sum().unstack()
        immature = dates + pd.Timedelta(days=W) > cutoff
        for name, tab in ((f"repeat_buyers_{W}d", buyers), (f"repeat_orders_{W}d", orders)):
            tab = tab.reindex(index=dates, columns=geos).fillna(0) if tab is not None and len(tab) else \
                pd.DataFrame(0.0, index=dates, columns=geos)
            v = tab.to_numpy(float).copy()
            v[censor | immature] = np.nan
            out[name] = GeoPanel(dates.values, geos, v, name, {"additive": True, "window_days": W})
        with np.errstate(invalid="ignore", divide="ignore"):
            sh = out[f"repeat_buyers_{W}d"].values / np.where(sz > 0, sz, np.nan)
        out[f"repeat_share_{W}d"] = GeoPanel(dates.values, geos, sh, f"repeat_share_{W}d",
                                             {"additive": False, "window_days": W})
        info[f"last_mature_cohort_{W}d"] = str((cutoff - pd.Timedelta(days=W)).date())
    out["_info"] = info
    return out


def repeat_window_report(df: pd.DataFrame, date: str, geo: str, user: str,
                         windows: Sequence[int] = (7, 14, 30, 60, 90), horizon: int | None = None,
                         lookback_days: int = 90, capture_target: float = 0.7, test_len: int = 28) -> dict:
    """Какое окно брать для повторных заказов: сколько повторов «успевает» случиться за W дней.

    Берутся когорты новых клиентов, для которых виден весь horizon (по умолчанию max(windows)).
    - repeat_within[W] — доля когорты с повторным заказом за W дней;
    - capture[W] — какую часть повторов за horizon ловит окно W;
    - median_days_to_repeat — медиана дней до второго заказа у повторивших в пределах horizon.
    Рекомендация: наименьшее W с capture ≥ capture_target. Цена окна: итог теста будет готов через
    W дней после окончания теста (и ещё задержка выгрузки), а последние W дней данных до среза в
    дизайне не используются. Сравните окна и по шуму: metric_noise_report на панелях
    cohort_repeat_panels(..., windows=...).
    """
    d = df[[date, geo, user]].copy()
    d[date] = pd.to_datetime(d[date]).dt.normalize()
    horizon = horizon or max(windows)
    cutoff = d[date].max()
    ud = _repeat_flags(d, date, geo, user, lookback_days)
    start = d[date].min() + pd.Timedelta(days=lookback_days)
    coh = ud[ud.is_new & (ud[date] >= start) & (ud[date] + pd.Timedelta(days=horizon) <= cutoff)]
    if len(coh) < 100:
        raise ValueError(f"Мало когорт с полным горизонтом {horizon} дн. ({len(coh)} клиентов): нужна более длинная история.")
    t2 = (coh["next_day"] - coh[date]).dt.days
    within = {W: float((t2 <= W).mean()) for W in sorted(set(windows) | {horizon})}
    base = within[horizon]
    capture = {W: (within[W] / base if base > 0 else float("nan")) for W in windows}
    rec = next((W for W in sorted(windows) if capture[W] >= capture_target), max(windows))
    rep = t2[t2 <= horizon]
    return {"n_customers": int(len(coh)), "horizon": horizon, "repeat_within": within, "capture": capture,
            "median_days_to_repeat": float(rep.median()) if len(rep) else float("nan"),
            "recommended_window": rec,
            "note": (f"Окно {rec} дн. ловит {capture[rec]:.0%} повторов за {horizon} дн. Итог теста длиной "
                     f"{test_len} дн. по этой метрике — через {rec} дн. после окончания теста плюс задержка выгрузки.")}


def maturity_plan(test_start, test_end, window_days: int = 0, data_lag_days: int = 0, cooldown_days: int = 0,
                  metric: str = "calendar") -> dict:
    """Когда метрика «соберётся» и можно читать результат.

    metric="calendar" (заказы, выручка, повторные заказы по дню заказа): готово после теста + cooldown +
      задержка выгрузки. Эффект на повторы новых клиентов из теста растянется после теста — для него
      cooldown ≥ окна повторов или когортная метрика.
    metric="cohort" (повторные покупки когорт теста в окне W): когорта последнего дня теста созреет
      через W дней; итог — test_end + W + задержка. Промежуточный срез возможен только по созревшим
      когортам (первые дни теста) — отметьте это как незапланированный взгляд.
    """
    ts, te = pd.Timestamp(test_start), pd.Timestamp(test_end)
    if metric == "cohort":
        ready = te + pd.Timedelta(days=window_days + data_lag_days)
        analysis = (str(ts.date()), str(te.date()))
        note = (f"Когорты {ts.date()}…{te.date()}, окно {window_days} дн.: данные до {(te + pd.Timedelta(days=window_days)).date()}, "
                f"результат не раньше {ready.date()}.")
    elif metric == "calendar":
        ready = te + pd.Timedelta(days=cooldown_days + data_lag_days)
        analysis = (str(ts.date()), str((te + pd.Timedelta(days=cooldown_days)).date()))
        note = (f"Анализ {analysis[0]}…{analysis[1]} (тест + cooldown {cooldown_days} дн.), результат не раньше {ready.date()}.")
        if window_days and cooldown_days < window_days:
            note += f" Повторы клиентов из теста (окно {window_days} дн.) попадут лишь частично: cooldown < окна."
    else:
        raise ValueError("metric: calendar | cohort")
    return {"analysis_dates": analysis, "result_ready": str(ready.date()), "note": note}


def _random_split_noise(Y: np.ndarray, test_len: int, n_splits: int, rng: np.random.Generator,
                        share: float = 0.5, n_windows: int = 4, pre_len: int | None = None) -> np.ndarray:
    """Относительная ошибка прогноза суммы (в долях от контроля) за окно длины test_len для случайных разбиений гео
    на нескольких последних окнах истории (одни и те же разбиения для всех окон)."""
    T, G = Y.shape
    pre_len = pre_len or 3 * test_len
    wins = _windows(T, test_len, min(pre_len, T - test_len), n_windows, max(7, test_len // 2))
    masks = []
    for _ in range(n_splits):
        m = np.zeros(G, bool)
        m[rng.choice(G, max(1, int(round(share * G))), replace=False)] = True
        if not m.all():
            masks.append(m)
    errs = []
    for pre, post in wins:
        for m in masks:
            y, x = Y[:, m].sum(1), Y[:, ~m].sum(1)
            a, b = _scale_fit(x[pre], y[pre])
            cf = a + b * x[post]
            if cf.sum() > 0:
                errs.append((y[post].sum() - cf.sum()) / cf.sum())
    return np.asarray(errs)


def metric_noise_report(candidates: Mapping[str, GeoPanel], test_len: int = 28, n_splits: int = 100,
                        alpha: float = 0.1, power: float = 0.8, seed: int = 0, n_windows: int = 4) -> pd.DataFrame:
    """Сравнивает метрики-кандидаты по шуму, который важен именно для гео-теста.

    Для каждой метрики (на полных датах):
    - cv_daily: коэффициент вариации суммы по дням (сырая шумность);
    - acf1: автокорреляция суммы по дням (высокая → наблюдения не независимы, «n дней» обманчиво);
    - zero_share: доля нулевых гео-дней;
    - geo_noise: стандартное отклонение относительной ошибки прогноза суммы за окно test_len
      по прогнозу «половина гео ↔ другая половина» (доля от контроля) на случайных разбиениях и n_windows
      последних окнах истории (одинаковых для всех метрик). Общие колебания
      (сезонность, распродажи) сокращаются, остаётся то, что мешает гео-тесту;
    - mde_proxy: (z_{1−α/2} + z_мощности) × geo_noise — ориентир минимального lift при 50/50.

    Сравнивайте mde_proxy между метриками: метрика с меньшим значением даст тест мощнее.
    Но это разные вопросы бизнеса — выбор метрики остаётся за человеком.
    """
    zsum = _z(1 - alpha / 2) + _z(power)
    rows = []
    for name, p in candidates.items():
        rng = np.random.default_rng(seed)  # одинаковые разбиения для всех метрик
        if name.startswith("_"):
            continue
        Y = p.values[_complete_rows(p.values)]
        if len(Y) < 3 * test_len:
            rows.append({"metric": name, "note": f"мало полных дат ({len(Y)} < 3 × {test_len})"})
            continue
        tot = Y.sum(1)
        errs = _random_split_noise(Y, test_len, n_splits, rng, n_windows=n_windows)
        gn = float(np.std(errs, ddof=1)) if len(errs) > 2 else float("nan")
        rows.append({
            "metric": name, "additive": bool(p.meta.get("additive", False)),
            "mean_daily_total": float(tot.mean()), "cv_daily": float(tot.std(ddof=1) / tot.mean()) if tot.mean() else float("nan"),
            "acf1": float(_acf1(tot)), "zero_share": float((Y == 0).mean()),
            "geo_noise": gn, "aa_bias": float(np.mean(errs)) if len(errs) else float("nan"),
            "mde_proxy": zsum * gn,
        })
    df = pd.DataFrame(rows)
    if "mde_proxy" in df:
        df = df.sort_values("mde_proxy", na_position="last").reset_index(drop=True)
    return df


def metric_history_shift(panel: GeoPanel, window: int = 28, yoy: bool = True) -> dict:
    """Насколько сильно метрика менялась сама по себе: изменения суммы между соседними окнами
    длины window, тренд, недельная сезонность, год к году (если истории хватает).

    Нужен, чтобы сравнить ожидаемый эффект с естественными колебаниями: если метрика сама
    гуляет на ±15% от окна к окну, эффект 3% виден только за счёт контрольных гео, а не «до/после».
    """
    Y = panel.values
    tot = np.where(_complete_rows(Y), Y.sum(1), np.nan)
    T = len(tot)
    out: dict = {"window": window}
    chg = []
    for s in range(window, T - window + 1, max(1, window // 4)):
        a, b = np.nansum(tot[s - window:s]), np.nansum(tot[s:s + window])
        if a > 0 and np.isfinite(tot[s - window:s + window]).mean() > 0.9:
            chg.append(b / a - 1)
    chg = np.asarray(chg)
    if len(chg):
        out["window_change_quantiles"] = {q: float(np.quantile(chg, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
        out["window_change_sd"] = float(chg.std(ddof=1)) if len(chg) > 1 else float("nan")
    ok = np.isfinite(tot)
    t = np.arange(T, dtype=float)
    if ok.sum() > 10:
        b = np.polyfit(t[ok], tot[ok], 1)[0]
        out["trend_per_window_rel"] = float(b * window / np.nanmean(tot))
    if panel.meta.get("freq", "D") == "D" and ok.sum() >= 28:
        dow = (panel.dates.view("int64") - 4) % 7
        prof = np.array([np.nanmean(tot[dow == k]) for k in range(7)])
        out["weekday_profile_rel"] = (prof / np.nanmean(prof)).round(3).tolist()  # пн…вс
        out["weekday_amplitude"] = float((prof.max() - prof.min()) / np.nanmean(prof))
    if yoy and T >= 365 + window:
        cur, prev = np.nansum(tot[-window:]), np.nansum(tot[-window - 364:-364])
        out["yoy_last_window"] = float(cur / prev - 1) if prev > 0 else None
    return out


def _acf1(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan")
    x = x - x.mean()
    den = (x * x).sum()
    return float((x[1:] * x[:-1]).sum() / den) if den > 0 else 0.0


def _z(q: float) -> float:
    return float(stats.norm.ppf(q))


# ======================================================================
# 2. География: перетекания и укрупнение гео
# ======================================================================

def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def spillover_clusters(geos: Sequence[str], lat: Sequence[float] | None = None, lon: Sequence[float] | None = None,
                       radius_km: float | None = None, flows: np.ndarray | None = None,
                       flow_threshold: float = 0.05, volume: Sequence[float] | None = None,
                       max_cluster_share: float = 0.3) -> dict:
    """Группирует гео, между которыми вероятны перетекания, в «супер-гео» (назначаются целиком).

    Связь между гео i и j, если:
    - расстояние между центрами < radius_km (люди ездят, доставка из соседнего склада, общий ТВ-регион);
    - или flows[i, j] ≥ flow_threshold: доля отклика гео i, пришедшая из j (заказы с доставкой в
      другой регион, поездки, пересечение аудиторий рекламы). Матрица не обязана быть симметричной.
    Кластеры — компоненты связности. Плюс подсказки:
    - pairs: все связанные пары с причиной;
    - big_clusters: кластеры с долей объёма > max_cluster_share — их нельзя целиком отдать в тест
      без потери мощности; варианты: буферные гео (исключить связующие) или более крупная единица.
    """
    geos = [str(g) for g in geos]
    G = len(geos)
    adj = np.zeros((G, G), bool)
    reason: dict = {}
    if lat is not None and lon is not None and radius_km is not None:
        la, lo = np.asarray(lat, float), np.asarray(lon, float)
        D = haversine_km(la[:, None], lo[:, None], la[None, :], lo[None, :])
        close = (D < radius_km) & ~np.eye(G, dtype=bool)
        adj |= close
        for i, j in zip(*np.where(np.triu(close))):
            reason[(i, j)] = f"{D[i, j]:.0f} км"
    if flows is not None:
        F = np.asarray(flows, float)
        if F.shape != (G, G):
            raise ValueError("flows должна быть G × G в порядке geos.")
        strong = (np.maximum(F, F.T) >= flow_threshold) & ~np.eye(G, dtype=bool)
        adj |= strong
        for i, j in zip(*np.where(np.triu(strong))):
            reason[(i, j)] = (reason.get((i, j), "") + f" поток {max(F[i, j], F[j, i]):.0%}").strip()
    # компоненты связности
    label = -np.ones(G, int)
    c = 0
    for s in range(G):
        if label[s] >= 0:
            continue
        stack = [s]
        label[s] = c
        while stack:
            u = stack.pop()
            for v in np.where(adj[u])[0]:
                if label[v] < 0:
                    label[v] = c
                    stack.append(v)
        c += 1
    vol = np.ones(G) if volume is None else np.asarray(volume, float)
    clusters = {}
    for k in range(c):
        mem = [geos[i] for i in np.where(label == k)[0]]
        clusters[f"cl{k}" if len(mem) > 1 else mem[0]] = mem
    mapping = {g: name for name, mem in clusters.items() for g in mem}
    share = {name: float(vol[[geos.index(g) for g in mem]].sum() / vol.sum()) for name, mem in clusters.items()}
    big = {k: v for k, v in share.items() if v > max_cluster_share}
    pairs = [{"geo_a": geos[i], "geo_b": geos[j], "reason": r} for (i, j), r in sorted(reason.items())]
    advice = []
    multi = {k: v for k, v in clusters.items() if len(v) > 1}
    if multi:
        advice.append(f"{len(multi)} групп связанных гео: назначайте каждую целиком (merge_geos), иначе часть "
                      "эффекта утечёт в контроль и lift занизится.")
    if big:
        advice.append(f"Слишком крупные группы {list(big)} (> {max_cluster_share:.0%} объёма): разорвите их "
                      "буферными гео (исключить связующие гео из теста и контроля) или оставьте в контроле.")
    if not multi:
        advice.append("Связанных гео не найдено при заданных порогах.")
    return {"mapping": mapping, "clusters": clusters, "volume_share": share, "pairs": pairs,
            "big_clusters": big, "n_units": c, "advice": advice}


def merge_geos(panel: GeoPanel, mapping: Mapping[str, str]) -> GeoPanel:
    """Суммирует гео в укрупнённые единицы по mapping {гео: единица}. Пропуск в любом гео → NaN единицы."""
    units = sorted(set(mapping.get(g, g) for g in panel.geos))
    out = np.zeros((panel.T, len(units)))
    for k, u in enumerate(units):
        cols = [j for j, g in enumerate(panel.geos) if mapping.get(g, g) == u]
        out[:, k] = panel.values[:, cols].sum(1)
    p = GeoPanel(panel.dates, units, out, panel.name, panel.meta)
    return p


# ======================================================================
# 3. Динамика по гео: профиль, кластеры, аномалии
# ======================================================================

def _scale_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Прогноз y по x в долях: y ≈ k·x, k = Σy / Σx на обучающих датах (как в разности разностей).

    Это диагностика для этапов 1–3 и для порога ререндомизации, а не метод оценки эффекта:
    эффект по TBR считает Meridian GeoX (geox_tools.py). Возвращает (0, k), чтобы прогноз был a + k·x.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    sx = x[ok].sum()
    return 0.0, float(y[ok].sum() / sx) if sx > 0 else 0.0


def geo_profile(panel: GeoPanel, recent: int = 28, holdout_share: float = 1 / 3, weekly: bool = True) -> pd.DataFrame:
    """Признаки динамики каждого гео (только полные даты).

    share — доля объёма; mean; cv — вариация по дням; acf1; trend_rel — изменение за весь период
    по линейному тренду относительно среднего; trend_vs_rest — тот же тренд минус тренд остальных;
    corr_rest — корреляция недельных изменений гео и суммы остальных (похожесть направления);
    r2_rest — доля дисперсии гео, предсказанная по сумме остальных вне выборки (последняя треть
    истории; по неделям, если weekly и недель ≥ 12): низкий r2 → гео плохо прогнозируется;
    noise_rest — относительная ошибка этого прогноза (RMSE / среднее);
    recent_shift — изменение за последние `recent` дат против предыдущих, минус то же у остальных
    (недавний разворот или локальное событие); zero_share.
    """
    Y = panel.values[_complete_rows(panel.values)]
    T, G = Y.shape
    if T < 3 * recent:
        recent = max(7, T // 4)
    tot = Y.sum(1)
    t = np.arange(T, dtype=float)
    rows = []
    for j, g in enumerate(panel.geos):
        y = Y[:, j]
        rest = tot - y
        m = y.mean()
        slope = np.polyfit(t, y, 1)[0] if m else 0.0
        slope_r = np.polyfit(t, rest, 1)[0]
        tr = slope * T / m if m else float("nan")
        trr = slope_r * T / rest.mean()
        wk = _weekly_sums(y)
        wr = _weekly_sums(rest)
        dy, dr = np.diff(np.log(np.maximum(wk, 1e-9))), np.diff(np.log(np.maximum(wr, 1e-9)))
        corr = float(np.corrcoef(dy, dr)[0, 1]) if len(dy) > 3 and dy.std() > 0 and dr.std() > 0 else float("nan")
        # прогноз по остальным — на неделях (дневной шум мелких гео не должен решать), если их ≥ 12
        yy, xx = (wk, wr) if weekly and len(wk) >= 12 else (y, rest)
        k_tr = int(len(yy) * (1 - holdout_share))
        a, b = _scale_fit(xx[:k_tr], yy[:k_tr])
        res = yy[k_tr:] - (a + b * xx[k_tr:])
        var = yy[k_tr:].var()
        r2 = float(1 - (res ** 2).mean() / var) if var > 0 else float("nan")
        noise = float(np.sqrt((res ** 2).mean()) / yy.mean()) if yy.mean() else float("nan")
        if T >= 2 * recent:
            ry = y[-recent:].sum() / max(y[-2 * recent:-recent].sum(), 1e-9) - 1
            rr = rest[-recent:].sum() / max(rest[-2 * recent:-recent].sum(), 1e-9) - 1
            shift = ry - rr
        else:
            shift = float("nan")
        rows.append({"geo": g, "share": y.sum() / tot.sum(), "mean": m,
                     "cv": y.std(ddof=1) / m if m else float("nan"), "acf1": _acf1(y),
                     "trend_rel": tr, "trend_vs_rest": tr - trr, "corr_rest": corr, "r2_rest": r2,
                     "noise_rest": noise,
                     "recent_shift": shift, "zero_share": float((y == 0).mean())})
    return pd.DataFrame(rows).sort_values("share", ascending=False).reset_index(drop=True)


def _weekly_sums(y: np.ndarray) -> np.ndarray:
    n = len(y) // 7
    return y[: n * 7].reshape(n, 7).sum(1) if n >= 2 else y


def _kmeans(X: np.ndarray, k: int, rng: np.random.Generator, n_init: int = 20, iters: int = 100):
    best = (np.inf, None, None)
    n = len(X)
    for _ in range(n_init):
        c = [X[rng.integers(n)]]
        for _ in range(1, k):  # k-means++
            d2 = np.min(((X[:, None, :] - np.array(c)[None]) ** 2).sum(-1), axis=1)
            c.append(X[rng.choice(n, p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(n)])
        C = np.array(c)
        for _ in range(iters):
            lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
            C_new = np.array([X[lab == i].mean(0) if (lab == i).any() else C[i] for i in range(k)])
            if np.allclose(C_new, C):
                break
            C = C_new
        inertia = ((X - C[lab]) ** 2).sum()
        if inertia < best[0]:
            best = (inertia, lab, C)
    return best[1], best[2]


def _silhouette(X: np.ndarray, lab: np.ndarray) -> float:
    D = np.sqrt(((X[:, None, :] - X[None]) ** 2).sum(-1))
    s = []
    for i in range(len(X)):
        same = lab == lab[i]
        if same.sum() <= 1:
            s.append(0.0)
            continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, lab == k].mean() for k in np.unique(lab) if k != lab[i])
        s.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(s))


def cluster_geos(panel: GeoPanel, k: int | None = None, k_range: Sequence[int] = (2, 3, 4, 5, 6),
                 features: Sequence[str] = ("cv", "trend_vs_rest", "corr_rest", "acf1", "noise_rest"),
                 shape_components: int = 2, seed: int = 0, min_cluster_share: float = 0.05) -> dict:
    """Кластеры гео по динамике метрики (k-means на стандартизованных признаках).

    Признаки по умолчанию — из geo_profile плюс форма ряда: первые `shape_components` главных
    компонент недельного ряда гео, нормированного на своё среднее (похожие сезонность и пики).
    Объём не входит в признаки, чтобы кластеры были про динамику; доля объёма показана в таблице.
    Выбросы признаков обрезаются (медиана ± 4 MAD), затем стандартизация. k=None — выбор k по силуэту
    из k_range среди разбиений, где в каждом кластере ≥ min_cluster_share гео (≥ 2). Те же кластеры годятся как страты для назначения
    (как stratified sampling в Meridian GeoX: там признаки среднее, CV, тренд, автокорреляция, DTW).
    """
    rng = np.random.default_rng(seed)
    prof = geo_profile(panel).set_index("geo").loc[panel.geos]
    X = prof[list(features)].to_numpy(float)
    if shape_components:
        Y = panel.values[_complete_rows(panel.values)]
        W = np.array([_weekly_sums(Y[:, j]) for j in range(panel.G)])
        W = W / np.maximum(W.mean(1, keepdims=True), 1e-12)
        W = W - W.mean(0)
        U, S, _ = np.linalg.svd(W, full_matrices=False)
        X = np.column_stack([X, U[:, :shape_components] * S[:shape_components]])
    # обрезка выбросов (медиана ± 4 MAD), затем обычная стандартизация: одно аномальное гео не
    # забирает себе целый кластер, а двухвершинный признак (две группы трендов) не сжимается
    cols = []
    for c in range(X.shape[1]):
        x = X[:, c].astype(float)
        med = np.nanmedian(x)
        mad = np.nanmedian(np.abs(x - med)) * 1.4826
        if np.isfinite(mad) and mad > 0:
            x = np.clip(x, med - 4 * mad, med + 4 * mad)
        sd = np.nanstd(x)
        cols.append((x - np.nanmean(x)) / sd if sd > 0 else np.zeros_like(x))
    X = np.nan_to_num(np.column_stack(cols))
    G = len(X)
    sil = {}
    min_size = max(2, int(math.ceil(min_cluster_share * G)))
    if k is None:
        best = None
        for kk in k_range:
            if kk >= G:
                break
            lab, _ = _kmeans(X, kk, rng)
            if np.bincount(lab, minlength=kk).min() < min_size:
                continue
            sil[kk] = _silhouette(X, lab)
            if best is None or sil[kk] > sil[best]:
                best = kk
        k = best or 2
    lab, _ = _kmeans(X, k, rng)
    prof = prof.assign(cluster=lab)
    tab = prof.groupby("cluster").agg(n_geos=("share", "size"), volume_share=("share", "sum"),
                                      cv=("cv", "median"), trend_vs_rest=("trend_vs_rest", "median"),
                                      corr_rest=("corr_rest", "median"), r2_rest=("r2_rest", "median"),
                                      noise_rest=("noise_rest", "median"))
    return {"labels": dict(zip(panel.geos, lab.tolist())), "k": k, "silhouette": sil,
            "clusters": tab.reset_index(), "profile": prof.reset_index()}


def flag_geos(profile: pd.DataFrame, max_share: float = 0.3, min_r2: float | None = None, z: float = 3.0,
              z_noise: float = 3.0, max_zero_share: float = 0.5, shift_thr: float = 0.25) -> dict:
    """Флаги гео по профилю (geo_profile или cluster_geos()["profile"]) и сколько объёма уходит.

    - dominant: доля > max_share — нельзя отдать в тест (GeoX ограничивает тест 30% объёма);
      обычно оставляют в контроле (included_control_geos в GeoX) или исключают;
    - noisy: шум прогноза по остальным (noise_rest) заметно выше, чем у других гео
      (робастный z логарифма > z_noise), или (если задан) r2_rest < min_r2;
    - divergent: тренд относительно остальных с робастным z > z, или корреляция направлений < 0;
    - shifted: недавний сдвиг |recent_shift| > shift_thr — локальное событие или разворот;
    - low_response: доля нулей > max_zero_share.
    Решение «исключить» принимает человек: смотрите, сколько объёма теряется.
    """
    p = profile.reset_index(drop=True).copy()
    flags = {g: [] for g in p.geo}
    zn = _robust_z(np.log(np.maximum(p.noise_rest.to_numpy(float), 1e-9)))
    zt = _robust_z(p.trend_vs_rest.to_numpy(float))
    for i, r in p.iterrows():
        f = flags[r.geo]
        if r.share > max_share:
            f.append("dominant")
        if (min_r2 is not None and np.isfinite(r.r2_rest) and r.r2_rest < min_r2) or zn[i] > z_noise:
            f.append("noisy")
        if abs(zt[i]) > z or (np.isfinite(r.corr_rest) and r.corr_rest < 0):
            f.append("divergent")
        if np.isfinite(r.recent_shift) and abs(r.recent_shift) > shift_thr:
            f.append("shifted")
        if r.zero_share > max_zero_share:
            f.append("low_response")
    flagged = {str(g): f for g, f in flags.items() if f}
    share = dict(zip(map(str, p.geo), p.share))
    lost = {fl: float(sum(share[g] for g, f in flagged.items() if fl in f))
            for fl in ("dominant", "noisy", "divergent", "shifted", "low_response")}
    drop = [g for g, f in flagged.items() if {"noisy", "divergent", "low_response"} & set(f) and "dominant" not in f]
    return {"flags": flagged, "volume_share_flagged": lost, "drop_candidates": drop,
            "volume_share_if_drop_noisy_divergent": float(sum(share[g] for g in drop))}


# ======================================================================
# 4. Дизайн: законы назначения, методы оценки, мощность
# ======================================================================

@dataclass
class AssignmentLaw:
    """Закон случайного назначения гео — одинаково используется в дизайне и в анализе.

    rule: "random" | "stratified" | "pairs".
    share: доля гео в тесте (для pairs не нужна — по одному из пары).
    strata: {гео: страта} для stratified; pairs: {гео: номер пары} для pairs.
    control_only: гео, которые всегда в контроле (крупные, «защищённые»).
    exclude: гео вне эксперимента (буферы, аномальные).
    max_treat_volume: максимум доли объёма в тесте (как max_conversions_percent в GeoX); при
      превышении назначение перетягивается заново.
    min_r2: порог качества прогноза на истории (ререндомизация). Тот же порог применяется к
      плацебо-назначениям в анализе — иначе p-value смещён (см. references/methods.md).
    """
    rule: str = "random"
    share: float = 0.5
    strata: Mapping[str, object] | None = None
    pairs: Mapping[str, int] | None = None
    control_only: Sequence[str] = ()
    exclude: Sequence[str] = ()
    max_treat_volume: float | None = None
    min_r2: float | None = None
    max_tries: int = 200
    balance_periods: int | None = None
    balance_signature: str | None = None

    def draw(self, geos: Sequence[str], rng: np.random.Generator, volume: np.ndarray | None = None) -> np.ndarray:
        """Одно назначение: маска гео в тесте (False для контроля и исключённых)."""
        geos = [str(g) for g in geos]
        G = len(geos)
        excl = set(map(str, self.exclude)) | set(map(str, self.control_only))
        elig = np.array([g not in excl for g in geos])
        for _ in range(self.max_tries):
            m = np.zeros(G, bool)
            if self.rule == "random":
                idx = np.where(elig)[0]
                n = int(round(self.share * len(idx)))
                m[rng.choice(idx, n, replace=False)] = True
            elif self.rule == "stratified":
                if not self.strata:
                    raise ValueError("Для stratified нужен strata {гео: страта}.")
                lab = np.array([self.strata.get(g, "_none") for g in geos], dtype=object)
                carry = 0.0
                for s in sorted(set(lab[elig].tolist()), key=str):
                    idx = np.where(elig & (lab == s))[0]
                    want = self.share * len(idx) + carry
                    n = int(math.floor(want + rng.random()))  # случайное округление
                    n = min(max(n, 0), len(idx))
                    carry = want - n
                    m[rng.choice(idx, n, replace=False)] = True
            elif self.rule == "pairs":
                if not self.pairs:
                    raise ValueError("Для pairs нужен pairs {гео: номер пары}.")
                pid = np.array([self.pairs.get(g, -1) for g in geos])
                for k in np.unique(pid[pid >= 0]):
                    idx = np.where(pid == k)[0]
                    if len(idx) != 2:
                        raise ValueError(f"Пара {k}: {len(idx)} гео, нужно 2.")
                    if not elig[idx].all():
                        raise ValueError(f"Пара {k} содержит исключённое или закреплённое в контроле гео.")
                    m[idx[rng.integers(2)]] = True
            else:
                raise ValueError("rule: random | stratified | pairs")
            if self.max_treat_volume is None or volume is None or volume[m].sum() <= self.max_treat_volume * volume.sum():
                return m
        raise ValueError("Не удалось выполнить ограничение max_treat_volume: увеличьте порог или исключите крупные гео.")

    def control_mask(self, geos: Sequence[str], treat: np.ndarray) -> np.ndarray:
        excl = set(map(str, self.exclude))
        if self.rule == "pairs":
            pid = np.array([(self.pairs or {}).get(str(g), -1) for g in geos])
            return (~treat) & (pid >= 0) & np.array([str(g) not in excl for g in geos])
        return (~treat) & np.array([str(g) not in excl for g in geos])


def assign_random(share: float = 0.5, **kw) -> AssignmentLaw:
    return AssignmentLaw(rule="random", share=share, **kw)


def assign_stratified(strata: Mapping[str, object], share: float = 0.5, **kw) -> AssignmentLaw:
    return AssignmentLaw(rule="stratified", share=share, strata=dict(strata), **kw)


def make_pairs(panel: GeoPanel, by: str = "volume", exclude: Sequence[str] = (), pre_end=None) -> dict:
    """Пары гео для парного дизайна (Trimmed Match).

    by="volume" — сортировка по объёму и пары соседей (как в дизайне Trimmed Match, Chen et al. 2021);
    by="shape" — жадный подбор пар с минимальным расстоянием между нормированными рядами.
    При нечётном числе гео самое мелкое остаётся вне пар (его можно держать в контроле).
    """
    p = panel if pre_end is None else panel.subset(end=pre_end)
    Y = p.values[_complete_rows(p.values)]
    excl = set(map(str, exclude))
    idx = [j for j, g in enumerate(p.geos) if g not in excl]
    vol = Y.sum(0)
    pairs: dict = {}
    if by == "volume":
        order = sorted(idx, key=lambda j: -vol[j])
        for k in range(len(order) // 2):
            pairs[p.geos[order[2 * k]]] = k
            pairs[p.geos[order[2 * k + 1]]] = k
        left = [p.geos[order[-1]]] if len(order) % 2 else []
    elif by == "shape":
        Z = Y[:, idx] / np.maximum(Y[:, idx].mean(0), 1e-12)
        D = np.sqrt(((Z[:, :, None] - Z[:, None, :]) ** 2).mean(0))
        D += np.diag(np.full(len(idx), np.inf))
        free = set(range(len(idx)))
        k = 0
        while len(free) >= 2:
            f = sorted(free)
            sub = D[np.ix_(f, f)]
            a, b = np.unravel_index(np.argmin(sub), sub.shape)
            pairs[p.geos[idx[f[a]]]] = k
            pairs[p.geos[idx[f[b]]]] = k
            free -= {f[a], f[b]}
            k += 1
        left = [p.geos[idx[j]] for j in free]
    else:
        raise ValueError("by: volume | shape")
    return {"pairs": pairs, "unpaired": left, "n_pairs": len(pairs) // 2}


# ---------------- методы оценки ----------------

def _proj_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    th = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(v - th, 0)


def synthetic_control_weights(X: np.ndarray, y: np.ndarray, intercept: bool = False, ridge: float = 0.0,
                              iters: int = 2000, tol: float = 1e-9) -> tuple[np.ndarray, float]:
    """Веса на симплексе (w ≥ 0, Σw = 1): min ||y − c − Xw||² + ridge·||w||².

    X: T × K рядов контроля, y: T. intercept=True — со свободным сдвигом c (как в SDID и
    «demeaned SC»). Ускоренный проекционный градиент (FISTA).
    """
    T, K = X.shape
    if intercept:
        Xc, yc = X - X.mean(0), y - y.mean()
    else:
        Xc, yc = X, y
    L = 2 * (np.linalg.norm(Xc, 2) ** 2 + ridge) + 1e-12
    w = np.full(K, 1.0 / K)
    z, tk = w.copy(), 1.0
    f_old = np.inf
    for _ in range(iters):
        g = 2 * (Xc.T @ (Xc @ z - yc) + ridge * z)
        w_new = _proj_simplex(z - g / L)
        t_new = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
        z = w_new + (tk - 1) / t_new * (w_new - w)
        w, tk = w_new, t_new
        f = float(((Xc @ w - yc) ** 2).sum() + ridge * (w ** 2).sum())
        if abs(f_old - f) <= tol * max(1.0, f):
            break
        f_old = f
    c = float(y.mean() - X.mean(0) @ w) if intercept else 0.0
    return w, c


def panel_cols(mask: np.ndarray) -> list:
    return np.where(mask)[0].tolist()


def _prep_rows(Y: np.ndarray, pre: np.ndarray, post: np.ndarray, cols: np.ndarray):
    ok = _complete_rows(Y[:, cols])
    return pre & ok, post & ok


def estimate_effect(Y: np.ndarray, treat: np.ndarray, control: np.ndarray, pre: np.ndarray, post: np.ndarray,
                    method: str = "did", pairs: np.ndarray | None = None, trim_rate: float | None = None) -> dict:
    """Эффект на суммарную метрику тестовых гео за период post.

    Y: T × G; treat/control: булевы маски гео; pre/post: булевы маски дат.
    Методы:
    - "did": разность разностей в долях: контрфакт = контроль × (тест/контроль на предпериоде);
    - "sc": синтетический контроль — выпуклая комбинация контрольных гео (каждое приведено к
      масштабу суммы теста), без сдвига (Abadie et al. 2010);
    - "sdid": синтетическая разность разностей — веса гео со сдвигом и регуляризацией плюс веса
      дат предпериода (Arkhangelsky et al. 2021);
    - "tm": Trimmed Match по парам (нужен pairs: номер пары на каждое гео, −1 — вне пар).
    Даты с пропуском в нужных гео пропускаются.
    Возвращает effect (абсолютный), counterfactual (сумма), lift, rmse_pre (масштаб шума на
    предпериоде), series (по датам post: факт, контрфакт).
    """
    if not treat.any() or not control.any() or (treat & control).any() or (pre & post).any():
        raise ValueError("Нужны непересекающиеся группы и периоды; обе группы должны содержать гео.")
    used = treat | control
    pre, post = _prep_rows(Y, pre, post, np.where(used)[0])
    if pre.sum() < 3 or post.sum() < 1:
        raise ValueError("Мало полных дат в предпериоде или тесте.")
    xc = Y[np.ix_(pre, control)]
    if not np.isfinite(xc).all() or np.nanmax(np.abs(xc)) == 0:
        raise ValueError("Контроль на предпериоде нулевой: контрфакт не построить "
                         "(нет данных по контрольным гео или выгрузка сломана).")
    y = Y[:, treat].sum(1)
    out: dict = {"method": method}
    if method == "did":
        x = Y[:, control].sum(1)
        baseline = x[pre].sum()
        if baseline <= 0:
            raise ValueError("Для DiD в долях нужна положительная сумма контроля до теста.")
        k = y[pre].sum() / baseline
        cf = k * x
        rmse = float(np.sqrt(np.mean((y - cf)[pre] ** 2)))
        out.update(scale=k)
    elif method == "sc":
        # синтетический контроль по форме ряда: каждое контрольное гео приведено к среднему теста
        Xc = Y[:, control]
        scale = y[pre].mean() / np.maximum(Xc[pre].mean(0), 1e-12)
        Xs = Xc * scale
        w, _ = synthetic_control_weights(Xs[pre], y[pre])
        cf = Xs @ w
        rmse = float(np.sqrt(np.mean((y - cf)[pre] ** 2)))
        out.update(weights=dict(zip(panel_cols(control), (w * scale).tolist())))
    elif method == "sdid":
        # SDID (Arkhangelsky et al. 2021) на среднем по тестовым гео: веса гео со сдвигом и
        # регуляризацией ζ, веса дат предпериода; эффект умножается на число тестовых гео
        n_t = int(treat.sum())
        ym = y / n_t
        Xc = Y[:, control]
        dX = np.diff(Xc[pre], axis=0)
        sigma = float(np.std(dX, ddof=1)) if dX.size > 1 else 0.0
        zeta = (n_t * int(post.sum())) ** 0.25 * sigma
        w, _ = synthetic_control_weights(Xc[pre], ym[pre], intercept=True, ridge=zeta ** 2 * pre.sum())
        lam, _ = synthetic_control_weights(Xc[pre].T, Xc[post].mean(0), intercept=True, ridge=1e-6 * pre.sum())
        synth = Xc @ w
        gap_pre = float(lam @ (ym[pre] - synth[pre]))
        cf = (synth + gap_pre) * n_t
        rmse = float(np.sqrt(np.mean(((ym - synth) - (ym - synth)[pre].mean())[pre] ** 2))) * n_t
        out.update(weights=dict(zip(panel_cols(control), w.tolist())), time_weights=lam)
    elif method == "tm":
        if pairs is None:
            raise ValueError("Для tm нужен pairs.")
        pid = np.asarray(pairs)
        ks = sorted(set(pid[(pid >= 0) & used].tolist()))
        dy, base, actual, res_pre = [], [], [], []
        k_pre = post.sum() / pre.sum()
        for k in ks:
            t_i = np.where((pid == k) & treat)[0]
            c_i = np.where((pid == k) & control)[0]
            if len(t_i) != 1 or len(c_i) != 1:
                continue
            yt, yc = Y[:, t_i[0]], Y[:, c_i[0]]
            # контрфакт пары: контроль в тесте + разность пары на предпериоде, приведённая к длине теста
            cf_i = yc[post].sum() + (yt[pre].sum() - yc[pre].sum()) * k_pre
            dy.append(yt[post].sum() - cf_i)
            base.append(cf_i)
            actual.append(yt[post].sum())
            res_pre.append(yt[pre] - yc[pre] - (yt[pre] - yc[pre]).mean())
        if len(dy) < 3:
            raise ValueError("Для Trimmed Match нужно ≥ 3 пар.")
        base = np.array(base)
        if np.any(base <= 0):
            raise ValueError("Контрфакт пары ≤ 0: пары слишком разные по уровню, переподберите пары.")
        # θ = lift: усечённое среднее (Δy_i − θ·cf_i) = 0 — крайние пары не решают исход
        tm = trimmed_match(np.array(dy), base, trim_rate=trim_rate)
        cf_sum = float(base.sum())
        eff = tm["estimate"] * cf_sum
        rmse = float(np.sqrt(np.mean(np.sum(res_pre, axis=0) ** 2)))
        out.update(effect=float(eff), counterfactual=cf_sum, lift=float(tm["estimate"]),
                   rmse_pre=rmse, n_pairs=len(dy), trim_rate=tm["trim_rate"], tm=tm,
                   actual=float(np.sum(actual)))
        return out
    else:
        raise ValueError(f"method: {METHODS}")
    eff_t = (y - cf)[post]
    cf_sum = float(cf[post].sum())
    out.update(effect=float(eff_t.sum()), counterfactual=cf_sum, actual=float(y[post].sum()),
               lift=float(eff_t.sum() / cf_sum) if cf_sum > 0 else float("nan"), rmse_pre=rmse,
               r2_pre=float(1 - np.mean((y - cf)[pre] ** 2) / np.var(y[pre])) if np.var(y[pre]) > 0 else float("nan"),
               series={"actual": y[post], "counterfactual": cf[post], "cumulative_effect": np.cumsum(eff_t)})
    return out


def _trimmed_stats(e: np.ndarray, lam: float) -> tuple[float, float, int]:
    """Усечённое среднее и его стандартная ошибка по винзоризованной дисперсии (Tukey–McLaughlin, Yuen)."""
    n = len(e)
    g = int(math.floor(lam * n))
    s = np.sort(e)
    tm = s[g:n - g].mean()
    w = np.clip(e, s[g], s[n - 1 - g])
    sw2 = w.var(ddof=1)
    h = n - 2 * g
    se = math.sqrt(sw2 * (n - 1) / (h * (h - 1))) if h > 1 else float("inf")
    return float(tm), float(se), h


def trimmed_match(delta_response: Sequence[float], delta_spend: Sequence[float], trim_rate: float | None = None,
                  conf: float = 0.9, max_trim: float = 0.25) -> dict:
    """Trimmed Match (Chen & Au 2019): устойчивая оценка iROAS по парам гео.

    delta_response[i] — разность отклика (тест − контроль) пары i за тест (можно минус разность
    на предпериоде), delta_spend[i] — разность расходов (> 0). Оценка θ решает
    «усечённое среднее e_i(θ) = Δy_i − θ·Δx_i равно 0»: доля trim_rate крайних пар с каждой стороны
    не участвует, поэтому одна аномальная пара не решает исход.
    Если delta_spend = 1 для всех пар, θ — усечённое среднее эффекта на пару.
    trim_rate=None — выбор из сетки 0…max_trim по минимальной ширине интервала (как в trimmed_match).
    Интервал — обращение теста Юэна для усечённого среднего (df = h − 1).
    """
    dy = np.asarray(delta_response, float)
    dx = np.asarray(delta_spend, float)
    if dy.shape != dx.shape or len(dy) < 3:
        raise ValueError("Нужны массивы одной длины, ≥ 3 пар.")
    if np.any(~np.isfinite(dy)) or np.any(~np.isfinite(dx)):
        raise ValueError("Пропуски в данных пар.")
    if np.any(dx <= 0):
        raise ValueError("delta_spend должен быть > 0 во всех парах (тестовое гео тратит больше). "
                         "Для go-dark поменяйте знаки обеих разностей.")
    n = len(dy)

    def solve(lam):
        f = lambda th: _trimmed_stats(dy - th * dx, lam)[0]
        r = dy / dx
        lo, hi = r.min() - 1, r.max() + 1
        th = optimize.brentq(f, lo, hi, xtol=1e-12)
        conf_q = stats.t.ppf(1 - (1 - conf) / 2, df=n - 2 * int(lam * n) - 1)
        tstat = lambda t0: (lambda m, se, h: m / se)(*_trimmed_stats(dy - t0 * dx, lam))
        span = (hi - lo) * 10 + 1
        try:
            low = optimize.brentq(lambda t0: tstat(t0) - conf_q, th - span, th, xtol=1e-10)
            high = optimize.brentq(lambda t0: tstat(t0) + conf_q, th, th + span, xtol=1e-10)
        except ValueError:
            low, high = -np.inf, np.inf
        return th, (low, high)

    grid = [trim_rate] if trim_rate is not None else [x for x in np.arange(0, max_trim + 1e-9, 0.05)
                                                         if n - 2 * int(x * n) >= 3]
    best = None
    for lam in grid:
        th, ci = solve(lam)
        width = ci[1] - ci[0]
        if best is None or width < best[2]:
            best = (lam, th, width, ci)
    lam, th, _, ci = best
    g = int(math.floor(lam * n))
    return {"estimate": float(th), "ci": (float(ci[0]), float(ci[1])), "trim_rate": float(lam),
            "pairs_trimmed_each_side": g, "n_pairs": n, "conf": conf,
            "note": "Выбор trim_rate по данным слегка сужает интервал; при < 10 пар фиксируйте trim_rate=0 или 0.1."}


def mde_from_se(se: float, alpha: float = 0.1, power: float = 0.8, two_sided: bool = True) -> float:
    """MDE = (z_{1−α/2} + z_мощности) × SE (формула Meridian GeoX)."""
    za = _z(1 - alpha / 2) if two_sided else _z(1 - alpha)
    return float((za + _z(power)) * se)


def _windows(T: int, test_len: int, pre_len: int, n_windows: int, step: int) -> list[tuple[np.ndarray, np.ndarray]]:
    wins = []
    end = T
    while len(wins) < n_windows and end - test_len - pre_len >= 0:
        pre = np.zeros(T, bool)
        post = np.zeros(T, bool)
        post[end - test_len:end] = True
        pre[end - test_len - pre_len:end - test_len] = True
        wins.append((pre, post))
        end -= step
    return wins


def _r2_out_of_sample(Y: np.ndarray, treat: np.ndarray, control: np.ndarray, rows: np.ndarray, val_len: int) -> float:
    """R² прогноза в долях от контроля на последних val_len датах предпериода (обучение на предыдущих)."""
    idx = np.where(rows & _complete_rows(Y[:, treat | control]))[0]
    if len(idx) < val_len + 7:
        return float("nan")
    tr, va = idx[:-val_len], idx[-val_len:]
    y, x = Y[:, treat].sum(1), Y[:, control].sum(1)
    a, b = _scale_fit(x[tr], y[tr])
    res = y[va] - (a + b * x[va])
    v = y[va].var()
    return float(1 - (res ** 2).mean() / v) if v > 0 else float("nan")


def simulate_design(panel: GeoPanel, law: AssignmentLaw, method: str = "did", test_len: int = 28,
                    pre_len: int | None = None, n_windows: int = 6, n_draws: int = 50, step: int | None = None,
                    effects: Sequence[float] = (0.0, 0.02, 0.05, 0.1), alpha: float = 0.1, power: float = 0.8,
                    seed: int = 0, cost_per_incremental: float | None = None) -> dict:
    """Мощность дизайна на истории: «а что, если бы тест прошёл в прошлом».

    Для n_windows прошлых окон длины test_len (с предпериодом pre_len перед каждым) и n_draws
    назначений из закона law: оценка lift при нулевом эффекте (A/A) и с добавленным эффектом
    (значения тестовых гео в окне × (1 + δ)). Так учитываются реальная автокорреляция, сезонность
    и разнородность гео — то, что ломает формулы «как в A/B».

    Возвращает:
    - aa_bias, se — среднее и разброс оценок lift в A/A; mde = (z + z) × se;
    - fpr_naive — доля A/A, где |lift| > критического значения при нормальной аппроксимации;
    - power_curve — доля обнаружений при каждом δ (порог — квантиль |A/A|, т.е. уровень α
      соблюдён по построению);
    - treat_volume_share — средняя доля объёма в тесте; mde_abs и budget (если задан
      cost_per_incremental = 1 / целевой iROAS: сколько стоит «купить» MDE).
    """
    rng = np.random.default_rng(seed)
    Y = panel.values
    T = len(Y)
    pre_len = pre_len or 3 * test_len
    step = step or max(7, test_len // 2)
    wins = _windows(T, test_len, pre_len, n_windows, step)
    if not wins:
        raise ValueError(f"Истории мало: нужно ≥ {test_len + pre_len} дат, есть {T}.")
    vol = np.nan_to_num(Y).sum(0)
    pairs_arr = None
    if law.rule == "pairs":
        pairs_arr = np.array([(law.pairs or {}).get(g, -1) for g in panel.geos])
    lifts = {e: [] for e in effects}
    abs_eff, vols, win_id = [], [], []
    for d in range(n_draws):
        treat = _draw_accepted(law, panel, rng, vol, wins[0][0] | wins[0][1], test_len)
        control = law.control_mask(panel.geos, treat)
        vols.append(vol[treat].sum() / vol[treat | control].sum())
        for wi, (pre, post) in enumerate(wins):
            for e in effects:
                Ye = Y
                if e:
                    Ye = Y.copy()
                    Ye[np.ix_(post, treat)] *= (1 + e)
                try:
                    r = estimate_effect(Ye, treat, control, pre, post, method, pairs=pairs_arr)
                except ValueError:
                    continue
                lifts[e].append(r["lift"])
                if e == 0:
                    abs_eff.append((r["effect"], r["counterfactual"]))
                    win_id.append(wi)
    aa = np.asarray(lifts[effects[0]] if effects[0] == 0 else lifts.get(0.0, []))
    if len(aa) < 10:
        raise ValueError("Слишком мало успешных симуляций A/A.")
    se = float(aa.std(ddof=1))
    crit = float(np.quantile(np.abs(aa - aa.mean()), 1 - alpha))
    zc = _z(1 - alpha / 2)
    curve = {float(e): float(np.mean(np.abs(np.asarray(v) - aa.mean()) > crit)) for e, v in lifts.items() if v}
    mde = mde_from_se(se, alpha, power)
    base = float(np.mean([c for _, c in abs_eff]))
    out = {"method": method, "rule": law.rule, "test_len": test_len, "pre_len": pre_len,
           "n_sims_aa": len(aa), "aa_bias": float(aa.mean()), "se": se, "mde": mde,
           "mde_abs": mde * base, "fpr_naive": float(np.mean(np.abs(aa) > zc * se)),
           "power_curve": curve, "treat_volume_share": float(np.mean(vols)),
           "aa_lifts": aa}
    if cost_per_incremental is not None:
        out["budget"] = out["mde_abs"] * cost_per_incremental
    wid = np.asarray(win_id)
    wmeans = np.array([aa[wid == k].mean() for k in np.unique(wid)]) if len(wid) == len(aa) else np.array([aa.mean()])
    out["aa_bias_by_window"] = wmeans.round(4).tolist()
    if len(wmeans) >= 3:
        t_bias = wmeans.mean() / (wmeans.std(ddof=1) / math.sqrt(len(wmeans)) + 1e-12)
    else:
        t_bias = 0.0
    if abs(t_bias) > 2.5 and abs(out["aa_bias"]) > 0.25 * se:
        out["warning"] = (f"Смещение A/A {out['aa_bias']:+.2%} одного знака во всех окнах истории: метод "
                          "систематически ошибается (тренды групп расходятся, крупное гео всегда в контроле). "
                          "Попробуйте другой метод, стратификацию, другой состав контроля или исключите "
                          "расходящиеся гео.")
    return out


def _draw_accepted(law: AssignmentLaw, panel: GeoPanel, rng: np.random.Generator, vol: np.ndarray,
                   rows: np.ndarray, val_len: int) -> np.ndarray:
    for _ in range(500):
        treat = law.draw(panel.geos, rng, vol)
        if law.min_r2 is None:
            return treat
        control = law.control_mask(panel.geos, treat)
        r2 = _r2_out_of_sample(panel.values, treat, control, rows, val_len)
        if np.isfinite(r2) and r2 >= law.min_r2:
            return treat
    raise ValueError(f"За 500 попыток не нашлось назначения с R² ≥ {law.min_r2}: снизьте порог.")


def _balance_signature(panel: GeoPanel, rows: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(repr(list(panel.geos)).encode("utf-8"))
    digest.update(panel.dates[rows].astype("<i8").tobytes())
    values = panel.values[rows].astype("<f8")
    values[np.isnan(values)] = np.nan
    digest.update(values.tobytes())
    return digest.hexdigest()


def choose_assignment(panel: GeoPanel, law: AssignmentLaw, test_len: int = 28, n_candidates: int = 500,
                      accept_top: float = 0.2, seed: int = 0) -> dict:
    """Выбор конкретного назначения через ререндомизацию (Morgan & Rubin 2012).

    1) n_candidates назначений из law; 2) у каждого — R² прогноза в долях от контроля на последних test_len
    датах истории; 3) порог = квантиль R² уровня 1 − accept_top; 4) итоговое назначение —
    независимое назначение по исходному закону с принятием при R² не ниже порога. Порог записывается в law.min_r2, и тот же закон
    используется в анализе (randomization_test): плацебо-назначения проходят тот же фильтр,
    поэтому p-value честный. Выбор «лучшего из 500» без этого даёт завышенную долю ложных
    находок (обсуждение в google/meridian-geox, issue #28).
    """
    rng = np.random.default_rng(seed)
    Y = panel.values
    vol = np.nan_to_num(Y).sum(0)
    rows = np.ones(len(Y), bool)
    r2s = []
    for _ in range(n_candidates):
        t = law.draw(panel.geos, rng, vol)
        c = law.control_mask(panel.geos, t)
        r2s.append(_r2_out_of_sample(Y, t, c, rows, test_len))
    r2s = np.asarray(r2s)
    finite = r2s[np.isfinite(r2s)]
    if not len(finite):
        raise ValueError("Нет назначений с конечным R²: проверьте длину истории, пропуски и размер групп.")
    thr = float(np.quantile(finite, 1 - accept_top))
    law_out = AssignmentLaw(**{**law.__dict__, "min_r2": thr, "balance_periods": test_len,
                              "balance_signature": _balance_signature(panel, rows)})
    # Независимая выборка после фиксации порога; этот же закон применяется в анализе.
    treat = _draw_accepted(law_out, panel, rng, vol, rows, test_len)
    r2 = _r2_out_of_sample(Y, treat, law.control_mask(panel.geos, treat), rows, test_len)
    return {"treat": treat, "treat_geos": panel.geos[treat].tolist(),
            "control_geos": panel.geos[law.control_mask(panel.geos, treat)].tolist(),
            "r2": float(r2), "r2_threshold": thr, "law": law_out,
            "treat_volume_share": float(vol[treat].sum() / vol[treat | law.control_mask(panel.geos, treat)].sum())}


# ======================================================================
# 5. Анализ теста
# ======================================================================

def _stat_parts(Y: np.ndarray, treat: np.ndarray, control: np.ndarray, pre: np.ndarray, post: np.ndarray,
                method: str, real_treat: np.ndarray, pairs: np.ndarray | None) -> tuple[float, float, float, float]:
    """Разложение эффекта на часть из «реально тестовых» гео (b) и остальное (a):
    effect(δ) = a + b/(1+δ), если значения реально тестовых гео в post делятся на (1+δ).
    Для did/sc веса зависят только от предпериода, поэтому эффект линеен по Y[post]. Для sdid веса по
    времени зависят от post контроля: разложение верно только при δ = 0 (p-value), интервал не строится.
    Возвращает (a, b, масштаб шума предпериода, контрфакт при δ=0).
    """
    r0 = estimate_effect(Y, treat, control, pre, post, method, pairs=pairs)
    if not real_treat.any():
        return r0["effect"], 0.0, r0["rmse_pre"], r0["counterfactual"]
    Y1 = Y.copy()
    zero = post[:, None] & real_treat[None, :] & ~np.isnan(Y)   # пропуски остаются пропусками
    Y1[zero] = 0.0
    r1 = estimate_effect(Y1, treat, control, pre, post, method, pairs=pairs)
    a = r1["effect"]
    b = r0["effect"] - a
    return a, b, r0["rmse_pre"], r0["counterfactual"]


def randomization_test(panel: GeoPanel, treat_geos: Sequence[str], law: AssignmentLaw, pre: np.ndarray,
                       post: np.ndarray, method: str = "did", n_perm: int = 500, conf: float = 0.9,
                       lift_grid: Sequence[float] | None = None, seed: int = 0) -> dict:
    """Рандомизационный тест для гео-эксперимента с интервалом обращением теста.

    Нулевая гипотеза H0(δ): в тестовых гео lift = δ. При H0 «очищенные» значения тестовых гео
    Y/(1+δ) — то, что было бы без воздействия, и любое назначение из закона law так же вероятно,
    как реальное. Статистика — эффект, делённый на шум предпериода (стьюдентизация, как в
    GeoX). p(δ) = доля назначений (включая реальное) со статистикой не меньше по модулю.
    Интервал — все δ, где p(δ) > 1 − conf. Если в law задан min_r2, плацебо-назначения
    проходят тот же фильтр (ререндомизация).

    Валидность требует, чтобы реальное назначение действительно было случайным по law.
    """
    rng = np.random.default_rng(seed)
    Y = panel.values
    treat = panel.mask(treat_geos)
    control = law.control_mask(panel.geos, treat)
    pairs = np.array([(law.pairs or {}).get(g, -1) for g in panel.geos]) if law.rule == "pairs" else None
    vol = np.nan_to_num(Y[pre]).sum(0)
    if not 0 < conf < 1 or n_perm < 1:
        raise ValueError("Нужны 0 < conf < 1 и n_perm ≥ 1.")
    if set(map(str, treat_geos)) & set(map(str, (*law.exclude, *law.control_only))):
        raise ValueError("Фактический тест содержит гео, запрещённые законом назначения.")
    if law.rule == "random":
        eligible = ~panel.mask([g for g in (*law.exclude, *law.control_only) if g in panel.geos])
        if treat.sum() != round(law.share * eligible.sum()):
            raise ValueError("Размер фактической тестовой группы расходится с законом назначения.")
    if pairs is not None:
        pair_ids = np.unique(pairs[pairs >= 0])
        if (treat & (pairs < 0)).any() or any(
                ((pairs == k) & treat).sum() != 1 or ((pairs == k) & control).sum() != 1 for k in pair_ids):
            raise ValueError("В каждой назначенной паре нужны ровно одно тестовое и одно контрольное гео.")
    if law.max_treat_volume is not None and vol[treat].sum() > law.max_treat_volume * vol.sum():
        raise ValueError("Фактическое назначение превышает ограничение объёма.")
    val_len = law.balance_periods if law.balance_periods is not None else int(post.sum())
    if law.min_r2 is not None:
        if law.balance_signature is not None and _balance_signature(panel, pre) != law.balance_signature:
            raise ValueError("Предпериод назначения изменился. Нужен исходный снимок для рандомизационного вывода.")
        r2 = _r2_out_of_sample(Y, treat, control, pre, val_len)
        if not np.isfinite(r2) or r2 < law.min_r2:
            raise ValueError("Фактическое назначение не проходит зафиксированный порог R².")
    if method == "tm":
        # Trimmed Match нелинеен по данным: p-value рандомизацией при δ = 0, интервал — обращение
        # теста Юэна внутри trimmed_match (как в пакете trimmed_match).
        obs = estimate_effect(Y, treat, control, pre, post, "tm", pairs=pairs)
        s = [obs["lift"]]
        for _ in range(n_perm):
            t = _draw_accepted(law, panel, rng, vol, pre, val_len)
            s.append(estimate_effect(Y, t, law.control_mask(panel.geos, t), pre, post, "tm", pairs=pairs)["lift"])
        s = np.abs(np.array(s))
        return {"lift": obs["lift"], "effect": obs["effect"], "counterfactual": obs["counterfactual"],
                "p_value": float(np.mean(s >= s[0] - 1e-12)), "ci_lift": obs["tm"]["ci"], "conf": obs["tm"]["conf"],
                "n_perm": n_perm, "min_p_possible": 1 / (n_perm + 1),
                "warning": "Интервал Trimmed Match построен с уровнем 90%." if abs(conf - 0.9) > 1e-9 else None}
    parts = [_stat_parts(Y, treat, control, pre, post, method, treat, pairs)]
    seen = 0
    while len(parts) < n_perm + 1 and seen < 20 * n_perm:
        seen += 1
        t = _draw_accepted(law, panel, rng, vol, pre, val_len) if law.min_r2 is not None \
            else law.draw(panel.geos, rng, vol)
        c = law.control_mask(panel.geos, t)
        try:
            parts.append(_stat_parts(Y, t, c, pre, post, method, treat, pairs))
        except ValueError:
            continue
    P = np.array(parts)  # a, b, scale, cf
    a, b, sc = P[:, 0], P[:, 1], np.maximum(P[:, 2], 1e-12)

    def pval(delta):
        s = (a + b / (1 + delta)) / sc
        return float(np.mean(np.abs(s) >= np.abs(s[0]) - 1e-12))

    if len(parts) != n_perm + 1:
        raise ValueError("Недостаточно допустимых перестановок для рандомизационного вывода.")
    obs = estimate_effect(Y, treat, control, pre, post, method, pairs=pairs)
    if not np.isfinite(obs["lift"]):
        raise ValueError("Относительный эффект не определён при неположительном контрфакте.")
    if lift_grid is None:
        L = obs["lift"]
        span = max(0.05, 6 * abs(L), 6 * np.std((a + b) / P[:, 3]))
        lift_grid = np.linspace(L - span, L + span, 241)
    grid = np.asarray([d for d in lift_grid if d > -0.99])
    ps = np.array([pval(d) for d in grid])
    keep = grid[ps > 1 - conf]
    ci = (float(keep.min()), float(keep.max())) if len(keep) else (float("nan"), float("nan"))
    edge = len(keep) and (keep.min() == grid.min() or keep.max() == grid.max())
    warning = "Интервал упёрся в край сетки — расширьте lift_grid." if edge else None
    if method == "sdid":
        ci = (float("nan"), float("nan"))
        warning = ("Для SDID интервал обращением теста неверен (веса по времени зависят от post): p-value "
                   "точный, интервал смотрите у DiD или SC.")
    return {"lift": obs["lift"], "effect": obs["effect"], "counterfactual": obs["counterfactual"],
            "p_value": pval(0.0), "ci_lift": ci, "conf": conf, "n_perm": len(P) - 1,
            "min_p_possible": 1 / len(P), "warning": warning}


def time_placebo_test(panel: GeoPanel, treat_geos: Sequence[str], control_geos: Sequence[str], pre: np.ndarray,
                      post: np.ndarray, method: str = "did", conf: float = 0.9, step: int = 7,
                      pre_len: int | None = None, pairs: Mapping[str, int] | None = None,
                      min_windows: int = 19) -> dict:
    """Плацебо во времени: тот же дизайн (те же гео) на прошлых окнах той же длины.

    Ошибки прогноза на прошлых окнах — эмпирическое распределение «шума без эффекта» для
    ЭТОГО назначения. p-value = доля окон с |ошибкой| ≥ |наблюдаемого эффекта|; интервал —
    эффект минус квантили ошибок. Работает при малом числе гео, где рандомизационный тест
    слишком грубый; требует длинной истории (окон ≥ 10 для α = 0,1).
    """
    Y = panel.values
    treat, control = panel.mask(treat_geos), panel.mask(control_geos)
    pa = np.array([(pairs or {}).get(g, -1) for g in panel.geos]) if pairs else None
    n_post = int(post.sum())
    if not n_post:
        raise ValueError("Для плацебо нужны даты теста.")
    first_post = int(np.where(post)[0][0])
    # длина предпериода для окон-плацебо: чтобы влезло ~min_windows окон с шагом step
    room = first_post - n_post - (min_windows - 1) * step
    pre_len = pre_len or int(min(pre.sum(), max(room, 3 * n_post)))
    hist = Y[:first_post]
    errs = []
    for p_, q_ in _windows(first_post, n_post, pre_len, 999, step):
        try:
            r = estimate_effect(hist, treat, control, p_, q_, method, pairs=pa)
        except ValueError:
            continue
        errs.append(r["lift"])
    errs = np.asarray(errs)
    # наблюдаемый эффект с тем же по длине предпериодом — для честного сравнения с окнами
    pre_same = np.zeros(len(Y), bool)
    pre_same[max(0, first_post - pre_len):first_post] = True
    obs = estimate_effect(Y, treat, control, pre_same & pre, post, method, pairs=pa)
    errs = errs[np.isfinite(errs)]
    if len(errs) < 5 or not np.isfinite(obs["lift"]):
        return {"lift": obs["lift"], "warning": f"Мало прошлых окон ({len(errs)}): нужна более длинная история."}
    lo_q, hi_q = np.quantile(errs, [(1 - conf) / 2, 1 - (1 - conf) / 2])
    out = {"lift": obs["lift"], "effect": obs["effect"], "n_windows": len(errs), "pre_len": pre_len,
            "placebo_lifts": errs, "p_value": float((1 + np.sum(np.abs(errs) >= abs(obs["lift"]))) / (1 + len(errs))),
            "ci_lift": (float(obs["lift"] - hi_q), float(obs["lift"] - lo_q)), "conf": conf,
            "placebo_bias": float(errs.mean())}
    if len(errs) < 1 / (1 - conf) * 2 - 1:
        out["warning"] = (f"Окон {len(errs)}: минимально возможный p = {1 / (1 + len(errs)):.2f}; для α = {1 - conf:.2f} "
                          "нужно больше истории или меньше шаг.")
    return out


def leave_one_out(panel: GeoPanel, treat_geos: Sequence[str], control_geos: Sequence[str], pre: np.ndarray,
                  post: np.ndarray, method: str = "did", top: int = 10) -> pd.DataFrame:
    """Устойчивость: оценка lift без каждого из крупнейших тестовых и контрольных гео."""
    Y = panel.values
    treat, control = panel.mask(treat_geos), panel.mask(control_geos)
    base = estimate_effect(Y, treat, control, pre, post, method)["lift"]
    vol = np.nan_to_num(Y[pre]).sum(0)
    rows = []
    for grp, m in (("test", treat), ("control", control)):
        idx = np.where(m)[0]
        idx = idx[np.argsort(-vol[idx])][:top]
        for j in idx:
            t2, c2 = treat.copy(), control.copy()
            (t2 if grp == "test" else c2)[j] = False
            if not t2.any() or not c2.any():
                continue
            r = estimate_effect(Y, t2, c2, pre, post, method)
            rows.append({"dropped": panel.geos[j], "group": grp, "lift": r["lift"], "change": r["lift"] - base})
    return pd.DataFrame(rows, columns=["dropped", "group", "lift", "change"]).sort_values(
        "change", key=np.abs, ascending=False).reset_index(drop=True)


def per_geo_effects(panel: GeoPanel, treat_geos: Sequence[str], control_geos: Sequence[str], pre: np.ndarray,
                    post: np.ndarray, method: str = "did") -> pd.DataFrame:
    """Эффект по каждому тестовому гео против общего контроля (как «unpooled» в CausalPy).

    Средний lift группы может скрывать разнородность: половина гео +15%, половина 0%. Разброс
    ограничивает перенос результата на другие регионы, а одно гео с огромным эффектом — повод
    проверить локальное событие. Оценки по одному гео шумные: читайте разброс, а не каждое число."""
    Y = panel.values
    control = panel.mask(control_geos)
    vol = np.nan_to_num(Y[pre]).sum(0)
    rows = []
    for g in treat_geos:
        t = panel.mask([g])
        r = estimate_effect(Y, t, control, pre, post, method)
        rows.append({"geo": str(g), "lift": r["lift"], "volume_share_in_test": float(vol[t].sum())})
    df = pd.DataFrame(rows)
    if len(df):
        df["volume_share_in_test"] /= max(df.volume_share_in_test.sum(), 1e-12)
    return df.sort_values("lift").reset_index(drop=True)


def conversion_lag_window(lag_days: Sequence[float], quantile: float = 0.9, min_test_days: int = 14,
                          purchase_cycle_days: int | None = None) -> dict:
    """Срок теста и окно после него по задержке «касание (показ, клик, звонок) → заказ».

    lag_days — задержки в днях по истории (из CRM, аналитики, отчёта по времени до конверсии).
    Окно после теста (cooldown, post-treatment window) = квантиль задержки (по умолчанию 90%):
    заказы, вызванные рекламой последних дней теста, ещё успеют прийти. Срок теста — не меньше
    двух недель (недельный цикл), не меньше окна и цикла покупки, округлён до целых недель.
    Ориентиры из практики (Haus): поиск 2–3 недели всего, соцсети 3–5, видео и ТВ 5–8 с окном
    2 недели; это бенчмарки вендора, а не правило."""
    lag = np.asarray(lag_days, float)
    lag = lag[np.isfinite(lag) & (lag >= 0)]
    if len(lag) < 20:
        raise ValueError("Нужно хотя бы 20 наблюдений задержки «касание → заказ».")
    q = {p: float(np.quantile(lag, p)) for p in (0.5, 0.75, 0.9, 0.95)}
    ptw = int(math.ceil(np.quantile(lag, quantile)))
    base = max(min_test_days, ptw, purchase_cycle_days or 0)
    test_days = int(7 * math.ceil(base / 7))
    return {"lag_quantiles": q, "post_window_days": ptw, "test_days": test_days,
            "share_within_test": float(np.mean(lag <= test_days)),
            "note": (f"{quantile:.0%} заказов приходят за {ptw} дн.: тест {test_days} дн. + окно после теста "
                     f"{ptw} дн. (анализ = тест + окно, cooldown_end). Медиана задержки {q[0.5]:.0f} дн.")}


def reconvergence_check(panel: GeoPanel, treat_geos: Sequence[str], control_geos: Sequence[str], test_start,
                        test_end, margin: float = 0.02, smooth_days: int = 7, conf: float = 0.9) -> dict:
    """Когда тест и контроль снова «сошлись» после теста и держится ли эффект (идея ROPE из GeoLift).

    Ряд — дневной разрыв log(тест / контроль) минус его среднее на предпериоде.
    - Схождение: первое полное окно smooth_days дней после теста, начиная с которого среднее разрыва
      3 окна подряд внутри ±margin. margin — заранее заданный бизнес-порог «практически равны»
      (по умолчанию 2%), а не шум: полоса шума сходится и при остаточном эффекте.
    - Остаточный эффект: средний разрыв за все дни после теста и интервал conf по шуму — средним
      разрывам окон той же длины на предпериоде. Интервал без нуля — эффект держится (перенос,
      adstock): добавьте эти дни в оценку денег и в окно после теста для следующих тестов."""
    Y = panel.values
    t, c = panel.mask(treat_geos), panel.mask(control_geos)
    rows = _complete_rows(Y[:, t | c])
    ts, te = np.datetime64(test_start, "D"), np.datetime64(test_end, "D")
    pre = (panel.dates < ts) & rows
    after = (panel.dates > te) & rows
    if pre.sum() < 4 * smooth_days or after.sum() < smooth_days + 2:
        raise ValueError("Мало дней до теста или после него для проверки схождения.")
    gap = np.full(panel.T, np.nan)
    gap[rows] = np.log(np.maximum(Y[rows][:, t].sum(1), 1e-12) / np.maximum(Y[rows][:, c].sum(1), 1e-12))
    gap -= np.nanmean(gap[pre])
    idx = np.where(after)[0]
    sm_post = pd.Series(gap[idx]).rolling(smooth_days, min_periods=smooth_days).mean().to_numpy()
    lim = np.log1p(margin)
    inside = np.abs(sm_post) <= lim
    need, start = 3, None
    for k in range(smooth_days - 1, len(idx) - need + 1):       # только полные окна
        if inside[k:k + need].all():
            start = idx[k - smooth_days + 1]                    # начало первого окна в зоне
            break
    days = int((panel.dates[start] - te) / np.timedelta64(1, "D")) if start is not None else None
    L = len(idx)
    gpre = gap[pre]
    Lw = min(L, len(gpre) // 2)
    noise = pd.Series(gpre).rolling(Lw).mean().dropna().to_numpy()
    q_lo, q_hi = np.quantile(noise, [(1 - conf) / 2, (1 + conf) / 2])
    m_after = float(np.nanmean(gap[idx]))
    ci = (float(np.expm1(m_after - q_hi)), float(np.expm1(m_after - q_lo)))
    persists = ci[0] > 0 or ci[1] < 0
    in_test = panel.date_mask(ts, te) & rows
    note = (f"группы сошлись через {days} дн. после теста (±{margin:.0%})" if days is not None
            else f"до конца данных группы не сошлись в пределах ±{margin:.0%}")
    if persists:
        note += f"; после теста эффект держится: {np.expm1(m_after):+.1%} ({ci[0]:+.1%}…{ci[1]:+.1%}) — добавьте в оценку денег"
    return {"margin": margin, "gap_in_test": float(np.expm1(np.nanmean(gap[in_test]))),
            "post_effect": float(np.expm1(m_after)), "post_effect_ci": ci, "post_days": L,
            "effect_persists": bool(persists),
            "gap_last_week": float(np.expm1(np.nanmean(gap[idx[-smooth_days:]]))), "days_to_reconverge": days,
            "note": note}


def spillover_check(panel: GeoPanel, treat_geos: Sequence[str], control_geos: Sequence[str],
                    near_control: Sequence[str], pre: np.ndarray, post: np.ndarray, method: str = "did") -> dict:
    """Перетекание после теста: lift против «близких» контрольных гео и против «далёких».

    Если близкий контроль тоже получил часть эффекта (или потерял продажи в пользу теста),
    оценки разойдутся. Сравнивайте разницу с разбросом из randomization_test.
    """
    Y = panel.values
    t = panel.mask(treat_geos)
    near = panel.mask(near_control) & panel.mask(control_geos)
    far = panel.mask(control_geos) & ~near
    if not near.any() or not far.any():
        raise ValueError("Нужны и близкие, и далёкие контрольные гео.")
    rn = estimate_effect(Y, t, near, pre, post, method)
    rf = estimate_effect(Y, t, far, pre, post, method)
    # близкий контроль как «тест» против далёкого
    rc = estimate_effect(Y, near, far, pre, post, method)
    return {"lift_vs_near": rn["lift"], "lift_vs_far": rf["lift"], "near_control_vs_far": rc["lift"],
            "note": "near_control_vs_far ≠ 0 при эффекте в тесте — признак перетекания в соседние гео."}


def incremental_spend(spend: GeoPanel, treat_geos: Sequence[str], control_geos: Sequence[str], pre: np.ndarray,
                      post: np.ndarray, experiment: str = "heavy_up") -> float:
    """Дополнительный расход в тестовых гео за тест.

    holdback (в тесте реклама включена, в контроле её нет) — весь расход теста;
    heavy_up / go_dark — факт минус ожидаемый расход по расходам контроля (в долях, как DiD)
    (для go_dark получится отрицательное число: эффект тоже будет отрицательным).
    """
    Y = spend.values
    t, c = spend.mask(treat_geos), spend.mask(control_geos)
    if experiment not in ("holdback", "heavy_up", "go_dark"):
        raise ValueError("experiment: holdback | heavy_up | go_dark.")
    if not post.any() or not t.any():
        raise ValueError("Нет дат теста или тестовых гео для расчёта расходов.")
    used = t if experiment == "holdback" else t | c
    values = Y[np.ix_(post if experiment == "holdback" else pre | post, used)]
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Пропуск или отрицательное значение расходов на датах расчёта.")
    if experiment == "holdback":
        return float(Y[np.ix_(post, t)].sum())
    r = estimate_effect(Y, t, c, pre, post, "did")
    return float(r["effect"])


def analyze_geo_test(panel: GeoPanel, treat_geos: Sequence[str], law: AssignmentLaw, test_start, test_end,
                     pre_start=None, pre_end=None, method: str = "did", cooldown_end=None,
                     exclude_dates: Sequence = (), spend: GeoPanel | None = None, experiment: str = "heavy_up",
                     conf: float = 0.9, n_perm: int = 500, seed: int = 0,
                     assignment_verified: bool = False, delivery_audit: Mapping | None = None) -> dict:
    """Полный разбор гео-теста: оценка, рандомизационный тест, плацебо во времени, качество данных,
    устойчивость, iROAS. Порядок и чтение результата — references/analysis.md.

    pre_end по умолчанию — день перед тестом; cooldown_end — конец периода «после» (эффект
    с задержкой); exclude_dates — даты сбоев, исключаются во всех гео.
    """
    p = panel.copy()
    if len(exclude_dates):
        p, _ = clean_panel(p, drop_dates=exclude_dates)
    ts, te = np.datetime64(test_start, "D"), np.datetime64(test_end, "D")
    pe = np.datetime64(pre_end, "D") if pre_end is not None else ts - np.timedelta64(1, "D")
    pre = p.date_mask(pre_start, pe)
    post = p.date_mask(ts, te)
    if p.dates[-1] < te:
        raise ValueError(f"Данные заканчиваются {p.dates[-1]}, а тест — {te}: дождитесь выгрузки или сдвиньте test_end.")
    treat = p.mask(treat_geos)
    control = law.control_mask(p.geos, treat)
    ctrl_geos = p.geos[control].tolist()
    coverage = analysis_coverage(panel, p.geos[treat | control], ts, te, exclude_dates)
    if pe >= ts or not coverage["used_dates"]:
        raise ValueError("Предпериод должен закончиться до запуска; нужны полные даты теста.")
    lost = post & ~_complete_rows(p.values[:, treat | control])
    warnings_pre = []
    if post.sum() and lost.sum() > 0.25 * post.sum():
        warnings_pre.append(f"Из {int(post.sum())} дней теста {int(lost.sum())} без полных данных: метрика не "
                            "созрела (когортная/повторная — см. maturity_plan) или сбой выгрузки. Оценка — только "
                            "по полным датам (coverage); до решения дождитесь догрузки.")
    if p.meta.get("additive") is False:
        warnings_pre.append(f"Метрика «{p.name}» неаддитивна: методы работают с суммами по регионам; для доли "
                            "анализируйте числитель и знаменатель отдельно.")
    pairs = np.array([(law.pairs or {}).get(g, -1) for g in p.geos]) if law.rule == "pairs" else None
    out: dict = {"method": method, "n_treat": int(treat.sum()), "n_control": int(control.sum()),
                 "pre_days": int(pre.sum()), "test_days": int(post.sum())}
    est = estimate_effect(p.values, treat, control, pre, post, method, pairs=pairs)
    out["estimate"] = {k: v for k, v in est.items() if k not in ("series", "tm")}
    out["series"] = est.get("series")
    out["coverage"] = coverage
    out["ad_delivery"] = delivery_audit if delivery_audit is not None else {"status": "unverified"}
    if out["series"] is not None:
        out["series"]["dates"] = coverage["used_dates"]
    rt = {"error": "Фактический случайный механизм назначения не подтверждён."}
    if assignment_verified:
        try:
            rt = randomization_test(p, treat_geos, law, pre, post, method, n_perm=n_perm, conf=conf, seed=seed)
        except ValueError as ex:
            rt = {"error": str(ex)}
    out["randomization"] = rt
    try:
        tp = time_placebo_test(p, treat_geos, ctrl_geos, pre, post, method, conf=conf,
                               pairs=law.pairs if law.rule == "pairs" else None)
    except ValueError as ex:
        tp = {"error": str(ex)}
    out["time_placebo"] = {k: v for k, v in tp.items() if k != "placebo_lifts"}
    if cooldown_end is not None:
        post2 = p.date_mask(ts, cooldown_end)
        out["with_cooldown"] = estimate_effect(p.values, treat, control, pre, post2, method, pairs=pairs)["lift"]
    # качество данных в тесте: недолёты по группам
    sub = p.subset(start=None, end=te)
    dq = panel_quality_report(sub)
    in_test = [g for g in dq["gaps"] if np.datetime64(g["end"]) >= ts]
    tg = {_geo_str(g) for g in treat_geos}
    out["data_quality_test"] = {
        "gaps_in_test_treat": [g for g in in_test if g["geo"] in tg],
        "gaps_in_test_control": [g for g in in_test if g["geo"] in set(ctrl_geos)],
        "spikes_in_test": [s for s in dq["spikes"] if np.datetime64(s["date"]) >= ts]}
    if method != "tm":
        for name, check in (
            ("leave_one_out", lambda: leave_one_out(p, treat_geos, ctrl_geos, pre, post, method, top=5)),
            ("fake_launch", lambda: fake_launch_test(p, treat_geos, ctrl_geos, ts, int(post.sum()), method)),
        ):
            try:
                out[name] = check()
            except ValueError as ex:
                out[name] = {"error": str(ex)}
    try:
        out["pretrend"] = pretrend_test(p, treat_geos, ctrl_geos, pre, test_len=int(post.sum()))
    except ValueError as ex:
        out["pretrend"] = {"error": str(ex)}
    warn = []
    if not coverage["complete"]:
        warn.append("Неполный плановый период: оценка относится только к датам из coverage.used_dates.")
    if spend is not None:
        used = treat | control
        kpi_pre, kpi_post = _prep_rows(p.values, pre, post, np.where(used)[0])
        spend_aligned = GeoPanel(
            p.dates, p.geos, spend.to_frame().reindex(index=pd.to_datetime(p.dates),
                                                     columns=p.geos).to_numpy(),
            spend.name, spend.meta)
        try:
            ds = incremental_spend(spend_aligned, treat_geos, ctrl_geos, kpi_pre, kpi_post, experiment)
            out["incremental_spend"] = ds
            if ds == 0 or np.sign(ds) != (-1 if experiment == "go_dark" else 1):
                warn.append("Изменение расхода нулевое или его знак расходится с планом теста.")
            elif panel.meta.get("additive") is not False:
                out["incremental_kpi_per_spend"] = est["effect"] / ds
                if panel.meta.get("outcome_type") == "revenue":
                    out["iroas"] = out["incremental_kpi_per_spend"]
                    if rt.get("ci_lift") and not rt.get("warning") and np.isfinite(rt["ci_lift"]).all():
                        lo, hi = rt["ci_lift"]
                        cf = est["counterfactual"]
                        out["iroas_ci"] = tuple(sorted((cf * lo / ds, cf * hi / ds)))
        except ValueError as ex:
            out["spend_error"] = str(ex)
            warn.append("Денежная оценка недоступна: " + str(ex))
    if "error" in rt:
        warn.append("Рандомизационный вывод недоступен: " + rt["error"])
    if rt.get("p_value", 1) < 1 - conf and tp.get("p_value", 0) >= 1 - conf:
        warn.append("Рандомизационный тест значим, плацебо во времени — нет: эффект сравним с обычными "
                    "расхождениями этих гео. Смотрите на оба и на график кумулятивного эффекта.")
    if out["data_quality_test"]["gaps_in_test_treat"] or out["data_quality_test"]["gaps_in_test_control"]:
        warn.append("Недолёты данных в тестовом периоде: исключите эти даты во всех гео (exclude_dates) "
                    "и покажите результат с ними и без.")
    if est.get("r2_pre", 1) < 0.5:
        warn.append(f"Слабая подгонка на предпериоде (R² = {est.get('r2_pre', float('nan')):.2f}): контрфакт ненадёжен.")
    if out["ad_delivery"]["status"] != "ok":
        warn.append("Сопоставимость рекламной доставки и выполнение плана не подтверждены.")
    out["warnings"] = warnings_pre + warn
    return out


def pretrend_test(panel: GeoPanel, treat_geos: Sequence[str], control_geos: Sequence[str], pre: np.ndarray,
                  test_len: int = 28, weekly: bool = True, n_perm: int = 300, seed: int = 0) -> dict:
    """Пре-тренды: расходились ли тест и контроль до запуска.

    Ряд r(t) = log(сумма теста / сумма контроля) на предпериоде (по неделям, если weekly и данные
    дневные) и его наклон по времени. drift_per_test — на сколько отношение «уезжает» само за срок теста:
    сравнивайте с ожидаемым эффектом.

    p_value — перестановочный: тот же наклон для n_perm случайных разбиений тех же гео (столько же в тесте)
    и доля разбиений с наклоном не меньше по модулю. Ошибка Ньюи–Уэста (se, p_value_hac) дана для справки:
    на ~20 недельных точках она занижена, и в A/A HAC даёт 20–27% ложных находок при α = 0,1, а
    перестановка — около 10% (tests/test_geo_tools.py).
    """
    Y = panel.values
    t, c = panel.mask(treat_geos), panel.mask(control_geos)
    rows = pre & _complete_rows(Y[:, t | c])
    Z = Y[rows][:, t | c]
    zt = t[t | c]
    weekly = bool(weekly and panel.meta.get("freq", "D") == "D" and len(Z) >= 8 * 7)
    step = 7 if weekly else 1

    def series(mask):
        yt, yc = Z[:, mask].sum(1), Z[:, ~mask].sum(1)
        if weekly:
            yt, yc = _weekly_sums(yt), _weekly_sums(yc)
        return np.log(np.maximum(yt, 1e-12) / np.maximum(yc, 1e-12))

    r = series(zt)
    n = len(r)
    if n < 6:
        raise ValueError("Мало точек предпериода для проверки трендов.")
    x = np.arange(n, dtype=float)
    X = np.column_stack([np.ones(n), x])
    beta = np.linalg.lstsq(X, r, rcond=None)[0]
    xc = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    rng = np.random.default_rng(seed)
    ref = np.array([xc @ series(rng.permutation(zt)) for _ in range(n_perm)])
    p_perm = float((1 + np.sum(np.abs(ref) >= abs(beta[1]) - 1e-15)) / (n_perm + 1))
    e = r - X @ beta
    L = int(math.floor(4 * (n / 100) ** (2 / 9))) + 1
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for lag in range(1, L + 1):
        w = 1 - lag / (L + 1)
        G_ = (X[lag:] * e[lag:, None]).T @ (X[:-lag] * e[:-lag, None])
        S += w * (G_ + G_.T)
    V = XtX_inv @ S @ XtX_inv
    se = float(math.sqrt(max(V[1, 1], 0)))
    zst = beta[1] / se if se > 0 else 0.0
    return {"slope_per_period": float(beta[1]), "se": se, "p_value": p_perm,
            "p_value_hac": float(2 * stats.t.sf(abs(zst), n - 2)), "n_perm": n_perm,
            "drift_per_test": float(math.expm1(beta[1] * test_len / step)), "n_points": n, "hac_lags": L,
            "period": "неделя" if step == 7 else "период данных"}


def fake_launch_test(panel: GeoPanel, treat_geos: Sequence[str], control_geos: Sequence[str], test_start,
                     test_len: int = 28, method: str = "did", shifts: Sequence[int] | None = None,
                     pairs: Mapping[str, int] | None = None) -> pd.DataFrame:
    """Фейковый запуск: «тест» в прошлом (start − shift) на тех же гео и только на данных до реального
    старта. Эффект должен быть ≈ 0; систематически ненулевой — модель контрфакта смещена на этих гео.
    Для дизайна GeoX то же делает geox_tools.validity_checks (сам GeoX на фейковом окне)."""
    ts = np.datetime64(test_start, "D")
    hist = panel.subset(end=str(ts - np.timedelta64(1, "D")))
    shifts = shifts or (test_len, 2 * test_len, 3 * test_len)
    t, c = hist.mask(treat_geos), hist.mask(control_geos)
    pa = np.array([(pairs or {}).get(g, -1) for g in hist.geos]) if pairs else None
    rows = []
    for sh in shifts:
        fs = ts - np.timedelta64(int(sh), "D")
        post = hist.date_mask(fs, fs + np.timedelta64(test_len - 1, "D"))
        pre = hist.dates < fs
        if pre.sum() < 2 * test_len or post.sum() < test_len // 2:
            continue
        r = estimate_effect(hist.values, t, c, pre, post, method, pairs=pa)
        rows.append({"fake_start": str(fs), "lift": r["lift"], "effect": r["effect"]})
    return pd.DataFrame(rows)


def meridian_calibration_inputs(iroas: float, iroas_ci: tuple[float, float], total_spend: float,
                                start, end, conf: float = 0.9, kpi_type: str = "revenue") -> dict:
    """Аргументы для CalibrationBuilder.with_incrementality_experiment_result в Meridian — для
    результатов альтернативных методов скила (для GeoX есть with_meridian_geox_experiment_result,
    geox_tools.meridian_calibration). SE = ширина интервала / (2·z). Отказ при iROAS ≤ 0 или интервале,
    задевающем 0: Meridian такой результат не примет."""
    lo, hi = iroas_ci
    if iroas <= 0 or lo <= 0:
        return {"ok": False, "reason": "iROAS ≤ 0 или интервал включает 0: для калибровки ROI не подходит."}
    se = (hi - lo) / (2 * _z(1 - (1 - conf) / 2))
    return {"ok": True, "point_estimates": float(iroas), "standard_errors": float(se),
            "experiment_total_spends": float(total_spend), "experiment_start_dates": str(start),
            "experiment_end_dates": str(end), "experiment_kpi_types": kpi_type}
