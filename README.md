# geo-test-marketing

Скил для Claude и Codex: ведёт маркетингового аналитика через гео-эксперимент — когда рандомизировать людей нельзя (инкрементальность рекламы, бюджет канала, ТВ, офлайн) — от выбора метрики до решения, и считает всё кодом с проверенными формулами.

Основа — открытая методология Google **Meridian GeoX**; плюс синтетический контроль, SDID, Trimmed Match и разность разностей. Формат диалога — как в [ab-test-marketing](https://github.com/ttyupina109-debug/ab-test-marketing): точные вопросы с пояснением «Зачем», бюджет вопросов, режим обучения.

## Этапы

| Этап | Что делает скил | Функции |
| --- | --- | --- |
| 0. Данные | аудит панели «дата × регион»: пропуски, недолёты данных по регионам, всплески, даты-выбросы, регионы без отклика; очистка с логом | `GeoPanel`, `panel_quality_report`, `clean_panel` |
| 1. Метрика | кандидаты из транзакций (выручка, с ограничением «китов», log, заказы, платящие, перцентили, доли платящих выше порога) и их шум именно для гео-теста; как метрика менялась сама по себе | `metric_candidates_from_transactions`, `metric_noise_report`, `metric_history_shift` |
| 2. География | перетекания по расстояниям и потокам, склейка регионов, буферы | `spillover_clusters`, `merge_geos` |
| 3. Динамика | профиль регионов, кластеры по динамике, флаги: доминирующие, шумные, расходящиеся, со сдвигом | `geo_profile`, `cluster_geos`, `flag_geos` |
| 4. Дизайн | методы TBR / DiD / SC / SDID / Trimmed Match; законы назначения (случайно, страты, пары, ограничения); мощность и MDE на истории; таблица вариантов дизайна и очистки; ререндомизация | `estimate_effect`, `AssignmentLaw`, `make_pairs`, `simulate_design`, `design_options`, `choose_assignment` |
| 5. Lift | оценка, рандомизационный тест с интервалом, плацебо во времени, cooldown, недолёты в тесте по группам, leave-one-out, перетекания, iROAS, ROI-приор для Meridian | `analyze_geo_test`, `randomization_test`, `time_placebo_test`, `leave_one_out`, `spillover_check`, `incremental_spend`, `meridian_roi_prior` |

## Пример запроса

> Хотим проверить, приносит ли реклама в Яндекс Директе дополнительные заказы. Есть выгрузка транзакций по 40 регионам за 10 месяцев. Помоги выбрать метрику и спроектировать гео-тест на 4 недели.

Что сделает скил: аудит данных → сравнение метрик по шуму (`mde_proxy`) → склейка соседних регионов → кластеры и флаги регионов → таблица вариантов дизайна с MDE и бюджетом → назначение регионов → после теста — lift с интервалом и решение по правилу. Пример с цифрами — `skills/geo-test-marketing/references/pipeline.md`.

## Установка

Собрать архивы: `python build.py` → папка `dist/`.

**Claude.ai / Claude Desktop.** Настройки → Capabilities → Skills → Upload skill → `dist/geo-test-marketing-claude.zip`.

**Claude Code.**
- как плагин: `/plugin marketplace add ttyupina109-debug/geo-test-marketing`, затем `/plugin install geo-test-marketing@geo-test-marketing`;
- или скопировать папку `skills/geo-test-marketing` в `~/.claude/skills/`.

**Codex.** Скопировать папку `skills/geo-test-marketing` в `~/.agents/skills/` (для всех проектов) или в `.agents/skills/` внутри репозитория. Файл `agents/openai.yaml` задаёт название и описание в интерфейсе Codex; Claude его игнорирует.

Для расчётов нужен Python с `numpy`, `scipy`, `pandas`. Meridian GeoX не обязателен; если он установлен, его дизайн можно сравнить с вариантами скила.

## Проверка формул

`python tests/test_geo_tools.py` — 30 проверок (~3 мин; с установленным meridian-geox — ещё и живая сверка):

- **сверка**: точечная оценка TBR = Meridian GeoX 1.0.1 на общих данных; TBR = OLS `statsmodels`; Trimmed Match = `scipy.trim_mean` и тест Юэна `scipy`; без усечения = ΣΔy/ΣΔx; веса синтетического контроля = `scipy` SLSQP; формула MDE GeoX; ROI-приор;
- **симуляции с известным ответом**: доля ложных находок рандомизационного теста ≈ 10% при α = 10% (TBR, SDID, с ререндомизацией), покрытие интервалов, несмещённость при lift +5%; MDE с истории даёт обещанные 80% мощности на новых данных; SDID и TBR при разных уровнях регионов; плацебо во времени; Trimmed Match против аномальной пары;
- **грязные данные**: недолёт данных в регионе на 3 дня, крупный заказ, пропуск, общий провал, регион без отклика — находятся и не путаются; восстановление по доле; очистка снижает MDE; недолёт в тестовом периоде ловится в анализе;
- **метрика и география**: перцентили и доли = прямой расчёт `pandas`; при «китах» ограниченная выручка тише сырой; перетекания; кластеры по трендам; флаги; пары и страты; понятные ошибки на плохих входных данных.

`python tests/demo_pipeline.py` — сквозной прогон всех этапов на грязных данных (~30 с). Тесты и прогон запускаются в GitHub Actions на каждый push.

Одно наблюдение из сверки: на одних и тех же данных (истинный lift +5%) GeoX 1.0.1 и скил дали одинаковую оценку +8,2%, но 90% интервал GeoX 5,6…8,3% истину не накрыл, а рандомизационный интервал скила 4,5…12,0% накрыл. Это согласуется с [issue #28](https://github.com/google/meridian-geox/issues/28) в репозитории GeoX.

## Структура

```
skills/geo-test-marketing/
  SKILL.md                     # инструкции (общие для Claude и Codex)
  agents/openai.yaml           # метаданные для Codex
  references/                  # metric, geography, methods, analysis, data-quality, pipeline
  scripts/geo_tools.py         # все расчёты
  templates/                   # бриф метрики, дизайн, отчёт
tests/test_geo_tools.py        # проверки
tests/demo_pipeline.py         # сквозной прогон
tests/data/                    # эталон Meridian GeoX
build.py                       # zip для Claude и Codex
.claude-plugin/                # плагин и маркетплейс для Claude Code
```

Источники и лицензии — в [NOTICE.md](NOTICE.md).
