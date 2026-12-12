# Источники и лицензии

Код скила (`scripts/geo_tools.py`) и тесты написаны для этого репозитория. Чужой код не копировался; из открытых проектов взяты идеи и методология.

- **Meridian GeoX** (google/meridian-geox, Apache 2.0): основа методологии — Time-Based Regression с неотрицательным наклоном, стратифицированное назначение по признакам динамики, отбор дизайнов по R² вне выборки и A/A, формула MDE и бюджета, проверки данных (выбросы дат по IQR, гео без отклика, ограничение доли объёма в тесте), стьюдентизованное плацебо, калибровка Meridian. Точечная оценка TBR сверена с meridian-geox 1.0.1 (`tests/data/geox_reference.json`). Обсуждение issue #28 (доля ложных находок после отбора дизайна) — основа решения с ререндомизацией.
- **Trimmed Match** (google/trimmed_match, Apache 2.0): метод оценки по парам гео (Chen & Au, 2019) и парный дизайн (Chen, Longfils & Remy, 2021). Реализация своя, интервал — обращение теста Юэна; сверено со `scipy`.
- **matched_markets**, **GeoexperimentsResearch** (Google, Apache 2.0): ориентир по TBR и подбору рынков (Kerman, Wang & Vaver, 2017).
- **GeoLift** (facebookincubator/GeoLift; лицензия по rdrr.io — GPL ≥ 2, проверьте LICENSE в репозитории): идеи выбора рынков по мощности на симуляциях и синтетического контроля. Код не брался.
- **CausalImpact** (google/CausalImpact, google/tfp-causalimpact, Apache 2.0): идея плацебо во времени и кумулятивного эффекта.
- **geo-holdout-kit** (farhanmunshico, MIT): идея фиксировать дизайн до запуска.
- **ab-test-marketing** (этот же автор): формат диалога (этапы, бюджет вопросов, «Зачем», режим обучения), правила работы с грязными данными. Из скила ab-test-guide (без лицензии) напрямую ничего не взято.

Методы по первоисточникам: Abadie, Diamond & Hainmueller (2010) — синтетический контроль; Arkhangelsky et al. (2021) — SDID; Chen & Au (2019) — Trimmed Match; Kerman, Wang & Vaver (2017) — TBR; Morgan & Rubin (2012) — ререндомизация; Yuen (1974) — тест для усечённого среднего; Ye et al. (2026) — Meridian GeoX.
