# Дизайн v2 и порядок запуска

Документ фиксирует дизайн перезапуска и порядок команд. Числа §§3–16
[practice_report.md](practice_report.md) относятся к прежнему дизайну и не
смешиваются с результатами v2: v2 пишется в отдельные каталоги `results/v2_*`
и разбирается отдельными CSV.

## 1. Что исправлено относительно §§3–16

| Дефект | Как исправлено |
|---|---|
| `retrain_window=2500` больше числа доступных меток, из-за чего drift-retrain совпадал с обычным обновлением | `detector.retrain_window: 300` во всех матричных конфигах |
| Детекторы в матрице на дефолтных порогах и почти не срабатывали | пороги из §18: ADWIN `delta=0.05`, PH `threshold=5`, `warmup_batches=10` |
| Не было контроля «дрейф концепции» против «дрейф доли fraud» | `configs/prevalence_control_v2.yaml`: `dataset.prevalence: constant`, те же ячейки и seeds |
| H2 сравнивалась с baseline, который не тратит метки | в матрице варианты `al_only`, `adwin_al`, `ph_al` — один бюджет, разный механизм |
| Recovery считался средним по восстановившимся (selection bias) | `recovery_rate` и медиана Kaplan-Meier с цензурированием на 12 батчей |
| H5 без формального теста тренда | Page's L по бюджетам внутри seed, односторонний тест в направлении H5 |
| Семейства Holm задавались размером таблицы | семейства зафиксированы заранее: одно сравнение — одно семейство |

## 2. Гипотезы и primary endpoints

| Гипотеза | Primary endpoint | Вторичные |
|---|---|---|
| H1 | phase-aligned падение PR-AUC baseline, sudden минус gradual | fraud rate до/после, тот же расчёт при `prevalence=constant` |
| H2 | `al_only` / `adwin_al` / `ph_al` против `baseline` и `adwin_al` / `ph_al` против `al_only`: PR-AUC и recall@budget, парно по seed | `recovery_rate`, медиана recovery с цензурированием |
| H3 | `uncertainty` против `random` внутри `adwin_al`: recall@budget | PR-AUC |
| H4 | `rare_aware` против `uncertainty` внутри `adwin_al`: recall@budget | PR-AUC |
| H5 | Page's L: сжимается ли преимущество `rare_aware` над `random` по recall с ростом бюджета | средние разницы по бюджетам |

Primary endpoint выбирается до запуска. Всё остальное — вторичный и
разведочный анализ; на него не переносится вывод о подтверждении гипотезы.

## 3. Семейства Holm

Коррекция применяется внутри одного сравнения, а не внутри всей таблицы:

| Сравнение | Тестов в v2 |
|---|---:|
| HistGBDT против Logistic: 4 варианта × 2 дрейфа × 2 метрики | 16 |
| H2: 5 пар (3 против baseline, 2 против `al_only`) × 2 дрейфа × 2 метрики | 20 |
| H3: 2 дрейфа × 3 бюджета × 2 метрики | 12 |
| H4: 2 дрейфа × 3 бюджета × 2 метрики | 12 |
| H5: Page's L по 2 типам дрейфа | 2 |
| Контроль prevalence: 4 варианта × 2 дрейфа × 1 бюджет × 2 метрики | 16 |

Размер семейства в v2 фиксирован этими числами. При неполной матрице семейство
уменьшается только за счёт отсутствующих ячеек, а не за счёт смены правил.

## 4. Параметры, общие для матрицы

- synthetic: 12 000 строк, 20 признаков (8 информативных), fraud rate 1%,
  `t0=6000`, `width=1200`, батч 500 → 24 батча, дрейф на батче 12;
- warm-up 4 батча; окно обычного обновления — 2500 меток (при бюджете 1–10%
  это все доступные метки, то есть растущее окно);
- детекторы: ADWIN `delta=0.05`, PH `threshold=5`, `retrain_window=300`,
  `cooldown_batches=3`, `warmup_batches=10`, сигнал — score модели;
- active learning: бюджеты 1/5/10%, стратегии `random`, `uncertainty`,
  `rare_aware` (доли 0.5 подозрительных / 0.5 неясных);
- модели: `logistic` и `hist_gbdt`, `class_weight: balanced`;
- evaluation: `pr_auc_window=6`, `threshold_strategy=validation_f1`,
  `recovery_level=0.95`, `recovery_metric=rolling`,
  `false_alarm_tolerance_batches=1`;
- seeds: `7, 17, 42, 99, 123, 2024, 2025, 2026, 31415, 271828`.

Ограничение, которое дизайн не снимает: при бюджете 1% доступных меток меньше
окна 300, поэтому drift-retrain и обычное обновление там сближаются. Это
ожидаемо и должно читаться вместе с `recovery_rate`.

## 5. Конфиги и объём

| Шаг | Конфиг | Запусков |
|---|---|---:|
| Пилот | `configs/pilot_v2_histgbdt.yaml` | 48 |
| Матрица, LogReg | `configs/report_experiment_v2_logistic.yaml` | 720 |
| Матрица, HistGBDT | `configs/report_experiment_v2_histgbdt.yaml` | 720 |
| Контроль prevalence | `configs/prevalence_control_v2.yaml` | 240 |

Матрица: 2 дрейфа × 3 бюджета × 3 стратегии × 4 варианта × 10 seeds.
Контроль: 2 дрейфа × 1 бюджет (5%) × 3 стратегии × 4 варианта × 10 seeds —
пары с матрицей по (дрейф, бюджет, вариант, seed), стратегии усредняются.

## 6. Порядок запуска

Все команды — из корня репозитория. Sweep можно прерывать: повторный запуск
продолжает с `sweep_checkpoint.jsonl`.

### Шаг 0. Окружение

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

### Шаг 1. Пилот (≈5 минут)

```bash
python -m afd.run --config configs/pilot_v2_histgbdt.yaml --sweep
```

Проверить до большой матрицы:

- в `sweep_metrics.csv` все 48 запусков со `status=success`;
- детекторы срабатывают: `alarm_batches` непустой в большинстве запусков
  `adwin_al` и `ph_al` при sudden drift;
- `recovery_time_batches` заполнен хотя бы в части запусков;
- средние PR-AUC у `al_only`, `adwin_al`, `ph_al` различаются сильнее, чем
  разброс по seeds. Если нет — менять пороги или число seeds, а не размер
  матрицы.

### Шаг 2. Основная матрица (две модели)

```bash
python -m afd.run --config configs/report_experiment_v2_logistic.yaml --sweep
python -m afd.run --config configs/report_experiment_v2_histgbdt.yaml --sweep
```

`progress` печатает `rate=runs/min` и ETA: по первым десяткам запусков видно
фактическое время, оценку заранее не фиксируем.

### Шаг 3. Контроль prevalence

```bash
python -m afd.run --config configs/prevalence_control_v2.yaml --sweep
```

### Шаг 4. Разбор

```bash
python scripts/analyze_paired_models.py \
  --logistic results/v2_practice_logistic \
  --histgbdt results/v2_practice_histgbdt \
  --output results/v2_practice_histgbdt
```

Скрипт читает `results/v2_prevalence_control` по умолчанию и добавляет
`prevalence_comparison.csv` и
`baseline_phase_aligned_prevalence_constant.csv`. Если контроля нет, он
пропускается с сообщением.

Выходные файлы:

- `adaptation_holm.csv` — H2 по трём вариантам адаптации;
- `strategy_holm.csv` — H3 и H4;
- `budget_trend_test.csv` — Page's L для H5 (`p_value` — в направлении H5);
- `detector_recovery.csv` — `recovery_rate` и медиана Kaplan-Meier по
  `al_only`, `adwin_al`, `ph_al`;
- `baseline_phase_aligned.csv` и `..._prevalence_constant.csv` — H1 и контроль;
- `prevalence_comparison.csv` — дрейф доли против постоянной доли;
- `model_comparison_paired.csv` — HistGBDT против LogReg.

### Шаг 5. Сведение

Числа v2 записываются отдельным разделом отчёта; §§3–16 не переписываются.
Статус гипотез обновляется только по primary endpoint после Holm внутри
зафиксированного семейства.

## 7. Что проверять в результате

- H1: падение PR-AUC есть, sudden и gradual сравниваются на установившихся
  фазах; контроль prevalence показывает, сколько даёт изменение доли fraud.
- H2: улучшение относительно baseline и относительно `al_only`; отдельно
  `recovery_rate` — доля запусков, где качество вообще вернулось.
- H3/H4: эффект по recall@budget, а не по PR-AUC; отсутствие значимости
  фиксируется как отсутствие эффекта, а не как «тенденция».
- H5: отрицательный `page_z` и малый `p_value` поддерживают H5; при
  положительном `page_z` H5 отвергается.
