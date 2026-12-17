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
| Разница `adwin_al − al_only` смешивает сигнал детектора и короткое окно 300 | добавлен `recent_only`: окно 300 без детектора; влияние сигнала и расписания окон по-прежнему не изолировано полностью |
| Recovery считался средним по восстановившимся (selection bias) | `recovery_rate` и медиана Kaplan-Meier с цензурированием на 20 батчей |
| H5 без формального теста тренда | Page's L по бюджетам внутри seed, односторонний тест в направлении H5 |
| Семейства Holm задавались размером таблицы | семейства зафиксированы заранее: одно сравнение — одно семейство |
| `baseline` не зависит от бюджета и стратегии, но запускался 9 раз на seed | один запуск на (дрейф, seed), строки реплицируются по ячейкам |
| На потоке 24 батча детектор видел только 2 батча до дрейфа, false alarms не о чем судить | поток 20 000 строк: 40 батчей, 10 наблюдаемых батчей до дрейфа |
| H4 упиралась в мощность при 10 seeds | добор 10 seeds на HistGBDT, sudden, бюджет 10% |
| BAF считался с фиксированным порогом | `configs/real_bank_account_fraud_v2.yaml`: `threshold_strategy: validation_f1` |

## 2. Гипотезы и primary endpoints

| Гипотеза | Primary endpoint | Вторичные |
|---|---|---|
| H1 | phase-aligned падение PR-AUC baseline, sudden минус gradual | fraud rate до/после, тот же расчёт при `prevalence=constant` |
| H2 | `al_only` / `adwin_al` / `ph_al` против `baseline` и `adwin_al` / `ph_al` против `al_only`: PR-AUC и recall@budget, парно по seed | `recovery_rate`, медиана recovery с цензурированием; абляция окна `window_ablation` |
| H3 | `uncertainty` против `random` внутри `adwin_al`: recall@budget | PR-AUC |
| H4 | `rare_aware` против `uncertainty` внутри `adwin_al`: recall@budget | PR-AUC |
| H5 | Page's L: сжимается ли преимущество `rare_aware` над `random` по recall с ростом бюджета | средние разницы по бюджетам |

Primary endpoint выбирается до запуска. Всё остальное — вторичный и
разведочный анализ; на него не переносится вывод о подтверждении гипотезы.

## 3. Семейства Holm

Коррекция применяется внутри одного сравнения, а не внутри всей таблицы:

| Сравнение | Тестов в v2 |
|---|---:|
| HistGBDT против Logistic: 5 вариантов × 2 дрейфа × 2 метрики | 20 (пул) + 20 на бюджет |
| H2: 5 пар (3 против baseline, 2 против `al_only`) × 2 дрейфа × 2 метрики, отдельно по каждому бюджету | 20 на бюджет |
| Абляция окна: `recent_only − al_only`, `adwin_al − recent_only`, `ph_al − recent_only` × 2 дрейфа × 2 метрики, отдельно по каждому бюджету | 12 на бюджет |
| H3: 2 дрейфа × 3 бюджета × 2 метрики | 12 |
| H4: 2 дрейфа × 3 бюджета × 2 метрики | 12 |
| H2_post: те же 5 пар по постдрейфовой фазе (`--post-phase`) | 20 на бюджет |
| Абляция окна_post: те же 3 пары по постдрейфовой фазе | 12 на бюджет |
| H3_post / H4_post: те же сравнения стратегий по постдрейфовой фазе | 12 каждое |
| Модельное сравнение по бюджетам (`--comparisons-by-budget`) | 20 на бюджет |
| H5: Page's L по 2 типам дрейфа на каждой модели | 2 |
| Контроль prevalence: 5 вариантов × 2 дрейфа × 1 бюджет × 2 метрики | 20 |

Размер семейства в v2 фиксирован этими числами. При неполной матрице семейство
уменьшается только за счёт отсутствующих ячеек, а не за счёт смены правил.

H2–H4 считаются дважды: по всему потоку (`H2`, `H3`, `H4`) и по постдрейфовой
фазе (`H2_post`, `H3_post`, `H4_post`, `--post-phase`). Постдрейфовая фаза —
основной endpoint: преддрейфовые батчи разбавляют эффект примерно вдвое, а
batch-строки уже есть в `sweep_batch_metrics.csv`, поэтому дополнительные
запуски не нужны. Для gradual фаза начинается после перехода
(`--drift-batch + --drift-width-batches`).

H2 и абляция окна считаются отдельно по бюджетам (`--adaptation-by-budget`):
при бюджете 1% окно 300 больше всех доступных меток, поэтому `al_only`,
`recent_only`, `adwin_al` и `ph_al` дают одну и ту же модель, и контрасты там
нулевые по построению. Основная ячейка — бюджет 10%, где окно заполняется
через 6 батчей после warm-up; 5% — вторичная, 1% остаётся описательным.

## 4. Параметры, общие для матрицы

- synthetic: 20 000 строк, 20 признаков (8 информативных), fraud rate 1%,
  `t0=10000`, `width=2000`, батч 500 → 40 батчей, дрейф на батче 20;
- warm-up 4 батча; окно обычного обновления — 2500 меток (при бюджете 1–10%
  это все доступные метки, то есть растущее окно);
- детектор наблюдает 10 батчей до дрейфа (батчи 10–19) и 20 после;
  recovery цензурируется на 20 батчах, phase cutoffs — 20 и 24;
- детекторы: ADWIN `delta=0.05`, PH `threshold=5`, `retrain_window=300`,
  `cooldown_batches=3`, `warmup_batches=10`, сигнал — score модели;
- active learning: бюджеты 1/5/10%, стратегии `random`, `uncertainty`,
  `rare_aware` (доли 0.5 подозрительных / 0.5 неясных);
- модели: `logistic` и `hist_gbdt`, `class_weight: balanced`;
- evaluation: `pr_auc_window=6`, `threshold_strategy=validation_f1`,
  `recovery_level=0.95`, `recovery_metric=rolling`,
  `recovery_definition=drop_registered`, `false_alarm_tolerance_batches=1`;
- recovery фиксируется только при зарегистрированном провале: reference —
  медиана последних 8 преддрейфовых батчей, отсчёт от батча провала; runs без
  провала помечаются `recovery_degraded=false` и не считаются восстановлением;
- `false_alarm_count` считает только тревоги до первого дрейфа вне tolerance,
  повторные тревоги после дрейфа идут в `retrigger_count`, а `detection_delay`
  засчитывает тревогу в пределах tolerance до дрейфа как delay 0;
- seeds матрицы: `7, 17, 42, 99, 123, 2024, 2025, 2026, 31415, 271828`;
- seeds добора H4: `5, 11, 23, 31, 47, 53, 61, 71, 83, 97`.

Ограничение, которое дизайн не снимает: при бюджете 1% доступно 180 меток —
меньше окна 300, поэтому drift-retrain и обычное обновление там эквивалентны,
а `recent_only` не отличается от `al_only`. Это ожидаемо и должно читаться
вместе с `recovery_rate`; выводы по детектору и окну делаются на 5% и 10%.

## 5. Конфиги и объём

| Шаг | Конфиг | Запусков |
|---|---|---:|
| Пилот | `configs/pilot_v2_histgbdt.yaml` | 54 |
| Матрица, LogReg | `configs/report_experiment_v2_logistic.yaml` | 740 |
| Матрица, HistGBDT | `configs/report_experiment_v2_histgbdt.yaml` | 740 |
| Контроль prevalence | `configs/prevalence_control_v2.yaml` | 260 |
| Добор seeds для H3/H4 | `configs/strategy_extension_v2_histgbdt.yaml` | 30 |
| BAF v2 | `configs/real_bank_account_fraud_v2.yaml` | 35 |

Матрица: 2 дрейфа × 3 бюджета × 3 стратегии × 5 вариантов × 10 seeds = 900,
минус 160 дубликатов baseline (он не зависит от бюджета и стратегии).
Контроль: 2 × 1 бюджет (5%) × 3 стратегии × 5 вариантов × 10 seeds = 300,
минус 40 дубликатов baseline. Пилот: 2 × 1 × 2 × 5 × 3 = 60 минус 6.
Добор H4: sudden, бюджет 10%, стратегии `random`/`uncertainty`/`rare_aware`,
вариант `adwin_al`, 10 новых seeds = 30. BAF: бюджет 5%, две стратегии,
4 варианта (без `ph_al`: пороги PH на реальных данных не калибровались),
5 seeds, минус 5 дубликатов baseline.

## 6. Порядок запуска

Все команды — из корня репозитория. Sweep можно прерывать: повторный запуск
продолжает с `sweep_checkpoint.jsonl`. Ctrl-C дожидается только запусков,
которые уже в работе (не больше `2 × workers`), после чего пул закрывается.

Запуски независимы и распараллеливаются флагом `--workers N` (по умолчанию 1).
Число воркеров не меняет числа и порядок строк в артефактах. На четырёх
воркерах 54 запуска пилота идут примерно в 3,5 раза быстрее, чем
последовательно (≈20 s против ≈70 s на ноутбуке), и оба прогона дают
побайтово одинаковые `sweep_metrics.csv` и `sweep_batch_metrics.csv`. Воркер
получает один поток OpenMP: внутри HistGBDT потоки делят память и ускорения
не дают, а четырёх воркеров уже достаточно — на восьми прирост около 7%. BAF
грузит датасет в каждый процесс, поэтому для него `--workers 2`–`4`.
Запускать sweep нужно файлом (`python -m afd.run`): из ноутбука и `python -`
пул процессов не стартует ни на macOS, ни на Windows.

### Шаг 0. Окружение

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

### Шаг 1. Пилот

```bash
python -m afd.run --config configs/pilot_v2_histgbdt.yaml --sweep --workers 4
```

Проверить до большой матрицы:

- в `sweep_metrics.csv` 60 строк при 54 запусках: 48 строк адаптивных
  вариантов плюс 12 строк baseline (6 запусков, продублированных в обе
  стратегии), все со `status=success`;
- детекторы срабатывают: `alarm_batches` непустой в большинстве запусков
  `adwin_al` и `ph_al` при sudden drift;
- `recovery_time_batches` заполнен хотя бы в части запусков;
- средние PR-AUC у `al_only`, `recent_only`, `adwin_al`, `ph_al` различаются
  сильнее, чем разброс по seeds. Если нет — менять пороги или число seeds,
  а не размер матрицы;
- у `recent_only` в `sweep_metrics.csv` те же ячейки, что у `al_only`: это
  проверка, что абляция окна вообще влияет.

### Шаг 2. Основная матрица (две модели)

```bash
python -m afd.run --config configs/report_experiment_v2_logistic.yaml --sweep --workers 4
python -m afd.run --config configs/report_experiment_v2_histgbdt.yaml --sweep --workers 4
```

`progress` печатает `rate=runs/min` и ETA: по первым десяткам запусков видно
фактическое время, оценку заранее не фиксируем. Поток вырос до 40 батчей,
поэтому один запуск примерно в 1,7 раза дольше, чем в §§3–16.

### Шаг 3. Контроль prevalence

```bash
python -m afd.run --config configs/prevalence_control_v2.yaml --sweep --workers 4
```

### Шаг 4. Добор seeds для H3/H4

```bash
python -m afd.run --config configs/strategy_extension_v2_histgbdt.yaml --sweep --workers 4
```

Эти запуски добавляются только к `strategy_holm.csv`. В модельные и
H2-сравнения они не попадают: там нужен полный крест вариантов. Добор даёт
20 seeds только в ячейке sudden / 10%; остальные ячейки H3/H4 остаются с 10
seeds, поэтому Holm-семейство смешивает ячейки разной мощности, а `n_seeds`
нужно читать по строке.

### Шаг 5. BAF v2 (внешняя проверка)

```bash
python -m afd.run --config configs/real_bank_account_fraud_v2.yaml --sweep --workers 2
```

Нужен файл `data/Bank_Account_Fraud_(NeurIPS_2022).csv`. На реальных данных
нет известной точки дрейфа, поэтому detection delay и recovery там не
считаются: проверяются PR-AUC, recall и влияние порога `validation_f1`.
Детекторы на BAF не калибровались — это ограничение, а не результат.

Окна в матрице и на BAF заданы в метках, а соотношение с данными разное. В
матрице за 40 батчей при бюджете 5–10% набирается 1 000–2 000 меток, то есть
`update_window_samples: 2500` не срезает ничего: модель учится на всех
приобретённых метках. На BAF бюджет 45 000 меток, и окно 10 000 оставляет от
них четверть. `recent_only` с окном 300 меток в матрице — это 6–12 приёмов
меток; на BAF 10 000 меток — 4 приёма.

Первое сравнение с матрицей сделано на этих окнах. Проверить, не в них ли
дело, позволяет отдельный конфиг
`configs/real_bank_account_fraud_v2_window_scale.yaml`: окно меток 45 000 (весь
бюджет, как у `al_only` в матрице) и `retrain_window` 30 000 (12 приёмов
меток, как у `recent_only`). Это проверка чувствительности, запущенная уже
после того, как стали известны основные числа, поэтому её результат читается
как отдельный прогон, а не как основной вывод. Итог — §20.9 отчёта: широкие
окна поднимают адаптивные варианты с `0.040–0.078` до `0.086–0.090` PR-AUC.

```bash
python scripts/analyze_sweep.py --results results/bank_account_fraud_v2
python -m afd.run --config configs/real_bank_account_fraud_v2_window_scale.yaml --sweep --workers 2
python scripts/analyze_sweep.py --results results/bank_account_fraud_v2_window_scale
```

### Шаг 6. Разбор

```bash
python scripts/analyze_paired_models.py \
  --logistic results/v2_practice_logistic \
  --histgbdt results/v2_practice_histgbdt \
  --output results/v2_practice_histgbdt \
  --drift-batch 20 --drift-width-batches 4 --recovery-horizon 20 \
  --adaptation-by-budget --post-phase --comparisons-by-budget \
  --strategy-extension results/v2_strategy_extension_histgbdt
```

Скрипт читает `results/v2_prevalence_control` по умолчанию и добавляет
`prevalence_comparison.csv` и
`baseline_phase_aligned_prevalence_constant.csv`. Если контроля нет, он
пропускается с сообщением.

Выходные файлы:

- `adaptation_holm.csv` — H2 и абляция окна по бюджетам и по фазам
  (`H2`, `H2_post`, `window_ablation`, `window_ablation_post`);
- `strategy_holm.csv` — H3 и H4 с добором seeds;
- `budget_trend_test_histgbdt.csv` и `budget_trend_test_logistic.csv` — Page's L
  для H5 по каждой модели (`p_value` — в направлении H5);
- `detector_recovery.csv` — `recovery_rate` и медиана Kaplan-Meier по
  `al_only`, `recent_only`, `adwin_al`, `ph_al`;
- `baseline_phase_aligned.csv` и `..._prevalence_constant.csv` — H1 и контроль;
- `prevalence_comparison.csv` — дрейф доли против постоянной доли;
- `model_comparison_paired.csv` — HistGBDT против LogReg.

### Шаг 7. Сведение

Числа v2 записываются отдельным разделом отчёта; §§3–16 не переписываются.
Статус гипотез обновляется только по primary endpoint после Holm внутри
зафиксированного семейства.

## 7. Что проверять в результате

- H1: падение PR-AUC есть, sudden и gradual сравниваются на установившихся
  фазах; контроль prevalence показывает, сколько даёт изменение доли fraud.
- H2: улучшение относительно baseline и относительно `al_only`; основная
  ячейка — бюджет 10% и постдрейфовая фаза, по 1% вывод не делается. Recovery
  читается условно: `degraded_rate` — доля запусков с провалом,
  `recovery_rate` — доля восстановившихся среди них, медиана Kaplan-Meier
  цензурируется на горизонте.
- Абляция окна: если `recent_only − al_only` объясняет почти весь эффект,
  детектору приписывать его нельзя. Разница `adwin_al − recent_only` — это
  вклад триггера, а не окна.
- H3/H4: эффект по recall@budget, а не по PR-AUC; отсутствие значимости
  фиксируется как отсутствие эффекта, а не как «тенденция».
- H5: отрицательный `page_z` и малый `p_value` поддерживают H5; при
  положительном `page_z` H5 отвергается.
- False alarms: на 40 батчах детектор видит 10 батчей до дрейфа, поэтому
  `false_alarm_count` (только до дрейфа) и `retrigger_count` (после дрейфа)
  сравнимы между вариантами; на потоке 24 батча эта метрика была почти пустой.
