# adaptive-fraud-detection

Исследовательский прототип для обнаружения мошенничества в меняющемся потоке
операций. Он сравнивает модель без обновления с вариантами, которые получают
ограниченное число новых меток и переобучаются по расписанию или сигналу
детектора дрейфа.

Вопрос работы: помогает ли детектор дрейфа обновлять модель, когда разметить
можно только часть операций? Сначала сравнения проводятся на синтетическом
потоке с известным моментом дрейфа, затем — на Bank Account Fraud (BAF): это
синтетический набор на основе анонимизированных банковских заявок, а не сырые
транзакции. IEEE-CIS используется как пилот.

## Что получилось

Основные результаты относятся к конфигурации v2; условия и таблицы приведены
в [отчёте](docs/practice_report.md), §20.

- На синтетическом потоке качество модели без обновления после дрейфа падает.
  Даже при постоянной доле мошенничества падение сохраняется; различие между
  резким и постепенным дрейфом статистически не выявлено.
- При бюджете 10% короткое окно без детектора улучшило PR-AUC относительно
  обычного обновления на `0.0542` при резком дрейфе на HistGBDT
  (`p_holm=0.023`, среднее по стратегиям). Дополнительное преимущество
  детектора поверх обычного обновления статистически не обнаружено.
- При выборе меток uncertainty при бюджете 5% чаще отбирал fraud, чем random.
  При бюджете 10% на HistGBDT значимого улучшения PR-AUC не выявлено.
  Recall@budget измеряет долю всех мошеннических операций, отобранных на
  разметку, а PR-AUC — качество ранжирования моделью.
- На BAF адаптивные варианты уступили baseline по PR-AUC. Расширение окон
  сократило разрыв; при пяти повторах сравнения стратегий остаются
  описательными. Baseline обучается на всех метках начального окна, а
  адаптивные модели затем получают новые метки в пределах бюджета.

Это результаты для одного синтетического генератора и проверенных настроек,
а не доказательство эффективности в рабочей fraud-системе. Метки в симуляции
поступают сразу; задержка и стоимость разметки не измерялись.

## Как устроен эксперимент

После начального обучения каждый пакет сначала оценивается моделью. Затем
стратегия выбирает операции для разметки, и только полученные метки могут
использоваться для обновления. Истинные метки всего пакета доступны для
оценки качества, но не для обучения. Такой порядок помогает избежать утечки
будущих данных.

В парных сравнениях варианты получают один и тот же поток и seed. Для группы
сравнений применяется поправка Холма; результаты, интервалы и ограничения
сохранены вместе с конфигурациями в `results/`.

В матрице v2 детекторные варианты обновляются и без тревоги: при сигнале
используется короткое окно меток вместо обычного. Поэтому сравнение с
`al_only` не изолирует влияние сигнала от изменения окна.

## Гипотезы и результаты v2

| Гипотеза | Что проверялось | Результат v2 |
|---|---|---|
| **H1** | Падает ли PR-AUC без обновления и отличается ли падение для резкого и постепенного дрейфа? | Падение есть; различие между типами дрейфа не выявлено. |
| **H2** | Как меняются качество и восстановление модели при адаптации, и добавляет ли пользу сигнал детектора? | Короткое окно улучшило PR-AUC в проверенных условиях; отдельная польза детектора не установлена. |
| **H3** | Отбирает ли uncertainty больше fraud, чем random, при равном бюджете? | При бюджетах 5–10% recall@budget выше; при 10% значимого роста PR-AUC не выявлено. |
| **H4** | Превосходит ли rare-aware стратегию uncertainty? | Значимого преимущества не выявлено в синтетической матрице; на BAF v2 это сравнение не проводилось. |
| **H5** | Сокращается ли преимущество rare-aware над random при росте бюджета? | По recall@budget наблюдался обратный тренд. Эта метрика зависит от бюджета; отдельный тест тренда PR-AUC не проводился. |

Подробные числа, интервалы и ограничения — в [§20 отчёта](docs/practice_report.md).
Это результаты для проверенных конфигураций, не универсальные свойства методов.

## Документация

- [Подробный отчёт об экспериментах](docs/practice_report.md) — результаты v2 в §20,
  предыдущие эксперименты и пилоты в §§2–18;
- [Дизайн v2 и команды запуска](docs/v2_design_and_runbook.md);
- [Разведочный анализ данных](docs/eda.md) — синтетический пример относится
  к прежней конфигурации на 12 000 записей, а не к матрице v2;
- [Обзор методов и источников](docs/stage0_literature_and_metrics.md);
- [Словарь терминов](GLOSSARY.md).

Презентации и тексты выступлений в `docs/` хранятся локально и исключены из Git.

## Стек

Python 3.11–3.12, numpy, pandas, scikit-learn, LightGBM, XGBoost, river (ADWIN, Page-Hinkley), PyYAML, kagglehub, matplotlib, pytest.
Одна точка входа: `python -m afd.run --config configs/experiment.yaml`.

## Структура репозитория

```
adaptive-fraud-detection/
├── README.md                          # этот файл (инструкции по использованию)
├── pyproject.toml                     # метаданные проекта + зависимости
├── requirements.txt                   # зафиксированные версии пакетов
├── configs/
│   ├── experiment.yaml                # основной синтетический эксперимент
│   ├── report_experiment.yaml         # конфигурация факторного отчётного прогона
│   ├── report_experiment_10seed.yaml  # расширенный прогон для отчёта
│   ├── report_experiment_v2_*.yaml    # прогон с al_only / recent_only / ph_al
│   ├── pilot_v2_histgbdt.yaml         # пилот v2 перед матрицей
│   ├── prevalence_control_v2.yaml     # контроль постоянной доли фрода
│   ├── strategy_extension_v2_histgbdt.yaml  # добор seeds для H3/H4
│   ├── imbalance_ablation_v2.yaml     # сравнение class_weight
│   ├── detector_comparison_v2_*.yaml  # сравнение ADWIN и Page-Hinkley
│   └── real_*.yaml                    # реальные датасеты и модельные пилоты
├── src/afd/
│   ├── __init__.py
│   ├── run.py                         # thin CLI adapter
│   ├── experiment_runner.py           # single-run/sweep execution, progress and resume
│   ├── data.py                        # загрузка IEEE-CIS (kagglehub) + генератор дрейфа
│   ├── metrics.py                     # PR-AUC, F1, recall@budget, recovery, false alarms
│   ├── features.py                    # causal chronological feature adapter
│   ├── simulator.py                   # преквенциальный симулятор, бюджет разметки
│   ├── baseline.py                    # модель без адаптации + class/cost weights
│   ├── detector.py                    # ADWIN / Page-Hinkley + drift-triggered retraining
│   ├── active_learning.py             # стратегии random / uncertainty / rare_aware
│   └── pipeline.py                    # сборка конвейера из YAML (стадия 5)
├── tests/
│   ├── __init__.py
│   ├── test_config_loads.py           # конфиги и точка входа
│   ├── test_data.py                   # загрузчик и генератор с дрейфом
│   ├── test_features.py               # причинные хронологические признаки
│   ├── test_baseline.py               # параметры адаптеров моделей
│   ├── test_simulator.py              # порядок, бюджет и отсутствие утечек
│   ├── test_detector.py               # ADWIN, Page-Hinkley и retraining
│   ├── test_active_learning.py        # стратегии и бюджет разметки
│   ├── test_pipeline.py               # сборка конвейера из конфига
│   ├── test_runner.py                 # sweep, progress и resume
│   ├── test_metrics.py                # recovery, delay, false alarms, rolling PR-AUC
│   ├── test_analyze_paired_models.py  # Holm, paired deltas, bootstrap
│   ├── test_analyze_imbalance.py      # class_weight ablation
│   └── test_analyze_detectors.py      # парсинг alarms и сводка детекторов
├── scripts/
│   ├── plot_results.py                # графики batch-level PR-AUC и стоимости разметки
│   ├── analyze_sweep.py               # mean±std, ranking и paired Wilcoxon
│   ├── analyze_paired_models.py       # межмодельные сравнения и Holm-коррекции
│   ├── analyze_imbalance.py           # class_weight ablation: средние и paired deltas
│   ├── analyze_detectors.py           # ADWIN vs Page-Hinkley: детекция и downstream
│   ├── plot_sweep_report.py           # отчётные графики factorial sweep
│   ├── analyze_monthly.py             # сводка real-data метрик по времени
│   ├── eda_report.py                  # генерация docs/eda.md
│   └── tune_ieee_models.py            # подбор HistGBDT / XGBoost на warm-up
└── docs/
    ├── eda.md                         # разведочный анализ данных
    ├── stage0_literature_and_metrics.md  # обзор методов, выбор метрик, допущения
    └── practice_report.md             # результаты экспериментов для практики
```

### Causal feature preparation

Для real-data потоков `ExperimentPipeline` использует
`ChronologicalFeatureAdapter`. Он обучает numeric statistics и categorical
vocabulary только на warm-up, затем преобразует поток batch за batch. Новые
категории получают `__unknown__`, а behavioral features для configured entities
считаются только по предыдущим строкам и сохраняют состояние между batches.
Mutable adapter state создаётся заново для каждого run; общий cache не содержит
состояние entity aggregation.

## Быстрый старт

```powershell
# 1. Активировать виртуальное окружение
.\.venv\Scripts\Activate.ps1

# 2. Установить зафиксированные зависимости и сам пакет
pip install -r requirements.txt
pip install -e . --no-deps

# 3. Прогон тестов (должны все проходить)
pytest -q

# 4. Запуск эксперимента
python -m afd.run --config configs/experiment.yaml
```

Во время выполнения выводится прогресс с количеством завершённых запусков,
скоростью и ETA. Для sweep:

```powershell
python -m afd.run --config configs/report_experiment_10seed.yaml --sweep
```

Порядок перезапуска v2 (пилот, матрица, контроль prevalence, добор seeds,
BAF) — в [docs/v2_design_and_runbook.md](docs/v2_design_and_runbook.md).

Запуски sweep независимы, поэтому их можно считать в несколько процессов:

```powershell
python -m afd.run --config configs/report_experiment_10seed.yaml --sweep --workers 4
```

Число воркеров влияет только на время: порядок строк и значения в артефактах
совпадают с последовательным прогоном. Sweep нужно запускать файлом
(`python -m afd.run`), а не из ноутбука: пул процессов не стартует, если точку
входа нельзя импортировать.

Sweep сохраняет каждый успешный запуск сразу в
`sweep_checkpoint.jsonl`, а агрегаты — в `sweep_metrics.csv` и
`sweep_batch_metrics.csv`. Повторный запуск автоматически пропускает
успешные кейсы и продолжает незавершённые. Сводка состояния хранится в
`checkpoint.json`; ошибки записываются как `status: failed` с текстом
исключения. Чтобы начать заново:

```powershell
python -m afd.run --config configs/report_experiment_10seed.yaml --sweep --no-resume
```

Для CI или перенаправления вывода прогресс можно отключить:

```powershell
python -m afd.run --config configs/experiment.yaml --no-progress
```

Пример вывода:
```
[afd.run] config loaded: configs/experiment.yaml
[afd.run] experiment: stage5_pipeline
[afd.progress] 1/3 ( 33.3%) rate=0.42 runs/min eta=4.8 min
```

## Источник данных

По умолчанию используется **синтетический генератор** (`dataset.source: synthetic`), который не требует интернета и аккаунтов Kaggle. Он порождает хронологический поток с двумя класс-обусловленными концепциями, внедряет sudden или gradual drift в точку `t0` (сохраняется в `drift_points`) и калибрует долю фрода (0.1–2%).

Для реальных данных IEEE-CIS Fraud Detection укажите в конфиге:
```yaml
dataset:
  source: "ieee-cis"
  path: "C:\\путь\\к\\train_transaction.csv"   # локальный CSV, или оставьте null для kagglehub
  time_column: "TransactionDT"
  target_column: "isFraud"
```
Если `path` не задан, код вызовет `kagglehub.competition_download('ieee-fraud-detection')` — для этого нужны учётные данные Kaggle (`KAGGLE_USERNAME`/`KAGGLE_KEY` или `~/.kaggle/kaggle.json`). Строки сортируются по времени без перемешивания; колонки-идентификаторы удаляются.

Поддерживаемые источники Kaggle:
- Credit Card Fraud: `mlg-ulb/creditcardfraud`;
- Bank Account Fraud (NeurIPS 2022): `sgpjesus/bank-account-fraud-dataset-neurips-2022`;
- IEEE-CIS Fraud Detection: `kagglehub.competition_download('ieee-fraud-detection')`;
- Credit Card Fraud Detection Dataset 2023: `nelgiriyewithana/credit-card-fraud-detection-dataset-2023`.

## Конфигурация эксперимента

Основной конфиг примера: `configs/experiment.yaml`. Для отдельных прогонов
используются файлы в `configs/`. Основные секции:

- `experiment` — имя, сид, output_dir
- `dataset` — источник (synthetic / ieee-cis / creditcard / bank_account_fraud), параметры генератора, тип дрейфа (`none` / `sudden` / `gradual`), `t0`, `width`, `interpolation` (`linear` / `sigmoid`), `prevalence` (`drift` / `constant`), сид
- `simulator` — `batch_size`, `warmup_batches`, `adaptation_enabled`, `update_window_samples` (скользящее окно приобретённых меток для refit; `null` — обучение только на текущем батче)
- `model` — `lightgbm` / `logistic` / `sgd` / `hist_gbdt` / `xgboost`, `class_weight` (`none` / `balanced` / `manual`), `scale_pos_weight`, `cost_fp` / `cost_fn`, гиперпараметры
- `detector` — `enabled`, `type` (`adwin` / `page_hinkley`), `delta`, `clock`, `input_signal` (`error` / `score`), `retrain_window`, `cooldown_batches`, `warmup_batches`; для Page-Hinkley вложенная секция `page_hinkley` (`threshold`, `delta`, `alpha`, `mode`, `input_signal`, `min_instances`) переопределяет плоские ключи
- `active_learning` — `enabled`, `budget_fraction` (0.01 / 0.05 / 0.10), `total_budget`, `strategy` (`random` / `uncertainty` / `rare_aware`), `uncertainty_measure`, параметры `rare_aware`
- `evaluation` — метрики, окно rolling PR-AUC, порог F1, уровень восстановления
- `seeds` — список сидов для многократных запусков
- `dataset.seed` — базовый seed synthetic stream; фактический seed потока равен
  `dataset.seed + experiment seed`, поэтому варианты при одном seed используют
  одинаковый stream, а разные seeds дают независимые paired streams.

## Прогон по стадиям

Репозиторий разработан поэтапно (одна стадия за раз). Состояние по стадиям:

| Стадия | Содержание | Статус | Как проверить |
|---|---|---|---|
| **0** | Обзор методов, метрики, структура репозитория, конфиг, точка входа | ✅ done | `pytest -q`, `python -m afd.run --config configs/experiment.yaml` |
| **1** | Загрузка данных + синтетический генератор дрейфа + тесты | ✅ done | `pytest tests/test_data.py -q` |
| **2** | Stream simulator, prequential test-then-train, baseline, баланс классов + тесты | ✅ done | `pytest tests/test_simulator.py -q` |
| **3** | ADWIN детектор + дрейф-триггерное переобучение | ✅ done | `pytest tests/test_detector.py -q` |
| **4** | Цикл активного обучения, 3 стратегии, бюджет | ✅ done | `pytest tests/test_active_learning.py -q` |
| **5** | Конфиг-конвейер, CLI, раннер экспериментов, скрипты графиков | ✅ done | `python -m afd.run --config configs/experiment.yaml` (полный прогон) |
| **6** | Таблицы, фигуры, выводы по H1–H5, ограничения, будущая работа | ✅ done | `python scripts/analyze_sweep.py --results results/practice_report_10seed` |

## Модульное тестирование

```powershell
.\.venv\Scripts\Activate.ps1
pytest -q                     # все тесты
pytest tests/test_data.py -q  # только стадия 1
pytest tests/test_simulator.py -q  # только стадия 2
pytest tests/test_detector.py -q  # только стадия 3
pytest tests/test_active_learning.py -q  # только стадия 4
```

Ключевые инварианты, которые покрыты тестами:
- Порядок test-then-train: после начального warm-up предсказание на батче происходит до обновления модели на этом батче.
- Warm-up используется только для инициализации модели и исключается из evaluation-метрик.
- Бюджет разметки никогда не превышается (ни доля в батче, ни общий лимит `total_budget`).
- Нет утечки будущего: модель обучается только на приобретённых метках из прошлого.
- Static baseline можно запустить с отключённым post-warm-up обновлением (`adaptation_enabled=False`).
- ADWIN получает `error` только для приобретённых меток, а `score` — для всех наблюдений; retraining использует только recent labeled window.
- Active learning поддерживает стратегии `random`, `uncertainty` (`margin` / `least_confidence` / `entropy`) и `rare_aware`; при отсутствии внешнего selector симулятор использует встроенный strategy-driven selector.
- Stage 5 сохраняет исходный конфиг, метрики по seed (`metrics_by_seed.csv/json`) и batch-level результаты (`batch_metrics.csv`) в `experiment.output_dir`; оптимальный режим выбирается только после фактического сравнения этих результатов.
- График результатов: `python scripts/plot_results.py --results results/stage5_pipeline`.
- Полный factorial sweep: `python -m afd.run --config configs/experiment.yaml --sweep`.
- Анализ sweep: `python scripts/analyze_sweep.py --results results/stage5_pipeline`.
- Парные сравнения моделей и Holm-коррекции:
  `python scripts/analyze_paired_models.py --logistic results/practice_report_10seed --histgbdt results/practice_report_10seed_histgbdt`.
- В baseline active learning и detector отключены; в `adwin` active learning отключён, а в `adwin_al` включены оба механизма.
- `al_only` — контроль без детектора, `ph_al` использует Page-Hinkley. При тревоге размер окна меняется, поэтому влияние сигнала и окна в этом сравнении смешано.
- Все comparisons в paired Wilcoxon используют одинаковые seeds и один и тот же drift/budget/variant.
- Для `source: creditcard` необходимо явно указать локальный CSV path и
  соответствующие `time_column`/`target_column` (обычно `Time`/`Class`);
  автоматическая загрузка доступна только для IEEE-CIS через KaggleHub.
- Для `source: bank_account_fraud` используется локальный CSV
  `Bank_Account_Fraud_(NeurIPS_2022).csv` (Kaggle:
  `sgpjesus/bank-account-fraud-dataset-neurips-2022`), порядок по `month`, target
  `fraud_bool`; числовые пропуски и категориальные признаки кодируются по
  warm-up данным, без использования будущих строк.
- Дрейф вставлен ровно в позицию `t0` (ground truth хранится в `drift_points`).
- Генерация детерминирована при фиксированном сиде.

## Pinned requirements

Версии зафиксированы после проверенной установки (`requirements.txt`):

```
numpy==1.26.4
pandas==2.3.3
scikit-learn==1.9.1
scipy==1.17.1
lightgbm==4.7.0
xgboost==3.4.1
river==0.23.0
PyYAML==6.0.3
typing_extensions==4.15.0
matplotlib==3.11.2
kagglehub==1.0.3
pytest==9.2.0
```

Обновить: `pip install -e .` → `pip freeze > requirements.txt` (в `.venv`).

## Допущения и ограничения

- Python 3.11–3.12; `.python-version` фиксирует 3.12, потому что
  `numpy==1.26.4` не имеет wheel для Python 3.13. На 3.13 нужен `numpy>=2` и
  перепроверка остальных пинов из `requirements.txt`.
- Реальные данные через kagglehub требуют аутентификации Kaggle; при её отсутствии используется синтетический генератор.
- scikit-learn 1.9.1 / LightGBM 4.7.0 — версии из текущего индекса пакетов; при переносе окружения перепроверить совместимость.
- river 0.23.0: ADWIN создаётся через `ADWIN(delta=..., clock=...)`; smoke-тест импорта и API пройден.
- LightGBM на macOS требует `libomp` (`brew install libomp`); без него импорт
  падает с `OSError` (обычно `Library not loaded: @rpath/libomp.dylib`). Пакет
  перехватывает `OSError` при импорте LightGBM/XGBoost и продолжает работать с
  остальными моделями; такие конфиги нужно запускать после установки `libomp`.
- Тесты и линтер (`ruff check --select E9,F63,F7,F82`) запускаются в GitHub
  Actions на Python 3.11 и 3.12 (`.github/workflows/tests.yml`).

## Лицензия

Внутренний прототип для исследовательских целей.
