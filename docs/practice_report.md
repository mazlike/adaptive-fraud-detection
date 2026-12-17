# Отчёт по учебной практике

## Тема

**Прототип адаптивного ML-pipeline для обнаружения мошеннических транзакций
с активным обучением в условиях дрейфа концепций и дисбаланса классов**

**Выполняет:** Суббота Даниил Олегович

## Краткий результат

Эксперимент отвечает на два связанных вопроса: помогает ли обновление модели
после дрейфа и даёт ли сигнал детектора пользу сверх обучения на новых метках.
На синтетическом потоке baseline теряет PR-AUC; различия между резким и
постепенным дрейфом не выявлены. Короткое окно без детектора превзошло обычное
обновление в основной ячейке v2 (`+0.0542` PR-AUC, `p_holm=0.023`). Это вывод
для проверенных условий, а не гарантия для других потоков.

На BAF результат зависит от масштаба окон, а пять повторов не позволяют
надёжно ранжировать стратегии. Далее сначала описана прежняя конфигурация и
её пилоты (§§2–18), затем изменения дизайна (§19) и результаты v2 (§20).
Эти части нельзя объединять: между ними менялись параметры эксперимента.

## 1. Цель и реализованный прототип

Цель работы — проверить, помогают ли обнаружение дрейфа, переобучение по его
сигналу и активное обучение сохранять качество модели обнаружения мошенничества,
когда fraud встречается редко, а бюджет разметки ограничен.

Сначала сравниваются модель без обновления и адаптивные варианты на
синтетическом потоке, где момент дрейфа известен. Затем проверяется, что даёт
сигнал детектора отдельно от обновления на свежих метках. Для внешней проверки
используется Bank Account Fraud (BAF). Прежняя конфигурация и пилоты описаны
в §§2–18; переработанный дизайн и результаты v2 — в §§19–20. Их результаты
не следует объединять в одну таблицу: конфигурации отличаются.

В прототип вошли:

- chronological synthetic stream с базовой fraud rate 1% до дрейфа;
- sudden и gradual concept drift с известной точкой `t0`;
- prequential test-then-train evaluation;
- static baseline без post-warm-up адаптации;
- ADWIN с `score` signal;
- retraining по recent labeled window;
- random, uncertainty и rare-aware active learning;
- бюджеты 1%, 5% и 10%;
- сохранение batch-level и aggregate metrics;
- paired Wilcoxon comparisons по одинаковым seed/stream conditions.

Обзор работ по active learning, concept drift и дисбалансу классов, обоснование
метрик и список из 9 источников — в
[stage0_literature_and_metrics.md](stage0_literature_and_metrics.md).

## 2. Дизайн фактического эксперимента

В первоначальном эксперименте сравнивались три варианта модели. Для каждого
сочетания условий использованы одни и те же 10 seeds:

```text
2 drift types × 3 budgets × 3 strategies × 3 variants × 10 seeds
= 540 runs
```

Варианты:

- `baseline`: static model, без ADWIN и active learning;
- `adwin`: ADWIN включён, active learning выключен;
- `adwin_al`: ADWIN и active learning включены.

Использована конфигурация
[report_experiment_10seed.yaml](../configs/report_experiment_10seed.yaml):

- 12 000 synthetic samples;
- 20 features, 8 informative;
- базовая fraud rate 1% для исходной концепции;
- batch size 500;
- warm-up 4 batches;
- Logistic Regression с balanced class weights;
- seeds `7`, `17`, `42`, `99`, `123`, `2024`, `2025`, `2026`, `31415`,
  `271828`.

Это синтетический эксперимент, не результат на IEEE-CIS или Credit Card Fraud.
После смены концепции фактическая доля fraud меняется; значения до и после
дрейфа приведены в разделе 3.1.

Команды запуска:

```powershell
.\.venv\Scripts\python.exe -m afd.run `
  --config configs\report_experiment_10seed.yaml --sweep

.\.venv\Scripts\python.exe scripts\analyze_sweep.py `
  --results results\practice_report_10seed

.\.venv\Scripts\python.exe scripts\plot_sweep_report.py `
  --results results\practice_report_10seed
```

## 3. Основные результаты

### 3.1. Деградация baseline после drift

Чтобы оценить влияние дрейфа, сначала рассмотрим модель без обновления.
В таблице приведены средняя доля fraud и средний PR-AUC по батчам для десяти
seeds:

| Drift | Fraud rate: до → после | PR-AUC: до | PR-AUC: после | Снижение PR-AUC |
|---|---:|---:|---:|---:|
| Sudden | 0.975% → 2.080% | 0.2970 ± 0.0792 | 0.0155 ± 0.0032 | 0.2815 ± 0.0802 |
| Gradual | 0.975% → 2.064% | 0.2970 ± 0.0792 | 0.0153 ± 0.0025 | 0.2816 ± 0.0802 |

После смены концепции меняется и фактическая доля положительного класса:
конфигурация задаёт 1% для исходной концепции, но не фиксирует prevalence
после drift. Для phase-aligned сравнения pre-drift — batches с индексами `<12`;
устойчивая post-drift фаза начинается с batch `12` для sudden и с batch `15`
для gradual, после окончания интерполяции. Ранее gradual post-drift включал
переходные batches от `t0`; поэтому прежние `1.738%`, `0.0261` и `p=0.0137`
не являются сравнением установившихся фаз и здесь заменены. Снижение baseline
наблюдалось при обоих типах дрейфа, но после выравнивания фаз разница между
падениями не обнаружена: sudden минус gradual `-0.00016`, bootstrap 95% CI
`[-0.00074, 0.00035]`, paired Wilcoxon `p=0.7695` (`n=10`). Это вывод только
для проверенной synthetic-конфигурации.

### 3.2. Средние показатели вариантов

| Drift | Variant | Mean PR-AUC ± SD | Mean recall@budget ± SD | Mean labels |
|---|---|---:|---:|---:|
| Sudden | baseline | 0.0330 ± 0.0088 | 0.0000 ± 0.0000 | 0 |
| Sudden | adwin | 0.0330 ± 0.0088 | 0.0000 ± 0.0000 | 0 |
| Sudden | adwin_al | 0.0511 ± 0.0120 | 0.1074 ± 0.0231 | 533.3 |
| Gradual | baseline | 0.0366 ± 0.0104 | 0.0000 ± 0.0000 | 0 |
| Gradual | adwin | 0.0366 ± 0.0104 | 0.0000 ± 0.0000 | 0 |
| Gradual | adwin_al | 0.0480 ± 0.0079 | 0.0986 ± 0.0209 | 533.3 |

`adwin` без active learning не получает labels для retraining, поэтому в этой
конфигурации он практически совпадает со static baseline. Это ожидаемое
следствие строгой постановки: evaluation labels доступны для оценки, но не
могут автоматически поступать в обучение.

Средние значения выше рассчитаны по всем budgets и strategies. По десяти
paired seeds `adwin_al` повысил средний PR-AUC относительно baseline на
`0.0181` при sudden и на `0.0114` при gradual drift; для этих per-seed
средних paired Wilcoxon дал `p=0.0020` в обоих случаях. Это агрегированный
эффект по проверенной матрице, а не утверждение, что каждый strategy/budget
улучшает PR-AUC.

### 3.3. Лучшие режимы по PR-AUC

| Drift | Budget | Strategy | Variant | PR-AUC mean ± std | Recall mean |
|---|---:|---|---|---:|---:|
| Sudden | 1% | random | adwin_al | 0.0549 ± 0.0195 | 0.0105 |
| Sudden | 5% | random | adwin_al | 0.0621 ± 0.0161 | 0.0580 |
| Sudden | 10% | rare-aware | adwin_al | 0.0746 ± 0.0347 | 0.3582 |
| Gradual | 1% | random | adwin_al | 0.0553 ± 0.0218 | 0.0106 |
| Gradual | 5% | random | adwin_al | 0.0688 ± 0.0202 | 0.0615 |
| Gradual | 10% | rare-aware | adwin_al | 0.0635 ± 0.0306 | 0.3095 |

Максимальный recall был получен у rare-aware при бюджете 10%, особенно для
sudden drift. При бюджетах 1% и 5% лучший PR-AUC показал random; лучший
результат по PR-AUC не совпадает с лучшим результатом по recall.

## 4. Графики

### Sudden drift

![Sudden drift: PR-AUC и recall в зависимости от бюджета](../results/practice_report_10seed/sudden_quality_budget.png)

### Gradual drift

![Gradual drift: PR-AUC и recall в зависимости от бюджета](../results/practice_report_10seed/gradual_quality_budget.png)

### Временная динамика качества при бюджете 5%

![Temporal rolling PR-AUC](../results/practice_report_10seed/temporal_quality_budget_5pct.png)

Графики также сохранены в:

- [sudden_quality_budget.png](../results/practice_report_10seed/sudden_quality_budget.png)
- [gradual_quality_budget.png](../results/practice_report_10seed/gradual_quality_budget.png)
- [temporal_quality_budget_5pct.png](../results/practice_report_10seed/temporal_quality_budget_5pct.png)

## 5. Проверка гипотез

Статусы ниже получены на прежней конфигурации (§§3–16). Проверка на
конфигурации v2 — в §20.11; при расхождении приоритет у неё.

### H1 — частично подтверждена в synthetic эксперименте

Без адаптации PR-AUC снизился при обоих типах дрейфа. Среднее падение составило
`0.2815` для sudden и `0.2816` для gradual при сравнении установившихся фаз.
Гипотеза о более сильном падении при sudden не получила поддержки: разница
падений sudden минус gradual — `-0.00016`, bootstrap 95% CI
`[-0.00074, 0.00035]`, paired Wilcoxon `p=0.7695` (`n=10`). Ранее gradual
post-drift рассчитывался от начала перехода и включал переходные batches;
эта несопоставимая фазовая схема давала кажущееся преимущество sudden и теперь
не используется для вывода о H1.

Статус: **частично подтверждена для проверенной synthetic конфигурации**.
Поддержана часть о заметной деградации без адаптации; часть о более сильном
вреде sudden drift не подтверждена после выравнивания фаз. Результат включает
как concept shift, так и изменение fraud prevalence. Проверка на HistGBDT
приведена в разделе 16 и показывает такой же вывод. На реальных данных H1 не
проверялась: размеченных sudden/gradual drift points нет.

### H2 — частично подтверждена

В среднем по бюджетам и стратегиям `adwin_al` повысил PR-AUC относительно
baseline с `0.0330` до `0.0511` при sudden и с `0.0366` до `0.0480` при
gradual drift. Paired Wilcoxon по средним каждого seed дал `p=0.0020` для
обоих типов. Recall@budget также вырос с нуля до `0.1074` и `0.0986`
соответственно. При этом результат неодинаков для всех сочетаний стратегии и
бюджета, а парные тесты по отдельным настройкам не корректировались на
множественные сравнения.

В `50/90` sudden и `52/90` gradual комбинаций `adwin_al` достигла порога
recovery в 95% от pre-drift PR-AUC — это 56% и 58% запусков. Медиана
восстановления по Kaplan-Meier с цензурированием на 12 батчей составила `8.0`
при обоих типах дрейфа; условное среднее по восстановившимся (`4.2` и `4.0`)
остаётся заниженным, потому что не учитывает запуски без восстановления. Для
gradual `t0` отмечает начало интерполяции, поэтому нулевое время не обязательно
означает восстановление после завершения дрейфа. `adwin` без active learning не
получает labels и совпадает с baseline.

Статус: **частично подтверждена**: средние PR-AUC и recall улучшились, но
эффект зависит от настройки, а recovery при gradual drift требует осторожной
интерпретации.

### H3 — не подтверждена однозначно

Uncertainty не превосходила random по PR-AUC: при бюджетах 1% различие
статистически значимо в пользу random при обоих drift types; различия также
значимы при отдельных больших бюджетах. При sudden drift и бюджете 5%
uncertainty повысила recall относительно random (`0.1105` против `0.0580`,
`p=0.0195`), но это не универсальный эффект.

Статус: **не подтверждена как общее преимущество**; наблюдается отдельный
recall-эффект, тогда как PR-AUC часто лучше у random.

### H4 — частично подтверждена

Rare-aware превосходила uncertainty по recall в среднем для всех шести
сочетаний drift type и budget; paired differences были статистически значимы
в отдельных режимах, включая sudden при 10% (`0.3582` против `0.1742`,
`p=0.0059`). По PR-AUC устойчивого превосходства над uncertainty нет.

Статус: **частично подтверждена для recall**, но не для PR-AUC. Pairwise
`p`-значения не скорректированы на множественные сравнения.

### H5 — опровергнута: преимущество растёт с бюджетом

H5 предполагала, что преимущество active learning над случайным выбором
сжимается с ростом бюджета. Наблюдается обратный эффект: разница rare-aware
минус random по recall растёт —

- Logistic: `0.0118` → `0.0714` → `0.2668` при sudden и `0.0195` → `0.0570`
  → `0.2199` при gradual;
- HistGBDT: `0.0061` → `0.0217` → `0.1653` при sudden и `0.0069` → `0.0244`
  → `0.1493` при gradual.

Page's L внутри seed (10 seeds × 3 бюджета, упорядоченная альтернатива)
подтверждает рост: `z=3.80`, односторонний `p=7.2e-5` для sudden и `z=3.24`,
`p=5.9e-4` для gradual на Logistic; `z=4.02`, `p=2.8e-5` и `z=3.80`,
`p=7.2e-5` на HistGBDT. Односторонний `p` в направлении H5 при этом близок к
единице.

Статус: **опровергнута в проверенных synthetic условиях**: тренд значим в
противоположную сторону. Ограничение — три бюджета, поэтому проверяется
монотонность, а не форма кривой. Тренд измерен на `recall_at_budget`, которая
растёт с бюджетом механически; по PR-AUC отдельный тест не проводился (§20.5).

### Сводная матрица гипотез

| Гипотеза | Synthetic LogReg | Synthetic HistGBDT | Bank Account Fraud | IEEE-CIS pilot |
|---|---|---|---|---|
| **H1** | Частично: деградация без адаптации есть, sudden не сильнее gradual | Частично: тот же вывод на phase-aligned данных | Не проверялась: controlled drift points отсутствуют | Не проверялась |
| **H2** | Частично: PR-AUC и recall выросли | Частично: recall вырос, overall PR-AUC нет | Частично: F1 и recall лучше baseline, PR-AUC хуже | Частично: F1 и recall, не PR-AUC |
| **H3** | Не подтверждена: uncertainty не лучше random по PR-AUC | Частично: recall выше при 10%, PR-AUC нет | Частично: recall и PR-AUC выше, значимость не достигнута | Не подтверждена на одном seed |
| **H4** | Частично: recall да, PR-AUC нет | Не подтверждена статистически | Подтверждена: самый устойчивый real-data результат | Предварительная поддержка |
| **H5** | Опровергнута: рост преимущества значим (Page's L) | Опровергнута: то же | Не подтверждена | Не проверялась: один бюджет |

«Подтверждена» означает значимость после коррекции на множественные сравнения
там, где она применялась; иначе статус остаётся частичным. Источники — §5,
§11, §12 и §16.

## 6. ADWIN и ограничения интерпретации

Для `adwin_al` среднее число false alarms составило:

| Drift | Mean false alarms |
|---|---:|
| Sudden | 4.02 |
| Gradual | 3.28 |

Это существенный риск: retraining может запускаться не только из-за истинного
drift, но и из-за fluctuations score signal. Поэтому в текущем виде ADWIN
следует считать рабочим исследовательским baseline, а не оптимальным detector.

Основные ограничения:

1. Synthetic generator не заменяет проверку на реальном временном датасете.
2. Использовано 10 seed на одной synthetic-конфигурации; это не покрывает
   разнообразие реальных потоков.
3. В основном Logistic-анализе pairwise comparisons между стратегиями не
   корректировались; их отдельные `p`-значения exploratory. Для HistGBDT в
   разделе 16 приведены Holm-корректировки внутри семейств тестов.
4. В `adwin` без AL нет acquired labels для retraining.
5. Средний PR-AUC может скрывать неоднородность по batch и по фазам drift.
6. Параметры ADWIN, rare-aware shares и retrain window не оптимизировались
   nested validation и должны рассматриваться как заранее выбранные настройки.

## 7. Итоговый вывод

Прототип и экспериментальная инфраструктура работают end-to-end. В десяти
повторах controlled synthetic stream baseline терял PR-AUC после drift на
обеих проверенных моделях. Результаты адаптации зависят от модели: на Logistic
Regression `adwin_al` улучшил средние
PR-AUC и recall, а на HistGBDT статистически устойчиво вырос recall, но
улучшение PR-AUC не подтвердилось. После phase alignment не обнаружено, что
sudden drift ухудшает качество сильнее gradual. Rare-aware показывала рост
recall при увеличении бюджета, но модельное сравнение не подтверждает
универсального преимущества стратегии.

Эти результаты относятся к одному synthetic generator и двум конфигурациям
модели; они не доказывают превосходства стратегий на реальных данных. На
реальном Bank Account Fraud у адаптации также есть trade-off между recall и
общим PR-AUC. Для дальнейшего исследования необходимы другие временные
датасеты, больше seeds и заранее заданные критерии восстановления.

Проверка на конфигурации v2 (§20) уточняет результат: короткое окно без
детектора улучшило PR-AUC в проверенных условиях, а дополнительный эффект
детектора поверх непрерывного AL статистически не обнаружен (§20.11).

## 8. Артефакты эксперимента

- [sweep_metrics.csv](../results/practice_report_10seed/sweep_metrics.csv)
- [sweep_batch_metrics.csv](../results/practice_report_10seed/sweep_batch_metrics.csv)
- [sweep_summary.csv](../results/practice_report_10seed/sweep_summary.csv)
- [best_configurations.csv](../results/practice_report_10seed/best_configurations.csv)
- [paired_wilcoxon.csv](../results/practice_report_10seed/paired_wilcoxon.csv)
- [bootstrap_ci.csv](../results/practice_report_10seed/bootstrap_ci.csv)
- [report_experiment_10seed.yaml](../configs/report_experiment_10seed.yaml)
- [eda.md](eda.md) — разведочный анализ synthetic, Bank Account Fraud и IEEE-CIS

## 9. Дополнительный запуск на реальном CSV

После synthetic эксперимента был выполнен диагностический запуск на
`creditcard_2023.csv`, источник Kaggle:
`nelgiriyewithana/credit-card-fraud-detection-dataset-2023`.

Конфигурация:

[real_creditcard_2023.yaml](../configs/real_creditcard_2023.yaml)

Выполнена матрица из 18 запусков:

```text
1 observed order × 3 budgets × 3 strategies × 2 variants × 1 seed
= 18 runs
```

Для real-data запуска использован `id` как доступный порядок строк, а `Class`
как target. Это решение технически сохраняет порядок строк, но не доказывает,
что `id` является физическим временем транзакции.

### Диагностика датасета

| Свойство | Значение |
|---|---:|
| Число строк | 568 630 |
| Число признаков после удаления `id` | 30 |
| Fraud rate по всему файлу | 50.0% |
| Fraud rate в первом квартиле `id` | 0.189% |
| Fraud rate во втором квартиле `id` | 0.157% |
| Fraud rate в третьем квартиле `id` | 99.654% |
| Fraud rate в четвёртом квартиле `id` | 100.0% |

Таким образом, файл непригоден как чистая проверка severe class imbalance:
в нём присутствует сильное упорядочивание target по `id`. Высокие значения
PR-AUC нельзя сравнивать напрямую с synthetic результатами. Наблюдаемый
скачок распределения класса является свойством организации файла и может
вызывать detector alarms, а не обязательно отражает реальный concept drift.

### Результаты real-data diagnostic sweep

| Budget | Strategy | Variant | PR-AUC | F1 | Recall@budget | Labels | ADWIN alarms |
|---:|---|---|---:|---:|---:|---:|---:|
| 1% | random | adwin_al | 0.9987 | 0.9751 | 0.0100 | 5 486 | 12 |
| 1% | uncertainty | adwin_al | 0.9688 | 0.9142 | 0.0105 | 5 486 | 16 |
| 1% | rare-aware | adwin_al | 0.9505 | 0.7094 | 0.0113 | 5 486 | 19 |
| 5% | random | adwin_al | 0.9845 | 0.9364 | 0.0500 | 27 431 | 12 |
| 5% | uncertainty | adwin_al | 0.9573 | 0.9124 | 0.0517 | 27 431 | 11 |
| 5% | rare-aware | adwin_al | 0.9687 | 0.9128 | 0.0520 | 27 431 | 12 |
| 10% | random | adwin_al | 0.9972 | 0.9532 | 0.1000 | 54 863 | 15 |
| 10% | uncertainty | adwin_al | 0.9990 | 0.9837 | 0.1026 | 54 863 | 11 |
| 10% | rare-aware | adwin_al | 0.9991 | 0.9729 | 0.1027 | 54 863 | 12 |

Baseline на всех трёх бюджетах имеет одинаковые показатели:
PR-AUC `0.9741`, F1 `0.8676`, поскольку budget не используется без адаптации.
В real-data запуске `adwin_al` повысил средний PR-AUC до `0.9935` для random,
но это нельзя считать доказательством H2 из-за confounded order по `id`.

На данном CSV H3/H4 не воспроизводятся как общие закономерности: при 1% и 5%
rare-aware хуже random по PR-AUC, а при 10% все adaptive стратегии дают почти
идеальный PR-AUC. Это согласуется с диагностикой target ordering, а не с
надёжным выводом о качестве active learning.

Графики real-data запуска:

- [observed_quality_budget.png](../results/creditcard_2023/observed_quality_budget.png)
- [temporal_quality_budget_5pct.png](../results/creditcard_2023/temporal_quality_budget_5pct.png)

Артефакты:

- [sweep_metrics.csv](../results/creditcard_2023/sweep_metrics.csv)
- [sweep_batch_metrics.csv](../results/creditcard_2023/sweep_batch_metrics.csv)
- [paired_wilcoxon.csv](../results/creditcard_2023/paired_wilcoxon.csv)

### Вывод по real-data запуску

Код успешно работает на этом диагностическом CSV, сохраняет порядок строк и
выполняет prequential evaluation. Однако `creditcard_2023.csv` не используется
как основной научный датасет из-за target ordering и fraud rate 50%.
Основным real-data датасетом ниже служит Bank Account Fraud.

## 10. Датасет Bank Account Fraud

Использован датасет `Bank_Account_Fraud_(NeurIPS_2022).csv` из Kaggle
(`sgpjesus/bank-account-fraud-dataset-neurips-2022`). Для chronological
ordering применён столбец `month`, для целевой переменной — `fraud_bool`.
Датасет содержит 1 000 000 строк, fraud rate — `1.1029%`; значения `month`
идут в возрастающем порядке от 0 до 7.

Экспериментальная конфигурация: [real_bank_account_fraud.yaml](../configs/real_bank_account_fraud.yaml).
Числовые пропуски заполняются медианами, рассчитанными на warm-up; категориальные
признаки кодируются по категориям warm-up, а неизвестные последующие категории
получают отдельное значение. После сортировки `month` исключается из признаков.

### Fraud rate по месяцам

| Month | Samples | Frauds | Fraud rate |
|---:|---:|---:|---:|
| 0 | 132 440 | 1 500 | 1.1326% |
| 1 | 127 620 | 1 198 | 0.9387% |
| 2 | 136 979 | 1 198 | 0.8746% |
| 3 | 150 936 | 1 392 | 0.9222% |
| 4 | 127 691 | 1 452 | 1.1371% |
| 5 | 119 323 | 1 411 | 1.1825% |
| 6 | 108 168 | 1 450 | 1.3405% |
| 7 | 96 843 | 1 428 | 1.4746% |

Изменение fraud rate от `0.8746%` до `1.4746%` указывает на временную
неоднородность доли положительного класса. Датасет не содержит размеченных
точек sudden или gradual drift, поэтому наблюдаемое изменение не позволяет
оценить detection delay или подтвердить тип дрейфа.

## 11. Результаты Bank Account Fraud

Результаты агрегированы по пяти seeds: `42`, `123`, `2026`, `31415`, `271828`.
Экспериментальная матрица включает три бюджета, три стратегии, три варианта и
пять seeds:

```text
1 observed temporal stream × 3 budgets × 3 strategies × 3 variants × 5 seeds
= 135 runs
```

Для агрегатов дополнительно рассчитаны непараметрические bootstrap 95%
доверительные интервалы (`5000` resamples). Это интервалы неопределённости
среднего по пяти seed, а не гарантия обобщения на другие датасеты.

### Обновлённые средние `adwin_al`

| Budget | Strategy | PR-AUC | F1 | Recall@budget | ADWIN alarms |
|---:|---|---:|---:|---:|---:|
| 1% | random | 0.03364 | 0.08057 | 0.01001 | 15.0 |
| 1% | uncertainty | 0.03676 | 0.08826 | 0.04596 | 17.0 |
| 1% | rare-aware | 0.04387 | 0.09810 | 0.10052 | 17.0 |
| 5% | random | 0.05148 | 0.10081 | 0.05019 | 15.8 |
| 5% | uncertainty | 0.05664 | 0.11673 | 0.20382 | 16.6 |
| 5% | rare-aware | 0.06777 | 0.14000 | 0.36856 | 16.8 |
| 10% | random | 0.06239 | 0.10182 | 0.09904 | 16.8 |
| 10% | uncertainty | 0.07088 | 0.12678 | 0.34548 | 16.6 |
| 10% | rare-aware | 0.08223 | 0.15264 | 0.55091 | 16.8 |

Baseline и `adwin` в основной матрице совпадают: оба не получают меток после
warm-up:

```text
baseline/adwin PR-AUC: 0.11026 ± 0.00142
95% bootstrap CI:      [0.10913, 0.11139]
```

Для самой сильной рабочей конфигурации — rare-aware с бюджетом 10%:

```text
PR-AUC:          0.08223
Recall@budget:   0.55091
```

Для rare-aware с бюджетом 5% bootstrap-интервал PR-AUC составил
`[0.06653, 0.06901]`, интервал recall — `[0.36169, 0.37518]`. Полная таблица
доступна в [bootstrap_ci.csv](../results/bank_account_fraud/bootstrap_ci.csv).

### Оценка по месяцам

Метрики батчей сопоставлены с доминирующим наблюдённым `month` каждого
хронологического батча. При бюджете 5% и `adwin_al` rare-aware дал следующие
средние batch PR-AUC по месяцам:

| Month | Random | Uncertainty | Rare-aware |
|---:|---:|---:|---:|
| 0 | 0.11346 | 0.11346 | 0.11346 |
| 1 | 0.03262 | 0.02465 | 0.07108 |
| 2 | 0.04570 | 0.05406 | 0.06681 |
| 3 | 0.05631 | 0.06597 | 0.08645 |
| 4 | 0.06894 | 0.08805 | 0.10613 |
| 5 | 0.07683 | 0.07721 | 0.10704 |
| 6 | 0.07036 | 0.08063 | 0.09964 |
| 7 | 0.08806 | 0.10655 | 0.14158 |

Таблица описательная: батчи могут пересекать границы соседних месяцев, поэтому
она не заменяет построчную оценку по месячным партициям. Полная
сгенерированная таблица —
[monthly_metrics.csv](../results/bank_account_fraud/monthly_metrics.csv).

### Абляция категориальных признаков

После общего сравнения проверялся вклад категориальных признаков. Для этого
выполнен согласованный прогон только с числовыми признаками, rare-aware,
бюджетом 5% и теми же пятью seeds:

[real_bank_account_fraud_numeric_only.yaml](../configs/real_bank_account_fraud_numeric_only.yaml)

| Features | Variant | PR-AUC | F1 | Recall@budget |
|---|---|---:|---:|---:|
| Numeric + categorical | baseline | 0.11026 | 0.07419 | 0.00000 |
| Numeric + categorical | adwin_al | 0.06777 | 0.14000 | 0.36856 |
| Numeric only | baseline | 0.08981 | 0.06602 | 0.00000 |
| Numeric only | adwin_al | 0.05429 | 0.11583 | 0.31083 |

В этом согласованном сценарии категориальные признаки улучшили и baseline
PR-AUC, и адаптивный recall. Значит, one-hot preprocessing вносит измеримый
вклад, и улучшение нельзя приписывать только active learning.

### Обновлённый статус гипотез

- **H1:** на real data не проверяется как sudden vs gradual, но временная
  неоднородность подтверждена таблицей fraud rate по месяцам.
- **H2:** частично подтверждена: `adwin_al` лучше baseline по F1 и recall, но
  хуже по overall PR-AUC.
- **H3:** частично подтверждена: uncertainty лучше random по recall и PR-AUC
  на всех трёх бюджетах, но разница не достигла надёжной статистической
  значимости при пяти seed.
- **H4:** наиболее устойчивый результат real-data эксперимента: rare-aware
  превосходит uncertainty по PR-AUC и recall при всех бюджетах.
- **H5:** не подтверждена: в данном потоке преимущество rare-aware по recall
  увеличивается с budget.

При пяти paired seed Wilcoxon comparisons всё ещё не дают `p < 0.05`. Это
ожидаемо для малого числа независимых повторов и не должно интерпретироваться
как доказательство отсутствия эффекта.

### Финальные артефакты

- [bootstrap_ci.csv](../results/bank_account_fraud/bootstrap_ci.csv)
- [monthly_metrics.csv](../results/bank_account_fraud/monthly_metrics.csv)
- [numeric-only sweep_metrics.csv](../results/bank_account_fraud_numeric_only/sweep_metrics.csv)
- [numeric-only bootstrap_ci.csv](../results/bank_account_fraud_numeric_only/bootstrap_ci.csv)
- [final observed_quality_budget.png](../results/bank_account_fraud/observed_quality_budget.png)
- [final temporal_quality_budget_5pct.png](../results/bank_account_fraud/temporal_quality_budget_5pct.png)

## 12. IEEE-CIS Fraud Detection: pilot benchmark

После BAF проведён отдельный пилот на IEEE-CIS. В этом наборе больше
признаков, а fraud rate составляет около 3.5%; результаты пилота не входят
в основную матрицу v2.

### Данные и preprocessing

Использовался только
`data/ieee-cis-fraud/train_transaction.csv`:

- 590 540 транзакций;
- 20 663 fraud;
- fraud rate: **3.4990%**;
- `TransactionDT` монотонен и используется только для chronological ordering;
- `TransactionID` удалён как идентификатор;
- категориальные признаки в pilot отключены;
- пропуски заменяются train-only статистиками;
- числовые признаки стандартизируются по mean/std, рассчитанным только на
  warm-up window;
- строки не перемешиваются.

Ключевая временная неоднородность уже видна в квартилях `TransactionDT`:

| Time quartile | Rows | Fraud | Fraud rate |
|---|---:|---:|---:|
| Q1 | 147 635 | 3 888 | 2.6335% |
| Q2 | 147 635 | 6 006 | 4.0681% |
| Q3 | 147 635 | 5 669 | 3.8399% |
| Q4 | 147 635 | 5 100 | 3.4545% |

Это является observed temporal heterogeneity, но не размеченной ground-truth
точкой concept drift.

### Pilot design

Полный 81-run sweep оказался слишком дорогим для текущей реализации на
Windows: исходная Logistic Regression длительно оптимизировалась на
высокоразмерном потоке, а результаты сохранялись только после завершения
всего sweep. Для проверяемого pilot использована более быстрая
`SGDClassifier(loss="log_loss")` с той же class-weight и prequential
семантикой.

Матрица pilot:

```text
1 budget × 3 strategies × 3 variants × 1 seed = 9 runs
budget = 5%, seed = 42
```

Это pilot evidence, а не статистически подтверждённая многосемпловая оценка.

### Pilot results

| Strategy | Variant | PR-AUC | F1 | Recall@budget | Labels |
|---|---|---:|---:|---:|---:|
| random | baseline | 0.18824 | 0.16401 | 0.00000 | 0 |
| random | adwin | 0.18824 | 0.16401 | 0.00000 | 0 |
| random | adwin_al | 0.09019 | 0.14849 | 0.04784 | 24 527 |
| uncertainty | baseline | 0.18824 | 0.16401 | 0.00000 | 0 |
| uncertainty | adwin | 0.18824 | 0.16401 | 0.00000 | 0 |
| uncertainty | adwin_al | 0.06572 | 0.11627 | 0.04138 | 24 527 |
| rare-aware | baseline | 0.18824 | 0.16401 | 0.00000 | 0 |
| rare-aware | adwin | 0.18824 | 0.16401 | 0.00000 | 0 |
| rare-aware | adwin_al | 0.15362 | 0.23578 | 0.24180 | 24 527 |

На этом pilot rare-aware существенно превосходит uncertainty и random по
`F1` и `recall@budget`:

```text
rare-aware recall@budget: 0.24180
uncertainty recall@budget: 0.04138
random recall@budget:      0.04784
```

При этом baseline выше всех адаптивных вариантов по overall PR-AUC. Тот же
компромисс наблюдался на Bank Account Fraud: адресная разметка улучшает
обнаружение положительного класса и F1, но ухудшает глобальное качество
ранжирования.

ADWIN с `input_signal="score"` подал alarm на каждом батче после warm-up
(`10` alarms в каждом adaptive run). Поскольку IEEE-CIS не содержит
размеченных drift points, эти alarms нельзя интерпретировать как
подтверждённые false alarms или как корректно измеренную detection delay.

### Статус гипотез на IEEE-CIS pilot

- **H1:** строго не проверена: временная неоднородность наблюдается, но
  размеченных точек sudden/gradual drift нет.
- **H2:** частично подтверждена по F1 и recall, но не по PR-AUC.
- **H3:** на одном seed не подтверждена: uncertainty не превзошла random по
  recall или PR-AUC.
- **H4:** получила предварительную поддержку: rare-aware превзошла uncertainty
  по F1, recall и PR-AUC при бюджете 5%.
- **H5:** при одном бюджете не проверяется.

### Ограничения pilot

Результаты IEEE-CIS пока нельзя объединять с основными таблицами как
полноценную статистическую репликацию: использован один seed, один budget и
`SGDClassifier`, тогда как Bank Account Fraud sweep использовал другой
масштаб и другой estimator. Для окончательной публикационной версии следует
повторить IEEE-CIS pilot минимум на 5 seed и добавить ablation:

1. numeric-only против categorical encoding;
2. `isFraud`-independent preprocessing;
3. сравнение SGD с LightGBM на уменьшенном matched subset;
4. временные batch/quarter metrics;
5. effect size и bootstrap CI по seed.

Артефакты pilot:

- [real_ieee_cis_pilot.yaml](../configs/real_ieee_cis_pilot.yaml)
- [sweep_metrics.csv](../results/ieee_cis_pilot/sweep_metrics.csv)
- [sweep_batch_metrics.csv](../results/ieee_cis_pilot/sweep_batch_metrics.csv)
- [sweep_summary.csv](../results/ieee_cis_pilot/sweep_summary.csv)
- [best_configurations.csv](../results/ieee_cis_pilot/best_configurations.csv)

## 13. IEEE-CIS: сравнение моделей

Чтобы проверить, не является ли низкий PR-AUC следствием слишком простой
линейной модели, тот же pilot был повторён с
`HistGradientBoostingClassifier`. Сравнение использует одинаковые dataset,
budget (5%), seed (`42`) и 9-run matrix.

| Model | Variant | Strategy | PR-AUC | F1 | Recall@budget |
|---|---|---|---:|---:|---:|
| SGD | baseline | any | 0.18824 | 0.16401 | 0.00000 |
| HistGBDT | baseline | any | **0.45590** | **0.30108** | 0.00000 |
| SGD | adwin_al | random | 0.09019 | 0.14849 | 0.04784 |
| HistGBDT | adwin_al | random | **0.35904** | **0.35463** | 0.04784 |
| SGD | adwin_al | uncertainty | 0.06572 | 0.11627 | 0.04138 |
| HistGBDT | adwin_al | uncertainty | **0.28492** | **0.27828** | **0.12755** |
| SGD | adwin_al | rare-aware | 0.15362 | 0.23578 | 0.24180 |
| HistGBDT | adwin_al | rare-aware | **0.39575** | **0.37445** | **0.45531** |

Нелинейная модель повысила baseline PR-AUC с `0.18824` до `0.45590`, а
адаптивный rare-aware поднял recall с `0.24180` до `0.45531`. Поэтому низкий
результат SGD был в значительной степени связан с ограниченной
выразительностью линейной модели, а не только с дисбалансом.

При этом adaptive variant всё ещё уступает static baseline по overall PR-AUC:

```text
HistGBDT baseline PR-AUC:       0.45590
HistGBDT rare-aware PR-AUC:     0.39575
HistGBDT rare-aware F1:         0.37445
HistGBDT rare-aware recall:     0.45531
```

Это ещё раз показывает, что в данной постановке ranking quality и recall при
ограниченном бюджете оптимизируют разные operational objectives.

### Обновлённая интерпретация

- **H3:** в пилоте SGD не показал преимущества uncertainty над random по
  recall. В запуске HistGBDT recall выше (`0.12755` против `0.04784`), но
  одного seed недостаточно для статистического вывода.
- **H4:** получил более сильную предварительную поддержку: rare-aware
  превзошла uncertainty по PR-AUC (`0.39575` против `0.28492`), F1
  (`0.37445` против `0.27828`) и recall (`0.45531` против `0.12755`).
- **H2:** остаётся частично подтверждённой: адаптивный rare-aware улучшает F1
  и recall относительно baseline, но не overall PR-AUC.

Это сравнение основано на одном seed и одном budget. Для финального вывода
нужно повторить HistGBDT как минимум на пяти seed.

Артефакты HistGBDT pilot:

- [sweep_config.yaml](../results/ieee_cis_pilot_gbdt/sweep_config.yaml)
- [sweep_metrics.csv](../results/ieee_cis_pilot_gbdt/sweep_metrics.csv)
- [sweep_batch_metrics.csv](../results/ieee_cis_pilot_gbdt/sweep_batch_metrics.csv)
- [sweep_summary.csv](../results/ieee_cis_pilot_gbdt/sweep_summary.csv)

## 14. Разведочные эксперименты с XGBoost и LightGBM

В отдельном XGBoost pilot проверялись prior-only признаки по `card1` и
`addr1`:

- число предыдущих транзакций сущности;
- средняя сумма предыдущих транзакций сущности.

Для каждой транзакции вычислялись число предыдущих операций и средняя сумма
для сущности; в агрегаты включались только записи с индексами меньше текущего.
Эти результаты не включены в количественное сравнение моделей: пилоты
использовали разные наборы признаков и не образуют matched ablation.

LightGBM завершался нативной ошибкой `access violation` при установке labels,
поэтому сравнимых метрик для этой модели нет.

## 15. IEEE-CIS: matched сравнение HistGBDT и XGBoost

Предыдущие пилотные конфигурации отличались набором признаков и способом
выбора порога, поэтому напрямую сравнивать их модели нельзя. В следующем
эксперименте использованы одинаковые полные числовые признаки,
предобработка без категориального кодирования и масштабирования, balanced
sample weights, threshold с warm-up validation, batch size 50 000 и seeds
`42`, `123`, `2026`. Behavioral features отключены для обеих моделей.
Fraud rate потока — `3.499%`.

Каждая модель выполнила 27 запусков: три стратегии × три варианта × три seed.
Все 54 запуска завершились успешно. Таблица показывает mean ± std по трём
paired seeds.

| Variant / strategy | HistGBDT PR-AUC | XGBoost PR-AUC | HistGBDT recall@5% | XGBoost recall@5% |
|---|---:|---:|---:|---:|
| baseline | 0.45998 ± 0.00359 | 0.44963 ± 0.00114 | 0 | 0 |
| adwin_al / random | 0.36037 ± 0.00988 | 0.35463 ± 0.01093 | 0.05049 ± 0.00250 | 0.05049 ± 0.00250 |
| adwin_al / uncertainty | 0.29411 ± 0.00931 | 0.28667 ± 0.00935 | 0.13057 ± 0.00278 | 0.12087 ± 0.00480 |
| adwin_al / rare-aware | 0.36263 ± 0.05664 | 0.37436 ± 0.02237 | 0.43918 ± 0.02214 | 0.44131 ± 0.01436 |

На baseline HistGBDT имеет больший средний PR-AUC на `0.01035`, при этом
различие незначимо по paired Wilcoxon (`p=0.25`, `n=3`). В adaptive
rare-aware варианте XGBoost имеет немного больший recall@5%. При трёх seed тест
имеет низкую мощность, поэтому это пилотная оценка, а не подтверждение
превосходства одной модели.

### Подбор гиперпараметров и проверка на отложенной части потока

Кандидаты сравнивались только на первом 100 000-строчном warm-up окне:
первые 50 000 строк использовались для обучения, следующие 50 000 — для
validation. Preprocessing fit выполнялся на train-части; post-warm-up данные
не участвовали в выборе параметров. Выбор делался по validation PR-AUC.

| Model | Parameters | Validation PR-AUC | Validation F1 |
|---|---|---:|---:|
| HistGBDT | `max_iter=150`, `max_leaf_nodes=31` | **0.49408** | 0.49694 |
| HistGBDT | `max_iter=100`, `max_leaf_nodes=31` | 0.48793 | 0.49157 |
| HistGBDT | `max_iter=100`, `max_leaf_nodes=63` | 0.48078 | 0.49729 |
| XGBoost | `n_estimators=200`, `max_depth=4` | **0.47459** | 0.48285 |
| XGBoost | `n_estimators=200`, `max_depth=6` | 0.46422 | 0.47792 |
| XGBoost | `n_estimators=100`, `max_depth=6` | 0.45352 | 0.45513 |

Победившие настройки затем проверены на post-warm-up потоке для трёх seed:

| Model | Parameters | Post-warm-up PR-AUC |
|---|---|---:|
| HistGBDT | `max_iter=150`, `max_leaf_nodes=31` | **0.46208 ± 0.00091** |
| XGBoost | `n_estimators=200`, `max_depth=4` | 0.45054 ± 0.00115 |

Подбор немного повысил baseline PR-AUC относительно default matched
конфигурации для обеих моделей, но при трёх seed эффект незначим. Параметры
подбирались по validation seed `42`, поэтому независимая проверка на большем
числе seed и периоде остаётся необходимой.

Для воспроизведения подбора:

```powershell
python scripts/tune_ieee_models.py `
  --config configs/real_ieee_cis_pilot_gbdt.yaml `
  --output results/ieee_model_tuning_validation.csv `
  --seed 42

python -m afd.run --config configs/real_ieee_cis_pilot_gbdt.yaml --sweep
python -m afd.run --config configs/real_ieee_cis_pilot_xgb.yaml --sweep
python -m afd.run --config configs/real_ieee_cis_tuned_gbdt.yaml --sweep
python -m afd.run --config configs/real_ieee_cis_tuned_xgb.yaml --sweep
```

Артефакты matched-сравнения и tuned baseline:

- [HistGBDT matched metrics](../results/ieee_cis_pilot_gbdt_matched_3seed/sweep_metrics.csv)
- [XGBoost matched metrics](../results/ieee_cis_pilot_xgb_matched_3seed/sweep_metrics.csv)
- [Warm-up tuning metrics](../results/ieee_model_tuning_validation.csv)
- [Tuned HistGBDT metrics](../results/ieee_cis_tuned_hist_gbdt_3seed/sweep_metrics.csv)
- [Tuned XGBoost metrics](../results/ieee_cis_tuned_xgboost_3seed/sweep_metrics.csv)

### LightGBM

Повторный isolated baseline запуск на numeric subset завершился ошибкой native
библиотеки во время установки labels: `OSError: exception: access violation
reading 0x0000000000000000` внутри `LGBM_DatasetSetField`. Метрики LightGBM не
получены и модель не включена в сравнение; результат не интерпретируется как
качество алгоритма.

## 16. Synthetic robustness check: HistGBDT

Чтобы проверить, зависят ли выводы synthetic эксперимента от модели, выполнена
та же факторная матрица с HistGradientBoosting:

```text
2 drift types × 3 budgets × 3 strategies × 3 variants × 10 seeds
= 540 runs
```

Все 540 запусков завершились успешно. Поток, seeds, batch size, warm-up,
бюджеты, стратегии и варианты совпадают с Logistic-экспериментом. HistGBDT
использовал `class_weight=balanced`, `max_iter=100`, `learning_rate=0.05` и
`max_leaf_nodes=31`. Конфигурация:
[report_experiment_10seed_histgbdt.yaml](../configs/report_experiment_10seed_histgbdt.yaml).

### Phase-aligned baseline и H1

На HistGBDT baseline также резко деградирует в установившейся фазе. Среднее
падение составляет `0.1776` для обоих типов дрейфа; paired сравнение падений
по десяти seeds не выявило различия: sudden минус gradual `-0.00012`,
bootstrap 95% CI `[-0.00073, 0.00044]`, Wilcoxon `p=0.8457`. Вместе с
Logistic результатом это поддерживает вывод, что baseline теряет качество,
но не подтверждает более сильное воздействие sudden drift. Числа фаз,
detector/recovery и H5-тренда ниже рассчитаны
[analyze_paired_models.py](../scripts/analyze_paired_models.py) и сохранены в
[baseline_phase_aligned.csv](../results/practice_report_10seed_histgbdt/baseline_phase_aligned.csv),
[detector_recovery.csv](../results/practice_report_10seed_histgbdt/detector_recovery.csv) и
[budget_trend.csv](../results/practice_report_10seed_histgbdt/budget_trend.csv).

### Адаптация, recovery и detector

| Drift | Δ PR-AUC: adwin_al − baseline (95% CI) | Holm p | Δ recall@budget (95% CI) | Holm p |
|---|---:|---:|---:|---:|
| Sudden | +0.0031 `[-0.0007, 0.0066]` | 0.3203 | +0.0893 `[0.0850, 0.0933]` | 0.0078 |
| Gradual | +0.0003 `[-0.0036, 0.0040]` | 0.8457 | +0.0895 `[0.0821, 0.0961]` | 0.0078 |

Разницы усреднены по budget/strategy на каждом seed; тесты парные по seed.
Bootstrap CI рассчитаны по десяти seed, Holm-коррекция применена к четырём
проверкам `adwin_al` против baseline; это отдельное семейство от 12
межмодельных сравнений ниже. Для HistGBDT evidence поддерживает рост
recall, но не рост overall PR-AUC. Средний budget на один запуск не является
постоянным в этой агрегации; фактические бюджеты — 100, 500 и 1 000 labels.

| Drift | ADWIN detection | Delay, batches* | Mean false alarms | Recovery к 95% pre-drift PR-AUC |
|---|---:|---:|---:|---:|
| Sudden | 38/90 | 2.66 | 3.92 | 34/90; mean 4.91 |
| Gradual | 39/90 | 3.90 | 3.71 | 36/90; mean 5.25 |

`*` Delay усреднён только по запускам, в которых зафиксирована detection;
он отсчитывается от известной ground-truth точки drift. Recovery также
усреднён только среди достигших порога запусков. Эти условные средние не
означают, что detector или recovery успешны во всех runs.

### Парное сравнение моделей

HistGBDT сравнивался с Logistic по совпадающим drift/budget/strategy/variant и
seed. Для каждой комбинации сначала усреднялись настройки на seed, затем
сравнивались десять paired seeds. В таблице приведён результат `adwin_al`;
Holm-коррекция выполнена по 12 сравнениям (2 metrics × 2 drift types × 3
variants). Средние разницы и bootstrap 95% CI (5000 resamples, seed 2026)
рассчитаны скриптом
[analyze_paired_models.py](../scripts/analyze_paired_models.py).

| Drift | Δ PR-AUC: HistGBDT − Logistic (95% CI) | Holm p | Δ recall@budget (95% CI) | Holm p |
|---|---:|---:|---:|---:|
| Sudden | -0.0215 `[-0.0270, -0.0155]` | 0.0234 | -0.0181 `[-0.0336, -0.0018]` | 0.3711 |
| Gradual | -0.0202 `[-0.0248, -0.0150]` | 0.0234 | -0.0091 `[-0.0267, 0.0089]` | 1.0000 |

На этой synthetic-конфигурации HistGBDT не улучшил результат относительно
Logistic: в `adwin_al` его overall PR-AUC ниже после Holm-коррекции, а
различия recall после коррекции незначимы. Это сравнение двух конкретных
настроек на одном генераторе, а не общий рейтинг семейств моделей.

### Проверка H2–H5 на HistGBDT

- **H2 — частично поддержана:** при фиксированных бюджетах `adwin_al`
  увеличивает recall относительно baseline, но улучшение PR-AUC не подтверждено.
  Recovery достигается в 34–36 из 90 запусков для каждого drift type (38–40%),
  медиана по Kaplan-Meier — `4.9` и `5.3` батча. Сравнение не доказывает, что
  качество восстановлено с меньшим числом labels, чем у альтернативы: baseline
  labels не запрашивает, а адаптивные варианты сравниваются при заданных
  бюджетах.
- **H3 — частично поддержана только по recall при больших бюджетах:**
  uncertainty дала более высокий средний recall, чем random, во всех шести
  drift/budget сочетаниях; при 10% различие значимо после Holm-коррекции
  внутри 12 тестов H3 (`p_adj=0.0234` для каждого drift type). Общего
  преимущества по PR-AUC нет.
- **H4 — не подтверждена статистически:** rare-aware выше uncertainty по
  среднему recall при бюджетах 5% и 10%, но не при 1%; ни одно из 12
  сравнений PR-AUC/recall не остаётся значимым после Holm-коррекции.
- **H5 — опровергнута:** по среднему recall преимущество rare-aware над
  random растёт, а не уменьшается с бюджетом. Для sudden разницы составляют
  `0.0061`, `0.0217`, `0.1653` при 1%, 5%, 10%; для gradual — `0.0069`,
  `0.0244`, `0.1493`. Page's L внутри seed даёт `z=4.02`, `p=2.8e-5` для
  sudden и `z=3.80`, `p=7.2e-5` для gradual: тренд значим в противоположную
  H5 сторону.

Стратегические различия на HistGBDT не отменяют модельную зависимость
результатов: при небольших бюджетах преимущество rare-aware непоследовательно,
а рост recall не сопровождается устойчивым ростом PR-AUC.

Числа этого раздела получены на прежней конфигурации; HistGBDT перепроверен
на v2 в §20.7, сводный статус гипотез — в §20.11.

Артефакты и воспроизведение:

- [sweep_metrics.csv](../results/practice_report_10seed_histgbdt/sweep_metrics.csv)
- [sweep_batch_metrics.csv](../results/practice_report_10seed_histgbdt/sweep_batch_metrics.csv)
- [sweep_summary.csv](../results/practice_report_10seed_histgbdt/sweep_summary.csv)
- [paired_wilcoxon.csv](../results/practice_report_10seed_histgbdt/paired_wilcoxon.csv)
- [model_comparison_paired.csv](../results/practice_report_10seed_histgbdt/model_comparison_paired.csv)
- [adaptation_holm.csv](../results/practice_report_10seed_histgbdt/adaptation_holm.csv)
- [strategy_holm.csv](../results/practice_report_10seed_histgbdt/strategy_holm.csv)
- [baseline_phase_aligned.csv](../results/practice_report_10seed_histgbdt/baseline_phase_aligned.csv)
- [detector_recovery.csv](../results/practice_report_10seed_histgbdt/detector_recovery.csv)
- [budget_trend.csv](../results/practice_report_10seed_histgbdt/budget_trend.csv)
- [budget_trend_test_histgbdt.csv](../results/practice_report_10seed_histgbdt/budget_trend_test_histgbdt.csv)
- [budget_trend_test_logistic.csv](../results/practice_report_10seed_histgbdt/budget_trend_test_logistic.csv)
- [sudden_quality_budget.png](../results/practice_report_10seed_histgbdt/sudden_quality_budget.png)
- [gradual_quality_budget.png](../results/practice_report_10seed_histgbdt/gradual_quality_budget.png)
- [temporal_quality_budget_5pct.png](../results/practice_report_10seed_histgbdt/temporal_quality_budget_5pct.png)

```powershell
.\.venv\Scripts\python.exe -m afd.run `
  --config configs\report_experiment_10seed_histgbdt.yaml --sweep

.\.venv\Scripts\python.exe scripts\analyze_sweep.py `
  --results results\practice_report_10seed_histgbdt

.\.venv\Scripts\python.exe scripts\plot_sweep_report.py `
  --results results\practice_report_10seed_histgbdt

.\.venv\Scripts\python.exe scripts\analyze_paired_models.py `
  --logistic results\practice_report_10seed `
  --histgbdt results\practice_report_10seed_histgbdt
```

## 17. Сравнение методов взвешивания классов

Отдельно проверялось влияние весов классов. Дизайн: синтетический поток,
Logistic Regression, вариант `adwin_al`, стратегия rare-aware, бюджет 5%,
seeds `42`, `123`, `2026`, оба типа дрейфа. Сравниваются
три схемы: `none` (без весов), `balanced` (вес обратно частоте класса) и
`manual` (cost-sensitive, `cost_fp=1`, `cost_fn=10`). Всего 18 запусков, все
успешны.

| Drift | class_weight | PR-AUC | F1 | Recall@budget |
|---|---|---:|---:|---:|
| gradual | none | 0.0410 ± 0.0168 | 0.0631 ± 0.0389 | 0.1493 ± 0.0416 |
| gradual | balanced | 0.0482 ± 0.0250 | 0.0607 ± 0.0312 | 0.1473 ± 0.0482 |
| gradual | manual | 0.0469 ± 0.0207 | 0.0521 ± 0.0301 | 0.1448 ± 0.0379 |
| sudden | none | 0.0384 ± 0.0151 | 0.0599 ± 0.0358 | 0.1268 ± 0.0354 |
| sudden | balanced | 0.0443 ± 0.0216 | 0.0565 ± 0.0268 | 0.1269 ± 0.0399 |
| sudden | manual | 0.0444 ± 0.0194 | 0.0494 ± 0.0271 | 0.1229 ± 0.0337 |

Парные разницы к `none` по seed (оба дрейфа вместе, `n=6`):

| class_weight | Δ PR-AUC | Δ F1 | Δ Recall@budget |
|---|---:|---:|---:|
| balanced | +0.00657 (рост в 4/6) | −0.00295 (4/6) | −0.00094 (2/6) |
| manual | +0.00599 (6/6) | −0.01079 (0/6) | −0.00420 (0/6) |

Выводы:

- Взвешивание классов повышает overall PR-AUC: `balanced` — в среднем на
  `+0.0066`, `manual` — на `+0.0060` и во всех шести парах.
- Recall при фиксированном бюджете не растёт: адресная разметка rare-aware уже
  отбирает редкий класс, поэтому веса не добавляют покрытия.
- `manual` с `cost_fn=10` стабильно ухудшает F1 (все 6 пар) и recall: сильный
  сдвиг в сторону positive повышает ranking, но ломает порог.
- `balanced` — безопасный дефолт; `manual` оправдан только если FN дороже FP и
  порог пересчитывается под стоимость.
- Разброс по seed (SD `0.015–0.025`) сопоставим с эффектом, `n=3` на тип
  дрейфа; статистическая значимость не проверялась, вывод предварительный.

Артефакты:

- [sweep_metrics.csv](../results/v2_imbalance_ablation/sweep_metrics.csv)
- [imbalance_summary.csv](../results/v2_imbalance_ablation/imbalance_summary.csv)
- [imbalance_deltas.csv](../results/v2_imbalance_ablation/imbalance_deltas.csv)
- [imbalance_ablation_v2.yaml](../configs/imbalance_ablation_v2.yaml)

```powershell
python -m afd.run --config configs/imbalance_ablation_v2.yaml --sweep --workers 4
python scripts/analyze_imbalance.py --results results/v2_imbalance_ablation
```

## 18. Сравнение ADWIN и Page-Hinkley

Следующий эксперимент сравнивает детекторы ADWIN и Page-Hinkley. Дизайн:
синтетический поток, бюджет 5%, стратегия rare-aware, вариант `al_only`
(пассивное обновление на последних 2500 метках каждый батч) против `adwin_al` и
`ph_al`, 5 seeds × 2 типа дрейфа × 2 модели = 60 запусков, все успешны. Оба
детектора работают на score-сигнале, `retrain_window=300` меток, cooldown
3 батча, warmup 10 батчей. Дрейф начинается на батче 12 из 24.

`retrain_window=300` выбран намеренно: при бюджете 5% за весь поток набирается
около 600 меток, поэтому окно 2500 из основной матрицы больше всех доступных
меток и drift-retrain совпадает с обычным обновлением. С окном 300 срабатывание
детектора действительно заменяет историю свежими данными.

Калибровка: `warmup=4` давал срабатывания на сходимости модели (батчи 5–8).
После `warmup=10` выбраны настройки, которые на seed 42 ловят дрейф и не
тревожатся до него: ADWIN `delta=0.05` вместо 0.002, Page-Hinkley
`threshold=5` вместо 20. На остальных seeds отдельные ранние срабатывания
остались и видны в среднем числе ложных тревог.

| Model | Drift | Variant | Alarm | Detected | Median delay | FA | PR-AUC | Recall@budget |
|---|---|---|---:|---:|---:|---:|---:|---:|
| LogReg | sudden | `al_only` | 0/5 | 0/5 | — | 0.0 | 0.0380 ± 0.0183 | 0.1196 |
| LogReg | sudden | `adwin_al` | 2/5 | 1/5 | 6.0 | 0.4 | 0.0380 ± 0.0183 | 0.1196 |
| LogReg | sudden | `ph_al` | 5/5 | 5/5 | 7.0 | 1.2 | 0.0380 ± 0.0189 | 0.1196 |
| LogReg | gradual | `al_only` | 0/5 | 0/5 | — | 0.0 | 0.0418 ± 0.0207 | 0.1407 |
| LogReg | gradual | `adwin_al` | 3/5 | 2/5 | 8.5 | 0.6 | 0.0418 ± 0.0207 | 0.1407 |
| LogReg | gradual | `ph_al` | 5/5 | 4/5 | 6.5 | 1.0 | 0.0419 ± 0.0213 | 0.1407 |
| HistGBDT | sudden | `al_only` | 0/5 | 0/5 | — | 0.0 | 0.0305 ± 0.0103 | 0.1198 |
| HistGBDT | sudden | `adwin_al` | 5/5 | 5/5 | 4.0 | 1.2 | 0.0360 ± 0.0183 | 0.1314 |
| HistGBDT | sudden | `ph_al` | 5/5 | 5/5 | 2.0 | 1.0 | 0.0349 ± 0.0172 | 0.1290 |
| HistGBDT | gradual | `al_only` | 0/5 | 0/5 | — | 0.0 | 0.0281 ± 0.0141 | 0.1014 |
| HistGBDT | gradual | `adwin_al` | 5/5 | 5/5 | 3.0 | 1.0 | 0.0281 ± 0.0140 | 0.1027 |
| HistGBDT | gradual | `ph_al` | 5/5 | 5/5 | 2.0 | 1.0 | 0.0282 ± 0.0140 | 0.1027 |

Alarm — доля runs, где детектор вообще сработал; Detected — доля runs, где
тревога пришла не раньше точки дрейфа. FA — среднее число тревог вне допуска
±1 батч от батча 12; повторные тревоги после дрейфа (батчи 16–23) тоже попадают
в FA, поэтому метрика завышена относительно «ложных до дрейфа».

Парные разницы к `al_only` по seed (обе модели и оба дрейфа, `n=20`):

| Variant | Δ PR-AUC | Δ Recall@budget |
|---|---:|---:|
| `adwin_al` | +0.00136 (рост в 5/20) | +0.00323 (4/20) |
| `ph_al` | +0.00116 (рост в 8/20) | +0.00263 (2/20) |

Выводы:

- На HistGBDT оба детектора находят дрейф во всех 10 runs. У sudden drift
  адаптация даёт `+0.0055` PR-AUC у ADWIN и `+0.0044` у Page-Hinkley, recall
  при бюджете растёт с `0.120` до `0.129–0.131`.
- На gradual drift выигрыша нет: пассивного обновления на скользящем окне
  хватает, чтобы следовать плавному сдвигу.
- На LogReg детекторы работают на грани чувствительности: подтверждённое
  срабатывание ADWIN — 3 из 10 runs (с учётом ранних тревог — 5 из 10),
  Page-Hinkley — 9 из 10, задержка 6–8 батчей. Downstream-метрики не меняются,
  модель обновляется реже и сглаженнее.
- Page-Hinkley стабильнее ловит дрейф (10/10 на HistGBDT, 9/10 на LogReg) и на
  HistGBDT срабатывает на 1–2 батча раньше ADWIN. На LogReg ADWIN тревожится
  редко, поэтому сравнение задержек там не показательно. Качество детекции
  сильнее зависит от порога, чем от семейства: при `threshold=20` PH не
  срабатывал вовсе, при `threshold=1` давал 12 ложных тревог за поток.
- Средний эффект на PR-AUC (`+0.0012…+0.0014`) меньше разброса по seed
  (`SD 0.010–0.021`), поэтому вывод о пользе детектора держится на HistGBDT и
  sudden drift, а не на общем среднем.

Артефакты:

- [sweep_metrics.csv](../results/v2_detector_comparison_logistic/sweep_metrics.csv)
- [sweep_metrics.csv](../results/v2_detector_comparison_histgbdt/sweep_metrics.csv)
- [detector_comparison_summary.csv](../results/v2_detector_comparison/detector_comparison_summary.csv)
- [detector_comparison_deltas.csv](../results/v2_detector_comparison/detector_comparison_deltas.csv)
- [detector_comparison_v2_logistic.yaml](../configs/detector_comparison_v2_logistic.yaml)
- [detector_comparison_v2_histgbdt.yaml](../configs/detector_comparison_v2_histgbdt.yaml)

```powershell
python -m afd.run --config configs/detector_comparison_v2_logistic.yaml --sweep --workers 4
python -m afd.run --config configs/detector_comparison_v2_histgbdt.yaml --sweep --workers 4
python scripts/analyze_detectors.py
```

## 19. Приоритетные улучшения

Числа §§3–16 получены на прежней конфигурации. Пункты ниже меняют дизайн
эксперимента, поэтому старые числа и новые режимы в одном отчёте не
смешиваются: результаты перезапуска собраны отдельно в §20, порядок прогона —
в [v2_design_and_runbook.md](v2_design_and_runbook.md).

### 19.1 Реализовано и перезапущено

| Улучшение | Где | Значение в v2-конфигах |
|---|---|---|
| AL без детектора | вариант `al_only` | контроль H2 с тем же бюджетом меток |
| Окно без детектора | вариант `recent_only` | окно 300, обновление каждым батчем |
| Второй детектор | `PageHinkleyDetector`, вариант `ph_al` | score signal, `threshold=5` |
| Калибровка детекторов для матрицы | `detector.delta`, `page_hinkley.threshold` | `0.05` и `5`, warmup 10 |
| Короткое окно drift-retrain | `detector.retrain_window` | 300 (было 2500) |
| Дедупликация baseline | `_sweep_cases` + репликация строк | −320 запусков в матрице |
| H2 и абляция окна по бюджетам | `--adaptation-by-budget` | семейства Holm на каждый бюджет, primary 10% |
| Поток для валидных false alarms | `dataset.n_samples`, `t0`, `width` | 20 000 строк, дрейф на батче 20 |
| Добор seeds для H3/H4 | `configs/strategy_extension_v2_histgbdt.yaml` | 30 запусков |
| BAF с validation threshold | `configs/real_bank_account_fraud_v2.yaml` | 35 запусков, окна 10 000 / 2 500 |
| Окно меток | `simulator.update_window_samples` | 2500: при бюджетах 1–10% не скользит, а накапливается |
| Допуск ложных тревог | `evaluation.false_alarm_tolerance_batches` | 1 батч |
| Recovery по rolling-кривой | `evaluation.recovery_metric` | `rolling` (среднее batch PR-AUC) |
| Recovery только после провала | `evaluation.recovery_definition` | `drop_registered`: reference — медиана, отсчёт от провала |
| Recovery с цензурированием | `scripts/analyze_paired_models.py` | `degraded_rate`, условный `recovery_rate`, медиана Kaplan-Meier |
| Постдрейфовые семейства H2–H4 | `--post-phase` | `H2_post`, `H3_post`, `H4_post` из batch-строк |
| Ложные тревоги до дрейфа | `false_alarm_count` + `retrigger_count` | повторные тревоги после дрейфа не считаются ложными |
| Гиперпараметры HistGBDT | `BaselineModel._build_model` | `n_estimators`/`learning_rate` реально передаются |
| Порог по прошлым данным | `evaluation.threshold_strategy` | `validation_f1` |
| F1-порог в error-сигнале детектора | `_update_detector` берёт `f1_threshold` | — |
| Контроль prior shift | `dataset.prevalence: constant` | 5 вариантов, 10 seeds, 260 запусков |
| Тест тренда H5 | `page_l_test` | Page's L по бюджетам, применён к §§3–16 и к v2 |
| Пилот перед матрицей | `configs/pilot_v2_histgbdt.yaml` | 54 запуска |
| Сравнение дисбаланса | `class_weights` + `scripts/analyze_imbalance.py` | выполнено, §17 |
| Сравнение детекторов | `scripts/analyze_detectors.py` | выполнено, §18 |
| Ленивый импорт LightGBM | `baseline.py` ловит `OSError` | — |
| Параллельный sweep | `--workers N` | 4 воркера: 3,5x, артефакты побайтово те же |

Команды перезапуска:

```powershell
python -m afd.run --config configs/pilot_v2_histgbdt.yaml --sweep --workers 4
python -m afd.run --config configs/report_experiment_v2_logistic.yaml --sweep --workers 4
python -m afd.run --config configs/report_experiment_v2_histgbdt.yaml --sweep --workers 4
python -m afd.run --config configs/prevalence_control_v2.yaml --sweep --workers 4
python -m afd.run --config configs/strategy_extension_v2_histgbdt.yaml --sweep --workers 4
python -m afd.run --config configs/real_bank_account_fraud_v2.yaml --sweep --workers 2
python scripts/analyze_sweep.py --results results/bank_account_fraud_v2
python -m afd.run --config configs/real_bank_account_fraud_v2_window_scale.yaml --sweep --workers 2
python scripts/analyze_sweep.py --results results/bank_account_fraud_v2_window_scale
python -m afd.run --config configs/imbalance_ablation_v2.yaml --sweep
python -m afd.run --config configs/detector_comparison_v2_logistic.yaml --sweep
python -m afd.run --config configs/detector_comparison_v2_histgbdt.yaml --sweep
python scripts/analyze_paired_models.py --logistic results/v2_practice_logistic --histgbdt results/v2_practice_histgbdt --output results/v2_practice_histgbdt --drift-batch 20 --drift-width-batches 4 --recovery-horizon 20 --adaptation-by-budget --post-phase --comparisons-by-budget --strategy-extension results/v2_strategy_extension_histgbdt
```

Основная матрица — 2 модели × 2 типа дрейфа × 3 бюджета × 3 стратегии ×
5 вариантов × 10 seeds = 1800 запусков, из них 320 — дубликаты baseline,
которые не пересчитываются: фактически 1480 запусков. Плюс 260 запусков
контроля prevalence, 54 пилота, 30 добора seeds и 35 на BAF.
`scripts/analyze_paired_models.py` сравнивает `al_only`, `recent_only`,
`adwin_al` и `ph_al`, разделяет H2 и абляцию окна и считает их отдельно по
бюджетам (при 1% окно 300 не заполняется, поэтому варианты совпадают по
построению), добавляет семейства по постдрейфовой фазе (основной endpoint),
считает recovery только после зарегистрированного провала и тест тренда H5;
семейства Holm зафиксированы в
[v2_design_and_runbook.md](v2_design_and_runbook.md).

### 19.2 Остаётся

1. **DDM и `detector_fixed`.** Page-Hinkley добавлен, DDM и вариант с
   детектором при фиксированном отборе меток — нет. Пороги для матрицы
   зафиксированы по §18 (`ADWIN delta=0.05`, PH `threshold=5`, warmup 10),
   но на других генераторах их придётся калибровать заново.
2. **Тест тренда для H5.** Page's L применён к §§3–16: на обеих моделях и обоих
   типах дрейфа преимущество значимо растёт с бюджетом, поэтому H5
   опровергнута. На v2-матрице результат тот же — §20.5, но там же показано,
   почему метрика теста смещена.
3. **Real-data пересчёт.** BAF прогнан на `real_bank_account_fraud_v2.yaml`
   с `threshold_strategy: validation_f1` (результат — §20.9). Окна пришлось
   пересматривать: см. §20.10. IEEE-CIS остаётся на прежнем дизайне: там мало
   повторов и нет точки дрейфа.
4. **Ограничения старых чисел.** Запоздавшее срабатывание в §6 и §16 всё ещё
   считается одновременно detection и false alarm, пока v2-матрица не заменена.
   Новый допуск `false_alarm_tolerance_batches` снимает ложную тревогу, но
   `detection_delay` по-прежнему отсчитывается от первой точки дрейфа — метрики
   остаются асимметричными.
5. **Пропуски обновлений на малом бюджете.** Если окно меток попадает на один
   класс, `BaselineModel.fit` пропускает обновление без счётчика. Для бюджета 1%
   это стоит отслеживать отдельной метрикой.
6. **Малый бюджет и окно 300.** При бюджете 1% доступно 180 меток — меньше
   окна 300, поэтому `al_only`, `recent_only`, `adwin_al` и `ph_al` дают одну
   и ту же модель, а тревоги меняют только счётчики. Поэтому H2 и абляция окна
   считаются отдельно по бюджетам, основная ячейка — 10%, по 1% вывод не
   делается; 240 запусков detector-вариантов при 1% остаются в матрице ради
   полного факторного плана.

## 20. Эксперименты v2: результаты

Матрица перезапущена на новой конфигурации из §19.1: 740 запусков на модель,
260 контроля prevalence, 54 пилота, 30 добора seeds и 35 на BAF. Прогон шёл
на четырёх воркерах: Logistic — 33 s, HistGBDT — 499 s, контроль — 176 s,
добор — 36 s, BAF — 111 s, разбор — 4 s. Пилот (54 запуска) выполнен отдельным
прогоном, его артефакты в репозиторий не входят. Числа ниже взяты из
`results/v2_practice_logistic`, `results/v2_practice_histgbdt`,
`results/v2_prevalence_control`, `results/bank_account_fraud_v2` и
`results/bank_account_fraud_v2_window_scale`; данные §§3–16 относятся
к прежней конфигурации.

### 20.1 H1: baseline теряет качество

На HistGBDT PR-AUC baseline до дрейфа равен `0.2411` (sd `0.0391`), после
дрейфа — `0.0184` (sd `0.0018`), падение `0.2227`; на Logistic — `0.3338` и
`0.0147`, падение `0.3192`. Разница между sudden и gradual статистически не
выявлена: `-0.00003` (`p=0.8457`) на HistGBDT и `-0.0002` (`p=0.2754`) на
Logistic. Это не доказывает равенства эффектов.

В основном потоке доля фрода меняется с `1.02%` до `2.11%`. В контроле с
постоянной долей HistGBDT baseline тоже существенно теряет качество: при
sudden PR-AUC снижается с `0.2411` до `0.0103`, падение — `0.2308`. Поэтому
объяснять падение только изменением доли фрода нельзя. Числа `-0.0077` и
`-0.0129` в §20.8 относятся к другому сравнению: overall PR-AUC двух потоков,
а не к падению между фазами.

### 20.2 H2: адаптация лучше baseline

Числа об адаптации, окне и стратегиях в §§20.2–20.5 относятся к HistGBDT;
в §20.6 приведены обе модели, их сравнение — в §20.7. На Logistic сравнения
дают `+0.0143` (`al_only`) и `+0.0155` (`adwin_al`) при sudden.

Основная ячейка — бюджет 10%; разницы усреднены по трём стратегиям отбора
меток на каждом seed, поэтому они не совпадают с числами отдельного режима
`random`. Все три варианта обгоняют baseline по overall PR-AUC; единственное
исключение — `ph_al` на gradual, где эффект того же знака, но после Holm
незначим:

| Дрейф | Вариант | overall | post-drift | CI overall | p_holm |
|---|---|---:|---:|---|---:|
| sudden | `al_only` | +0.0184 | +0.0462 | [0.0136, 0.0229] | 0.039 |
| sudden | `adwin_al` | +0.0259 | +0.0622 | [0.0185, 0.0337] | 0.039 |
| sudden | `ph_al` | +0.0208 | +0.0538 | [0.0163, 0.0251] | 0.039 |
| gradual | `al_only` | +0.0139 | +0.0387 | [0.0061, 0.0228] | 0.043 |
| gradual | `adwin_al` | +0.0182 | +0.0506 | [0.0100, 0.0261] | 0.043 |
| gradual | `ph_al` | +0.0153 | +0.0437 | [0.0074, 0.0240] | 0.088 |

Постдрейфовая фаза даёт вдвое-втрое больший эффект, чем overall: как и
ожидалось, преддрейфовые батчи разбавляют разницу. По recall_at_budget
картина та же: `+0.2127…+0.2416` на sudden и gradual при `p_holm=0.039`.

### 20.3 Абляция окна: выигрыш даёт окно, а не детектор

Относительно baseline адаптация выигрывает, но источник выигрыша другой:
узкое окно без детектора (`recent_only`) обгоняет и `al_only`, и оба варианта
с детектором:

| Сравнение (бюджет 10%) | overall | post-drift | p_holm |
|---|---:|---:|---:|
| `recent_only - al_only`, sudden | +0.0542 | +0.1116 | 0.023 |
| `recent_only - al_only`, gradual | +0.0580 | +0.1332 | 0.023 |
| `adwin_al - recent_only`, sudden | -0.0467 | -0.0956 | 0.023 |
| `adwin_al - recent_only`, gradual | -0.0537 | -0.1213 | 0.023 |
| `ph_al - recent_only`, sudden | -0.0518 | -0.1040 | 0.023 |
| `ph_al - recent_only`, gradual | -0.0566 | -0.1281 | 0.023 |

Сравнение самих детекторов с `al_only` незначимо: `adwin_al - al_only`
`+0.0075` (sudden) и `+0.0043` (gradual) при `p_holm` `0.19` и `1.0`,
`ph_al - al_only` — `+0.0024` и `+0.0014` при `p_holm=1.0`. Постдрейфовая
фаза того же вывода не меняет: `+0.016` и `+0.012` у ADWIN при `p_holm`
`0.26` и `0.97`.

Recovery согласуется с этим: при бюджете 10% доля восстановившихся прогонов
у `recent_only` — `0.80–1.00` (медиана 9–13 батчей), у `al_only` — `0.07–0.27`,
у `adwin_al` — `0.07–0.33`, у `ph_al` — `0.17–0.33`. Провал зарегистрирован
во всех прогонах (`degraded_rate = 1.0`), так что разница не в выживании, а в
скорости возврата качества.

В этих условиях короткое окно без детектора улучшило PR-AUC. Дополнительное
преимущество детектора поверх `al_only` статистически не обнаружено; это не
доказывает, что его эффект равен нулю при других настройках.

### 20.4 H3 и H4: стратегии отбора меток

H3 (`uncertainty` против `random`) на HistGBDT значима по `recall_at_budget` на
5% и 10% бюджетах: `+0.0866` (sudden) и `+0.1014` (gradual) при `p_holm=0.0215`, на 10%
— `+0.2254` и `+0.2155` при `p_holm` `2.3e-5` и `0.0215`. На 1% бюджете эффект
почти исчезает: `+0.0085` на sudden (`p_holm=0.068`) и `+0.0131` на gradual
(`p_holm=0.047`). По PR-AUC тот же H3 даёт ноль: `+0.0045` и `+0.0040` при
`p_holm=0.996`.

`recall_at_budget` — доля всех фродов в потоке, чьи метки запрошены в рамках
бюджета; это характеристика отбора, а не точность модели. Стратегия
`uncertainty` отбирает больше фродов, но статистически значимого улучшения
PR-AUC в указанном сравнении не обнаружено.

H4 (`rare_aware` против `uncertainty`) не подтверждается ни в одной ячейке:
PR-AUC `+0.0017` (sudden) и `+0.0038` (gradual), recall `-0.0093` и `+0.0137`,
все `p_holm=1.0`; в постдрейфовой фазе то же. Это совпадает со статусом §16
(«не подтверждена статистически»), но расходится с выводом по BAF в §11, где
rare-aware выглядел устойчиво лучше uncertainty. На v2-BAF ветки `uncertainty`
нет, поэтому там сравниваются только `rare_aware` и `random` (§20.9).

### 20.5 H5: тренд преимущества по бюджетам

Page's L на HistGBDT отвергает H5 в обратную сторону: преимущество
`rare_aware` над `random` по recall не сжимается с ростом бюджета, а растёт. Односторонний
`p` для убывания — `0.99999`, для роста — `1.1e-5` (sudden) и `4.0e-6`
(gradual) на HistGBDT, `1.7e-4` и `4.0e-4` на Logistic.

Читать это нужно с поправкой на механику метрики: `recall_at_budget` считает
купленных мошенников, поэтому растёт с бюджетом сам по себе, и тест на нём
смещён в сторону «роста». По PR-AUC статистически значимого преимущества
`rare_aware` над `random` также не установлено.
У варианта `adwin_al`, по которому считается и тест тренда,
разница равна `-0.0284` и `-0.0220` на 1%, `-0.0086` и `-0.0027` на 5%,
`+0.0039` и `+0.0078` на 10% (sudden и gradual). Это описательные средние,
а не отдельный тест тренда PR-AUC. По исходной метрике H5 наблюдался обратный
тренд; обобщать его на качество ранжирования нельзя.

### 20.6 Детектор: задержка, ложные тревоги, повторы

При бюджете 10% (30 прогонов на ячейку):

| Модель | Дрейф | Вариант | delay | false alarms | повторы |
|---|---|---|---:|---:|---:|
| Logistic | sudden | `adwin_al` | 3.19 | 0.47 | 1.43 |
| Logistic | sudden | `ph_al` | 1.77 | 2.57 | 9.30 |
| HistGBDT | sudden | `adwin_al` | 7.68 | 0.43 | 1.17 |
| HistGBDT | sudden | `ph_al` | 5.81 | 0.83 | 1.50 |

PH срабатывает раньше ADWIN в обоих случаях (`1.77` против `3.19` на
Logistic, `5.81` против `7.68` на HistGBDT), но платит за это повторами: на
Logistic он выдаёт `9.3` повторных тревоги за прогон против `1.43` у ADWIN.
Ложных тревог до дрейфа мало (`0.43–2.57` на прогон), потому что тревоги после
первого дрейфа теперь считаются повторами, а не ложными: у PH основная часть
сигналов уходит именно туда.

### 20.7 HistGBDT против Logistic

HistGBDT проигрывает по overall PR-AUC во всех ячейках: от `-0.0130`
(baseline, sudden) до `-0.0563` (`recent_only`, gradual). Значимо в шести
ячейках из десяти (`p_holm=0.039`), в остальных — на границе
(`0.055–0.098`). По recall разницы нет: `-0.0186…+0.0232`, все `p_holm`
больше `0.05`.

Для синтетического потока с 20 признаками и 1% фрода бустинг с
`max_iter=100` в проверенных настройках не дал преимущества над логистической
регрессией. Роль размера обучающего окна отдельно не проверялась.

### 20.8 Контроль prevalence

Контроль шёл при бюджете 5%. Если сравнить overall PR-AUC двух потоков,
разница «меняющаяся доля минус постоянная» для baseline составляет `-0.0077`
(sudden, `p_holm=0.039`) и `-0.0129` (gradual, `p_holm=0.039`). Это не
падение между фазами: в контроле оно тоже велико (§20.1). У `recent_only`
разница положительна: `+0.0191` на sudden (`p_holm=0.039`). У `al_only`,
`adwin_al` и `ph_al` статистически значимых различий не обнаружено
(`p_holm` от `0.37` до `1.0`), у `recent_only` на gradual эффект того же знака,
но незначим (`+0.0123`, `p_holm=0.30`).

### 20.9 BAF: внешняя проверка

Все адаптивные варианты проигрывают baseline, обученному на всех метках
начального окна:
`al_only` — `0.0712` (random) и `0.0780` (rare_aware), `adwin_al` — `0.0627` и
`0.0743`, `recent_only` — `0.0396` и `0.0600` против `0.1103` у baseline.
Разрыв `-0.032…-0.071` PR-AUC.

Внутри адаптивных вариантов `rare_aware` выигрывает у `random` во всех пяти
seeds: `+0.0068` (`al_only`), `+0.0116` (`adwin_al`), `+0.0204`
(`recent_only`), Wilcoxon `p=0.0625`. Для двустороннего точного теста при
пяти ненулевых парах это минимальное возможное `p`, поэтому на уровне 0.05
значимость недостижима. О величине истинного эффекта это не говорит.

Baseline обучается на всех метках начального окна и затем не обновляется;
адаптивные варианты дополнительно получают метки для 5% последующего потока.
Условия обучения различаются, поэтому сравнение само по себе не выделяет
влияние адаптации или стоимости разметки.

Окна в этом прогоне короткие: 10 000 меток из 45 000, то есть 4 приёма по 2 500
против 6–12 в синтетической матрице. Проверка чувствительности с окнами в
масштабе матрицы (`update_window_samples: 45000`, `retrain_window: 30000`,
35 запусков, все `status=success`) поднимает все адаптивные варианты:
`al_only` — `0.0903` (random) и `0.0877` (rare_aware), `adwin_al` — `0.0901` и
`0.0872`, `recent_only` — `0.0887` и `0.0860`. Разрыв с baseline
сокращается с `-0.032…-0.071` до `-0.020…-0.024` PR-AUC. В частности,
`recent_only` (`0.0396` при коротком окне) заметно зависит от масштаба окна.

Сравнение стратегий при широких окнах меняет знак: `rare_aware - random` по
PR-AUC равно `-0.0026…-0.0029` (`rare_aware` хуже в четырёх парах из пяти,
Wilcoxon `p=0.125`), хотя по recall редкая стратегия по-прежнему сильно
впереди (`0.452–0.455` против `0.0502`, `p=0.0625`). То есть на широких окнах
`rare_aware` захватывает больше fraud при отборе меток, а оценка разницы
PR-AUC меняет знак. Проверка окон проведена после основного прогона; пяти пар
недостаточно для надёжного вывода о превосходстве стратегии.

Средний PR-AUC `adwin_al` на широких окнах — `0.0901` против `0.0903` у
`al_only`. Это описательное сравнение на пяти seed, недостаточное для вывода
об отсутствии эффекта детектора.

### 20.10 Что остаётся

1. **Окна BAF.** В матрице окно 2 500 меток не срезает ничего: за 40 батчей
   набирается 1 000–2 000 меток. На BAF бюджет 45 000 меток, а окно 10 000
   оставляло четверть, и `recent_only` получал 4 приёма меток вместо 6–12 в
   матрице. Проверка с окном 45 000 и `retrain_window` 30 000 подняла
   адаптивные варианты до `0.086–0.090` и сократила разрыв с baseline до
   `-0.02` PR-AUC (§20.9). Причину остаточного разрыва отдельно не установили;
   проверка охватывает один датасет и 5 seeds.
2. **H4 зависит от постановки.** В синтетической матрице v2 статистически
   значимого преимущества `rare_aware` над `uncertainty` не обнаружено. На BAF
   v2 сравнивались `rare_aware` и `random`, поэтому H4 там напрямую не
   проверялась.
3. **H5 зависит от метрики.** `recall_at_budget` — число мошеннических меток,
   отобранных в рамках бюджета, поэтому его рост при увеличении бюджета
   ожидаем механически. По PR-AUC отдельный тест тренда не проводился.
4. **Детектор без выявленного выигрыша.** Значимого преимущества ADWIN и
   Page-Hinkley над `al_only` не обнаружено, а `recent_only` лучше в проверенных
   сравнениях. Следующий шаг —
   либо детектор поверх короткого окна, либо отказ от триггера в пользу
   обновления каждым батчем.
5. **BAF и реальные данные.** Один датасет, 5 seeds, окна из синтетики и
   некалиброванные детекторы: выводы по BAF остаются описательными.

### 20.11 Статус гипотез v2

Ячейка ниже — бюджет 10%, 10 seeds на модель, Holm по семействам внутри
бюджета. Для H3 и H4 добавлены seeds из `strategy_extension`: 20 на sudden и
10 на gradual. Статусы относятся к §§20.1–20.9 и не переписывают §§3–16.

| Гипотеза | Статус v2 | Числа |
|---|---|---|
| H1: дрейф ухудшает модель | частично подтверждена | PR-AUC `0.2411 → 0.0184`, падение `0.2227`; различия sudden и gradual не обнаружены: `-0.00003`, `p=0.8457` |
| H2: адаптация лучше baseline | подтверждена для `al_only` и `adwin_al`; у `ph_al` на gradual тот же знак, но `p_holm=0.088` | `al_only` `+0.0184` / `+0.0139`, `adwin_al` `+0.0259` / `+0.0182`, post-drift до `+0.0622`, `p_holm=0.039` |
| H2 как эффект детектора | не подтверждён | `recent_only - al_only` `+0.0542` / `+0.0580` при `p_holm=0.023`; преимущество детектора над `al_only` не выявлено (`p_holm` `0.19` и `1.0`) |
| H3: uncertainty лучше random | только по отбору меток | recall@budget `+0.0866` / `+0.1014` на 5%, `+0.2254` / `+0.2155` на 10%; PR-AUC `+0.0045` / `+0.0040` при `p_holm=0.996` |
| H4: rare_aware лучше uncertainty | не подтверждена | все `p_holm=1.0`; на BAF `rare_aware - random` по PR-AUC `-0.0026…-0.0029` при `p=0.125`, по recall `0.452–0.455` против `0.0502` |
| H5: преимущество сжимается с бюджетом | не подтверждена; по recall тренд обратный | `p_growing` `1.1e-5` / `4.0e-6` на HistGBDT и `1.7e-4` / `4.0e-4` на Logistic по recall@budget; тест тренда PR-AUC не проводился |

Относительно статусов §5 проверка H2 стала подробнее: непрерывное обучение на
коротком окне превосходит оба детекторных варианта, а дополнительное
преимущество ADWIN и Page-Hinkley над `al_only` не выявлено. Невыявленное
различие не доказывает отсутствия эффекта.

Для H3 и H4 статистически значимое улучшение качества ранжирования не
выявлено в указанных сравнениях. Вывод §11 о H4 относится к прежнему прогону
BAF: на широких окнах v2 сравнивали `rare_aware` с `random`, а не с
`uncertainty`, поэтому прямой повтор H4 там не проводился.

По `recall_at_budget` H5 не подтвердилась: наблюдался обратный тренд. При этом
метрика зависит от размера бюджета, а тренд PR-AUC отдельно не проверялся.

Разведочный анализ данных вынесен в [eda.md](eda.md) и воспроизводится
`scripts/eda_report.py`.

Окружение закреплено: `.python-version` — 3.12, CI на Python 3.11/3.12 с
`pytest` и `ruff`, инструкция по `libomp` — в README.
