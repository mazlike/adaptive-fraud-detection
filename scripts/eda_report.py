"""Собирает docs/eda.md: разведочный анализ данных практики.

Скрипт детерминирован: synthetic поток строится с фиксированным seed, остальные
датасеты читаются из ``data/``. Запуск:
``PYTHONPATH=src python scripts/eda_report.py``.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from afd.data import SyntheticStreamConfig, SyntheticStreamGenerator, fraud_rate

SYNTHETIC = {
    "n_samples": 20_000,
    "n_features": 20,
    "informative_features": 8,
    "fraud_rate": 0.01,
    "t0": 10_000,
    "width": 2_000,
    "seed": 7,
}


def _count(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _reflow(markdown: str, width: int = 80) -> str:
    """Переносит обычные абзацы, не трогая таблицы, списки и заголовки."""
    blocks = markdown.split("\n\n")
    out: list[str] = []
    for block in blocks:
        text = block.strip()
        if not text or text[0] in "|#-" or text.startswith("```"):
            out.append(block)
            continue
        out.append(textwrap.fill(" ".join(text.split()), width=width))
    return "\n\n".join(out)


def _table(headers: list[str], rows: list[list[str]], align: str | None = None) -> str:
    separator = align or "|" + "---|" * len(headers)
    lines = ["| " + " | ".join(headers) + " |", separator]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _synthetic_section() -> list[str]:
    config = SyntheticStreamConfig(drift_type="sudden", **SYNTHETIC)
    X, y, drift_points = SyntheticStreamGenerator(config).generate()
    pre = y[y.index < config.t0]
    post = y[y.index >= config.t0 + config.width]

    batches = len(y) // 500
    batch_fraud = [int(y.iloc[index * 500 : (index + 1) * 500].sum()) for index in range(batches)]

    shifted = []
    for column in X.columns:
        pre_values = X.loc[X.index < config.t0, column]
        post_values = X.loc[X.index >= config.t0 + config.width, column]
        std = float(pre_values.std()) or 1.0
        delta = float(post_values.mean() - pre_values.mean()) / std
        shifted.append((column, float(pre_values.mean()), float(post_values.mean()), delta))
    shifted.sort(key=lambda item: abs(item[3]), reverse=True)

    constant = SyntheticStreamConfig(drift_type="sudden", prevalence="constant", **SYNTHETIC)
    _, y_constant, _ = SyntheticStreamGenerator(constant).generate()
    constant_post = fraud_rate(y_constant[y_constant.index >= constant.t0 + constant.width])

    rows = [
        ["Всего транзакций", _count(len(y))],
        ["Fraud rate, весь поток", f"{fraud_rate(y):.4f}"],
        ["Fraud rate до дрейфа", f"{fraud_rate(pre):.4f}"],
        ["Fraud rate после дрейфа", f"{fraud_rate(post):.4f}"],
        ["Точек дрейфа", str(len(drift_points))],
        ["Батчей по 500", str(batches)],
        [
            "Fraud на батч: min / median / max",
            f"{min(batch_fraud)} / {int(np.median(batch_fraud))} / {max(batch_fraud)}",
        ],
        ["Батчей с < 5 fraud", f"{sum(value < 5 for value in batch_fraud)} из {batches}"],
        ["Fraud rate после дрейфа, prevalence=constant", f"{constant_post:.4f}"],
    ]
    shifted_rows = [
        [name, f"{pre_mean:.3f}", f"{post_mean:.3f}", f"{delta:+.2f}"]
        for name, pre_mean, post_mean, delta in shifted[:5]
    ]

    return [
        "## 1. Синтетический поток",
        "",
        f"Разобран один представительный поток: {_count(len(y))} транзакций, 20 признаков",
        f"(8 информативных), sudden drift в `t0={_count(config.t0)}`, ширина перехода {_count(config.width)}, seed 7.",
        "",
        _table(["Показатель", "Значение"], rows, "|---|---|"),
        "",
        f"Дрейф меняет и концепцию, и долю fraud: {100.0 * fraud_rate(pre):.2f}% до перехода "
        f"против {100.0 * fraud_rate(post):.2f}% после. Режим `prevalence=constant` удерживает "
        f"долю около целевой ({100.0 * constant_post:.2f}% после дрейфа) и используется как "
        f"контроль prior shift. Отклонение от 1% здесь — выборочный шум Bernoulli при "
        f"{_count(len(pre))} наблюдений в фазе.",
        "",
        "Маргинальные распределения признаков почти не сдвигаются: максимальное изменение "
        "среднего не превышает 0.03σ. Drift заложен в зависимость признаков от метки, а не в их "
        "одномерные распределения, поэтому детектор наблюдает ошибку или score модели, а не "
        "сырые признаки.",
        "",
        _table(
            ["Признак", "Среднее до", "Среднее после", "Δ/σ"],
            shifted_rows,
            "|---|---:|---:|---:|",
        ),
        "",
        "Батч из 500 транзакций при fraud rate 1% содержит единицы fraud. Это",
        "объясняет шум batch PR-AUC и решение оценивать recall при фиксированном",
        "бюджете разметки, а не только по батчам.",
        "",
    ]


def _bank_account_fraud_section(data_dir: Path) -> list[str]:
    path = data_dir / "Bank_Account_Fraud_(NeurIPS_2022).csv"
    if not path.exists():
        return ["## 2. Bank Account Fraud", "", f"Файл `{path}` не найден.", ""]

    frame = pd.read_csv(path)
    monthly = frame.groupby("month")["fraud_bool"].agg(["count", "mean"]).reset_index()
    month_rows = [
        [
            str(int(row.month)),
            _count(int(row["count"])),
            f"{100.0 * row['count'] / len(frame):.1f}%",
            f"{100.0 * row['mean']:.2f}%",
        ]
        for _, row in monthly.iterrows()
    ]

    total_missing = int(frame.isna().sum().sum())
    missing_lines: list[str] = []
    if total_missing:
        missing = frame.isna().mean().sort_values(ascending=False)
        missing = missing[missing > 0].head(5)
        missing_rows = [[name, f"{100.0 * share:.2f}%"] for name, share in missing.items()]
        missing_lines = [
            "Пропуски (топ-5 колонок):",
            "",
            _table(["Колонка", "Доля пропусков"], missing_rows, "|---|---:|"),
        ]
    else:
        missing_lines = ["Пропусков в датасете нет; отдельная обработка не нужна."]

    categorical = frame.loc[:, [col for col in frame.columns if not pd.api.types.is_numeric_dtype(frame[col])]]
    cardinality = categorical.nunique().sort_values(ascending=False).head(5)
    cardinality_rows = [[name, str(int(value))] for name, value in cardinality.items()]

    return [
        "## 2. Bank Account Fraud (NeurIPS 2022)",
        "",
        f"Файл: `data/{path.name}`. Строк — {_count(len(frame))}, колонок — {frame.shape[1]}.",
        f"Доля fraud — {100.0 * frame['fraud_bool'].mean():.2f}%.",
        "",
        "BAF — синтетический набор на основе анонимизированных банковских заявок.",
        "В нём есть временная ось `month` (0–7) и различия распределения по месяцам,",
        "но размеченных точек дрейфа нет.",
        "",
        _table(["Month", "Строк", "Доля потока", "Fraud rate"], month_rows, "|---:|---:|---:|---:|"),
        "",
        *missing_lines,
        "",
        "Категориальные признаки (топ-5 по числу значений):",
        "",
        _table(["Колонка", "Уникальных значений"], cardinality_rows, "|---|---:|"),
        "",
        "Вывод: дисбаланс около 1%, категориальные признаки требуют one-hot или",
        "target encoding по warm-up, а месячная неоднородность fraud rate делает",
        "месяц естественной границей для temporal-анализа.",
        "",
    ]


def _ieee_section(data_dir: Path) -> list[str]:
    path = data_dir / "ieee-cis-fraud" / "train_transaction.csv"
    if not path.exists():
        return ["## 3. IEEE-CIS Fraud Detection", "", f"Файл `{path}` не найден.", ""]

    columns = [
        "TransactionDT",
        "isFraud",
        "TransactionAmt",
        "ProductCD",
        "card1",
        "card2",
        "card4",
        "card6",
        "addr1",
        "P_emaildomain",
        "R_emaildomain",
        "dist1",
    ]
    columns = [name for name in columns if name in pd.read_csv(path, nrows=0).columns]
    null_counts = {name: 0 for name in columns}
    unique_sets: dict[str, set[str]] = {}
    rows = 0
    fraud = 0
    dt_min: int | None = None
    dt_max: int | None = None

    for chunk in pd.read_csv(path, usecols=columns, chunksize=50_000):
        rows += len(chunk)
        fraud += int(chunk["isFraud"].sum())
        null_counts = {name: null_counts[name] + int(chunk[name].isna().sum()) for name in columns}
        for name in ("ProductCD", "card4", "card6", "P_emaildomain"):
            if name in chunk.columns:
                values = chunk[name].dropna().astype(str).unique()
                unique_sets.setdefault(name, set()).update(values)
        dt_min = int(chunk["TransactionDT"].min()) if dt_min is None else min(dt_min, int(chunk["TransactionDT"].min()))
        dt_max = int(chunk["TransactionDT"].max()) if dt_max is None else max(dt_max, int(chunk["TransactionDT"].max()))

    assert dt_min is not None and dt_max is not None
    span_days = (dt_max - dt_min) / 86_400
    missing = sorted(
        ((name, count / rows) for name, count in null_counts.items()),
        key=lambda item: item[1],
        reverse=True,
    )[:5]
    missing_rows = [[name, f"{100.0 * share:.2f}%"] for name, share in missing]
    cardinality_rows = [
        [name, str(len(unique_sets.get(name, set())))] for name in ("ProductCD", "card4", "card6", "P_emaildomain")
    ]

    identity_path = data_dir / "ieee-cis-fraud" / "train_identity.csv"
    identity_rows = sum(
        len(chunk) for chunk in pd.read_csv(identity_path, usecols=["TransactionID"], chunksize=200_000)
    )

    return [
        "## 3. IEEE-CIS Fraud Detection",
        "",
        f"Файл: `data/{path.relative_to(data_dir)}`. Строк — {_count(rows)}, доля fraud — {100.0 * fraud / rows:.2f}%.",
        f"`TransactionDT` покрывает примерно {span_days:.1f} дней; `train_identity` — "
        f"{_count(identity_rows)} строк из {_count(rows)}.",
        "",
        "Пропуски по ключевым колонкам (топ-5):",
        "",
        _table(["Колонка", "Доля пропусков"], missing_rows, "|---|---:|"),
        "",
        "Кардинальность категориальных колонок:",
        "",
        _table(["Колонка", "Уникальных значений"], cardinality_rows, "|---|---:|"),
        "",
        "Вывод: поток длиной около полугода, сильный дисбаланс и высокая доля",
        "пропусков в identity-признаках. Для честной временной оценки нужны",
        "warm-up fit preprocessing и батчи по `TransactionDT`, без перемешивания.",
        "",
    ]


def _creditcard_section(data_dir: Path) -> list[str]:
    rows: list[list[str]] = []
    for name, time_column in (
        ("creditcard_fraud_detection.csv", "Time"),
        ("creditcard_2023.csv", None),
    ):
        path = data_dir / name
        if not path.exists():
            continue
        if time_column is None:
            frame = pd.read_csv(path, usecols=["Class"])
            rows.append([name, _count(len(frame)), f"{100.0 * frame['Class'].mean():.2f}%", "нет"])
            continue
        frame = pd.read_csv(path, usecols=[time_column, "Class"])
        days = float(frame[time_column].max()) / 86_400
        rows.append(
            [
                name,
                _count(len(frame)),
                f"{100.0 * frame['Class'].mean():.2f}%",
                f"{days:.1f} дн.",
            ]
        )

    return [
        "## 4. Credit Card datasets",
        "",
        _table(["Файл", "Строк", "Fraud rate", "Временной охват"], rows, "|---|---:|---:|---:|"),
        "",
        "`creditcard_2023` не содержит временной колонки, поэтому не подходит для "
        "prequential-оценки. Кроме того, он сбалансирован (50% fraud), то есть не "
        "воспроизводит реальный дисбаланс. `creditcard_fraud_detection` покрывает двое "
        "суток — слишком короткий горизонт для дрейфа и месячной динамики. Оба датасета "
        "остаются источником для sanity-check моделей, но не для основной матрицы.",
        "",
    ]


def _conclusions() -> list[str]:
    return [
        "## 5. Что это значит для дизайна эксперимента",
        "",
        "- Дисбаланс 0.2–3.5% и единицы fraud на батч: основная метрика — PR-AUC,",
        "  дополняющая recall при фиксированном бюджете разметки.",
        "- Бюджеты 1%, 5% и 10% покрывают режимы от «почти нет меток» до",
        "  сопоставимого с долей fraud объёма.",
        "- Батч 500 транзакций даёт 40 шагов на synthetic потоке; для real data",
        "  размер батча задаётся отдельно по времени.",
        "- В synthetic drift меняет и концепцию, и prevalence; контрольный поток",
        "  `prevalence=constant` отделяет prior shift от concept drift.",
        "- В BAF и IEEE-CIS нет размеченных точек дрейфа: detector alarms на этих",
        "  данных описываются как срабатывания, а не как истинные drift events.",
        "",
        "Воспроизведение: `PYTHONPATH=src python scripts/eda_report.py`.",
        "",
    ]


def build_report(data_dir: Path) -> str:
    lines = [
        "# Разведочный анализ данных",
        "",
        "Документ закрывает пункт плана практики «разведочный анализ данных»:",
        "состав потоков, дисбаланс классов, пропуски, категориальные признаки,",
        "поведение synthetic drift. Числа получены скриптом из этого репозитория.",
        "",
        "Синтетический поток соответствует основной конфигурации: 20 000 записей,",
        "дрейф после `t0=10000`, ширина перехода 2 000. Параметры и результаты —",
        "в [отчёте](practice_report.md).",
        "",
    ]
    lines += _synthetic_section()
    lines += _bank_account_fraud_section(data_dir)
    lines += _ieee_section(data_dir)
    lines += _creditcard_section(data_dir)
    lines += _conclusions()
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("docs/eda.md"))
    args = parser.parse_args()

    report = _reflow(build_report(args.data_dir))
    args.output.write_text(report, encoding="utf-8")
    print(f"saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
