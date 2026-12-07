"""Causal chronological feature preparation для real fraud streams."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class _EntityState:
    count: int = 0
    amount_sum: float = 0.0


@dataclass
class ChronologicalFeatureAdapter:
    """Fit fixed feature schema на warm-up и causal transform следующих batches."""

    time_column: str
    include_categorical: bool = True
    scale_numeric: bool = False
    behavioral_entities: list[str] | None = None
    amount_column: str = "TransactionAmt"
    _fitted: bool = field(default=False, init=False)
    _numeric_fill: dict[str, float] = field(default_factory=dict, init=False)
    _numeric_scale: dict[str, tuple[float, float]] = field(default_factory=dict, init=False)
    _categories: dict[str, list[str]] = field(default_factory=dict, init=False)
    _entity_state: dict[str, dict[str, _EntityState]] = field(default_factory=dict, init=False)
    _output_columns: list[str] = field(default_factory=list, init=False)

    def fit(self, warmup: pd.DataFrame) -> ChronologicalFeatureAdapter:
        """Изучает representation statistics и category vocabulary только по warm-up."""
        prepared = self._with_behavioral_features(warmup, update_state=False)
        prepared = prepared.drop(columns=[self.time_column], errors="ignore")
        numeric = prepared.select_dtypes(include=[np.number]).columns.tolist()
        categorical = (
            [column for column in prepared.columns if column not in numeric]
            if self.include_categorical
            else []
        )
        self._numeric_fill = {}
        self._numeric_scale = {}
        self._categories = {}
        self._output_columns = []

        for column in numeric:
            values = self._clean_numeric(prepared[column])
            median = values.median()
            fill = 0.0 if pd.isna(median) else float(median)
            self._numeric_fill[column] = fill
            if self.scale_numeric:
                filled = values.fillna(fill)
                mean = float(filled.mean())
                std = float(filled.std(ddof=0))
                self._numeric_scale[column] = (mean, std if std > 0 else 1.0)
            self._output_columns.append(column)

        for column in categorical:
            values = self._clean_category(prepared[column])
            categories = sorted(values.unique().tolist())
            unknown = "__unknown__"
            self._categories[column] = [
                value for value in categories if value != unknown
            ] + [unknown]
            self._output_columns.extend(
                f"{column}_{category}" for category in self._categories[column]
            )

        self._entity_state = {
            entity: {} for entity in (self.behavioral_entities or [])
        }
        self._fitted = True
        return self

    def transform(self, batch: pd.DataFrame) -> pd.DataFrame:
        """Преобразует chronological batch и обновляет causal entity state."""
        if not self._fitted:
            raise RuntimeError("ChronologicalFeatureAdapter must be fitted before transform")
        prepared = self._with_behavioral_features(batch, update_state=True)
        prepared = prepared.drop(columns=[self.time_column], errors="ignore")
        output: dict[str, pd.Series] = {}

        for column, fill in self._numeric_fill.items():
            values = self._clean_numeric(prepared[column]).fillna(fill)
            if self.scale_numeric:
                mean, std = self._numeric_scale[column]
                values = (values - mean) / std
            output[column] = values

        for column, categories in self._categories.items():
            values = self._clean_category(prepared[column])
            values = values.where(values.isin(categories), "__unknown__")
            encoded = pd.get_dummies(
                pd.Categorical(values, categories=categories),
                prefix=column,
                dtype=float,
            )
            encoded = encoded.reindex(
                columns=[f"{column}_{category}" for category in categories],
                fill_value=0.0,
            )
            encoded.index = batch.index
            for encoded_column in encoded.columns:
                output[str(encoded_column)] = encoded[encoded_column]

        return pd.DataFrame(output, index=batch.index).reindex(
            columns=self._output_columns, fill_value=0.0
        ).astype(float)

    def fit_transform(self, warmup: pd.DataFrame) -> pd.DataFrame:
        """Fit на warm-up и transform без использования future rows."""
        return self.fit(warmup).transform(warmup)

    def _with_behavioral_features(
        self, frame: pd.DataFrame, *, update_state: bool
    ) -> pd.DataFrame:
        result = frame.copy()
        for entity in self.behavioral_entities or []:
            if entity not in result.columns:
                continue
            states = self._entity_state.setdefault(entity, {})
            counts: list[float] = []
            means: list[float] = []
            amounts = (
                pd.to_numeric(result[self.amount_column], errors="coerce")
                if self.amount_column in result.columns
                else pd.Series(np.nan, index=result.index)
            )
            for key, amount in zip(result[entity].astype("string"), amounts):
                state = states.setdefault(str(key), _EntityState())
                counts.append(float(state.count))
                means.append(
                    state.amount_sum / state.count if state.count else 0.0
                )
                if update_state:
                    state.count += 1
                    if not pd.isna(amount):
                        state.amount_sum += float(amount)
            result[f"{entity}_prior_count"] = counts
            result[f"{entity}_prior_amount_mean"] = means
        return result

    @staticmethod
    def _clean_numeric(values: pd.Series) -> pd.Series:
        return pd.to_numeric(values, errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )

    @staticmethod
    def _clean_category(values: pd.Series) -> pd.Series:
        return values.astype("string").fillna("__missing__")
