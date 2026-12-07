# Adaptive Fraud Detection

This glossary defines the domain language for chronological fraud experiments,
where a stream is evaluated under concept drift and a constrained labeling budget.

## Stream evaluation

**Batch**:
A contiguous chronological slice of the transaction stream processed as one prediction, evaluation, labeling, and update cycle.
_Avoid_: arbitrary chunk, shuffled batch

**Prequential evaluation**:
Evaluation in which a batch is predicted and scored before its acquired labels may update the model.
_Avoid_: test split, offline validation

**Acquired label**:
A label explicitly selected within the labeling budget and permitted to enter model training.
_Avoid_: observed label, available label

**True label**:
The ground-truth outcome used to evaluate every sample, regardless of whether its label was acquired for training.
_Avoid_: training label

**Warm-up**:
The initial chronological portion used to initialize the model before post-warm-up prequential evaluation.
_Avoid_: validation window

**Stream state**:
The mutable state accumulated while processing a stream, including labeling spend, detector alarms, retraining events, and batch results.
_Avoid_: global state
