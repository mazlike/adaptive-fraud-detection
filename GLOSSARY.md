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

## Labeling

**Labeling budget**:
The maximum share or total number of samples whose labels may be acquired across the stream.
_Avoid_: annotation quota, sampling rate

**Recall@budget**:
Share of fraud instances whose labels were acquired within the labeling budget.
_Avoid_: budget recall, top-k recall

**Random sampling**:
Label acquisition that selects samples uniformly at random from each batch.
_Avoid_: naive sampling

**Uncertainty sampling**:
Label acquisition that selects samples closest to the decision boundary (margin, least confidence, entropy).
_Avoid_: active learning (as a synonym)

**Rare-aware sampling**:
Label acquisition that mixes high-score and exploration shares to raise fraud recall under severe imbalance.
_Avoid_: cost-sensitive sampling

## Drift

**Prevalence**:
Share of the positive class in the stream. In synthetic data it may change together with the concept (`drift`) or stay at the target rate (`constant`).
_Avoid_: class imbalance (as a synonym)

**Drift detector**:
A per-sample monitor (ADWIN or Page-Hinkley) that raises an alarm when the mean of the observed signal shifts.
_Avoid_: anomaly detector

**Detector alarm**:
A detector event reported with its batch and sample position; it may trigger retraining.
_Avoid_: drift label

**Drift-triggered retraining**:
A model update fired by a detector alarm instead of every batch, bounded by warm-up and cooldown.
_Avoid_: online learning

**Recovery time**:
Number of post-drift batches until quality returns to a fixed share of the pre-drift level.
_Avoid_: convergence time

**Detection delay**:
Distance in batches between a ground-truth drift point and the first alarm at or after it.
_Avoid_: lag, latency
