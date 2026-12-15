```@meta
CurrentModule = DataSplits
```

# Time-Series Splitting

Time-ordered data requires special care because observations may be dependent and the information available for
prediction can change over time. Random splitting can therefore answer the wrong generalisation question or allow
information from held-out periods to influence model development.

For forecasting or prospective prediction, the evaluation design should reproduce the information available at
prediction time: models are trained on earlier observations and evaluated on later observations. Other time-aware
cross-validation schemes may instead hold out contiguous periods while using observations on both sides of the held-out
block when the objective is to estimate performance across a dependent series rather than simulate future forecasting
[robertsCrossvalidation17](@cite).

DataSplits provides several strategies for these different evaluation settings. The appropriate choice depends on
whether the goal is prospective prediction, evaluation across a dependent series, or protection against overlapping
labels or prediction horizons.

## The atomicity rule

All time-series strategies share one convention: observations with the same timestamp are kept together within a fold.
Train/test boundaries therefore fall between distinct time values rather than splitting observations that belong to the
same time point. This is useful when several observations share a timestamp, for example when multiple instruments,
locations, or experimental units are recorded on the same day.

Window sizes such as `test_size` are counted in distinct time values. Gaps, purges, and embargoes are counted in
observations, so they can cut through a group of equal timestamps on the
training side. They never move observations into the test cohort.

## TimeSplit: single train/test cutoff

[`TimeSplit`](@ref) creates one train/test partition after ordering observations by time. For prospective evaluation,
the earlier observations are used for training and the later observations for evaluation.

The following example uses daily meteorological measurements from the `airquality` dataset:

```@example time
using DataSplits
using RDatasets
using Dates

air = dataset("datasets", "airquality")

timestamps = Date.(1973, air.Month, air.Day)
X = air[:, [:Wind, :Temp]]

(first(timestamps), last(timestamps), size(X))
```

A forward 80/20 split can be constructed with TimeSplitOldest:

```@example time
res = partition(
    X,
    TimeSplitOldest();
    time = timestamps,
    train = 0.8,
    test = 0.2,
)

(last_train = maximum(timestamps[trainindices(res)]), first_test = minimum(timestamps[testindices(res)]))
```

The evaluation cohort begins strictly after the training cohort. The equivalent explicit ordering is:

```@example time
explicit = partition(X, TimeSplit(:asc); time = timestamps, train = 0.8, test = 0.2)

trainindices(explicit) == trainindices(res)
```

[`TimeSplitNewest`](@ref), or `TimeSplit(:desc)`, reverses the direction and places the newest observations in training.
This can be useful for retrospective analyses, but it does not represent prospective forecasting because the evaluation
observations precede the training observations.

Because observations with equal timestamps are kept together, the requested cohort proportions may not always be
achievable exactly.

## TimeSeriesSplit: expanding or rolling window CV

[`TimeSeriesSplit`](@ref) produces `k` folds in chronological order. Fold `i` trains on the observations before chunk
`i+1` and tests on chunk `i+1`. By default the training window grows across folds (expanding window); set
`max_train_size` for a rolling window of fixed length.

```@example time
cvs = partition( X, TimeSeriesSplit(5); time = timestamps)

[
(train_size = length(trainindices(fold)),
    train_end = maximum(timestamps[trainindices(fold)]),
    test_start = minimum(timestamps[testindices(fold)]))
        for fold in folds(cvs)
]
```

Every fold preserves the forward ordering: the latest training timestamp precedes the earliest evaluation timestamp. A
rolling window can instead restrict training to the most recent observations:

```@example time
rolling = partition(X, TimeSeriesSplit(5; max_train_size = 60); time = timestamps)

maximum(length(trainindices(fold)) for fold in folds(rolling))

```

This is useful when very old observations are considered less relevant to the current prediction problem or when a fixed
training-history length better represents deployment.

A `gap` drops the last observations before each evaluation cohort from training:

```@example time
gapped = partition(X, TimeSeriesSplit(5; gap = 5); time = timestamps)

(
    train_end_without_gap = maximum(timestamps[trainindices(folds(cvs)[1])]),
    train_end_with_gap = maximum(timestamps[trainindices(folds(gapped)[1])]),
    test_start = minimum(timestamps[testindices(folds(gapped)[1])]),
)
```

A gap can be useful when neighbouring observations are strongly dependent or when feature or target windows overlap
across the train/test boundary.

### Fixed test windows: rolling-origin evaluation

By default the `k + 1` chunks share the series equally, so the test windows are long and the first fold trains on little
data. With `test_size`, every fold instead tests on `test_size` distinct time values, placed at the end of the series;
`step` sets how far apart the test windows start (by default `test_size`, so they are adjacent). This is rolling-origin
evaluation [tashmanOutofsample00](@cite): the forecast origin moves forward through the most recent part of the series,
and each fold forecasts the same horizon.

```@example time
origin = partition(X, TimeSeriesSplit(6; test_size = 5); time = timestamps)

[(train_end = maximum(timestamps[trainindices(fold)]), test = extrema(timestamps[testindices(fold)]))
    for fold in folds(origin)]
```

With `step` smaller than `test_size` the test windows overlap: `TimeSeriesSplit(10; test_size = 7, step = 1)` gives
ten seven-step forecasts, each from the next origin. With `max_train_size` as well, the train window keeps a fixed
length and moves forward instead of growing. With `step` larger than `test_size`, the time values between test windows
are never tested.

## RepeatedTimeSplit: repeated holdout with random origins

[`RepeatedTimeSplit`](@ref) draws `n_splits` random forecast origins. Each fold trains on the `train_size` distinct time
values up to its origin and tests on the `test_size` time values right after it; sizes are counts of time values, or
fractions of them when in (0, 1). The defaults, 60% and 10%, follow the repeated holdout of
[cerqueiraEvaluating20](@citet), who found it, together with a single holdout, the most accurate of the estimators they
compared on non-stationary series, where cross-validation that ignores time order did worst.

```@example time
using Random

repeated = partition(X, RepeatedTimeSplit(10); time = timestamps, rng = Xoshiro(1))

[extrema(timestamps[testindices(fold)]) for fold in folds(repeated)]
```

The origins are spread over the whole series, not only its end as in [`TimeSeriesSplit`](@ref). The cohort sizes passed
to `partition` are ignored. Origins are drawn with replacement, so when few origins fit, two folds can be the same.

## BlockedCV: test block surrounded by train

[`BlockedCV`](@ref) divides the data into `k` contiguous blocks [robertsCrossvalidation17, bergmeirUse12](@cite). Each
block takes a turn as the test set while all other blocks, both before and after, form the training set. A symmetric
`gap` is removed on both sides of the test block to buffer against autocorrelation.

```@example time
blocked = partition(X, BlockedCV(5); time = timestamps)
fold = folds(blocked)[3]
train_times = timestamps[trainindices(fold)]
test_times = timestamps[testindices(fold)]
test_start = minimum(test_times)
test_end = maximum(test_times)

( training_before = any(t -> t < test_start, train_times), training_after = any(t -> t > test_end, train_times))
```

A symmetric `gap` can exclude observations immediately surrounding each held-out block:

```@example time
blocked_gap = partition(X, BlockedCV(5; gap = 2); time = timestamps)

(
    without_gap = length(trainindices(folds(blocked)[3])),
    with_gap = length(trainindices(folds(blocked_gap)[3])),
)
```

Blocked cross-validation can be appropriate when the objective is to estimate performance across a temporally dependent
series rather than simulate prospective forecasting. Because later observations can contribute to training for earlier
evaluation periods, it should not be used when the deployment task requires strictly forward-in-time prediction.

The gap can reduce dependence across the boundary of the held-out block, but the appropriate gap size depends on the
temporal structure of the application.

## PurgedKFold: purging and embargo

[`PurgedKFold`](@ref) is designed for settings where neighbouring observations can share information because their
features, labels, or prediction horizons extend across time. This problem is particularly common in event-based
financial machine learning, where labels may depend on returns over intervals that overlap neighbouring observations
[lopezdepradoAdvances18](@cite).

Like [`BlockedCV`](@ref), each evaluation fold is a contiguous time block and training data may occur on both sides.
[`PurgedKFold`](@ref) additionally removes observations around the held-out block:

- Purge: `purge` training observations immediately before the evaluation block are removed. This can protect against
  overlap between training labels or prediction horizons and the evaluation period.
- Embargo: `embargo` training observations immediately after the evaluation block are removed. This provides an
  additional buffer against dependence immediately following the held-out period.

For example:

```@example time
purged = partition(X, PurgedKFold(5; purge = 2, embargo = 1); time = timestamps)

length(folds(purged))
```

With no purge or embargo, the split reduces to the corresponding blocked design.

The purge and embargo sizes should reflect the structure of the data-generating process, such as the length of
overlapping target windows or the dependence expected around evaluation boundaries. They should not be chosen to improve
the performance estimate.

[`CombinatorialPurgedKFold`](@ref) applies the same purge and embargo while holding out every combination of several
blocks; see [Combinatorial Purged K-Fold](17-cpcv.md).

## Choosing a time-series strategy

| Question                                                            | Answer                             |
| ------------------------------------------------------------------- | ---------------------------------- |
| One prospective train/test cutoff                                   | [`TimeSplit`](@ref)                |
| Repeated forecasting or walk-forward evaluation                     | [`TimeSeriesSplit`](@ref)          |
| Forecasts of a fixed horizon from the latest origins                | `TimeSeriesSplit(k; test_size)`    |
| Forecasts from random origins across the whole history              | [`RepeatedTimeSplit`](@ref)        |
| Hold out contiguous periods while allowing training on both sides   | [`BlockedCV`](@ref)                |
| Buffer held-out periods against overlapping labels or time horizons | [`PurgedKFold`](@ref)              |
| A distribution of purged estimates rather than one per block        | [`CombinatorialPurgedKFold`](@ref) |

[`TimeSplit`](@ref), [`TimeSeriesSplit`](@ref) and [`RepeatedTimeSplit`](@ref) train only on the past, as a deployed
forecaster would. [`BlockedCV`](@ref), [`PurgedKFold`](@ref) and [`CombinatorialPurgedKFold`](@ref) also train on
observations after the test period: they make better use of short series, but assume the relation being learned does
not drift over time. [cerqueiraEvaluating20](@citet) found blocked cross-validation competitive on stationary series and
the forward-only designs more accurate on non-stationary ones. The `gap` of [`TimeSeriesSplit`](@ref) plays the role of
the purge of [`PurgedKFold`](@ref): with training data only before the test period, no embargo is needed.
