# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed (breaking)

- The separate lazy strategy types are gone. Pass `lazy = true` to the strategy instead; the selected samples are the same.

  | Before (0.3)                                  | Now                                                     |
  | --------------------------------------------- | ------------------------------------------------------- |
  | `LazyKennardStoneSplit(metric)`               | `KennardStoneSplit(metric; lazy = true)`                |
  | `LazyCADEXSplit(metric)`                      | `CADEXSplit(metric; lazy = true)`                       |
  | `LazyDuplexSplit(metric)`                     | `DuplexSplit(metric; lazy = true)`                      |
  | `LazyOptiSimSplit(; kwargs...)`               | `OptiSimSplit(; kwargs..., lazy = true)`                |
  | `LazyMinimumDissimilaritySplit(; kwargs...)`  | `MinimumDissimilaritySplit(; kwargs..., lazy = true)`   |
  | `LazyMaximumDissimilaritySplit(; kwargs...)`  | `MaximumDissimilaritySplit(; kwargs..., lazy = true)`   |
  | `LazySPXYSplit(; kwargs...)`                  | `SPXYSplit(; kwargs..., lazy = true)`                   |
  | `LazyMDKSSplit()`                             | `MDKSSplit(; lazy = true)`                              |

- `MDKSSplit` no longer takes a `metric`: it always uses the Mahalanobis distance from the covariance of `X`. Replace `MDKSSplit(; metric)` with `SPXYSplit(; metric_X = metric)`, which selects the same samples.

### Changed (breaking)

- `KennardStoneSplit`, `DuplexSplit`, `OptiSimSplit`, `SPXYSplit` and `MDKSSplit` have a new `lazy::Bool` field, and all but `MDKSSplit` have their metric types as type parameters (e.g. `KennardStoneSplit{Euclidean}`). Code that dispatched on the `Lazy*` types must check the `lazy` field instead.
- `MinimumDissimilaritySplit` and `MaximumDissimilaritySplit` are no longer types: they are constructors that return an `OptiSimSplit` with `max_subsample_size = 1` and `0` (all candidates) respectively. Selected samples are unchanged for a given `rng`.
- `MoraisLimaMartinSplit.swap_frac` is now a plain number instead of a `ValidFraction`; the unexported `ValidFraction` wrapper is removed.
- `OnionSplit` and `XYOnionSplit` store their metric in a `metric` field instead of `metric_X`.
- `MDKSSplit` throws a `SplitInputError` when the data has no more samples than features + 1. With so few samples every Mahalanobis distance is the same, so the split depended on rounding noise and the response alone.

### Added

- `KennardStoneSplit` (and `CADEXSplit`), `DuplexSplit` and `FieldStrengthSplit` accept the metric as a keyword, `KennardStoneSplit(; metric = Cityblock())`, like the other distance-based strategies. The positional form still works.
- `EmpiricalMahalanobis()`: the Mahalanobis distance with the covariance of the data being split, usable as the metric of every distance-based strategy, e.g. `KennardStoneSplit(; metric = EmpiricalMahalanobis())`.
- `OnionSplit` and `XYOnionSplit` take a `metric` keyword: `Euclidean()`, `WeightedEuclidean(w)`, `Mahalanobis(Q)` or `EmpiricalMahalanobis()`.
- `PuchweinSplit`: Puchwein (1988) calibration-set selection, outside in by Mahalanobis distance on the leading principal components, skipping samples within a limiting distance. The limiting distance is searched so the requested training size is met exactly.
- `MinDistanceSplit`: every test sample is at least `min_distance` from every training sample, following Steshin (2023) with a greedy cut instead of an integer program. Samples that would break this are discarded and returned by `discardedindices` on the new `TrainTestDiscardSplit` result type.
- `GroupBootstrapSplit`: bootstrap that resamples whole groups; the groups never drawn form the out-of-bag test cohort.
- `RepeatedGroupKFold`: `GroupKFold` repeated with a different random group-to-fold assignment each time.
- `sphere_exclusion(...; centre_order = :density)`: Butina clustering, which takes as centres first the samples with the most neighbours within the radius. The default, `:data`, keeps the data-order centres.
- `TimeSeriesSplit` takes `test_size` and `step`: fixed-length test windows at the end of the series, `step` time values apart, for rolling-origin evaluation. With `max_train_size` the train window slides.
- `RepeatedTimeSplit`: repeated time holdout; each fold trains on a fixed window before a random origin and tests on the window after it.
- `GroupSizeSplit`: deterministic group split that sends the largest groups to train and the rarest to test. With scaffold labels or Butina clusters as groups it gives the scaffold and Butina splits.

### Changed

- Strategies check their own parameters when constructed, so `KFold(1)` or `ShuffleSplit(0)` throws a `SplitParameterError` at once instead of at `partition`. Checks that depend on the data, such as `k` against the number of samples or groups, still run in `partition`.
- Pull requests from forks report benchmark changes.

### Deprecated

- `OnionSplit(; metric_X)` and `XYOnionSplit(; metric_X)`, and `nothing` as the positional metric: use `metric`. `metric_X = nothing` is `metric = EmpiricalMahalanobis()`.

### Fixed

- The positional constructors of `BlockedCV`, `PurgedKFold`, `CombinatorialPurgedKFold`, `TimeSeriesSplit`, `GroupStratifiedSplit` and `OptiSimSplit` no longer skip parameter validation; `BlockedCV(3, -1)` built a strategy with a negative gap.
- `SpectralSplit(0)` and a negative `n_layers` in `OnionSplit` or `XYOnionSplit` throw a `SplitParameterError`.
- Kennard–Stone, Duplex, SPXY and MDKS (eager and lazy) throw a `SplitInputError` naming the sample pair when a distance is NaN (NaN in the data, an all-zero sample with `CosineDist`), instead of returning a split with duplicated and missing indices.
- `SPXYSplit` and `MDKSSplit` with a constant target no longer return an invalid split; the target then contributes nothing, as it already did with lazy distances.
- `OnionSplit` and `XYOnionSplit` accept `Float32` data (and target); they threw a `MethodError` from `BLAS.gemv!`. They now give the same split as for the same values in `Float64`.
- `OnionSplit` and `XYOnionSplit` no longer throw an `ArgumentError` when the remaining samples are all identical.
- `OnionSplit` and `XYOnionSplit` throw a `SplitInputError` for NaN or Inf in the data or target, instead of an `ArgumentError` about unsorted indices.
- `MDKSSplit`, and `OnionSplit` / `XYOnionSplit` with `metric_X = nothing`, no longer depend on the scale of `X`. The Mahalanobis transform floored covariance eigenvalues at a fixed `eps()`, so data with small variances (e.g. values around 1e-9) got different distances and a different split. The floor is now relative to the largest eigenvalue.
- `OnionSplit` and `XYOnionSplit` throw a `SplitParameterError` for a metric they cannot use, such as `Cityblock()`, instead of silently using the Euclidean distance.
- `TimeSplit` and `TargetPropertySplit` throw a `SplitParameterError` for an unknown order symbol (e.g. `TimeSplit(:dsc)`), instead of silently splitting in ascending order. The accepted symbols and their aliases are listed in the docstrings.

## [0.3.1] - 2026-10-13

### Fixed

- `MDKSSplit` and `LazyMDKSSplit` now build the default Mahalanobis metric from the inverse covariance matrix, as `Distances.Mahalanobis` expects.
- Sphere exclusion seeds clusters in index order, so cluster assignment is reproducible across Julia versions for a fixed RNG.
- Type instabilities in `LazyDuplexSplit` and `LazySPXYSplit`.

### Changed

- Faster Kennard–Stone, OptiSim, Duplex, FieldStrength, SPXY, Spectral and `CombinatorialPurgedKFold` implementations, with lower memory use. OptiSim keeps its selection order, so selected indices for a given seed can differ from 0.3.0.
- Rewritten documentation: introduction, getting started walkthrough, and the distance-based, cross-validation, time-series and group-aware pages.
- CI runs on Windows and macOS; pull requests report benchmark changes.
- Added contributing guidelines and complete citation metadata (`CITATION.cff`).

## [0.3.0] - 2026-05-29

### Added

- **`FieldStrengthSplit`** — electrostatic field-strength greedy selection; deterministic O(N²) split that maximises coverage of the feature space.
- **`SpectralSplit`** — RBF affinity → normalised Laplacian → spectral embedding → k-means cluster assignment; exposes the cluster structure of the data across train/test.
- **`CombinatorialPurgedKFold`** — combinatorial purged cross-validation (CPCV, de Prado 2018); generates all C(k, n\_test) purged walk-forward pairs for a more exhaustive evaluation on financial time series.
- **`OnionSplit`** — peels concentric shells (Onion method, Gallagher & O'Sullivan 2022) to produce a training set that covers the boundary of the feature space.
- **`XYOnionSplit`** — joint X–y variant of `OnionSplit`; distance from the centroid is measured in normalised SPXY space so outer layers cover both feature and response diversity.
- **`DuplexSplit`** / **`LazyDuplexSplit`** — simultaneous maximin selection for train *and* test (Duplex algorithm, Snee 1977); unlike Kennard–Stone, both cohorts independently cover the feature space.
- **`VenetianBlindsCV`** — round-robin fold assignment over samples sorted by target value; guarantees a perfectly uniform spread of the target range across all folds without binning (Kennedy & Halvorsen 1992).
- `LinearAlgebra` added to explicit package dependencies (required by Julia 1.12+).
- CI now validates against Julia 1.9 (the declared minimum) in addition to the latest 1.x release.

## [0.2.0] - 2025-05-28

Initial public release.
