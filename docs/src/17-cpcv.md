```@meta
CurrentModule = DataSplits
```

# Combinatorial Purged K-Fold

**Combinatorial Purged K-Fold (CPCV)** [lopezdepradoAdvances18](@cite) generalises [`PurgedKFold`](@ref) by testing
_every combination_ of `n_test_folds` out of `k` time-ordered blocks, rather than each block once. This produces
C(k, n_test_folds) train/test pairs.

## Motivation

[`PurgedKFold`](@ref) tests each temporal block once, so it yields a single out-of-sample prediction per observation and
a single performance path through the data. A walk-forward backtest has the same limitation. CPCV tests each observation
in C(k−1, n_test_folds−1) folds, each trained on a different set of blocks, so the results can be recombined into several
backtest paths and give a distribution of performance estimates rather than a single number.

## How it works

1. Sort observations by `time=` and assign them to `k` contiguous temporal blocks.
2. For every combination of `n_test_folds` blocks out of `k`:
   - **Test set**: the observations in the selected blocks.
   - **Exclusion zone**: `purge` observations immediately before each test block and `embargo` observations immediately
     after each test block are removed from train, as in [`PurgedKFold`](@ref).
   - **Train set**: all observations outside the test set and exclusion zone.
3. Return a [`CrossValidationSplit`](@ref) with one fold per combination.

## CPCV vs. PurgedKFold

|                                   | [`PurgedKFold`](@ref) | [`CombinatorialPurgedKFold`](@ref) |
| --------------------------------- | --------------------- | ---------------------------------- |
| Number of folds                   | k                     | C(k, n_test_folds)                 |
| Each obs in test                  | Exactly once          | C(k−1, n_test_folds−1) times       |
| Provides performance distribution | No                    | Yes                                |

Setting `n_test_folds = 1` gives the same folds as [`PurgedKFold`](@ref) with the same `k`, `purge` and `embargo`.

## Choosing k and n_test_folds

| Goal                           | Guidance                       |
| ------------------------------ | ------------------------------ |
| A few paths at moderate cost   | k=6, n_test_folds=2 → 15 folds |
| More paths                     | k=8, n_test_folds=3 → 56 folds |
| Reproduce PurgedKFold          | n_test_folds=1                 |
| Most folds for a given k       | n_test_folds close to k/2      |
| Largest test sets              | n_test_folds close to k        |

The number of folds grows combinatorially. For k=10 and n_test_folds=4 there are C(10,4) = 210 folds, and the total run
time is proportional to the fold count.

## API reference

- [`CombinatorialPurgedKFold`](@ref)
- [`PurgedKFold`](@ref)
