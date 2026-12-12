```@meta
CurrentModule = DataSplits
```

# OptiSim and the Dissimilarity Family

OptiSim [clarkOptiSim97](@cite) is a dissimilarity-selection algorithm with a tunable subsample size. Where Kennard–Stone
evaluates every remaining candidate at each step, OptiSim draws a random subsample of candidates and adds the one
farthest from the current selection. The subsample size sets where the method sits between random selection and
maximum-dissimilarity selection.

## How it works

1. Select a random first sample, and remove from the candidate pool every sample closer than `distance_cutoff` to it.
2. Draw a random subsample of `max_subsample_size` candidates from the pool (`0` uses the whole pool).
3. Add the subsample candidate whose nearest selected sample is farthest away.
4. Remove from the pool every candidate closer than `distance_cutoff` to the new sample.
5. Repeat from step 2 until `n_train` samples are selected or the pool is empty.

Unselected samples form the test cohort.

## The dissimilarity family

| Strategy                            | Equivalent to                  | Selection                                          |
| ----------------------------------- | ------------------------------ | -------------------------------------------------- |
| [`MinimumDissimilaritySplit`](@ref) | `max_subsample_size = 1`       | Random among candidates outside the cutoff spheres |
| [`OptiSimSplit`](@ref)              | `max_subsample_size` tunable   | Farthest of a random subsample                     |
| [`MaximumDissimilaritySplit`](@ref) | `max_subsample_size = 0` (all) | Farthest of all remaining candidates               |

All three are [`OptiSimSplit`](@ref): `MinimumDissimilaritySplit(...)` and `MaximumDissimilaritySplit(...)` return an
`OptiSimSplit` with the subsample size fixed. All three take `lazy = true`, which avoids storing the full N × N matrix
(O(N) peak memory) at the cost of recomputing distances. Both modes select the same samples for the same `rng`. Use
`lazy = true` when the full matrix does not fit in memory; see [Estimating memory use](@ref).

## Usage

```julia
using DataSplits

# Minimum dissimilarity: one random candidate per step.
res = partition(X, MinimumDissimilaritySplit(); train = 0.8, test = 0.2)
X_train, X_test = splitdata(res, X)

# OptiSim with a custom subsample size.
res = partition(X, OptiSimSplit(; max_subsample_size = 20); train = 0.8, test = 0.2)

# Maximum dissimilarity: every remaining candidate per step.
res = partition(X, MaximumDissimilaritySplit(); train = 0.8, test = 0.2)

# Large datasets — lazy distances.
res = partition(X, OptiSimSplit(; max_subsample_size = 10, lazy = true); train = 0.8, test = 0.2)
res = partition(X, MinimumDissimilaritySplit(; lazy = true); train = 0.8, test = 0.2)
res = partition(X, MaximumDissimilaritySplit(; lazy = true); train = 0.8, test = 0.2)

# Custom metric.
using Distances
res = partition(X, OptiSimSplit(; metric = Cityblock()); train = 0.8, test = 0.2)
```

## Tuning `distance_cutoff`

The `distance_cutoff` (default `0.35`) is in the units of the chosen metric, so it depends on the scale of `X`. If it is
too large relative to the data's spread, the candidate pool empties before `n_train` samples are selected; a `@warn` is
emitted and the training set is returned smaller than requested.

To silence the warning for a large batch of splits:

```julia
using Logging, LoggingExtras

silent = EarlyFilteredLogger(
    log -> log.id !== :datasplits_optisim_undershoot,
    current_logger()
)
with_logger(silent) do
    results = [partition(X, OptiSimSplit(); train = 0.8, test = 0.2) for _ in 1:100]
end
```

Reduce `distance_cutoff` if you are consistently getting smaller-than-requested training sets.

## OptiSim vs. Kennard–Stone

Both are greedy. Kennard–Stone is deterministic: it starts from the most distant pair and always adds the candidate
farthest from the current selection. OptiSim starts from a random sample, looks at a random subsample of candidates, and
excludes candidates within `distance_cutoff` of the selection, so different `rng` seeds give different selections.

Use Kennard–Stone for a single reproducible maximin selection, and OptiSim when you want several different diverse
selections, or a selection between random and maximin.

## Limitation: outliers

`MaximumDissimilaritySplit` selects the candidate farthest from the current selection at each step, so outliers are
likely to enter the training set. Review outliers before splitting.

## API reference

- [`OptiSimSplit`](@ref)
- [`MinimumDissimilaritySplit`](@ref)
- [`MaximumDissimilaritySplit`](@ref)
