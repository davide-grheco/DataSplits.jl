```@meta
CurrentModule = DataSplits
```

# Minimum-Distance Split

A random or coverage-based split can put near-duplicates of a test sample in the training set, so the test score says
little about samples unlike anything seen in training. [`MinDistanceSplit`](@ref) guarantees that every test sample is
at least `min_distance` from every training sample, following the method Steshin proposed for molecules
[steshinLoHi23](@cite). Samples that would break the guarantee are left out of both cohorts.

## How it works

1. Link every pair of samples closer than `min_distance`. Linked samples must end up in the same cohort.
2. Fill the test cohort with whole groups of linked samples, the largest that still fits first.
3. If the groups do not add up to the requested test size, cut the rest from the largest remaining group: start from
   one of its least-connected samples and take the samples fewest links away. Of up to 32 candidate starts (the
   least-connected samples), keep the one whose cut leaves the fewest linked samples outside it.
4. Discard the samples of that group linked to the cut-off test samples. Everything else is training data.

The test cohort has exactly the requested size. The training cohort is smaller than requested by the number of discarded
samples.

Because whole groups go to the test cohort largest first, a large group that fits the test size is taken in one piece.
When most samples form a single group, the cut from it decides how many samples are discarded.

```julia
res = partition(X, MinDistanceSplit(; min_distance = 0.5); train = 80, test = 20)
X_train, X_test = splitdata(res, X)
discardedindices(res)
```

The result is a [`TrainTestDiscardSplit`](@ref). It works like a [`TrainTestSplit`](@ref) (`train, test = res`,
`splitdata`, `trainindices`), and [`discardedindices`](@ref) returns the samples in neither cohort. It cannot be the
first strategy of a three-way `partition(X, alg, val_alg; ...)`, which needs a plain `TrainTestSplit`.

## Choosing `min_distance`

`min_distance` is in the units of `metric`. A larger value gives a harder, more extrapolative test set, at the cost of
more discarded samples; when nothing is left for training the split throws a `SplitInputError`. Standardise the features
first or use `metric = EmpiricalMahalanobis()` when their scales differ.

Samples count as linked when they are strictly closer than `min_distance`, so `min_distance = 0` links nothing and
duplicate samples can then land in both cohorts. Use a small positive value to keep duplicates together. NaN distances
throw a `SplitInputError`.

## Differences from Steshin's method

Steshin finds the cut by solving an integer program that minimises the number of discarded samples. `MinDistanceSplit`
uses the greedy cut above, with no solver dependency; it may discard more samples than the optimum.

## API reference

- [`MinDistanceSplit`](@ref)
- [`TrainTestDiscardSplit`](@ref)
- [`discardedindices`](@ref)
