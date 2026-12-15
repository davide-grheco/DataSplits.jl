```@meta
CurrentModule = DataSplits
```

# Puchwein Split

**Puchwein selection** [puchweinSelection88](@cite) builds a calibration set for near-infrared spectroscopy from the
principal components of the spectra. It works in Mahalanobis distance on the leading components, so it suits wide data
with many correlated features, such as spectra, where a Mahalanobis distance on the raw features is not defined.

## How it works

1. Centre the data and keep the leading principal components: the fewest that explain a fraction `pc` of the variance
   (default 95 %), or `pc` components when `pc` is an integer. Scale each component to unit variance.
2. Order the samples by their distance to the centre, largest first.
3. Walk through that order. Select a sample unless it lies within a limiting distance of a sample already selected.
4. The limiting distance is found by bisection so that at least `n_train` samples are selected. The training set is the
   first `n_train` of them; the remaining samples form the test set, also in outside-in order.

Because samples are taken from the outside in and neighbours are skipped, the training set covers the edges of the data
first and leaves gaps of about the limiting distance between selected samples.

```julia
res = partition(X, PuchweinSplit(); train = 70, test = 30)
X_train, X_test = splitdata(res, X)

res = partition(X, PuchweinSplit(; pc = 5); train = 70, test = 30)
```

## Differences from the original method

Puchwein, and the `puchwein` function of the R package prospectr, grow the limiting distance in steps of
`k × max(p − 2, 1)`, with `p` the number of components, and report one selection per step. prospectr then picks the step
with the largest excess leverage, so the training size is set by the data, not by the user. `PuchweinSplit` instead
searches the limiting distance so that the requested `train` size is met exactly. Compared with prospectr:

- There is no step size `k`, minimum selection `min.sel` or leverage criterion.
- The data is always centred and never scaled; standardise the features first if their units differ.
- A sample is skipped when it is strictly closer than the limiting distance to a selected one (prospectr: closer or
  equal). This only matters for ties, and lets a limit of zero keep every sample, duplicates included.
- `pc = 1.0` keeps every component with non-zero variance; prospectr reads `pc = 1` as one component. Pass the integer
  `1` for a single component.

Every kept component is scaled to unit variance, so a component that is mostly noise weighs as much as the first one.
Keep `pc` below `1.0` (the default is `0.95`) when the data is noisy.

## Puchwein vs. Kennard–Stone

|                     | [`KennardStoneSplit`](@ref)                  | [`PuchweinSplit`](@ref)                         |
| ------------------- | -------------------------------------------- | ----------------------------------------------- |
| Distance            | Any metric on the features                   | Mahalanobis on the leading principal components |
| Selection criterion | Farthest from the nearest selected sample    | Outside in, skipping samples within a distance  |
| First sample(s)     | Most distant pair                            | Sample farthest from the centre                 |
| Exact split sizes   | Yes                                          | Yes                                             |
| Deterministic       | Yes                                          | Yes                                             |
| Peak memory         | O(N²), or O(N) with `lazy = true`            | O(N²)                                           |

## API reference

- [`PuchweinSplit`](@ref)
