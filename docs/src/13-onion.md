```@meta
CurrentModule = DataSplits
```

# Onion and XYOnion

The **Onion** algorithms split a dataset into training and test sets by peeling layers from the data cloud
[gallagherSelection20](@cite). In each layer, the samples farthest from the centroid go to the training set and the
next-outermost samples go to the test set. The samples left after the last layer are assigned at random in the requested
proportion.

There are two variants:

- [`OnionSplit`](@ref) uses only the feature matrix `X`. The training set covers the boundary of the data space; the test
  set sits just inside it.
- [`XYOnionSplit`](@ref) uses both `X` and the target `y` [ezenarroXYOnion25](@cite). Distances are measured in the
  joint X–y space, each part normalised by its maximum as in [`SPXYSplit`](@ref), so the outer layers cover both feature
  and response variation.

Both share the same layered loop and accept an optional Mahalanobis metric.

## How it works

For a dataset with N samples and a requested training `fraction`:

1. In each of `n_layers` iterations, select about `10 % × fraction × remaining` of the remaining samples as the
   **outermost** (farthest from the centroid) and assign them to **train**; then select the next
   `10 % × (1 − fraction) × remaining` samples and assign them to **test**.
2. Assign the remaining **core** samples at random in the requested proportion.

The outer-layer selection uses the _distslct_ algorithm [gallagherCurve04](@cite):

- When the number of samples to select is at most F (the number of features), it uses iterative orthogonalisation: pick
  the sample farthest from the centroid, project it out of the working matrix (a Gram–Schmidt step), and repeat.
- When more than F samples are needed, it selects F samples by orthogonalisation, then adds samples one at a time, each
  maximising the sum of distances to the samples already selected.

Each layer takes about 10% of the samples that remain, so after `n_layers` layers about `0.9^n_layers` of the data is
assigned at random: about 73% with the default of 3 layers. More layers send more samples through the deterministic
selection.

### Approximate split sizes

Counts are rounded in each layer, so the final numbers of training and test samples may differ from the requested values
by a few samples.

## Onion vs. XYOnion

|                     | [`OnionSplit`](@ref)    | [`XYOnionSplit`](@ref)  |
| ------------------- | ----------------------- | ----------------------- |
| Requires `target =` | No                      | Yes                     |
| Distance space      | X only                  | X + y (normalised SPXY) |
| Typical use         | Unsupervised coverage   | Regression with known y |
| Same as             | XYOnion with constant y |                         |

Use **`OnionSplit`** when you do not have a target variable, or when covering the feature space is the primary concern
(e.g. spectroscopic calibration, geospatial sampling, molecular diversity).

Use **`XYOnionSplit`** when you have a regression target and want the outer training layers to cover the response range
as well as the feature space, for the same reasons as preferring SPXY over Kennard–Stone.

## Onion vs. Kennard–Stone

Both algorithms select training samples that cover the boundary of the data space, but they do it differently:

- **Kennard–Stone** is greedy over the whole dataset: every new sample maximises the minimum distance to the samples
  already selected. It gives exact split sizes and is deterministic.
- **Onion** peels layers of about 10% of the remaining samples, alternating train and test, and assigns the core at
  random. Training samples are therefore not concentrated only at the extremes, at the cost of approximate cohort sizes
  and one random step.

## Usage

### OnionSplit (X only)

```julia
using DataSplits

res = partition(X, OnionSplit(); train = 70, test = 30)
X_train, X_test = splitdata(res, X)
```

### XYOnionSplit (X and y)

```julia
using DataSplits

res = partition(X, XYOnionSplit(); target = y, train = 70, test = 30)
X_train, X_test = splitdata(res, X)
y_train, y_test = splitdata(res, y)
```

### Metric

Pass [`EmpiricalMahalanobis()`](@ref) as `metric` to use the Mahalanobis distance with the sample covariance at split
time. This accounts for feature scales and correlations.

```julia
res = partition(X, OnionSplit(; metric = EmpiricalMahalanobis()); train = 70, test = 30)
res = partition(X, XYOnionSplit(; metric = EmpiricalMahalanobis()); target = y, train = 70, test = 30)
```

Onion orthogonalises samples with an inner product, so it only takes metrics that are a linear transform of `X`:
`Euclidean()` (the default), `WeightedEuclidean(w)`, `Mahalanobis(Q)` and `EmpiricalMahalanobis()`. Any other metric
throws a `SplitParameterError`. The older keyword `metric_X` still works for now, with a deprecation warning;
`metric_X = nothing` means `metric = EmpiricalMahalanobis()`.

### Controlling the number of layers

```julia
res = partition(X, OnionSplit(; n_layers = 5); train = 70, test = 30)
```

## API reference

- [`OnionSplit`](@ref)
- [`XYOnionSplit`](@ref)
