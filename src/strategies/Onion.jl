"""
    OnionSplit(; n_layers = 3, metric = Euclidean()) <: AbstractSplitStrategy

Onion algorithm for train/test splitting.

Selects representative calibration and test samples by iteratively peeling
onion-like layers based on Euclidean distance from the centroid of `X`.
The outer layers (farthest from the centroid) go to the training set; the
next-outermost to the test set; remaining samples are assigned randomly in
the requested proportion.

This is the X-only counterpart of [`XYOnionSplit`](@ref): target values are not
used. The split sizes are approximate: rounding in each layer means the final
train/test counts may differ slightly from the requested percentages.

# Fields
- `n_layers::Int`: Number of onion layers (default: `3`)
- `metric::Distances.SemiMetric`: Distance metric for `X` (default: `Euclidean()`):
  `Euclidean()`, `WeightedEuclidean(w)`, `Mahalanobis(Q)` or
  [`EmpiricalMahalanobis()`](@ref). Other metrics throw a `SplitParameterError`,
  because the algorithm orthogonalises samples with an inner product. The keyword
  `metric_X` is deprecated: `metric_X = nothing` is `metric = EmpiricalMahalanobis()`.

# Examples
```julia
res = partition(X, OnionSplit(); train = 70, test = 30)
res = partition(X, OnionSplit(; metric = EmpiricalMahalanobis()); train = 70, test = 30)
X_train, X_test = splitdata(res, X)
```

# See also
[`XYOnionSplit`](@ref), the joint X–y variant of this algorithm.

# References
- [Gallagher and O'Sullivan, Eigenvector Research technical report (2020)](@cite gallagherSelection20)
"""
struct OnionSplit <: AbstractSplitStrategy
    n_layers::Int
    metric::Distances.SemiMetric
    function OnionSplit(n_layers::Integer, metric::Distances.SemiMetric)
        _check_at_least("OnionSplit", "n_layers", n_layers, 0)
        return new(n_layers, _onion_metric("OnionSplit", metric, _MetricUnset()))
    end
end

OnionSplit(; n_layers::Int = 3, metric = _MetricUnset(), metric_X = _MetricUnset()) =
    OnionSplit(n_layers, _onion_metric("OnionSplit", metric, metric_X))
OnionSplit(n_layers::Integer, metric_X::Nothing) = OnionSplit(; n_layers, metric_X)

consumes(::OnionSplit) = (:data,)
fallback_from_data(::OnionSplit) = ()
_stacks_vector_data(::OnionSplit) = true

function _partition(
        X,
        s::OnionSplit;
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    Xw = _onion_features(X, s.metric)
    train_idx, test_idx = _onion_partition!(Xw, nothing, n_train, n_test, s.n_layers, rng)
    return TrainTestSplit(train_idx, test_idx)
end
