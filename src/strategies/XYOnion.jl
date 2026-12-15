"""
    XYOnionSplit(; n_layers = 3, metric = Euclidean()) <: AbstractSplitStrategy

XY-Onion algorithm for train/test splitting.

Combines the SPXY joint X–y distance with the Onion layered-sampling strategy.
The dataset is peeled in `n_layers` concentric shells: in each layer, the outermost
samples (farthest from the centroid in the combined X–y space) are selected for the
training set and the next-outermost for the test set.  Remaining samples after all
layers are assigned randomly in the requested proportion.

The split sizes are approximate: rounding in each layer means the final train/test
counts may differ by a few samples from the requested percentages.

# Fields
- `n_layers::Int`: Number of onion layers (default: `3`)
- `metric::Distances.SemiMetric`: Distance metric for `X` (default: `Euclidean()`):
  `Euclidean()`, `WeightedEuclidean(w)`, `Mahalanobis(Q)` or
  [`EmpiricalMahalanobis()`](@ref), the latter matching the `mahalanobis=1` flag of
  the original MATLAB implementation. Other metrics throw a `SplitParameterError`,
  because the algorithm orthogonalises samples with an inner product. The keyword
  `metric_X` is deprecated: `metric_X = nothing` is `metric = EmpiricalMahalanobis()`.

# Examples
```julia
res = partition(X, XYOnionSplit(); target = y, train = 70, test = 30)
res = partition(X, XYOnionSplit(; metric = EmpiricalMahalanobis()); target = y, train = 70, test = 30)
X_train, X_test = splitdata(res, X)
```

# See also
[`OnionSplit`](@ref), the X-only variant of this algorithm.

# References
- [Ezenarro, Anal. Chim. Acta 1364, 344229 (2025)](@cite ezenarroXYOnion25)
"""
struct XYOnionSplit <: AbstractSplitStrategy
    n_layers::Int
    metric::Distances.SemiMetric
    function XYOnionSplit(n_layers::Integer, metric::Distances.SemiMetric)
        _check_at_least("XYOnionSplit", "n_layers", n_layers, 0)
        return new(n_layers, _onion_metric("XYOnionSplit", metric, _MetricUnset()))
    end
end

XYOnionSplit(; n_layers::Int = 3, metric = _MetricUnset(), metric_X = _MetricUnset()) =
    XYOnionSplit(n_layers, _onion_metric("XYOnionSplit", metric, metric_X))
XYOnionSplit(n_layers::Integer, metric_X::Nothing) = XYOnionSplit(; n_layers, metric_X)

consumes(::XYOnionSplit) = (:data, :target)
fallback_from_data(::XYOnionSplit) = ()
_stacks_vector_data(::XYOnionSplit) = true

function _partition(
        X,
        s::XYOnionSplit;
        target,
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    Xw = _onion_features(X, s.metric)
    all(isfinite, target) || throw(
        SplitInputError("XYOnionSplit needs a finite target. Remove or impute NaN and Inf values first."),
    )
    yf = Float64.(target)
    train_idx, test_idx = _onion_partition!(Xw, yf, n_train, n_test, s.n_layers, rng)
    return TrainTestSplit(train_idx, test_idx)
end
