"""
    XYOnionSplit <: AbstractSplitStrategy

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
- `metric_X::Union{Nothing,Distances.SemiMetric}`: Distance metric for `X`.
  `nothing` computes Mahalanobis distance via eigendecomposition of the data
  covariance at split time (equivalent to the `mahalanobis=1` flag in the original
  MATLAB implementation).  `Euclidean()` (default) uses standard Euclidean distance.

# Examples
```julia
res = partition(X, XYOnionSplit(); target = y, train = 70, test = 30)
res = partition(X, XYOnionSplit(; metric_X = nothing); target = y, train = 70, test = 30)
X_train, X_test = splitdata(res, X)
```

# References
Ezenarro, J. et al. (2025). *Analytica Chimica Acta*, 344229.
https://doi.org/10.1016/j.aca.2025.344229

# See also
[`OnionSplit`](@ref), the X-only variant of this algorithm.
"""
struct XYOnionSplit <: AbstractSplitStrategy
    n_layers::Int
    metric_X::Union{Nothing, Distances.SemiMetric}
end

XYOnionSplit(; n_layers::Int = 3, metric_X = Euclidean()) = XYOnionSplit(n_layers, metric_X)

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
    Xw = _onion_features(X, s.metric_X)
    all(isfinite, target) || throw(
        SplitInputError("XYOnionSplit needs a finite target. Remove or impute NaN and Inf values first."),
    )
    yf = Float64.(target)
    train_idx, test_idx = _onion_partition!(Xw, yf, n_train, n_test, s.n_layers, rng)
    return TrainTestSplit(train_idx, test_idx)
end
