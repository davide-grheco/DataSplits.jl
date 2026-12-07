using Distances, Random, MLUtils
import MLUtils: getobs, numobs

"""
    LazyOptiSimSplit <: AbstractSplitStrategy

Memory-efficient, lazy implementation of the OptiSim (Clark 1997) dissimilarity
selection strategy. Computes distances on-the-fly; avoids the full N×N matrix.

# Fields
- `max_subsample_size::Int`: Size of the temporary candidate subsample (default: 10)
- `distance_cutoff::Float64`: Similarity threshold (default: 0.35)
- `metric::Distances.SemiMetric`: Distance metric (default: `Euclidean()`)

# Notes
Emits the same undershoot warning as [`OptiSimSplit`](@ref) under
`_id = :datasplits_optisim_undershoot` when `distance_cutoff` exhausts the
candidate pool before reaching `n_train`. See `?OptiSimSplit` for the
silencing recipe.

# References
- Clark, R. D. (1997). OptiSim: An Extended Dissimilarity Selection Method for Finding
  Diverse Representative Subsets. *J. Chem. Inf. Comput. Sci.*, 37(6), 1181–1188.

# Examples
```julia
res = partition(X, LazyOptiSimSplit(); train = 70, test = 30)
X_train, X_test = splitdata(res, X)
```
"""
struct LazyOptiSimSplit{M <: Distances.SemiMetric} <: AbstractSplitStrategy
    max_subsample_size::Int
    distance_cutoff::Float64
    metric::M
end

function LazyOptiSimSplit(;
        max_subsample_size = 10,
        distance_cutoff = 0.35,
        metric = Euclidean(),
    )
    _check_max_subsample_size(max_subsample_size)
    _check_distance_cutoff(distance_cutoff)
    return LazyOptiSimSplit(max_subsample_size, Float64(distance_cutoff), metric)
end

consumes(::LazyOptiSimSplit) = (:data,)
fallback_from_data(::LazyOptiSimSplit) = ()

function _partition(
        X,
        s::LazyOptiSimSplit;
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    metric, cutoff = _optisim_metric(s.metric, s.distance_cutoff)
    return _optisim_partition(LazyDistances(X, metric), s, cutoff, n_train, rng)
end
