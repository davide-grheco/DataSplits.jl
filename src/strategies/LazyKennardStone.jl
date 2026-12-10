using Distances

"""
    LazyKennardStoneSplit <: AbstractSplitStrategy

Memory-efficient Kennard-Stone (CADEX) algorithm. Computes distances
on-the-fly (O(N) storage) rather than precomputing the full N×N matrix.

# Fields
- `metric::Distances.SemiMetric`: Distance metric (default: `Euclidean()`)

# Examples
```julia
res = partition(X, LazyKennardStoneSplit(); train = 80, test = 20)
X_train, X_test = splitdata(res, X)
```
"""
struct LazyKennardStoneSplit{M <: Distances.SemiMetric} <: AbstractSplitStrategy
    metric::M
end

LazyKennardStoneSplit() = LazyKennardStoneSplit(Euclidean())

"""
    LazyCADEXSplit

Alias for [`LazyKennardStoneSplit`](@ref).
"""
const LazyCADEXSplit = LazyKennardStoneSplit

consumes(::LazyKennardStoneSplit) = (:data,)
fallback_from_data(::LazyKennardStoneSplit) = ()

function _partition(
        data,
        s::LazyKennardStoneSplit;
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    order = kennard_stone_order(LazyDistances(data, _squared_metric(s.metric)))
    return TrainTestSplit(order[1:n_train], order[(n_train + 1):end])
end
