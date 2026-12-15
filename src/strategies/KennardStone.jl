using Distances, MLUtils

"""
    KennardStoneSplit(; metric = Euclidean(), lazy = false) <: AbstractSplitStrategy
    KennardStoneSplit(metric; lazy = false)

Kennard–Stone (CADEX) algorithm for train/test splitting.

By default the full N×N distance matrix is computed first. With `lazy = true`,
distances are computed when needed instead: O(N) memory, at the cost of computing
each distance several times. Both select the same samples.

# Fields
- `metric::Distances.SemiMetric`: Distance metric (default: `Euclidean()`)
- `lazy::Bool`: Compute distances when needed (default: `false`)

# Examples
```julia
res = partition(X, KennardStoneSplit(); train = 80, test = 20)
X_train, X_test = splitdata(res, X)

res = partition(X, KennardStoneSplit(; metric = Cityblock()); train = 70, test = 30)
res = partition(X, KennardStoneSplit(; lazy = true); train = 70, test = 30)
```

# References
- [Kennard and Stone, Technometrics 11, 137 (1969)](@cite kennardComputer69)
"""
struct KennardStoneSplit{M <: Distances.SemiMetric} <: AbstractSplitStrategy
    metric::M
    lazy::Bool
end

KennardStoneSplit(metric::Distances.SemiMetric; lazy::Bool = false) =
    KennardStoneSplit(metric, lazy)
KennardStoneSplit(; metric::Distances.SemiMetric = Euclidean(), lazy::Bool = false) =
    KennardStoneSplit(metric, lazy)

"""
    CADEXSplit

Alias for [`KennardStoneSplit`](@ref).
"""
const CADEXSplit = KennardStoneSplit

consumes(::KennardStoneSplit) = (:data,)
fallback_from_data(::KennardStoneSplit) = ()
_stacks_vector_data(s::KennardStoneSplit) = !s.lazy

function _partition(
        data,
        s::KennardStoneSplit;
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    X, metric = _resolve_metric(data, s.metric)
    order = kennard_stone_order(_distances(X, _squared_metric(metric); s.lazy))
    return TrainTestSplit(order[1:n_train], order[(n_train + 1):end])
end

"""
    kennard_stone_order(d::AbstractDistances) -> Vector{Int}

All sample indices in Kennard-Stone selection order: the most distant pair first, then
repeatedly the sample whose nearest selected sample is farthest away.
"""
function kennard_stone_order(d::AbstractDistances)
    N = nsamples(d)
    i, j = most_distant_pair(d)
    order = Vector{Int}(undef, N)
    order[1] = i
    order[2] = j
    min_dists = init_min_dists(d, (i, j))
    for k in 3:N
        next_i = argmax_nonan(min_dists)
        order[k] = next_i
        min_dists[next_i] = -Inf
        update_min_dists!(min_dists, d, next_i)
    end
    return order
end
