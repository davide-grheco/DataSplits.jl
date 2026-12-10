using Distances, MLUtils

"""
    KennardStoneSplit <: AbstractSplitStrategy

In-memory Kennard-Stone (CADEX) algorithm for train/test splitting.

Precomputes the full N×N distance matrix; prefer `LazyKennardStoneSplit`
for large datasets where that is prohibitive.

# Fields
- `metric::Distances.SemiMetric`: Distance metric (default: `Euclidean()`)

# Examples
```julia
res = partition(X, KennardStoneSplit(); train = 80, test = 20)
X_train, X_test = splitdata(res, X)

res = partition(X, KennardStoneSplit(Cityblock()); train = 70, test = 30)
```
"""
struct KennardStoneSplit <: AbstractSplitStrategy
    metric::Distances.SemiMetric
end

KennardStoneSplit() = KennardStoneSplit(Euclidean())

"""
    CADEXSplit

Alias for [`KennardStoneSplit`](@ref).
"""
const CADEXSplit = KennardStoneSplit

consumes(::KennardStoneSplit) = (:data,)
fallback_from_data(::KennardStoneSplit) = ()

function _partition(
        data,
        s::KennardStoneSplit;
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    D = distance_matrix(data, _squared_metric(s.metric))
    train_pos, test_pos = kennard_stone_from_distance_matrix(D, n_train)
    return TrainTestSplit(train_pos, test_pos)
end

function _partition(
        data::AbstractVector{<:AbstractVector},
        s::KennardStoneSplit;
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    return _partition(stack(data), s; n_train, n_test, rng)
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

function kennard_stone_from_distance_matrix(D::AbstractMatrix, n_train::Integer)
    order = kennard_stone_order(PrecomputedDistances(D))
    return order[1:n_train], order[(n_train + 1):end]
end
