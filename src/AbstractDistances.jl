using Distances
using MLUtils: numobs

"""
    AbstractDistances

Pairwise distances between samples. `PrecomputedDistances` holds an N×N matrix;
`LazyDistances` evaluates a metric on demand.

Methods: `nsamples`, `most_distant_pair`, `init_min_dists`, `update_min_dists!`.
"""
abstract type AbstractDistances end

struct PrecomputedDistances{M <: AbstractMatrix} <: AbstractDistances
    D::M
end

struct LazyDistances{T, M <: Distances.SemiMetric} <: AbstractDistances
    data::T
    metric::M
end

"""
    _distances(X, metric; lazy) -> AbstractDistances

Distances between the samples of `X`, precomputed unless `lazy` is `true`.
"""
_distances(X, metric; lazy::Bool) =
    lazy ? LazyDistances(X, metric) : PrecomputedDistances(distance_matrix(X, metric))

nsamples(d::PrecomputedDistances) = size(d.D, 1)
nsamples(d::LazyDistances) = numobs(d.data)

"""
    init_min_dists(d::AbstractDistances, references) -> Vector

Each sample's distance to the nearest of `references` (one index or an iterable of
them), with `-Inf` at the `references`.
"""
function init_min_dists(d::AbstractDistances, references)
    min_dists = fill(Inf, nsamples(d))
    for r in references
        min_dists[r] = -Inf
    end
    for r in references
        update_min_dists!(min_dists, d, r)
    end
    return min_dists
end

"""
    most_distant_pair(d::AbstractDistances) -> (i, j)

Indices `i < j` of the most distant pair; ties go to the first pair in column-major order.
Throws a `SplitInputError` if any distance is NaN.
"""
function most_distant_pair(d::PrecomputedDistances)
    D = d.D
    n = size(D, 1)
    max_d = -Inf
    best_i, best_j = 1, 2
    @inbounds for i in 1:(n - 1), j in (i + 1):n
        dist = D[j, i]
        isnan(dist) && throw(_nan_distance_error(i, j))
        if dist > max_d
            max_d = dist
            best_i, best_j = i, j
        end
    end
    return best_i, best_j
end

function most_distant_pair(d::LazyDistances)
    max_d, best_i, best_j = -Inf, 1, 2
    n = numobs(d.data)
    for i in 1:(n - 1)
        x = _obs(d.data, i)
        for j in (i + 1):n
            dist = Distances.evaluate(d.metric, x, _obs(d.data, j))
            isnan(dist) && throw(_nan_distance_error(i, j))
            if dist > max_d
                max_d, best_i, best_j = dist, i, j
            end
        end
    end
    return best_i, best_j
end

_nan_distance_error(i, j) = SplitInputError(
    "The distance between samples $i and $j is NaN. Check the data for NaN values, " *
        "for all-zero samples with CosineDist, and for constant samples with CorrDist.",
)

"""
    update_min_dists!(min_dists, d::AbstractDistances, k) -> min_dists
    update_min_dists!(min_dists, d::AbstractDistances, k, indices) -> min_dists

Update `min_dists`, the distance from each sample to its nearest reference sample, after
adding sample `k` to the references. Entries equal to `-Inf` are unchanged. If `indices`
is given, only the entries in `indices` are guaranteed to be updated.
"""
update_min_dists!(min_dists, d::PrecomputedDistances, k, indices) =
    update_min_dists!(min_dists, d, k)

function update_min_dists!(min_dists, d::LazyDistances, k, indices)
    ref = _obs(d.data, k)
    @inbounds for i in indices
        dist = Distances.evaluate(d.metric, ref, _obs(d.data, i))
        if dist < min_dists[i]
            min_dists[i] = dist
        end
    end
    return min_dists
end

function update_min_dists!(min_dists, d::PrecomputedDistances, k)
    col = @view d.D[:, k]
    @inbounds @simd for i in eachindex(min_dists, col)
        min_dists[i] = min(min_dists[i], col[i])
    end
    return min_dists
end

function update_min_dists!(min_dists, d::LazyDistances, k)
    ref = _obs(d.data, k)
    @inbounds for i in eachindex(min_dists)
        if min_dists[i] != -Inf
            dist = Distances.evaluate(d.metric, ref, _obs(d.data, i))
            if dist < min_dists[i]
                min_dists[i] = dist
            end
        end
    end
    return min_dists
end
