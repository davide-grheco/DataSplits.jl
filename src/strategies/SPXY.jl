using Statistics: cov
using Distances
using MLUtils
import MLUtils: numobs

"""
    SPXYSplit(; metric_X=Euclidean(), metric_y=Euclidean(), lazy=false)
    SPXYSplit(metric_X, metric_y; lazy=false)

Sample set Partitioning based on joint X–Y distance (SPXY).

A variant of Kennard–Stone where the joint distance is the sum of the pairwise
distances of `X` and of `y`, each divided by its maximum.

By default both N×N distance matrices are computed first. With `lazy = true`,
distances are computed when needed instead (O(N) memory). Both select the same
samples.

# Fields
- `metric_X::Distances.SemiMetric`: Distance metric for `X` (default: `Euclidean()`)
- `metric_y::Distances.SemiMetric`: Distance metric for `y` (default: `Euclidean()`)
- `lazy::Bool`: Compute distances when needed (default: `false`)

# Examples
```julia
res = partition(X, SPXYSplit(); target=y, train=70, test=30)

res = partition(X, SPXYSplit(; metric_X=Mahalanobis(inv(cov(X; dims=2))));
                target=y, train=70, test=30)
X_train, X_test = splitdata(res, X)

res = partition(X, SPXYSplit(; lazy = true); target=y, train=70, test=30)
```

# See also
[`KennardStoneSplit`](@ref) — the classical variant that uses only `X`.
"""
struct SPXYSplit{MX <: Distances.SemiMetric, MY <: Distances.SemiMetric} <:
    AbstractSplitStrategy
    metric_X::MX
    metric_y::MY
    lazy::Bool
end

SPXYSplit(metric_X::Distances.SemiMetric, metric_y::Distances.SemiMetric; lazy::Bool = false) =
    SPXYSplit(metric_X, metric_y, lazy)

SPXYSplit(; metric_X = Euclidean(), metric_y = Euclidean(), lazy::Bool = false) =
    SPXYSplit(metric_X, metric_y, lazy)

consumes(::SPXYSplit) = (:data, :target)
fallback_from_data(::SPXYSplit) = ()

"""
    MDKSSplit(; metric=nothing, lazy=false)

Minimum Dissimilarity Kennard–Stone (MDKS) split using Mahalanobis distance for `X`
and Euclidean distance for `y`: [`SPXYSplit`](@ref) with a Mahalanobis `X` metric.

# Fields
- `metric::Union{Nothing,Distances.PreMetric}`: Distance metric for `X`. When `nothing`
  (default), Mahalanobis distance is computed from the covariance of `X` at split time.
- `lazy::Bool`: Compute distances when needed, as for `SPXYSplit` (default: `false`)

# Examples
```julia
res = partition(X, MDKSSplit(); target=y, train=70, test=30)

res = partition(X, MDKSSplit(; metric=Mahalanobis(inv(cov(X; dims=2))));
                target=y, train=70, test=30)
X_train, X_test = splitdata(res, X)
```

# See also
[`SPXYSplit`](@ref)
"""
struct MDKSSplit{M <: Union{Nothing, PreMetric}} <: AbstractSplitStrategy
    metric::M
    lazy::Bool
end

MDKSSplit(; metric::Union{Nothing, PreMetric} = nothing, lazy::Bool = false) =
    MDKSSplit(metric, lazy)

consumes(::MDKSSplit) = (:data, :target)
fallback_from_data(::MDKSSplit) = ()

@inline function _norm_pairwise(X, metric)
    D = _to_float(distance_matrix(X, metric))
    # A NaN maximum would turn every entry of D into NaN.
    m = maximum(x -> isnan(x) ? zero(x) : x, D)
    return iszero(m) ? D : (D ./= m)
end

function _partition(
        X,
        s::SPXYSplit;
        target,
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    order = kennard_stone_order(_spxy_distances(X, target, s))
    return TrainTestSplit(order[1:n_train], order[(n_train + 1):end])
end

"""
    _spxy_distances(X, y, s::SPXYSplit) -> AbstractDistances

The SPXY distance `d_X / max d_X + d_y / max d_y`, maxima over all pairs. A zero
maximum (constant `X` or `y`) leaves that term at zero.
"""
function _spxy_distances(X, y, s::SPXYSplit)
    if s.lazy
        max_X, max_y = _find_max_distance_XY(X, y, s.metric_X, s.metric_y)
        metric = LazySPXYMetric(
            s.metric_X, s.metric_y, iszero(max_X) ? 1.0 : max_X, iszero(max_y) ? 1.0 : max_y,
        )
        return LazyDistances(XYObsTable(X, y), metric)
    end
    D = _norm_pairwise(X, s.metric_X)
    D .+= _norm_pairwise(y, s.metric_y)
    return PrecomputedDistances(D)
end

function _partition(
        X,
        s::MDKSSplit;
        target,
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    data, metric_X =
        s.metric === nothing ? (mahalanobis_transform(X), Euclidean()) : (X, s.metric)

    return _partition(
        data,
        SPXYSplit(metric_X, Euclidean(); s.lazy);
        target = target,
        n_train = n_train,
        n_test = n_test,
        rng = rng,
    )
end

function _find_max_distance_XY(X, y, metric_X, metric_y)
    N = numobs(X)
    max_dx = 0.0
    max_dy = 0.0
    for i in 1:(N - 1)
        xi = _obs(X, i)
        yi = y[i]
        for j in (i + 1):N
            xj = _obs(X, j)
            yj = y[j]
            dx = evaluate(metric_X, xi, xj)
            dy = evaluate(metric_y, yi, yj)
            # Not `max`, which would return NaN once any distance is NaN.
            dx > max_dx && (max_dx = dx)
            dy > max_dy && (max_dy = dy)
        end
    end
    return max_dx, max_dy
end

struct XYObsTable{TX, TY}
    X::TX
    y::TY
end

_obs(data::XYObsTable, i) = (obsview(data.X, i), data.y[i])
numobs(data::XYObsTable) = numobs(data.X)

struct LazySPXYMetric{MX <: Distances.SemiMetric, MY <: Distances.SemiMetric} <:
    Distances.SemiMetric
    metric_X::MX
    metric_y::MY
    max_X::Float64
    max_y::Float64
end

function Distances.evaluate(m::LazySPXYMetric, a, b)
    x1, y1 = a
    x2, y2 = b
    dx = Distances.evaluate(m.metric_X, x1, x2) / m.max_X
    dy = Distances.evaluate(m.metric_y, y1, y2) / m.max_y
    return dx + dy
end
