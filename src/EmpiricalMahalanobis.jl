using Distances

"""
    EmpiricalMahalanobis() <: Distances.Metric

Mahalanobis distance with the covariance of the data being split, estimated when the
split runs. Pass it as `metric` (or `metric_X` for [`SPXYSplit`](@ref)) to any
distance-based strategy.

Each strategy uses the covariance of the samples it receives: in a three-way
`partition(X, alg, val_alg; ...)` the validation strategy sees only the first
strategy's training pool. To fix the covariance yourself, pass
`Distances.Mahalanobis(Q)` with `Q` the inverse covariance.

The data must have more samples than features + 1; with fewer, every Mahalanobis
distance is the same. Reduce the number of features first, e.g. with PCA. Distance
thresholds such as `distance_cutoff` are then in Mahalanobis units.

# Examples
```julia
res = partition(X, KennardStoneSplit(; metric = EmpiricalMahalanobis()); train = 80, test = 20)
res = partition(X, SPXYSplit(; metric_X = EmpiricalMahalanobis()); target = y, train = 80, test = 20)
```
"""
struct EmpiricalMahalanobis <: Distances.Metric end

(::EmpiricalMahalanobis)(a, b) = throw(
    ArgumentError(
        "EmpiricalMahalanobis has no fixed covariance, so it only works as the metric of a split. " *
            "Use Distances.Mahalanobis(Q) to evaluate distances directly.",
    ),
)

"""
    _resolve_metric(X, metric) -> (X, metric)

`X` and `metric` unchanged, or for [`EmpiricalMahalanobis`](@ref) the
Mahalanobis-transformed `X` as a matrix with `Euclidean()`.
"""
_resolve_metric(X, metric::Distances.SemiMetric) = (X, metric)

function _resolve_metric(X, ::EmpiricalMahalanobis)
    M = X isa AbstractVector{<:AbstractVector} ? stack(X) : X
    M isa AbstractMatrix || throw(
        SplitInputError(
            "EmpiricalMahalanobis needs a features × samples matrix or a vector of feature vectors, " *
                "got $(typeof(X)).",
        ),
    )
    F, N = size(M)
    N > F + 1 || throw(
        SplitInputError(
            "EmpiricalMahalanobis needs more samples than features + 1, got $N samples and $F features: " *
                "with fewer, every Mahalanobis distance is the same. Reduce the number of features first, " *
                "e.g. with PCA.",
        ),
    )
    return mahalanobis_transform(M), Euclidean()
end

distance_matrix(X, metric::EmpiricalMahalanobis) = distance_matrix(_resolve_metric(X, metric)...)
# Without this method, matrix input is ambiguous with distance_matrix(::AbstractMatrix, ::SemiMetric).
distance_matrix(X::AbstractMatrix, metric::EmpiricalMahalanobis) =
    distance_matrix(_resolve_metric(X, metric)...)
