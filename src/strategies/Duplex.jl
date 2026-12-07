using Distances

"""
    DuplexSplit(metric = Euclidean(); lazy = false) <: AbstractSplitStrategy

Duplex algorithm for train/test splitting.

Unlike Kennard–Stone, which only ensures the *training* set covers the feature
space, Duplex builds both cohorts **simultaneously**: the training and test sets are
constructed in parallel via alternating maximin selection, so each independently
covers the data space.

Starts by assigning the globally most distant pair to train and test respectively,
then alternately adds to each cohort the unassigned sample that maximises the minimum
distance to that cohort's existing members.

# Fields
- `metric::Distances.SemiMetric`: Distance metric (default: `Euclidean()`)
- `lazy::Bool`: Compute distances when needed (default: `false`)

# Notes
- Split sizes are exact: `n_train` and `n_test` are filled precisely.
- By default the full N×N distance matrix is computed first (O(N²) memory). With
  `lazy = true`, distances are computed when needed instead (O(N) memory). Both
  select the same samples.

# Examples
```julia
res = partition(X, DuplexSplit(); train = 70, test = 30)
X_train, X_test = splitdata(res, X)

res = partition(X, DuplexSplit(Mahalanobis(inv(cov(X; dims=2)))); train = 0.8, test = 0.2)
res = partition(X, DuplexSplit(; lazy = true); train = 70, test = 30)
```

# See also
[`KennardStoneSplit`](@ref)

# References
Snee, R. D. Validation of Regression Models: Methods and Examples.
*Technometrics* 1977, 19(4), 415–428. <https://doi.org/10.2307/1267881>.
"""
struct DuplexSplit{M <: Distances.SemiMetric} <: AbstractSplitStrategy
    metric::M
    lazy::Bool
end

DuplexSplit(metric::Distances.SemiMetric = Euclidean(); lazy::Bool = false) =
    DuplexSplit(metric, lazy)

consumes(::DuplexSplit) = (:data,)
fallback_from_data(::DuplexSplit) = ()

# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

"""
    duplex_select(d::AbstractDistances, n_train, n_test) -> (train, test)

Duplex selection: the most distant pair seeds train and test, then each set in turn
takes the free sample farthest from its own nearest member.
"""
function duplex_select(d::AbstractDistances, n_train::Integer, n_test::Integer)
    i, j = most_distant_pair(d)

    train = Vector{Int}(undef, n_train)
    test = Vector{Int}(undef, n_test)
    train[1] = i
    test[1] = j

    min_dist_train = init_min_dists(d, i)
    min_dist_test = init_min_dists(d, j)
    min_dist_train[j] = min_dist_test[i] = -Inf

    for n in 2:max(n_train, n_test)
        if n <= n_train
            k = argmax_nonan(min_dist_train)
            train[n] = k
            min_dist_train[k] = min_dist_test[k] = -Inf
            update_min_dists!(min_dist_train, d, k)
        end
        if n <= n_test
            k = argmax_nonan(min_dist_test)
            test[n] = k
            min_dist_train[k] = min_dist_test[k] = -Inf
            update_min_dists!(min_dist_test, d, k)
        end
    end

    return train, test
end

"""
    duplex_from_distance_matrix(D, n_train, n_test) -> (train, test)

Duplex selection on a precomputed N×N distance matrix `D`.
"""
duplex_from_distance_matrix(D::AbstractMatrix, n_train::Integer, n_test::Integer) =
    duplex_select(PrecomputedDistances(D), n_train, n_test)

# ---------------------------------------------------------------------------
# _partition methods
# ---------------------------------------------------------------------------

function _partition(
        data,
        s::DuplexSplit;
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    X = s.lazy ? data : _stack_vectors(data)
    d = _distances(X, _squared_metric(s.metric); s.lazy)
    return TrainTestSplit(duplex_select(d, n_train, n_test)...)
end
