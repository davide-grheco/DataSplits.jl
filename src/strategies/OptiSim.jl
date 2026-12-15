using Distances, Random

"""
    OptiSimSplit(; max_subsample_size=10, distance_cutoff=0.35, metric=Euclidean(), lazy=false)

OptiSim K-dissimilarity selection for train/test splitting.

# Fields
- `max_subsample_size::Int`: Size of the temporary candidate subsample; `0` uses
  every remaining candidate
- `distance_cutoff::Float64`: Two points are "similar" if their distance < `distance_cutoff`
- `metric::Distances.SemiMetric`: Distance metric (default: `Euclidean()`)
- `lazy::Bool`: Compute distances when needed (default: `false`)

With `lazy = true`, distances are computed when needed instead of as a full N×N
matrix first (O(N) memory). Both select the same samples for the same `rng`.

# Notes
When `distance_cutoff` is restrictive relative to the data, the candidate pool may
exhaust before `n_train` samples have been selected. The train cohort is then
returned smaller than requested and a `@warn` is emitted with
`_id = :datasplits_optisim_undershoot` and `_group = :datasplits`.

To silence this warning for a batch of splits, filter by id (e.g. with
`LoggingExtras.EarlyFilteredLogger`):

```julia
using Logging, LoggingExtras
silent = EarlyFilteredLogger(log -> log.id !== :datasplits_optisim_undershoot,
                             current_logger())
with_logger(silent) do
    # repeated partition(...) calls here emit no undershoot warnings
end
```

# Examples
```julia
res = partition(X, OptiSimSplit(; max_subsample_size=10); train=70, test=30)
X_train, X_test = splitdata(res, X)

res = partition(X, OptiSimSplit(; lazy = true); train=70, test=30)
```

# See also
[`MinimumDissimilaritySplit`](@ref), [`MaximumDissimilaritySplit`](@ref)

# References
- [Clark, J. Chem. Inf. Comput. Sci. 37, 1181 (1997)](@cite clarkOptiSim97)
"""
struct OptiSimSplit{M <: Distances.SemiMetric} <: AbstractSplitStrategy
    max_subsample_size::Int
    distance_cutoff::Float64
    metric::M
    lazy::Bool
    function OptiSimSplit(
            max_subsample_size::Real,
            distance_cutoff::Real,
            metric::M,
            lazy::Bool,
        ) where {M <: Distances.SemiMetric}
        _check_at_least("OptiSimSplit", "max_subsample_size", max_subsample_size, 0)
        _check_at_least("OptiSimSplit", "distance_cutoff", distance_cutoff, 0)
        return new{M}(max_subsample_size, distance_cutoff, metric, lazy)
    end
end

OptiSimSplit(;
    max_subsample_size = 10,
    distance_cutoff = 0.35,
    metric::Distances.SemiMetric = Euclidean(),
    lazy::Bool = false,
) = OptiSimSplit(max_subsample_size, distance_cutoff, metric, lazy)

consumes(::OptiSimSplit) = (:data,)
fallback_from_data(::OptiSimSplit) = ()

function _partition(
        X,
        s::OptiSimSplit;
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    X, resolved = _resolve_metric(X, s.metric)
    metric, cutoff = _optisim_metric(resolved, s.distance_cutoff)
    d = _distances(X, metric; s.lazy)
    return _optisim_partition(d, s, cutoff, n_train, rng)
end

function _optisim_partition(d::AbstractDistances, s, cutoff, n_train, rng)
    train_pos = optisim_select(d, n_train, s.max_subsample_size, cutoff; rng)
    _warn_undershoot(length(train_pos), n_train; id = :datasplits_optisim_undershoot) do
        "OptiSim: selected $(length(train_pos))/$n_train training samples; " *
            "distance_cutoff=$(s.distance_cutoff) exhausted the candidate pool. " *
            "Lower `distance_cutoff`, reduce `train`, or silence this warning by its " *
            "`_id` (see `?OptiSimSplit`)."
    end
    return TrainTestSplit(train_pos, complement(nsamples(d), train_pos))
end

"""
    optisim_select(d::AbstractDistances, n_select, max_subsample_size, cutoff; rng) -> Vector{Int}

Up to `n_select` samples in OptiSim selection order, stopping early once every other
sample is closer than `cutoff` to a selected one.
"""
function optisim_select(
        d::AbstractDistances, n_select::Integer, max_subsample_size::Integer, cutoff::Real; rng,
    )
    N = nsamples(d)
    M = min(n_select, N)

    candidates = collect(1:N)
    idx = rand(rng, 1:N)
    first_sel = candidates[idx]
    candidates[idx] = candidates[end]
    pop!(candidates)
    selected = [first_sel]
    sizehint!(selected, M)

    # Invariant: every candidate has min_dists >= cutoff.
    min_dists = init_min_dists(d, first_sel)
    _prune_similar!(candidates, min_dists, cutoff)

    while length(selected) < M && !isempty(candidates)
        nc = length(candidates)
        k = max_subsample_size == 0 ? nc : min(max_subsample_size, nc)
        if k < nc
            @inbounds for j in 1:k
                ri = rand(rng, j:nc)
                candidates[j], candidates[ri] = candidates[ri], candidates[j]
            end
        end

        best_idx = 1
        best_score = min_dists[candidates[1]]
        @inbounds for j in 2:k
            sc = min_dists[candidates[j]]
            if sc > best_score
                best_score = sc
                best_idx = j
            end
        end

        best = candidates[best_idx]
        candidates[best_idx] = candidates[end]
        pop!(candidates)
        push!(selected, best)

        update_min_dists!(min_dists, d, best, candidates)
        _prune_similar!(candidates, min_dists, cutoff)
    end

    return selected
end
