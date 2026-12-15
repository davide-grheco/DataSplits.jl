using Distances, LinearAlgebra, Statistics

"""
    PuchweinSplit(; pc = 0.95) <: AbstractSplitStrategy

Puchwein (1988) calibration-set selection for train/test splitting.

The samples are projected on their leading principal components, with each
component scaled to unit variance, so distances are Mahalanobis distances in the
retained component space. Taken from the outside in (largest distance to the centre
first), a sample is selected unless it lies within a limiting distance of an already
selected one. The limiting distance is found by bisection so that at least `n_train`
samples are selected; the training set is the first `n_train` of them and the rest is
the test set.

# Fields
- `pc::Real`: Principal components kept. A float in `(0, 1]` keeps the fewest
  components explaining at least that fraction of the variance (default: `0.95`; `1.0`
  keeps every non-degenerate component); an integer keeps that many components.

# Notes
- Split sizes are exact.
- Precomputes the full N×N distance matrix (O(N²) memory).
- Every kept component counts equally, so a component that is mostly noise weighs as
  much as the first one. Keep `pc` below `1.0` on noisy data.

# Examples
```julia
res = partition(X, PuchweinSplit(); train = 70, test = 30)
X_train, X_test = splitdata(res, X)

res = partition(X, PuchweinSplit(; pc = 5); train = 70, test = 30)
```

# References
- [Puchwein, Anal. Chem. 60, 569 (1988)](@cite puchweinSelection88)
"""
struct PuchweinSplit{T <: Real} <: AbstractSplitStrategy
    pc::T
    function PuchweinSplit(pc::T) where {T <: Real}
        (pc isa Bool ? false : pc isa Integer ? pc >= 1 : 0 < pc <= 1) || throw(
            SplitParameterError(
                "PuchweinSplit requires pc in (0, 1] (a fraction of the variance) or an integer ≥ 1 " *
                    "(a number of components), got pc=$pc.",
            ),
        )
        return new{T}(pc)
    end
end

PuchweinSplit(; pc::Real = 0.95) = PuchweinSplit(pc)

consumes(::PuchweinSplit) = (:data,)
fallback_from_data(::PuchweinSplit) = ()
_stacks_vector_data(::PuchweinSplit) = true

function _partition(
        X,
        s::PuchweinSplit;
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    scores = puchwein_scores(X, s.pc)
    order = sortperm(vec(sum(abs2, scores; dims = 1)); rev = true)
    D = distance_matrix(scores, Euclidean())
    train = puchwein_train(D, order, n_train)
    selected = falses(length(order))
    selected[train] .= true
    return TrainTestSplit(train, filter(i -> !selected[i], order))
end

"""
    puchwein_scores(X, pc) -> Matrix

Principal-component scores of the samples (columns) of `X`, one row per kept
component, each row scaled to the same variance.
"""
function puchwein_scores(X::AbstractMatrix, pc::Real)
    Xc = X .- mean(X; dims = 2)
    F = svd(Xc)
    tol = isempty(F.S) ? zero(eltype(F.S)) : maximum(F.S) * maximum(size(Xc)) * eps(eltype(F.S))
    n_nonzero = count(>(tol), F.S)
    n_nonzero == 0 && return zeros(0, size(X, 2))
    n_components = if pc isa Integer
        min(pc, n_nonzero)
    else
        explained = cumsum(F.S[1:n_nonzero] .^ 2) ./ sum(abs2, F.S[1:n_nonzero])
        pc == 1 ? n_nonzero : something(findfirst(>=(pc), explained), n_nonzero)
    end
    return permutedims(F.V[:, 1:n_components])
end

"""
    puchwein_selection(D, order, limit) -> Vector{Int}

Samples taken in `order`, skipping any closer than `limit` (by the distance matrix
`D`) to one already taken.
"""
function puchwein_selection(D::AbstractMatrix, order::AbstractVector{Int}, limit::Real)
    excluded = falses(size(D, 1))
    selected = Int[]
    for i in order
        excluded[i] && continue
        push!(selected, i)
        @inbounds for j in axes(D, 1)
            D[j, i] < limit && (excluded[j] = true)
        end
    end
    return selected
end

"""
    puchwein_train(D, order, n_train) -> Vector{Int}

The first `n_train` samples of [`puchwein_selection`](@ref) at a limiting distance,
found by bisection, that selects at least `n_train` samples.
"""
function puchwein_train(D::AbstractMatrix, order::AbstractVector{Int}, n_train::Integer)
    lo = 0.0
    hi = nextfloat(Float64(maximum(D; init = 0.0)))
    widest = puchwein_selection(D, order, hi)
    length(widest) >= n_train && return widest[1:n_train]
    selection = puchwein_selection(D, order, lo)
    for _ in 1:64
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        candidate = puchwein_selection(D, order, mid)
        if length(candidate) >= n_train
            lo, selection = mid, candidate
        else
            hi = mid
        end
    end
    return selection[1:n_train]
end
