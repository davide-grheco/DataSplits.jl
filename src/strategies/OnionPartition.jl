using Distances, LinearAlgebra, Statistics

const _OnionMetric = Union{Euclidean, WeightedEuclidean, Mahalanobis, EmpiricalMahalanobis}

struct _MetricUnset end

"""
    _onion_metric(strategy_name, metric, deprecated_metric_X) -> Distances.SemiMetric

The metric an Onion strategy uses. Throws `SplitParameterError` for a metric that is
not a positive-definite linear transform of `X`, or for both arguments set.
"""
function _onion_metric(strategy_name::AbstractString, metric, deprecated_metric_X)
    if !(deprecated_metric_X isa _MetricUnset)
        metric isa _MetricUnset || throw(
            SplitParameterError("$strategy_name: pass `metric` or the deprecated `metric_X`, not both."),
        )
        Base.depwarn(
            "$strategy_name(; metric_X) is deprecated, use `metric`. `metric_X = nothing` is now " *
                "`metric = EmpiricalMahalanobis()`.",
            Symbol(strategy_name),
        )
        metric = deprecated_metric_X === nothing ? EmpiricalMahalanobis() : deprecated_metric_X
    end
    metric isa _MetricUnset && return Euclidean()
    metric isa Mahalanobis && !isposdef(Symmetric(metric.qmat)) && throw(
        SplitParameterError("$strategy_name: the matrix of Mahalanobis(Q) must be positive definite."),
    )
    metric isa _OnionMetric && return metric
    throw(
        SplitParameterError(
            "$strategy_name needs a metric that is a linear transform of X (Euclidean, WeightedEuclidean, " *
                "Mahalanobis or EmpiricalMahalanobis), because it orthogonalises samples with an " *
                "inner product. Got $metric.",
        ),
    )
end

"""
    _onion_features(X, metric) -> Matrix{Float64}

`X` as Float64, linearly transformed so that Euclidean distance on the result is
`metric` on `X`. Throws `SplitInputError` if `X` has NaN or Inf values.
"""
function _onion_features(X::AbstractMatrix, metric::_OnionMetric)
    all(isfinite, X) || throw(
        SplitInputError("Onion splits need finite data. Remove or impute NaN and Inf values first."),
    )
    return _onion_linear_map(_resolve_metric(Float64.(X), metric)...)
end

_onion_linear_map(X, ::Euclidean) = X
_onion_linear_map(X, m::WeightedEuclidean) = sqrt.(m.weights) .* X
_onion_linear_map(X, m::Mahalanobis) = cholesky(Symmetric(m.qmat)).U * X

function _onion_argmax_norm(X::AbstractMatrix, ::Nothing, n_active::Int, ::Nothing)
    F = size(X, 1)
    best = -Inf
    k = 1
    @inbounds for j in 1:n_active
        nX = 0.0
        @simd for f in 1:F
            nX = muladd(X[f, j], X[f, j], nX)
        end
        if nX > best
            best = nX
            k = j
        end
    end
    return k
end

# `norms_sq` must hold at least `n_active` elements: the loops are `@inbounds`.
function _onion_argmax_norm(
        X::AbstractMatrix,
        y::AbstractVector,
        n_active::Int,
        norms_sq::AbstractVector,
    )
    F = size(X, 1)
    max_nX = 0.0
    max_nY = 0.0
    @inbounds for j in 1:n_active
        nX = 0.0
        @simd for f in 1:F
            nX = muladd(X[f, j], X[f, j], nX)
        end
        norms_sq[j] = nX
        max_nX = max(max_nX, nX)
        max_nY = max(max_nY, y[j]^2)
    end
    inv_nX = max_nX > 0 ? 1.0 / max_nX : 0.0
    inv_nY = max_nY > 0 ? 1.0 / max_nY : 0.0
    best = -Inf
    k = 1
    @inbounds for j in 1:n_active
        s = muladd(y[j]^2, inv_nY, norms_sq[j] * inv_nX)
        if s > best
            best = s
            k = j
        end
    end
    return k
end

"""
    _onion_select_orthogonal(X, y, n_select) -> Vector{Int}

Select `n_select` outer samples from mean-centred `X` by iterative orthogonalisation,
scoring them on `X` and, unless it is `nothing`, on `y`.
"""
function _onion_select_orthogonal(
        X::AbstractMatrix, y::Union{Nothing, AbstractVector}, n_select::Int,
    )
    F, M = size(X)
    Xw = float.(X)
    yw = isnothing(y) ? nothing : float.(y)
    idx = collect(1:M)
    subset = Vector{Int}(undef, n_select)
    proj = Vector{Float64}(undef, M)
    norms_sq = isnothing(y) ? nothing : Vector{Float64}(undef, M)
    tmp_col = Vector{Float64}(undef, F)

    for i in 1:n_select
        n_active = M - i + 1
        k = _onion_argmax_norm(Xw, yw, n_active, norms_sq)
        subset[i] = idx[k]

        if k != n_active
            copyto!(tmp_col, view(Xw, :, k))
            copyto!(view(Xw, :, k), view(Xw, :, n_active))
            copyto!(view(Xw, :, n_active), tmp_col)
            idx[k], idx[n_active] = idx[n_active], idx[k]
            if !isnothing(yw)
                yw[k], yw[n_active] = yw[n_active], yw[k]
            end
        end

        if n_active > 1
            rx0 = view(Xw, :, n_active)
            nr2 = dot(rx0, rx0)
            if nr2 > 0
                Xrem = view(Xw, :, 1:(n_active - 1))
                pv = view(proj, 1:(n_active - 1))
                BLAS.gemv!('T', 1.0 / nr2, Xrem, rx0, 0.0, pv)
                BLAS.ger!(-1.0, rx0, pv, Xrem)
            end
            if !isnothing(yw)
                yw[1:(n_active - 1)] .-= yw[n_active]
            end
        end
    end
    return subset
end

function _onion_add_distances!(
        dX::AbstractVector,
        Xc::AbstractMatrix,
        col_norms_sq::AbstractVector,
        dots::AbstractVector,
        k::Int,
    )
    xsel = view(Xc, :, k)
    nsel_sq = dot(xsel, xsel)
    BLAS.gemv!('T', 1.0, Xc, xsel, 0.0, dots)
    @inbounds for j in eachindex(dX)
        dX[j] += sqrt(max(0.0, col_norms_sq[j] - 2 * dots[j] + nsel_sq))
    end
    return dX
end

function _onion_argmax_distance(dX::AbstractVector, dY::AbstractVector)
    max_dX = maximum(dX)
    max_dY = maximum(dY)
    inv_dX = max_dX > 0 ? 1.0 / max_dX : 0.0
    inv_dY = max_dY > 0 ? 1.0 / max_dY : 0.0
    best = -Inf
    k = 1
    @inbounds for j in eachindex(dX)
        s = muladd(dY[j], inv_dY, dX[j] * inv_dX)
        if s > best
            best = s
            k = j
        end
    end
    return k
end

_onion_argmax_distance(dX::AbstractVector, ::Nothing) = argmax_nonan(dX)

"""
    _onion_select_outer(X, y, n_select) -> Vector{Int}

Select `n_select` outer samples, scoring them on `X` and, unless it is `nothing`, on `y`.
"""
function _onion_select_outer(
        X::AbstractMatrix, y::Union{Nothing, AbstractVector}, n_select::Int,
    )
    n_select == 0 && return Int[]
    F, M = size(X)

    Xc = X .- mean(X; dims = 2)
    yc = isnothing(y) ? nothing : y .- mean(y)

    n_select <= F && return _onion_select_orthogonal(Xc, yc, n_select)

    isel = Vector{Int}(undef, n_select)
    isel[1:F] = _onion_select_orthogonal(Xc, yc, F)

    col_norms_sq = vec(sum(abs2, Xc; dims = 1))
    dX = zeros(M)
    dY = isnothing(yc) ? nothing : zeros(M)
    dots = Vector{Float64}(undef, M)

    for n in 1:n_select
        if n > F
            isel[n] = _onion_argmax_distance(dX, dY)
        end
        k = isel[n]
        dX[k] = -Inf
        isnothing(dY) || (dY[k] = -Inf)
        if n < n_select
            _onion_add_distances!(dX, Xc, col_norms_sq, dots, k)
            isnothing(dY) || (dY .+= abs.(yc .- yc[k]))
        end
    end

    return isel
end

function _onion_partition!(
        Xw::AbstractMatrix,
        yf::Union{Nothing, AbstractVector},
        n_train::Int,
        n_test::Int,
        n_layers::Int,
        rng,
    )
    N = size(Xw, 2)
    fraction = n_train / (n_train + n_test)
    loopfrac = 0.1

    i0 = collect(1:N)
    train_idx = sizehint!(Int[], n_train)
    test_idx = sizehint!(Int[], n_test)

    for _ in 1:n_layers
        m0 = length(i0)
        m0 == 0 && break

        ncal = round(Int, loopfrac * m0 * fraction)
        if ncal > 0
            y0 = isnothing(yf) ? nothing : yf[i0]
            isel = _onion_select_outer(Xw[:, i0], y0, min(m0, ncal))
            append!(train_idx, i0[isel])
            deleteat!(i0, sort(isel))
        end

        m0 = length(i0)
        m0 == 0 && break

        ntest = round(Int, loopfrac * m0 * (1 - fraction))
        if ntest > 0
            y0 = isnothing(yf) ? nothing : yf[i0]
            isel = _onion_select_outer(Xw[:, i0], y0, min(m0, ntest))
            append!(test_idx, i0[isel])
            deleteat!(i0, sort(isel))
        end
    end

    m0 = length(i0)
    if m0 > 0
        nc = ceil(Int, m0 * fraction)
        labels = shuffle(rng, [trues(nc); falses(m0 - nc)])
        for (j, to_train) in enumerate(labels)
            push!(to_train ? train_idx : test_idx, i0[j])
        end
    end

    return train_idx, test_idx
end
