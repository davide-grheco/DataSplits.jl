using Random
using MLUtils: numobs, getobs, obsview
using Tables


# ---------------------------------------------------------------------------
# Abstract types
# ---------------------------------------------------------------------------

"""
    AbstractSplitStrategy

Abstract supertype for all splitting strategies.

To implement a custom train/test (or train/val/test) strategy, subtype this and define:
- `_partition(data, alg; n_train, n_test, target, time, groups, rng)`
  returning an `AbstractSplitResult`. It must accept extra keywords with
  `kwargs...`, and it receives:
  - `n_train`, `n_test`: resolved integer counts.
  - `target`, `time`, `groups`: the resolved vector if `consumes` lists the
    slot, `nothing` otherwise.
  - `rng`: the caller's random number generator.
  - `data`: tables converted to a features × samples matrix when `:data` is
    consumed; other containers are passed through, so read them with `getobs`.
- `consumes(::MyStrategy)` returning a tuple of symbols from
  `(:data, :target, :time, :groups)`.
- `fallback_from_data(::MyStrategy)` returning the subset of `consumes`
  that can fall back to `data`.

For cross-validation strategies (returning `CrossValidationSplit`) see
[`AbstractCVStrategy`](@ref); the contract there omits `n_train` / `n_test`.
"""
abstract type AbstractSplitStrategy end

"""
    AbstractCVStrategy <: AbstractSplitStrategy

Abstract supertype for cross-validation strategies: strategies that produce
a `CrossValidationSplit` (a vector of folds) rather than a single
train/test partition.

Dispatching on this subtype selects the `partition(data, alg::AbstractCVStrategy; …)`
method, which does **not** accept `train` / `test` / `validation` keywords:
fold sizes are determined by the strategy itself (typically through `k`).

To implement a custom CV strategy:
- Subtype this and define `_partition(data, alg; target, time, groups, rng, kwargs...)`
  returning a `CrossValidationSplit`; it receives the same inputs as in
  [`AbstractSplitStrategy`](@ref) without `n_train` / `n_test`.
- Declare `consumes` and (optionally) `fallback_from_data` exactly as for
  any `AbstractSplitStrategy`.
"""
abstract type AbstractCVStrategy <: AbstractSplitStrategy end

"""
    AbstractResamplingCVStrategy <: AbstractCVStrategy

Abstract supertype for *resampling* cross-validation strategies: strategies
whose folds are independent random train/test splits sized by the caller.

Where a deterministic partition cuts the data into fixed, complementary slices,
each resample is drawn independently, so an observation may be evaluated in
several folds or in none.

Subtyping this routes calls to the `partition(data, alg; train, test, …)`
method, which forwards the resolved `n_train` / `n_test` to `_partition`.
Used by `ShuffleSplit`, `StratifiedShuffleSplit`, and `GroupShuffleSplitCV`.
"""
abstract type AbstractResamplingCVStrategy <: AbstractCVStrategy end

"""
    AbstractSplitResult

Abstract supertype for all split result types.
"""
abstract type AbstractSplitResult end


# ---------------------------------------------------------------------------
# Concrete result types
# ---------------------------------------------------------------------------

"""
    TrainTestSplit

A result type representing a train/test split.

# Fields
- `train`: Indices of training samples.
- `test`: Indices of test samples.

# Examples
```julia
res = partition(X, KennardStoneSplit(); train = 80, test = 20)
X_train, X_test = splitdata(res, X)
```
"""
struct TrainTestSplit{I} <: AbstractSplitResult
    train::I
    test::I
end

"""
    TrainValTestSplit

A result type representing a train/validation/test split.

# Fields
- `train`: Indices of training samples.
- `val`: Indices of validation samples.
- `test`: Indices of test samples.

# Examples
```julia
res = partition(X, RandomSplit(), KennardStoneSplit();
                train = 70, validation = 10, test = 20)
X_train, X_val, X_test = splitdata(res, X)
```
"""
struct TrainValTestSplit{I} <: AbstractSplitResult
    train::I
    val::I
    test::I
end

"""
    CrossValidationSplit

A result type representing a k-fold cross-validation split.

# Fields
- `folds::Vector{<:AbstractSplitResult}`: One result per fold.
"""
struct CrossValidationSplit{T <: AbstractSplitResult} <: AbstractSplitResult
    folds::Vector{T}
end

"""
    TrainTestDiscardSplit

A result type representing a train/test split that leaves some samples out of both
cohorts. It iterates as `(train, test)`.

# Fields
- `train`: Indices of training samples.
- `test`: Indices of test samples.
- `discarded`: Indices of samples in neither cohort.
"""
struct TrainTestDiscardSplit{I} <: AbstractSplitResult
    train::I
    test::I
    discarded::I
end

"""
    discardedindices(res::TrainTestDiscardSplit) -> indices

Indices of the samples in neither the train nor the test cohort.
"""
discardedindices(res::TrainTestDiscardSplit) = res.discarded

trainindices(res::TrainTestDiscardSplit) = res.train
testindices(res::TrainTestDiscardSplit) = res.test
rowpairs(res::TrainTestDiscardSplit) = [(res.train, res.test)]

splitdata(res::TrainTestDiscardSplit, data) = (getobs(data, res.train), getobs(data, res.test))
splitview(res::TrainTestDiscardSplit, data) = (obsview(data, res.train), obsview(data, res.test))
trainview(r::TrainTestDiscardSplit, data...) = _co_views(r.train, data...)
testview(r::TrainTestDiscardSplit, data...) = _co_views(r.test, data...)
traindata(r::TrainTestDiscardSplit, data...) = _co_data(r.train, data...)
testdata(r::TrainTestDiscardSplit, data...) = _co_data(r.test, data...)

Base.iterate(res::TrainTestDiscardSplit, state = 1) =
    state == 1 ? (res.train, 2) : state == 2 ? (res.test, 3) : nothing
Base.length(::TrainTestDiscardSplit) = 2

function Base.show(io::IO, res::TrainTestDiscardSplit)
    return print(
        io,
        "TrainTestDiscardSplit  train: $(length(res.train)) obs  test: $(length(res.test)) obs  " *
            "discarded: $(length(res.discarded)) obs",
    )
end


# ---------------------------------------------------------------------------
# Result accessors (stable contract; do not access fields directly)
# ---------------------------------------------------------------------------

"""
    trainindices(res::AbstractSplitResult) -> indices

Return the training indices from a split result.
"""
trainindices(res::TrainTestSplit) = res.train
trainindices(res::TrainValTestSplit) = res.train

"""
    testindices(res::AbstractSplitResult) -> indices

Return the test indices from a split result.
"""
testindices(res::TrainTestSplit) = res.test
testindices(res::TrainValTestSplit) = res.test

"""
    valindices(res::TrainValTestSplit) -> indices

Return the validation indices from a split result.
"""
valindices(res::TrainValTestSplit) = res.val

"""
    folds(res::CrossValidationSplit) -> Vector{<:AbstractSplitResult}

Return the individual fold results from a cross-validation split.
"""
folds(res::CrossValidationSplit) = res.folds

"""
    rowpairs(res) -> Vector{Tuple{Vector{Int}, Vector{Int}}}

Convert a split result into the index-pair format accepted by MLJ's
`evaluate!` `resampling=` keyword.

- `CrossValidationSplit` → one `(train, test)` pair per fold.
- `TrainTestSplit` → a single-element vector `[(train, test)]`.
- `TrainValTestSplit` → `[(train, val)]` (validation cohort, not test).

# Example
```julia
cvs = partition(X, StratifiedKFold(5); target = y)
mach = machine(model, X, y)
evaluate!(mach; resampling = rowpairs(cvs), measure = accuracy)
```
"""
rowpairs(res::CrossValidationSplit) =
    [(trainindices(fold), testindices(fold)) for fold in folds(res)]

rowpairs(res::TrainTestSplit) = [(trainindices(res), testindices(res))]

rowpairs(res::TrainValTestSplit) = [(trainindices(res), valindices(res))]

"""
    rowpairs(data, alg::AbstractSplitStrategy; kwargs...)

Convenience wrapper equivalent to:

    rowpairs(partition(data, alg; kwargs...))
"""
rowpairs(data, alg::AbstractSplitStrategy; kwargs...) =
    rowpairs(partition(data, alg; kwargs...))


# ---------------------------------------------------------------------------
# Single-cohort, multi-source extraction
# ---------------------------------------------------------------------------

_co_views(idxs, data) = obsview(data, idxs)
_co_views(idxs, d1, d2, rest...) = map(d -> obsview(d, idxs), (d1, d2, rest...))

_co_data(idxs, data) = getobs(data, idxs)
_co_data(idxs, d1, d2, rest...) = map(d -> getobs(d, idxs), (d1, d2, rest...))

"""
    trainview(res, data...)
    testview(res, data...)
    valview(res, data...)

Return lazy views of the requested cohort for one or more data sources.

When called with a **single** data source, returns the view directly.
When called with **two or more**, returns a `Tuple` of views, which can be
passed directly to `Flux.DataLoader` or similar.

`valview` is only defined for `TrainValTestSplit`.

For `CrossValidationSplit`, each function returns a `Vector` (one element per fold).

# Examples
```julia
# Single source
X_train = trainview(split, X)
X_test  = testview(split, X)

# Multiple sources: destructure the tuple
X_train, y_train = trainview(split, X, y)
X_test,  y_test  = testview(split, X, y)

# Flux DataLoader: pass the tuple directly
loader = Flux.DataLoader(trainview(split, X, y); batchsize = 64, shuffle = true)

# Train/val/test
X_train, y_train = trainview(split3, X, y)
X_val,   y_val   = valview(split3,   X, y)
X_test,  y_test  = testview(split3,  X, y)

# Cross-validation
for (X_tr, y_tr) in trainview(cvs, X, y)
    loader = Flux.DataLoader((X_tr, y_tr); batchsize = 64)
    # ...
end
```
"""
trainview(r::TrainTestSplit, data...) = _co_views(r.train, data...)
testview(r::TrainTestSplit, data...) = _co_views(r.test, data...)

trainview(r::TrainValTestSplit, data...) = _co_views(r.train, data...)
valview(r::TrainValTestSplit, data...) = _co_views(r.val, data...)
testview(r::TrainValTestSplit, data...) = _co_views(r.test, data...)

trainview(r::CrossValidationSplit, data...) =
    [trainview(fold, data...) for fold in folds(r)]
testview(r::CrossValidationSplit, data...) = [testview(fold, data...) for fold in folds(r)]

@doc (@doc trainview) testview
@doc (@doc trainview) valview

"""
    traindata(res, data...)
    testdata(res, data...)
    valdata(res, data...)

Like [`trainview`](@ref) / [`testview`](@ref) / [`valview`](@ref) but materialises
copies via `getobs` rather than returning lazy views.
"""
traindata(r::TrainTestSplit, data...) = _co_data(r.train, data...)
testdata(r::TrainTestSplit, data...) = _co_data(r.test, data...)

traindata(r::TrainValTestSplit, data...) = _co_data(r.train, data...)
valdata(r::TrainValTestSplit, data...) = _co_data(r.val, data...)
testdata(r::TrainValTestSplit, data...) = _co_data(r.test, data...)

traindata(r::CrossValidationSplit, data...) =
    [traindata(fold, data...) for fold in folds(r)]
testdata(r::CrossValidationSplit, data...) = [testdata(fold, data...) for fold in folds(r)]

@doc (@doc traindata) testdata
@doc (@doc traindata) valdata


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

"""
    splitdata(res, data)

Materialise the split: return a tuple of data subsets corresponding to the
train/test (and optionally validation) indices in `res`.

When `data` is a DataFrame or other Tables.jl-compatible container,
`splitdata` returns subsets of the same type.
"""
function splitdata(res::AbstractSplitResult, data)
    throw(
        SplitNotImplementedError(
            "splitdata is not implemented for $(typeof(res)). Implement splitdata(::$(typeof(res)), data).",
        ),
    )
end

splitdata(res::TrainTestSplit, data) = (getobs(data, res.train), getobs(data, res.test))

splitdata(res::TrainValTestSplit, data) =
    (getobs(data, res.train), getobs(data, res.val), getobs(data, res.test))

splitdata(res::CrossValidationSplit, data) = [splitdata(fold, data) for fold in res.folds]

"""
    splitview(res, data)

Like `splitdata` but returns lazy views via `MLUtils.obsview`; no data is
copied. Prefer `splitdata` when you need independent copies.
"""
splitview(res::TrainTestSplit, data) = (obsview(data, res.train), obsview(data, res.test))

splitview(res::TrainValTestSplit, data) =
    (obsview(data, res.train), obsview(data, res.val), obsview(data, res.test))

splitview(res::CrossValidationSplit, data) = [splitview(fold, data) for fold in res.folds]


# ---------------------------------------------------------------------------
# Trait system
# ---------------------------------------------------------------------------

"""
    consumes(alg::AbstractSplitStrategy) -> NTuple{N, Symbol}

Return the named slots this strategy reads, as a tuple of symbols from
`(:data, :target, :time, :groups)`.
"""
consumes(::AbstractSplitStrategy) = ()

"""
    fallback_from_data(alg::AbstractSplitStrategy) -> NTuple{N, Symbol}

Return the subset of `consumes(alg)` whose keyword may be omitted in
`partition`, in which case `data` itself fills that slot.

Must satisfy: `fallback_from_data(alg) ⊆ consumes(alg)`.
"""
fallback_from_data(::AbstractSplitStrategy) = ()

"""
Convert a Tables.jl-compatible input (e.g. DataFrame) to a features×samples
matrix (F×N), which is the internal convention for distance-based strategies.
Non-table inputs are returned unchanged.
"""
function _to_feature_matrix(X)
    return Tables.istable(X) ? transpose(Tables.matrix(X)) : X
end


# ---------------------------------------------------------------------------
# Slot resolution (works for one or two strategies via a tuple of algs)
# ---------------------------------------------------------------------------

function _resolve_slot(algs::Tuple, data, kwval, slot::Symbol)
    consumers = filter(a -> slot ∈ consumes(a), algs)
    if isempty(consumers)
        kwval === nothing || throw(SplitInputError("No strategy uses the `$slot=` keyword."))
        return nothing
    end
    user_provided = kwval !== nothing
    if !user_provided
        if all(a -> slot ∈ fallback_from_data(a), consumers)
            kwval = data
        else
            bad = first(filter(a -> slot ∉ fallback_from_data(a), consumers))
            throw(SplitInputError("$(typeof(bad)) requires the `$slot=` keyword."))
        end
    end
    kwval isa AbstractVector ||
        throw(SplitInputError("`$slot` must be a 1D AbstractVector, got $(typeof(kwval))."))
    if user_provided
        N = numobs(data)
        length(kwval) == N || throw(
            SplitInputError(
                "`$slot` length ($(length(kwval))) does not match number of observations ($N).",
            ),
        )
    end
    return kwval
end

# For the per-strategy call: only forward the slot if this strategy consumes it.
_slot_for(alg, value, slot::Symbol) = slot ∈ consumes(alg) ? value : nothing

# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------

# Must stay `false` for lazy strategies: stacking would materialise their data.
_stacks_vector_data(::AbstractSplitStrategy) = false

_alg_data(alg, X) = X
_alg_data(alg, X::AbstractVector{<:AbstractVector}) = _stacks_vector_data(alg) ? stack(X) : X

"""
    _prepare_inputs(data, algs, target, time, groups; sizes = nothing)

Validate `data`, resolve cohort `sizes = (train, validation, test)` (when given)
and the auxiliary slots, and convert tabular `data` to features × samples when
any strategy in `algs` consumes it. Returns `(; data, slots, sizes)`.
"""
function _prepare_inputs(data, algs::Tuple, target, time, groups; sizes = nothing)
    N = _assert_partitionable(data)
    resolved_sizes = sizes === nothing ? nothing : _resolve_sizes(N, sizes...)
    slots = (
        target = _resolve_slot(algs, data, target, :target),
        time = _resolve_slot(algs, data, time, :time),
        groups = _resolve_slot(algs, data, groups, :groups),
    )
    needs_matrix = any(a -> :data ∈ consumes(a), algs)
    return (; data = needs_matrix ? _to_feature_matrix(data) : data, slots, sizes = resolved_sizes)
end

function _run_partition(alg, data, slots, rng; sizes...)
    return _partition(
        _alg_data(alg, data),
        alg;
        sizes...,
        target = _slot_for(alg, slots.target, :target),
        time = _slot_for(alg, slots.time, :time),
        groups = _slot_for(alg, slots.groups, :groups),
        rng = rng,
    )
end


"""
    _resolve_sizes(N, train, validation, test) -> (n_train, n_val, n_test)

Validate and resolve cohort sizes.

**Integer form**: two interpretations, distinguished by the sum:
- sum == `100`: values are percentages of `N`.
- sum == `N`: values are absolute counts.
Any other sum is rejected.

**Float form**: values must each be in `(0, 1)` and sum to approximately 1.0.

When `validation === nothing`, `n_val == 0` and only train and test cohorts
are produced. Rounding remainder is absorbed by `n_test`.
"""
function _resolve_sizes(N::Integer, train::Integer, ::Nothing, test::Integer)
    parts = (:train => train, :test => test)

    _assert_positive_integer(:N, N)
    _assert_positive_integer_parts(parts...)

    n_train, n_test = _resolve_integer_parts(N, parts)

    _check_min_sizes(n_train, n_test)

    return n_train, 0, n_test
end

function _resolve_sizes(N::Integer, train::Integer, validation::Integer, test::Integer)
    parts = (:train => train, :validation => validation, :test => test)

    _assert_positive_integer(:N, N)
    _assert_positive_integer_parts(parts...)

    n_train, n_val, n_test = _resolve_integer_parts(N, parts)

    _check_min_sizes(n_train, n_val, n_test)

    return n_train, n_val, n_test
end

function _resolve_integer_parts(N::Integer, parts::Tuple)
    values = last.(parts)
    s = sum(values)

    if s == 100
        return _resolve_percentage_parts(N, values)
    elseif s == N
        return values
    end

    throw(
        SplitParameterError(
            "Cohort sizes must sum to 100 (percentages) or to N=$N (absolute counts); got $(_format_integer_parts(parts, s)).",
        ),
    )
end

function _resolve_percentage_parts(N::Integer, percentages::Tuple)
    leading = map(p -> round(Int, (p * N) / 100), Base.front(percentages))
    final = N - sum(leading)

    return (leading..., final)
end

function _format_integer_parts(parts::Tuple, total::Integer)
    expr = join(("$(name)($(value))" for (name, value) in parts), " + ")
    return "$expr = $total"
end

function _resolve_sizes(
        N::Integer,
        train::Real,
        validation::Union{Real, Nothing},
        test::Union{Real, Nothing},
    )
    _assert_positive_integer(:N, N)
    train = _check_fraction(:train, train)
    validation = _check_fraction(:validation, validation)
    test = _check_fraction(:test, test)

    if validation === nothing
        _assert_unit_fraction_sum(train, test)
    else
        _assert_unit_fraction_sum(train, validation, test)
    end

    return _resolve_fraction_sizes(N, train, validation, test)
end


function _resolve_fraction_sizes(
        N::Integer,
        train::Real,
        validation::Nothing,
        test::Union{Real, Nothing},
    )
    n_train = round(Int, train * N)
    n_val = 0
    n_test = N - n_train

    _check_min_sizes(n_train, n_test)

    return n_train, n_val, n_test
end

function _resolve_fraction_sizes(N::Integer, train::Real, validation::Real, test::Real)
    n_train = round(Int, train * N)
    n_val = round(Int, validation * N)
    n_test = N - n_train - n_val

    _check_min_sizes(n_train, n_val, n_test)

    return n_train, n_val, n_test
end

function _check_min_sizes(n_train::Integer, n_test::Integer)
    if n_train < 1 || n_test < 1
        throw(
            SplitParameterError(
                "Resolved cohort sizes must each be ≥ 1; got n_train=$n_train, n_test=$n_test.",
            ),
        )
    end

    return nothing
end


function _check_min_sizes(n_train::Integer, n_val::Integer, n_test::Integer)
    if n_train < 1 || n_val < 1 || n_test < 1
        throw(
            SplitParameterError(
                "Resolved cohort sizes must each be ≥ 1; got n_train=$n_train, n_val=$n_val, n_test=$n_test.",
            ),
        )
    end

    return nothing
end


function Base.show(io::IO, res::TrainTestSplit)
    return print(
        io,
        "TrainTestSplit  train: $(length(res.train)) obs  test: $(length(res.test)) obs",
    )
end

function Base.show(io::IO, res::TrainValTestSplit)
    return print(
        io,
        "TrainValTestSplit  train: $(length(res.train)) obs  val: $(length(res.val)) obs  test: $(length(res.test)) obs",
    )
end

function Base.show(io::IO, res::CrossValidationSplit)
    return print(io, "CrossValidationSplit  $(length(res.folds)) folds")
end


# ---------------------------------------------------------------------------
# Result type iteration (enables destructuring: train, test = res)
# ---------------------------------------------------------------------------

Base.iterate(res::TrainTestSplit, state = 1) =
    state == 1 ? (res.train, 2) : state == 2 ? (res.test, 3) : nothing

Base.iterate(res::TrainValTestSplit, state = 1) =
    state == 1 ? (res.train, 2) :
    state == 2 ? (res.val, 3) : state == 3 ? (res.test, 4) : nothing

Base.iterate(res::CrossValidationSplit, state = 1) =
    state <= length(res.folds) ? (res.folds[state], state + 1) : nothing

Base.length(res::TrainTestSplit) = 2
Base.length(res::TrainValTestSplit) = 3
Base.length(res::CrossValidationSplit) = length(res.folds)

Base.getindex(res::CrossValidationSplit, i::Integer) = res.folds[i]
Base.getindex(res::CrossValidationSplit, idx) = CrossValidationSplit(res.folds[idx])
Base.firstindex(res::CrossValidationSplit) = firstindex(res.folds)
Base.lastindex(res::CrossValidationSplit) = lastindex(res.folds)
Base.eltype(::Type{CrossValidationSplit{T}}) where {T} = T

"""
    partition(data, alg;
              train, test,
              target=nothing, time=nothing, groups=nothing,
              rng=Random.default_rng()) -> TrainTestSplit

Split `data` into train and test cohorts according to `alg`.

# Cohort sizes (`train`, `test`)

Integers are accepted in two ways:
- **Percentages**: values sum to `100`.
- **Absolute counts**: values sum to `N = numobs(data)`.

Floats in `(0, 1)` summing to `1.0` are also accepted and converted to counts.

# Auxiliary slots

- `target`: response/property vector (e.g. for `SPXYSplit`).
- `time`: temporal ordering vector (e.g. for `TimeSplit`).
- `groups`: group-membership vector (e.g. for `GroupShuffleSplit`).

# Examples
```julia
partition(X, KennardStoneSplit(); train = 80, test = 20)
partition(X, RandomSplit(); train = 0.8, test = 0.2)
partition(X, SPXYSplit(); target = y, train = 80, test = 20)
```
"""
function partition(
        data,
        alg::AbstractSplitStrategy;
        train::Real,
        test::Real,
        target = nothing,
        time = nothing,
        groups = nothing,
        rng = Random.default_rng(),
    )
    p = _prepare_inputs(data, (alg,), target, time, groups; sizes = (train, nothing, test))
    n_train, _, n_test = p.sizes
    return _run_partition(alg, p.data, p.slots, rng; n_train, n_test)
end

"""
    partition(data, alg, val_alg;
              train, validation, test,
              target=nothing, time=nothing, groups=nothing,
              rng=Random.default_rng()) -> TrainValTestSplit

Split `data` into train, validation, and test cohorts using two strategies.

`alg` separates the test cohort from the rest; `val_alg` then separates the
validation cohort from the remaining train pool.

# Cohort sizes (`train`, `validation`, `test`)

Integers are accepted in two ways:
- **Percentages**: values sum to `100`.
- **Absolute counts**: values sum to `N = numobs(data)`.

Floats in `(0, 1)` summing to `1.0` are also accepted.

# Examples
```julia
partition(X, RandomSplit(), KennardStoneSplit();
          train = 70, validation = 10, test = 20)
partition(X, RandomSplit(), KennardStoneSplit();
          train = 0.7, validation = 0.1, test = 0.2)
```
"""
function partition(
        data,
        alg::AbstractSplitStrategy,
        val_alg::AbstractSplitStrategy;
        train::Real,
        validation::Real,
        test::Real,
        target = nothing,
        time = nothing,
        groups = nothing,
        rng = Random.default_rng(),
    )
    p = _prepare_inputs(
        data, (alg, val_alg), target, time, groups; sizes = (train, validation, test)
    )
    n_train, n_val, n_test = p.sizes
    data_internal = p.data

    outer = _run_partition(
        alg, data_internal, p.slots, rng; n_train = n_train + n_val, n_test = n_test
    )
    outer isa TrainTestSplit || throw(
        SplitNotImplementedError(
            "First strategy must return a TrainTestSplit, got $(typeof(outer)).",
        ),
    )

    train_pool = outer.train
    test_idx = outer.test

    data_inner = obsview(data_internal, train_pool)
    inner_slots = map(s -> s === nothing ? nothing : view(s, train_pool), p.slots)

    inner = _run_partition(val_alg, data_inner, inner_slots, rng; n_train, n_test = n_val)
    inner isa TrainTestSplit || throw(
        SplitNotImplementedError(
            "Validation strategy must return a TrainTestSplit, got $(typeof(inner)).",
        ),
    )

    return TrainValTestSplit(train_pool[inner.train], train_pool[inner.test], test_idx)
end

"""
    partition(data, alg::AbstractCVStrategy;
              target=nothing, time=nothing, groups=nothing,
              rng=Random.default_rng()) -> CrossValidationSplit

Produce a cross-validation split: a `CrossValidationSplit` wrapping one
fold result per element of the partition.

Unlike the train/test and train/val/test forms, this method does **not**
accept `train` / `test` / `validation` keywords: fold sizes are fixed by
the strategy (typically via `k`). Resampling strategies that *do* take
caller-set cohort sizes subtype [`AbstractResamplingCVStrategy`](@ref)
and dispatch to a separate `partition` method.

# Auxiliary slots

- `target`: response/property vector (e.g. for `StratifiedKFold`).
- `time`: temporal ordering vector (e.g. for `TimeSeriesSplit`).
- `groups`: group-membership vector (e.g. for `GroupKFold`).

# Examples
```julia
cvs = partition(X, GroupKFold(5); groups = patient_ids)
for (X_train, X_test) in splitview(cvs, X)
  fit!(model, X_train); evaluate(model, X_test)
end
```
"""
function partition(
        data,
        alg::AbstractCVStrategy;
        target = nothing,
        time = nothing,
        groups = nothing,
        rng = Random.default_rng(),
    )
    p = _prepare_inputs(data, (alg,), target, time, groups)
    return _run_partition(alg, p.data, p.slots, rng)
end

"""
    partition(data, alg::AbstractResamplingCVStrategy;
              train, test,
              target=nothing, time=nothing, groups=nothing,
              rng=Random.default_rng()) -> CrossValidationSplit

Resampling cross-validation: each fold is an independent random
train/test split sized by the caller, and `n_splits` independent
resamples are produced. Used by `ShuffleSplit`, `StratifiedShuffleSplit`,
and `GroupShuffleSplitCV`.

`train` and `test` follow the same conventions as the train/test
`partition` form (percentages, absolute counts, or `(0,1)` fractions
summing to 1).

# Examples
```julia
cvs = partition(X, ShuffleSplit(10); train = 0.8, test = 0.2)
```
"""
function partition(
        data,
        alg::AbstractResamplingCVStrategy;
        train::Real,
        test::Real,
        target = nothing,
        time = nothing,
        groups = nothing,
        rng = Random.default_rng(),
    )
    p = _prepare_inputs(data, (alg,), target, time, groups; sizes = (train, nothing, test))
    n_train, _, n_test = p.sizes
    return _run_partition(alg, p.data, p.slots, rng; n_train, n_test)
end
