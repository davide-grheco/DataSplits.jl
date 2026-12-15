"""
    TimeSeriesSplit(k::Integer; gap=0, max_train_size=nothing, test_size=nothing, step=nothing) <: AbstractCVStrategy

Time-aware cross-validation. The temporal sequence is partitioned into
`k + 1` chronological chunks; fold `i` (1 ≤ i ≤ k) tests on chunk `i + 1`
and trains on the observations chronologically preceding it.

With `test_size`, every fold instead tests on `test_size` distinct time values,
and the test windows of consecutive folds start `step` time values apart
(default `step = test_size`, adjacent windows), the last one ending at the
latest time value. This is rolling-origin evaluation; `step < test_size`
gives overlapping test windows.

By default the train cohort expands across all earlier chunks. Pass
`max_train_size` (in observations) to cap the train cohort, mirroring
scikit-learn's `TimeSeriesSplit`: when set, each fold trains on at most
the most recent `max_train_size` observations before the test chunk.

Train and test cohorts in the same fold are separated by `gap` observations
(useful to avoid leakage between adjacent samples in autocorrelated series).

# Atomicity rule

Observations sharing the same timestamp are never split between train and
test of the same fold: chunk boundaries always fall between distinct time
values, mirroring `TimeSplit`. Chunk sizes are therefore measured in
**distinct time values**, not in observations.

`gap` and `max_train_size` are measured in **observations**, matching
sklearn's contract. When either falls inside a block of equal timestamps,
that block is split on the train side: some rows are kept, the rest
dropped. No row leaks into test (the test cohort still starts at the next
chunk), but the train side is no longer block-aligned.

# Fields
- `k::Int`: Number of folds (must be ≥ 2).
- `gap::Int`: Number of observations skipped from the end of the train
  cohort in each fold (must be ≥ 0; default `0`).
- `max_train_size::Union{Nothing,Int}`: When `nothing` (default), the train
  cohort expands across all earlier chunks. When an `Int ≥ 1`, the train
  cohort is capped to that many observations, taken from the most recent
  end (rolling window).
- `test_size::Union{Nothing,Int}`: Distinct time values in each test cohort
  (must be ≥ 1), or `nothing` (default) for the `k + 1` equal chunks.
- `step::Union{Nothing,Int}`: Distinct time values between the starts of
  consecutive test cohorts (must be ≥ 1; needs `test_size`). `nothing`
  (default) means `test_size`.

# Notes
- Requires at least `k + 1` distinct time values, or
  `test_size + (k - 1) * step + 1` with `test_size`.
- A fold whose train cohort would be empty (because `gap` consumes it)
  raises `SplitParameterError`.

# Examples
```julia
# Expanding window (default).
cvs = partition(X, TimeSeriesSplit(5); time = timestamps)

for (X_train, X_test) in splitview(cvs, X)
    fit!(model, X_train); evaluate(model, X_test)
end

# Rolling window: train uses at most the last 100 observations.
cvs = partition(X, TimeSeriesSplit(5; max_train_size = 100); time = timestamps)

# Rolling window with a one-observation gap between train and test.
cvs = partition(X, TimeSeriesSplit(5; gap = 1, max_train_size = 100); time = timestamps)

# Rolling origin: 12 one-day-ahead forecasts on the last 12 days.
cvs = partition(X, TimeSeriesSplit(12; test_size = 1); time = days)

# Sliding window: the last 90 observations as history, 7-day test windows.
cvs = partition(X, TimeSeriesSplit(8; test_size = 7, max_train_size = 90); time = days)
```

# References
- [Tashman, Int. J. Forecast. 16, 437 (2000)](@cite tashmanOutofsample00)
"""
struct TimeSeriesSplit <: AbstractCVStrategy
    k::Int
    gap::Int
    max_train_size::Union{Nothing, Int}
    test_size::Union{Nothing, Int}
    step::Union{Nothing, Int}
    function TimeSeriesSplit(
            k::Integer,
            gap::Integer,
            max_train_size::Union{Nothing, Integer},
            test_size::Union{Nothing, Integer},
            step::Union{Nothing, Integer},
        )
        _check_k("TimeSeriesSplit", k)
        _check_at_least("TimeSeriesSplit", "gap", gap, 0)
        isnothing(max_train_size) ||
            _check_at_least("TimeSeriesSplit", "max_train_size", max_train_size, 1)
        isnothing(test_size) || _check_at_least("TimeSeriesSplit", "test_size", test_size, 1)
        if !isnothing(step)
            isnothing(test_size) && throw(
                SplitParameterError("TimeSeriesSplit: `step` needs `test_size`; set both or neither."),
            )
            _check_at_least("TimeSeriesSplit", "step", step, 1)
        end
        return new(k, gap, max_train_size, test_size, step)
    end
end

TimeSeriesSplit(
    k::Integer;
    gap::Integer = 0,
    max_train_size::Union{Nothing, Integer} = nothing,
    test_size::Union{Nothing, Integer} = nothing,
    step::Union{Nothing, Integer} = nothing,
) = TimeSeriesSplit(k, gap, max_train_size, test_size, step)

"""
    _test_block_ranges(alg::TimeSeriesSplit, B) -> Vector{UnitRange{Int}}

The time-value positions (in `1:B`) of each fold's test cohort, oldest fold first.
"""
function _test_block_ranges(alg::TimeSeriesSplit, B::Integer)
    if isnothing(alg.test_size)
        alg.k + 1 <= B || throw(
            SplitParameterError(
                "TimeSeriesSplit(k=$(alg.k)) requires at least k+1 distinct time values; got $B.",
            ),
        )
        chunk_end = distribute_blocks(B, alg.k + 1)
        return [(chunk_end[i] + 1):chunk_end[i + 1] for i in 1:alg.k]
    end
    step = something(alg.step, alg.test_size)
    first_test_start = B - alg.test_size + 1 - (alg.k - 1) * step
    first_test_start >= 2 || throw(
        SplitParameterError(
            "TimeSeriesSplit(k=$(alg.k), test_size=$(alg.test_size), step=$step) needs at least " *
                "$(alg.test_size + (alg.k - 1) * step + 1) distinct time values; got $B.",
        ),
    )
    return [
        (first_test_start + (i - 1) * step):(first_test_start + (i - 1) * step + alg.test_size - 1)
            for i in 1:alg.k
    ]
end

consumes(::TimeSeriesSplit) = (:time,)
fallback_from_data(::TimeSeriesSplit) = (:time,)

function _partition(data, alg::TimeSeriesSplit; time, kwargs...)
    N = numobs(data)
    length(time) == N || throw(
        SplitInputError(
            "`time` length ($(length(time))) does not match number of observations ($N).",
        ),
    )

    sorted_dates, order = groupsortperm(time)
    B = length(sorted_dates)
    block_offset = group_offsets(sorted_dates, order, time)

    folds = Vector{TrainTestSplit{Vector{Int}}}(undef, alg.k)
    for (i, test_blocks) in enumerate(_test_block_ranges(alg, B))
        test_lo = block_offset[first(test_blocks)] + 1
        test_hi = block_offset[last(test_blocks) + 1]
        train_hi = test_lo - 1 - alg.gap
        train_lo = 1
        if alg.max_train_size !== nothing
            train_lo = max(train_lo, train_hi - alg.max_train_size + 1)
        end

        train_hi >= train_lo || throw(
            SplitParameterError(
                "TimeSeriesSplit: fold $i has empty train cohort (gap=$(alg.gap) too large for the train chunk).",
            ),
        )

        folds[i] = TrainTestSplit(order[train_lo:train_hi], order[test_lo:test_hi])
    end
    return CrossValidationSplit(folds)
end
