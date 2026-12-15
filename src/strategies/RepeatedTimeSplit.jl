using Random

"""
    RepeatedTimeSplit(n_splits::Integer; train_size = 0.6, test_size = 0.1) <: AbstractCVStrategy

Repeated time holdout (Monte Carlo origins). Each of the `n_splits` folds draws a
random origin; train is the `train_size` distinct time values up to the origin
and test the `test_size` distinct time values right after it. Origins are drawn
uniformly among those that leave room for both windows.

Sizes are counts of distinct time values when integers, or fractions of the
number of distinct time values when in (0, 1). Observations sharing a timestamp
are never split between train and test.

# Fields
- `n_splits::Int`: Number of folds (must be ≥ 1).
- `train_size::Union{Int,Float64}`: Length of the train window (default `0.6`).
- `test_size::Union{Int,Float64}`: Length of the test window (default `0.1`).

# Notes
- Origins are drawn with replacement, so folds can overlap or repeat.
- Throws a `SplitParameterError` when the two windows do not fit in the series.

# Examples
```julia
cvs = partition(X, RepeatedTimeSplit(10); time = timestamps, rng = Xoshiro(1))

# 100 time values of history, the next 20 as test.
cvs = partition(X, RepeatedTimeSplit(10; train_size = 100, test_size = 20); time = days)
```

# References
- [Cerqueira et al., Mach. Learn. 109, 1997 (2020)](@cite cerqueiraEvaluating20)
"""
struct RepeatedTimeSplit <: AbstractCVStrategy
    n_splits::Int
    train_size::Union{Int, Float64}
    test_size::Union{Int, Float64}
    function RepeatedTimeSplit(n_splits::Integer, train_size::Real, test_size::Real)
        _check_at_least("RepeatedTimeSplit", "n_splits", n_splits, 1)
        return new(
            n_splits,
            _check_window_size("train_size", train_size),
            _check_window_size("test_size", test_size),
        )
    end
end

RepeatedTimeSplit(n_splits::Integer; train_size::Real = 0.6, test_size::Real = 0.1) =
    RepeatedTimeSplit(n_splits, train_size, test_size)

function _check_window_size(parameter::AbstractString, window::Integer)
    _check_at_least("RepeatedTimeSplit", parameter, window, 1)
    return Int(window)
end

function _check_window_size(parameter::AbstractString, window::Real)
    0 < window < 1 || throw(
        SplitParameterError(
            "RepeatedTimeSplit: `$parameter` must be an integer ≥ 1 or a fraction in (0, 1), got $window.",
        ),
    )
    return Float64(window)
end

_window_length(window::Int, n_time_values::Integer) = window
_window_length(window::Float64, n_time_values::Integer) = max(1, round(Int, window * n_time_values))

consumes(::RepeatedTimeSplit) = (:time,)
fallback_from_data(::RepeatedTimeSplit) = (:time,)

function _partition(data, alg::RepeatedTimeSplit; time, rng = Random.default_rng(), kwargs...)
    N = numobs(data)
    length(time) == N || throw(
        SplitInputError(
            "`time` length ($(length(time))) does not match number of observations ($N).",
        ),
    )
    sorted_dates, order = groupsortperm(time)
    B = length(sorted_dates)
    block_offset = group_offsets(sorted_dates, order, time)
    n_train_blocks = _window_length(alg.train_size, B)
    n_test_blocks = _window_length(alg.test_size, B)
    n_train_blocks + n_test_blocks <= B || throw(
        SplitParameterError(
            "RepeatedTimeSplit: train ($n_train_blocks) and test ($n_test_blocks) windows need " *
                "$(n_train_blocks + n_test_blocks) distinct time values; got $B.",
        ),
    )

    observations(blocks) = order[(block_offset[first(blocks)] + 1):block_offset[last(blocks) + 1]]
    result = Vector{TrainTestSplit{Vector{Int}}}(undef, alg.n_splits)
    for i in 1:alg.n_splits
        origin = rand(rng, n_train_blocks:(B - n_test_blocks))
        train = observations((origin - n_train_blocks + 1):origin)
        test = observations((origin + 1):(origin + n_test_blocks))
        result[i] = TrainTestSplit(train, test)
    end
    return CrossValidationSplit(result)
end
