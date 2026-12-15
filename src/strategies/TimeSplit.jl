const TIME_ASCENDING = (:asc, :oldest, :earliest, :min, :minimum)
const TIME_DESCENDING = (:desc, :newest, :latest, :max, :maximum)

"""
    TimeSplit(order::Symbol=:asc) <: AbstractSplitStrategy

Splits a 1D array of dates/times into train/test sets, grouping by unique
values so that no group is split across train and test.

The actual training cohort size may slightly overshoot `n_train` but never
fall below it.

# Fields
- `order::Symbol`: `:asc` puts the oldest observations in train (default);
  `:desc` puts the newest in train. `:oldest`, `:earliest`, `:min` and `:minimum`
  also mean `:asc`; `:newest`, `:latest`, `:max` and `:maximum` also mean `:desc`.
  Any other symbol throws a `SplitParameterError`.

# Examples
```julia
# Oldest observations go to train (asc order).
res = partition(X, TimeSplit(:asc); time = dates, train = 70, test = 30)
X_train, X_test = splitdata(res, X)

# Convenience aliases.
res = partition(X, TimeSplitOldest(); time = dates, train = 70, test = 30)  # same as :asc
res = partition(X, TimeSplitNewest(); time = dates, train = 70, test = 30) # same as :desc

# When dates are the data themselves.
res = partition(dates, TimeSplitOldest(); train = 70, test = 30)
```
"""
struct TimeSplit <: AbstractSplitStrategy
    order::Symbol
    TimeSplit(order::Symbol) =
        new(_check_order("TimeSplit", order, TIME_ASCENDING, TIME_DESCENDING))
end

TimeSplit() = TimeSplit(:asc)

"""
    TimeSplitOldest()

Alias for `TimeSplit(:asc)`: oldest observations go to the training set.
"""
TimeSplitOldest() = TimeSplit(:asc)

"""
    TimeSplitNewest()

Alias for `TimeSplit(:desc)`: newest observations go to the training set.
"""
TimeSplitNewest() = TimeSplit(:desc)

consumes(::TimeSplit) = (:time,)
fallback_from_data(::TimeSplit) = (:time,)

function _partition(
        data,
        s::TimeSplit;
        time,
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    sorted_keys, order = groupsortperm(time)
    block_offset = group_offsets(sorted_keys, order, time)
    descending = s.order in TIME_DESCENDING
    block_range = descending ? (length(sorted_keys):-1:1) : (1:length(sorted_keys))
    total = 0
    train_idx = Int[]
    test_idx = Int[]
    for b in block_range
        inds = order[(block_offset[b] + 1):block_offset[b + 1]]
        if total < n_train
            append!(train_idx, inds)
            total += length(inds)
        else
            append!(test_idx, inds)
        end
    end
    return TrainTestSplit(train_idx, test_idx)
end
