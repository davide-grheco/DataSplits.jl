const TARGET_ASCENDING = (:low, :asc, :smallest, :min, :minimum)
const TARGET_DESCENDING = (:high, :desc, :largest, :max, :maximum)

"""
    TargetPropertySplit(order::Symbol) <: AbstractSplitStrategy

Splits observations by sorting a 1D property vector and selecting the top or
bottom slice as the training set.

# Fields
- `order::Symbol`: `:high` selects the largest values for training; `:low` selects the smallest.
  `:desc`, `:largest`, `:max` and `:maximum` also mean `:high`; `:asc`, `:smallest`, `:min`
  and `:minimum` also mean `:low`. Any other symbol throws a `SplitParameterError`.

# Examples
```julia
# Highest values go to train; y provides the ordering.
res = partition(X, TargetPropertySplit(:high); target = y, train = 80, test = 20)
X_train, X_test = splitdata(res, X)

# Convenience aliases.
res = partition(X, TargetPropertyHigh(); target = y, train = 80, test = 20)
res = partition(X, TargetPropertyLow();  target = y, train = 80, test = 20)

# When y is both data and property.
res = partition(y, TargetPropertyHigh(); train = 80, test = 20)
```
"""
struct TargetPropertySplit <: AbstractSplitStrategy
    order::Symbol
    TargetPropertySplit(order::Symbol) = new(
        _check_order("TargetPropertySplit", order, TARGET_ASCENDING, TARGET_DESCENDING),
    )
end

"""
    TargetPropertyHigh()

Alias for `TargetPropertySplit(:high)`: selects the highest-valued
observations for the training set.
"""
TargetPropertyHigh() = TargetPropertySplit(:high)

"""
    TargetPropertyLow()

Alias for `TargetPropertySplit(:low)`: selects the lowest-valued
observations for the training set.
"""
TargetPropertyLow() = TargetPropertySplit(:low)

consumes(::TargetPropertySplit) = (:target,)
fallback_from_data(::TargetPropertySplit) = (:target,)

function _partition(
        data,
        s::TargetPropertySplit;
        target,
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    descending = s.order in TARGET_DESCENDING
    idx = sortperm(target; rev = descending)
    return TrainTestSplit(idx[1:n_train], idx[(n_train + 1):end])
end
