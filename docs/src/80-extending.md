```@meta
CurrentModule = DataSplits
```

# Extending DataSplits

DataSplits is built around a small extension protocol: subtype an abstract strategy type, declare which auxiliary slots
you consume, and implement a single `_partition` method. `partition` handles cohort-size resolution, slot validation,
and result wrapping.

## Checklist

1. Choose the right abstract supertype.
   - [`AbstractSplitStrategy`](@ref): single-pass strategies that return a [`TrainTestSplit`](@ref).
   - [`AbstractCVStrategy`](@ref): cross-validation strategies whose fold sizes are fixed by the strategy itself
     (typically via `k`).
   - [`AbstractResamplingCVStrategy`](@ref): CV strategies whose folds are independent random splits sized by the
     caller (`train`/`test` per fold).
2. Declare the auxiliary slots your strategy reads with [`consumes`](@ref) and (optionally)
   [`fallback_from_data`](@ref).
3. Implement `DataSplits._partition` with the signature matching your supertype.

To contribute the strategy to DataSplits itself, also add a test file `test/test-<name>.jl` (`test/runtests.jl` picks up
any `test-*.jl`), `include` the new file and export the strategy in `src/DataSplits.jl`, and add a documentation page.

## Traits

```julia
consumes(alg)           -> NTuple{N,Symbol}    # subset of (:data, :target, :time, :groups)
fallback_from_data(alg) -> NTuple{N,Symbol}    # subset of consumes(alg)
```

`consumes` lists every slot the strategy reads; `partition` uses this to validate keyword arguments and length-check
the slot vectors. `fallback_from_data` is the subset of consumed slots for which `data` itself may stand in when the
caller omits the keyword (e.g. `partition(timestamps, TimeSplit(); …)` works because `TimeSplit` declares
`fallback_from_data = (:time,)`).

The default is `()` for both: the strategy reads no auxiliary slots and accepts no fallbacks. The special `:data` slot
does not add a keyword argument. Declaring it in `consumes` instructs `partition` to convert `data` to a
features×samples matrix (`_to_feature_matrix`) before forwarding it to `_partition`. Use it when your strategy operates
directly on the feature matrix (as all distance-based strategies do). Omit it if your strategy only needs indices or
auxiliary vectors.

## `_partition` contract

```julia
# AbstractSplitStrategy: single-pass
_partition(data, alg::MyStrategy;
           n_train, n_test,
           target, time, groups,
           rng,
           kwargs...) -> AbstractSplitResult

# AbstractCVStrategy: fold sizes intrinsic to the strategy
_partition(data, alg::MyCV;
           target, time, groups,
           rng,
           kwargs...) -> CrossValidationSplit

# AbstractResamplingCVStrategy: caller-sized resamples
_partition(data, alg::MyResamplingCV;
           n_train, n_test,
           target, time, groups,
           rng,
           kwargs...) -> CrossValidationSplit
```

The arguments are post-resolution: `n_train` and `n_test` are integer counts; `target`, `time`, and `groups` are either
the resolved vectors or `nothing` (only forwarded if your strategy declares them in `consumes`). Always accept
`kwargs...` so the signature stays forward-compatible as new slots are added.

Use [`MLUtils.numobs`](https://juliaml.github.io/MLUtils.jl/) for the observation count and
[`MLUtils.getobs`](https://juliaml.github.io/MLUtils.jl/) / [`MLUtils.obsview`](https://juliaml.github.io/MLUtils.jl/)
for container-agnostic access. Return indices in `1:N`, never the materialised data.

## Example: a single-pass strategy

A strategy that puts the first `n_train` observations (in container order) into the train cohort:

```@example extending
using DataSplits

struct FirstNSplit <: AbstractSplitStrategy end

DataSplits.consumes(::FirstNSplit) = ()
DataSplits.fallback_from_data(::FirstNSplit) = ()

function DataSplits._partition(data, ::FirstNSplit; n_train, n_test, kwargs...)
    return TrainTestSplit(1:n_train, (n_train + 1):(n_train + n_test))
end

X = rand(3, 10)  # 3 features × 10 samples
res = partition(X, FirstNSplit(); train = 0.8, test = 0.2)
X_train, X_test = splitdata(res, X)

size(X_train), size(X_test)
```

## Example: a CV strategy consuming groups

A toy `OddEvenGroupCV` that puts odd group IDs in test for fold 1 and even ones in test for fold 2:

```@example extending
struct OddEvenGroupCV <: AbstractCVStrategy end

DataSplits.consumes(::OddEvenGroupCV) = (:groups,)
DataSplits.fallback_from_data(::OddEvenGroupCV) = (:groups,)

function DataSplits._partition(data, ::OddEvenGroupCV; groups, kwargs...)
    odd_idx = findall(isodd, groups)
    even_idx = findall(iseven, groups)
    f1 = TrainTestSplit(even_idx, odd_idx)
    f2 = TrainTestSplit(odd_idx, even_idx)
    return CrossValidationSplit([f1, f2])
end

group_ids = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
cvs = partition(X, OddEvenGroupCV(); groups = group_ids)

[testindices(fold) for fold in folds(cvs)]
```

Because `(:groups,)` is also in `fallback_from_data`, the shorthand `partition(group_ids, OddEvenGroupCV())` works too.

## Custom result types

If your strategy returns a custom subtype of [`AbstractSplitResult`](@ref) rather than `TrainTestSplit` /
`TrainValTestSplit` / `CrossValidationSplit`, also implement:

- [`splitdata`](@ref) and [`splitview`](@ref), for the two-argument materialisation calls.
- [`trainview`](@ref), [`testview`](@ref), [`traindata`](@ref) and [`testdata`](@ref), for per-cohort access.
- [`trainindices`](@ref), [`testindices`](@ref), and (if applicable) [`valindices`](@ref), the stable accessor
  contract.
- Iteration if you want destructuring (`train, test = res`).

See `NestedFold` in `src/strategies/NestedCV.jl` for a worked example of a custom result type with all of the above.

## Validation

Cohort sizes are validated by `partition`, so `_partition` does not need to check them again. Validate the strategy's
own parameters (e.g. a swap rate that must lie in `(0, 1)`) in its constructor. Throw `SplitParameterError` for invalid
parameters and `SplitInputError` for malformed inputs; see [Core API Reference](03-core-api-reference.md#Exceptions).
