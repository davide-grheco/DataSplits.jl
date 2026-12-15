"""
    RepeatedGroupKFold(k::Integer; n_repeats::Integer = 10) <: AbstractCVStrategy

Repeated group k-fold cross-validation. Runs [`GroupKFold`](@ref) with
`shuffle = true` `n_repeats` times, producing `k * n_repeats` folds. Within each
repeat no group is in both the train and the test cohort of a fold; across repeats the
group-to-fold assignments differ.

Groups are passed with the `groups=` keyword, or `data` itself plays that role.

# Fields
- `k::Int`: Number of folds per repeat (must be ≥ 2 and ≤ the number of groups).
- `n_repeats::Int`: Number of repeats (must be ≥ 1).

# Examples
```julia
cvs = partition(X, RepeatedGroupKFold(5; n_repeats = 10); groups = patient_ids, rng = Xoshiro(42))
```
"""
struct RepeatedGroupKFold <: AbstractCVStrategy
    k::Int
    n_repeats::Int
    function RepeatedGroupKFold(k::Integer, n_repeats::Integer)
        _check_k("RepeatedGroupKFold", k)
        n_repeats >= 1 || throw(
            SplitParameterError("RepeatedGroupKFold requires n_repeats ≥ 1, got n_repeats=$n_repeats."),
        )
        return new(Int(k), Int(n_repeats))
    end
end

RepeatedGroupKFold(k::Integer; n_repeats::Integer = 10) = RepeatedGroupKFold(k, n_repeats)

consumes(::RepeatedGroupKFold) = (:groups,)
fallback_from_data(::RepeatedGroupKFold) = (:groups,)

function _partition(data, alg::RepeatedGroupKFold; groups, rng = Random.default_rng(), kwargs...)
    inner = GroupKFold(alg.k; shuffle = true)
    all_folds = TrainTestSplit{Vector{Int}}[]
    for _ in 1:alg.n_repeats
        append!(all_folds, folds(_partition(data, inner; groups, rng)))
    end
    return CrossValidationSplit(all_folds)
end
