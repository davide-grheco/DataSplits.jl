"""
    GroupBootstrapSplit(n_splits::Integer) <: AbstractCVStrategy

Group bootstrap cross-validation. Each of the `n_splits` resamples draws groups with
replacement, as many draws as there are groups. The train cohort holds every sample of
each drawn group, once per draw; the test cohort holds the samples of the groups never
drawn (out-of-bag). No group is in both cohorts.

Groups are passed with the `groups=` keyword, or `data` itself plays that role.

# Fields
- `n_splits::Int`: Number of bootstrap resamples (must be ≥ 1).

# Notes
- Train contains duplicates by design, as in [`BootstrapSplit`](@ref).
- Train and test sizes vary between resamples.
- A resample that draws every group, leaving no out-of-bag test cohort, is drawn
  again. Throws a `SplitParameterError` for fewer than 2 groups, or if 100 draws in a
  row leave no out-of-bag group.

# Examples
```julia
cvs = partition(X, GroupBootstrapSplit(50); groups = patient_ids, rng = Xoshiro(42))

# Fallback: ids are simultaneously the data and the groups.
cvs = partition(patient_ids, GroupBootstrapSplit(50); rng = Xoshiro(42))
```
"""
struct GroupBootstrapSplit <: AbstractCVStrategy
    n_splits::Int
    function GroupBootstrapSplit(n_splits::Integer)
        n_splits >= 1 || throw(
            SplitParameterError("GroupBootstrapSplit requires n_splits ≥ 1, got n_splits=$n_splits."),
        )
        return new(Int(n_splits))
    end
end

consumes(::GroupBootstrapSplit) = (:groups,)
fallback_from_data(::GroupBootstrapSplit) = (:groups,)

function _partition(data, alg::GroupBootstrapSplit; groups, rng = Random.default_rng(), kwargs...)
    sorted_keys, perm = groupsortperm(groups)
    off = group_offsets(sorted_keys, perm, groups)
    n_groups = length(sorted_keys)
    n_groups >= 2 || throw(
        SplitParameterError("GroupBootstrapSplit requires at least 2 groups, got $n_groups."),
    )
    members(b) = perm[(off[b] + 1):off[b + 1]]

    result = Vector{TrainTestSplit{Vector{Int}}}(undef, alg.n_splits)
    for i in 1:alg.n_splits
        drawn, out_of_bag = _draw_groups_with_out_of_bag(rng, n_groups)
        train = reduce(vcat, members.(drawn))
        test = sort!(reduce(vcat, members.(out_of_bag)))
        result[i] = TrainTestSplit(train, test)
    end
    return CrossValidationSplit(result)
end

const _MAX_GROUP_BOOTSTRAP_DRAWS = 100

"""
    _draw_groups_with_out_of_bag(rng, n_groups) -> (drawn, out_of_bag)

`n_groups` group indices drawn with replacement, redrawn until at least one group is
left out, and the sorted groups left out.
"""
function _draw_groups_with_out_of_bag(rng, n_groups::Integer)
    for _ in 1:_MAX_GROUP_BOOTSTRAP_DRAWS
        drawn = rand(rng, 1:n_groups, n_groups)
        out_of_bag = complement(n_groups, drawn)
        isempty(out_of_bag) || return drawn, out_of_bag
    end
    throw(
        SplitParameterError(
            "GroupBootstrapSplit: $_MAX_GROUP_BOOTSTRAP_DRAWS draws in a row drew every group, so no " *
                "out-of-bag test cohort was left. Use more groups.",
        ),
    )
end
