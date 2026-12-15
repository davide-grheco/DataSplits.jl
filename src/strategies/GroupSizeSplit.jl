"""
    GroupSizeSplit() <: AbstractSplitStrategy

Deterministic group-aware train/test split. Whole groups go to train from the
largest down until train holds at least `n_train` samples; the remaining,
smaller groups form the test cohort. Groups of equal size are taken in order of
first appearance in the data.

No test group is larger than a train group.

Groups are passed with the `groups=` keyword, or `data` itself plays that role.

# Notes
- Because groups are added whole, the train cohort may overshoot `n_train`.
- No `rng` is used: the same groups always give the same split.

# Examples
```julia
# Scaffold split, with scaffold labels computed beforehand (e.g. with RDKit).
res = partition(X, GroupSizeSplit(); groups = scaffolds, train = 0.8, test = 0.2)

# Butina split.
clusters = sphere_exclusion(X; radius = 0.3, centre_order = :density).assignments
res = partition(X, GroupSizeSplit(); groups = clusters, train = 0.8, test = 0.2)
```
"""
struct GroupSizeSplit <: AbstractSplitStrategy end

consumes(::GroupSizeSplit) = (:groups,)
fallback_from_data(::GroupSizeSplit) = (:groups,)

function _partition(data, ::GroupSizeSplit; groups, n_train, n_test, kwargs...)
    sorted_keys, perm = groupsortperm(groups)
    off = group_offsets(sorted_keys, perm, groups)
    group_size = diff(off)
    first_index = perm[off[1:(end - 1)] .+ 1]
    largest_first = sort(eachindex(sorted_keys); by = b -> (-group_size[b], first_index[b]))
    return _fill_train_test(perm, off, largest_first, n_train)
end
