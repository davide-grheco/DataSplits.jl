using Distances

"""
    MinDistanceSplit(; min_distance, metric = Euclidean()) <: AbstractSplitStrategy

Train/test split in which every test sample is at least `min_distance` from every
training sample, discarding the samples that would break this.

Samples closer than `min_distance` are linked, and linked samples stay in the same
cohort. The test cohort gets exactly `n_test` samples: whole groups of linked samples
first, largest that still fits first, then a cut from the largest remaining group.
Samples of that group linked to the cut are discarded; everything else is training
data, so the training cohort is the requested size minus the discarded samples.

# Fields
- `min_distance::Float64`: Smallest distance allowed between a training and a test
  sample.
- `metric::Distances.SemiMetric`: Distance metric (default: `Euclidean()`).

# Notes
- Returns a [`TrainTestDiscardSplit`](@ref); see [`discardedindices`](@ref).
- Throws a `SplitInputError` when no training sample is left or a distance is NaN.
- Precomputes the full N×N distance matrix (O(N²) memory).

# Examples
```julia
res = partition(X, MinDistanceSplit(; min_distance = 0.5); train = 80, test = 20)
X_train, X_test = splitdata(res, X)
discardedindices(res)
```

# References
- [Steshin, NeurIPS Datasets and Benchmarks (2023)](@cite steshinLoHi23)
"""
struct MinDistanceSplit{M <: Distances.SemiMetric} <: AbstractSplitStrategy
    min_distance::Float64
    metric::M
    function MinDistanceSplit(min_distance::Real, metric::M) where {M <: Distances.SemiMetric}
        min_distance >= 0 || throw(
            SplitParameterError("MinDistanceSplit requires min_distance ≥ 0, got min_distance=$min_distance."),
        )
        return new{M}(Float64(min_distance), metric)
    end
end

MinDistanceSplit(; min_distance::Real, metric::Distances.SemiMetric = Euclidean()) =
    MinDistanceSplit(min_distance, metric)

consumes(::MinDistanceSplit) = (:data,)
fallback_from_data(::MinDistanceSplit) = ()
_stacks_vector_data(::MinDistanceSplit) = true

function _partition(
        X,
        s::MinDistanceSplit;
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    D = distance_matrix(X, s.metric)
    any(isnan, D) && throw(
        SplitInputError("MinDistanceSplit found NaN distances. Remove or impute NaN values first."),
    )
    linked = (D .< s.min_distance) .| (D' .< s.min_distance)
    groups = sort(_linked_groups(linked); by = length, rev = true)
    in_test, missing_test = _whole_groups_to_test(groups, size(linked, 1), n_test)
    discarded = falses(length(in_test))
    if missing_test > 0
        group = groups[findfirst(g -> !in_test[first(g)], groups)]
        cut = _cut_from_group(linked, group, missing_test)
        in_test[cut] .= true
        discarded[group] .= .!in_test[group] .& vec(any(view(linked, group, cut); dims = 2))
    end

    train = findall(.!in_test .& .!discarded)
    isempty(train) && throw(
        SplitInputError(
            "MinDistanceSplit left no training samples: min_distance=$(s.min_distance) links too many " *
                "samples to the test cohort. Use a smaller min_distance or a smaller test cohort.",
        ),
    )
    return TrainTestDiscardSplit(train, findall(in_test), findall(discarded))
end

"""
    _breadth_first(linked, start; limit) -> Vector{Int}

Samples reached from `start` through `linked`, in breadth-first order, stopping
once `limit` samples are reached.
"""
function _breadth_first(linked::AbstractMatrix{Bool}, start::Int; limit::Integer = size(linked, 1))
    visited = falses(size(linked, 1))
    visited[start] = true
    order = [start]
    next = 1
    while next <= length(order) && length(order) < limit
        neighbours = findall(view(linked, :, order[next]) .& .!visited)
        visited[neighbours] .= true
        append!(order, neighbours)
        next += 1
    end
    return first(order, limit)
end

"""
    _whole_groups_to_test(groups, n_samples, n_test) -> (in_test, missing_test)

Marks whole `groups` as test, in order, skipping any that would exceed `n_test`.
Returns the test mask and how many test samples are still missing.
"""
function _whole_groups_to_test(groups, n_samples::Integer, n_test::Integer)
    in_test = falses(n_samples)
    missing_test = n_test
    for group in groups
        length(group) <= missing_test || continue
        in_test[group] .= true
        missing_test -= length(group)
    end
    return in_test, missing_test
end

"""
    _linked_groups(linked) -> Vector{Vector{Int}}

Connected components of the graph with adjacency matrix `linked`, each sorted.
"""
function _linked_groups(linked::AbstractMatrix{Bool})
    grouped = falses(size(linked, 1))
    groups = Vector{Int}[]
    for start in axes(linked, 1)
        grouped[start] && continue
        group = sort!(_breadth_first(linked, start))
        grouped[group] .= true
        push!(groups, group)
    end
    return groups
end

const _MAX_CUT_STARTS = 32

"""
    _cut_from_group(linked, group, cut_size) -> Vector{Int}

The `cut_size` samples of `group` nearest in link hops to one of its least-connected
samples, picking the start that leaves the fewest linked samples outside the cut.
"""
function _cut_from_group(linked::AbstractMatrix{Bool}, group::Vector{Int}, cut_size::Integer)
    degree = [count(view(linked, group, i)) for i in group]
    starts = group[sortperm(degree)][1:min(_MAX_CUT_STARTS, length(group))]
    cuts = [_breadth_first(linked, start; limit = cut_size) for start in starts]
    return argmin(cut -> _linked_outside(linked, group, cut), cuts)
end

"""
    _linked_outside(linked, group, cut) -> Int

Number of samples of `group` outside `cut` that are linked to a sample in `cut`.
"""
function _linked_outside(linked::AbstractMatrix{Bool}, group::Vector{Int}, cut::Vector{Int})
    in_cut = Set(cut)
    return count(i -> !(i in in_cut) && any(view(linked, i, cut)), group)
end
