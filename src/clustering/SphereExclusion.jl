using Distances
import Clustering: ClusteringResult, assignments, counts, nclusters, wcounts
import DataSplits: distance_matrix
using StatsBase: minmax

"""
    SphereExclusionResult

Result of sphere exclusion clustering.

# Fields
- `assignments::Vector{Int}`: Cluster index per point (1-based).
- `radius::Float64`: Exclusion radius used for clustering.
- `metric::Distances.SemiMetric`: Distance metric used.
"""
struct SphereExclusionResult <: ClusteringResult
    assignments::Vector{Int}
    radius::Float64
    metric::Distances.SemiMetric
end

assignments(R::SphereExclusionResult) = R.assignments
nclusters(R::SphereExclusionResult) = isempty(R.assignments) ? 0 : maximum(R.assignments)
counts(R::SphereExclusionResult) = [count(==(k), R.assignments) for k in 1:nclusters(R)]
wcounts(R::SphereExclusionResult) = Float64.(counts(R))

const _CENTRE_ORDERS = (:data, :density)

"""
    sphere_exclusion(data; radius::Real, metric::Distances.SemiMetric=Euclidean(), centre_order::Symbol=:data) -> SphereExclusionResult

Clusters samples in `data` using the sphere exclusion algorithm.

# Arguments
- `data`: Data matrix or container. Columns are samples.
- `radius::Real`: Exclusion radius (normalized to [0, 1]).
- `metric::Distances.SemiMetric`: Distance metric (default: Euclidean()).
- `centre_order::Symbol`: Order in which samples are tried as cluster centres.
  `:data` (default) takes them in data order. `:density` takes first the samples
  with the most neighbours within `radius`, ties in data order: the Butina (1999)
  algorithm.

# Returns
- `SphereExclusionResult`: Clustering result with assignments, radius, and metric.

# Notes
- The distance matrix is normalized to [0, 1] before clustering.
- Each cluster contains all points within `radius` of the cluster center.
- Neighbour counts for `:density` are computed once, on all samples.

# Examples
```julia
result = sphere_exclusion(X; radius=0.2)
assignments = result.assignments

# Butina clustering: densest samples become centres first.
result = sphere_exclusion(X; radius=0.2, centre_order=:density)
```
"""
function sphere_exclusion(
        data;
        radius::Real,
        metric::Distances.SemiMetric = Euclidean(),
        centre_order::Symbol = :data,
    )
    centre_order in _CENTRE_ORDERS || throw(
        SplitParameterError(
            "sphere_exclusion: unknown centre_order $(repr(centre_order)). Use one of $(join(repr.(_CENTRE_ORDERS), ", ")).",
        ),
    )
    N = numobs(data)
    if N == 0
        return SphereExclusionResult(Int[], float(radius), metric)
    end
    D = distance_matrix(data, metric)
    mn = minimum(D)
    mx = maximum(D)
    if mx > mn
        D .= (D .- mn) ./ (mx - mn)
    else
        fill!(D, zero(eltype(D)))
    end

    unassigned = trues(N)
    assign = zeros(Int, N)
    cid = 1
    rad = float(radius)
    centres = centre_order === :density ? sortperm(vec(count(<=(rad), D; dims = 1)); rev = true) : (1:N)

    @inbounds for i in centres
        unassigned[i] || continue

        col = @view D[:, i]
        for j in 1:N
            if unassigned[j] && col[j] <= rad
                assign[j] = cid
                unassigned[j] = false
            end
        end
        cid += 1
    end
    return SphereExclusionResult(assign, rad, metric)
end
