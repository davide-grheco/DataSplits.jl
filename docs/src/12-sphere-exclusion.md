```@meta
CurrentModule = DataSplits
```

# Sphere Exclusion

`sphere_exclusion` clusters samples by picking a centre point and assigning to it all samples within a specified radius.
The radius is applied to the **normalised** distance matrix (scaled to [0, 1]), so it is unitless and portable across
datasets with different absolute scales.

This is a clustering utility, not a split strategy itself. Use the resulting cluster assignments as the `groups=`
argument to any group-aware split or CV strategy.

## How it works

1. Normalise the pairwise distance matrix to [0, 1].
2. Take the first unassigned sample, in data order, as a new cluster centre.
3. Assign to that cluster every unassigned sample within `radius` of the centre.
4. Repeat until all samples are assigned.

The number of clusters is determined automatically by `radius`: smaller radii produce more, smaller clusters; larger
radii produce fewer, larger ones.

## Butina clustering

With `centre_order = :density`, step 2 takes centres in a different order: first the samples with the most neighbours
within `radius`, counted once on the whole data set, with ties in data order. This is the clustering of
[butinaUnsupervised99](@citet). A dense region then gets its centre in its middle rather than wherever its first sample
in the data happens to lie. Samples with equal neighbour counts are still taken in data order, and such ties are
common, so reordering the samples can still change the clusters.

```julia
result = sphere_exclusion(X; radius = 0.3, centre_order = :density)
```

A sample whose neighbours were all claimed by denser centres forms a cluster of its own, even if it has neighbours.

Butina clusters combined with [`GroupSizeSplit`](@ref), which sends the largest clusters to train and the rarest to
test, give the Butina split used in molecular property benchmarks; see [Group-Aware Splits](07-group-aware.md).

## Usage

```julia
using DataSplits

result = sphere_exclusion(X; radius = 0.3)
cluster_ids = result.assignments   # Vector{Int}, one entry per sample

# Use assignments as groups for a group-aware split.
res = partition(X, GroupShuffleSplit();
                groups = cluster_ids, train = 0.8, test = 0.2)

# Use with GroupKFold so that no cluster spans training and test folds.
cvs = partition(X, GroupKFold(5); groups = cluster_ids)

# Custom metric.
using Distances
result = sphere_exclusion(X; radius = 0.2, metric = Cityblock())
```

## Choosing the radius

The `radius` parameter (in [0, 1] after normalisation) controls cluster granularity:

| Radius            | Effect                                        |
| ----------------- | --------------------------------------------- |
| Small (0.05–0.15) | Many small, tight clusters                    |
| Medium (0.2–0.4)  | Moderate cluster sizes                        |
| Large (0.5+)      | Few large clusters; groups can be very uneven |

The right radius depends on the density of your data. Check the number and sizes of the clusters before splitting: a
group-aware split needs at least as many clusters as folds, and many more for cohort sizes close to those requested.
With the default `centre_order = :data`, centres are taken in data order, so reordering the samples can change the
clusters.

## Return value

`sphere_exclusion` returns a [`SphereExclusionResult`](@ref) with:

- `assignments::Vector{Int}`: cluster ID per sample (1-based).
- `radius::Float64`: the radius that was used.
- `metric::Distances.SemiMetric`: the metric that was used.

The result implements the `Clustering.ClusteringResult` interface, so the Clustering.jl accessors `assignments`,
`nclusters` and `counts` work after `using Clustering`.

## API reference

- [`sphere_exclusion`](@ref)
- [`SphereExclusionResult`](@ref)
