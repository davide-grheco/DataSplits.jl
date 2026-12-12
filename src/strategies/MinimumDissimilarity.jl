"""
    MinimumDissimilaritySplit(; distance_cutoff=0.35, metric=Euclidean(), lazy=false)

Minimum dissimilarity selection: [`OptiSimSplit`](@ref) with
`max_subsample_size = 1`, which adds one random candidate outside `distance_cutoff`
of the selection per iteration. Returns an `OptiSimSplit`.

# Arguments
- `distance_cutoff`: Similarity threshold (default: 0.35).
- `metric::Distances.SemiMetric`: Distance metric (default: `Euclidean()`).
- `lazy`: compute distances when needed instead of as a full matrix first.

# Examples
```julia
res = partition(X, MinimumDissimilaritySplit(); train=70, test=30)
X_train, X_test = splitdata(res, X)
```

# References
- [Clark, J. Chem. Inf. Comput. Sci. 37, 1181 (1997)](@cite clarkOptiSim97)
"""
MinimumDissimilaritySplit(; distance_cutoff = 0.35, metric = Euclidean(), lazy = false) =
    OptiSimSplit(; max_subsample_size = 1, distance_cutoff, metric, lazy)
