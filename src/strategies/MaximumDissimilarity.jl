"""
    MaximumDissimilaritySplit(; distance_cutoff=0.35, metric=Euclidean(), lazy=false)

Maximum dissimilarity selection (Clark 1997): [`OptiSimSplit`](@ref) with
`max_subsample_size = 0`, which considers all remaining candidates each iteration.
Returns an `OptiSimSplit`.

# Arguments
- `distance_cutoff`: Similarity threshold (default: `0.35`).
- `metric::Distances.SemiMetric`: Distance metric (default: `Euclidean()`).
- `lazy`: compute distances when needed instead of as a full matrix first.

# Notes
- Greedily includes outliers; remove them before splitting if not desired.

# References
- Clark, R. D. (1997). OptiSim: An Extended Dissimilarity Selection Method for Finding
  Diverse Representative Subsets. *J. Chem. Inf. Comput. Sci.*, 37(6), 1181–1188.

# Examples
```julia
res = partition(X, MaximumDissimilaritySplit(); train=70, test=30)
X_train, X_test = splitdata(res, X)
```
"""
MaximumDissimilaritySplit(; distance_cutoff = 0.35, metric = Euclidean(), lazy = false) =
    OptiSimSplit(; max_subsample_size = 0, distance_cutoff, metric, lazy)
