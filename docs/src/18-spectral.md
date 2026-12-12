```@meta
CurrentModule = DataSplits
```

# Spectral Split

**Spectral splitting** [klarnerDrug23](@cite) partitions samples into train and test cohorts by spectral clustering
[ngSpectral01](@cite) on the normalised graph Laplacian of a pairwise affinity matrix. Similar samples end up in the same
cluster, and whole clusters are assigned to either train or test, so the two cohorts are more separated than in a random
split.

This tests generalisation to regions of the feature space that are not represented in training, rather than
interpolation between nearby training points.

## How it works

1. **Pairwise distance matrix.** Compute the N × N distance matrix using the chosen metric (default: Euclidean).
2. **RBF affinity matrix.** Convert distances to affinities with a Gaussian kernel `W[i,j] = exp(−d²/(2σ²))`, where σ is
   the median pairwise distance (the _median heuristic_).
3. **Normalised graph Laplacian.** Form `L = I − D^{−1/2} W D^{−1/2}`, where D is the diagonal degree matrix.
4. **Spectral embedding.** Compute the eigenvectors of the `n_clusters` smallest eigenvalues of `L` and row-normalise the
   resulting N × n_clusters matrix.
5. **K-means clustering.** Run k-means on the embedding to assign each sample to one of `n_clusters` clusters.
6. **Cluster assignment.** Shuffle the clusters, then add them to the training cohort until `n_train` is reached; the
   remaining clusters go to test.

## Notes on split sizes

Because clusters are added whole, the training cohort can exceed `n_train` by up to one cluster's worth of samples. A
larger `n_clusters` reduces the maximum overshoot.

## Tuning n_clusters

`n_clusters` (default `10`) controls the granularity of the partition:

- **Fewer clusters**: larger blocks, so sizes may overshoot more, but train and test are more separated.
- **More clusters**: smaller blocks, so sizes are closer to those requested, but the separation is weaker, approaching
  random assignment as `n_clusters` approaches N.

## API reference

- [`SpectralSplit`](@ref)
