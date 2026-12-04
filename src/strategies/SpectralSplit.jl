using ArnoldiMethod: partialschur, partialeigen
using Clustering: kmeans, assignments
using Distances
using LinearAlgebra
using Statistics: median!

"""
    SpectralSplit <: AbstractSplitStrategy

Spectral graph-partitioning train/test split.

Builds an affinity graph over the samples, computes the normalised graph
Laplacian, embeds the data in the space spanned by its `n_clusters` smallest
eigenvectors, clusters with k-means, then assigns clusters to the training and
test cohorts (see Notes below).

Spectral splitting tends to produce train and test sets that are more
structurally separated than random or Kennard–Stone splits: samples within the
same cluster are similar; samples in different clusters are dissimilar.  This
creates a harder, more realistic evaluation scenario.

# Fields
- `n_clusters::Int`: Number of spectral clusters / k-means centres (default `10`).
- `metric::Distances.SemiMetric`: Distance metric for building the affinity
  matrix (default: `Euclidean()`).

# Notes
- **Approximate sizes.** Clusters are added to the training cohort in random
  order until `n_train` is reached; the actual count may exceed `n_train` by up
  to one cluster's worth of samples.
- **Bandwidth.** The RBF affinity kernel `W[i,j] = exp(−d²/(2σ²))` uses the
  median pairwise distance as the bandwidth `σ` (the *median heuristic*).
- Precomputes the full N×N distance matrix (O(N²) memory).

# Examples
```julia
res = partition(X, SpectralSplit(); train = 70, test = 30)
X_train, X_test = splitdata(res, X)

res = partition(X, SpectralSplit(20); train = 0.8, test = 0.2)
```

# References
Klarner et al. A tougher molecular data split: spectral split.
Oxford Protein Informatics Group Blog (2024).
<https://www.blopig.com/blog/2024/12/a-tougher-molecular-data-split-spectral-split/>.

Ng, A. Y.; Jordan, M. I.; Weiss, Y. On Spectral Clustering: Analysis and an
Algorithm. *NeurIPS* 2001.
"""
struct SpectralSplit <: AbstractSplitStrategy
    n_clusters::Int
    metric::Distances.SemiMetric
end

SpectralSplit(n_clusters::Integer = 10; metric = Euclidean()) =
    SpectralSplit(Int(n_clusters), metric)

consumes(::SpectralSplit) = (:data,)
fallback_from_data(::SpectralSplit) = ()

"""
    _leading_eigenvectors(M::Symmetric, k::Integer) -> Matrix

The `k` eigenvectors of `M` with the largest eigenvalues. These span the same
subspace as the `k` smallest eigenvectors of the Laplacian `L = I - M`.
"""
function _leading_eigenvectors(M::Symmetric, k::Integer)
    N = size(M, 1)
    dense() = eigen(M).vectors[:, N:-1:(N - k + 1)]

    (N <= 64 || k >= N - 1) && return dense()

    decomposition, history = partialschur(M; nev = k, which = :LR, tol = 1.0e-9)
    history.converged || return dense()

    return partialeigen(decomposition)[2][:, 1:k]
end

function _spectral_embed!(D::AbstractMatrix, n_clusters::Integer)
    σ = max(median!(D[triu(trues(size(D)), 1)]), 1.0e-10)
    inv_2σ² = 1 / (2 * σ^2)
    W = _to_float(D)
    W .= exp.(.-W .^ 2 .* inv_2σ²)
    W[diagind(W)] .= 0  # no self-loops

    # Normalised affinity M = D^{-1/2} W D^{-1/2}; the graph Laplacian is L = I − M.
    deg = vec(sum(W; dims = 2))
    deg_inv_sqrt = 1 ./ sqrt.(max.(deg, 1.0e-10))
    W .*= deg_inv_sqrt .* deg_inv_sqrt'
    M = Symmetric(W)

    embedding = _leading_eigenvectors(M, n_clusters)  # N × n_clusters

    # Row-normalise (standard spectral clustering step)
    row_norms = sqrt.(sum(embedding .^ 2; dims = 2))
    embedding = embedding ./ max.(row_norms, 1.0e-10)

    return embedding
end

function _partition(
        X,
        s::SpectralSplit;
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    N = numobs(X)
    n_clusters = min(s.n_clusters, N)

    D = distance_matrix(X, s.metric)
    embedding = _spectral_embed!(D, n_clusters)

    # k-means on the spectral embedding (Clustering.jl: columns = observations)
    km = kmeans(Matrix(embedding'), n_clusters; maxiter = 300, rng = rng)
    labels = assignments(km)

    # Assign clusters to train/test (GroupShuffleSplit-style greedy)
    sorted_keys, perm = groupsortperm(labels)
    off = group_offsets(sorted_keys, perm, labels)
    n_groups = length(sorted_keys)

    block_order = shuffle(rng, collect(1:n_groups))
    train_idx = Int[]
    test_idx = Int[]
    for b in block_order
        idxs = perm[(off[b] + 1):off[b + 1]]
        if length(train_idx) < n_train
            append!(train_idx, idxs)
        else
            append!(test_idx, idxs)
        end
    end

    return TrainTestSplit(train_idx, test_idx)
end

function _partition(
        X::AbstractVector{<:AbstractVector},
        s::SpectralSplit;
        n_train,
        n_test,
        rng = Random.default_rng(),
        kwargs...,
    )
    return _partition(stack(X), s; n_train, n_test, rng)
end
