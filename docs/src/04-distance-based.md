```@meta
CurrentModule = DataSplits
```

# Distance-Based Splitting

Distance-based strategies in DataSplits are sample-subset selection methods. Rather than selecting training
observations according to their frequency in the observed data, they deliberately choose observations that cover a
feature space, a response range, or both.

This approach has a long history in chemometrics, where a large pool of candidate samples may be available, but only a
subset can be included in a calibration experiment or subjected to expensive reference measurements. In this setting,
the aim is to construct a training or calibration set that represents as much of the available domain as possible
[daszykowskiOptimal02](@cite) [bianReview25](@cite).

This is a different objective from estimating future prediction performance. A strategy that constructs a useful
training set does not necessarily leave behind a representative test set.

## What problem do distance-based methods solve?

Random sampling follows the density of the observed data: observations from dense regions are more likely to be selected
than observations from sparse regions. This is appropriate when the aim is to reproduce that distribution, but it can be
undesirable when the objective is to construct a calibration set that covers the available domain with a limited number
of samples.

Distance-based selection instead uses a notion of similarity between observations to favour samples that add new
coverage to the selected set. Depending on the strategy, this similarity may be defined using:

- The predictor or feature space `X`;
- Both predictors `X` and response `y`;
- A covariance-aware distance such as Mahalanobis distance; or
- A stochastic or approximate search over candidate observations.

The result is generally a training set that is more uniformly spread through the space used for selection.

## Training-set design is not performance evaluation

The distinction between selecting informative training observations and selecting representative evaluation observations
is important.

A method such as Kennard–Stone deliberately selects observations near the boundaries and poorly covered regions of the
feature space for training. The observations left over therefore tend to occupy regions already covered by the selected
training set. They are not an independent or random sample from the original population, because their inclusion in the
test cohort is determined by the training-set selection procedure.

Use the complement as an evaluation set only when the question answered by that particular split matches the scientific
or deployment question you intend to study.

> When prospective performance is the objective, reserve evaluation data using a scheme that reflects the intended
> deployment population before applying distance-based sample selection. If performance is estimated by resampling,
> treat the distance-based selection step as part of model development and repeat it using only the training
> observations available in each evaluation fold.

[xuSplitting18](@citet) compared several validation procedures against large independent blind test sets and found that
Kennard–Stone and SPXY could give poor estimates of generalisation performance. In their experiments, the estimates
tended to be pessimistic with very small training sets and optimistic with larger training fractions. However, the
models selected using these methods often performed similarly to those selected by other resampling procedures.

Other studies have likewise shown that reported validation performance depends on how the data are partitioned. In six
QSAR/QSPR case studies, [puzynInvestigating11](@citet) reported better external-validation statistics for splits that
used descriptor information than for splits based only on the response.

These results are not contradictory: the quality of the training set and the quality of the performance estimate are
different properties of a split [crucittiTrain26](@cite).

## The family at a glance

| Strategy                            | Selection space | Main purpose                                                      |
| ----------------------------------- | --------------- | ----------------------------------------------------------------- |
| [`KennardStoneSplit`](@ref)         | `X`             | Maximin coverage of feature space                                 |
| [`SPXYSplit`](@ref)                 | `X` + `y`       | Coverage of predictors and response jointly                       |
| [`MDKSSplit`](@ref)                 | `X` + `y`       | Joint coverage using Mahalanobis distance in feature space        |
| [`OptiSimSplit`](@ref)              | `X`             | Approximate space-filling selection with tunable candidate search |
| [`MinimumDissimilaritySplit`](@ref) | `X`             | OptiSim with one random candidate per step                        |
| [`MaximumDissimilaritySplit`](@ref) | `X`             | OptiSim with every remaining candidate per step                   |
| [`MoraisLimaMartinSplit`](@ref)     | `X`             | Randomised perturbation of a Kennard–Stone selection              |
| [`DuplexSplit`](@ref)               | `X`             | Maximin selection of training and test sets in alternation        |
| [`FieldStrengthSplit`](@ref)        | `X`             | Selection by lowest cumulative inverse-squared distance           |
| [`OnionSplit`](@ref)                | `X`             | Layers peeled from the outside in, core assigned at random        |
| [`XYOnionSplit`](@ref)              | `X` + `y`       | Onion layers in the joint SPXY space                              |
| [`SpectralSplit`](@ref)             | `X`             | Whole spectral clusters to train or test, separating the cohorts  |
| [`PuchweinSplit`](@ref)             | `X`             | Outside-in selection in Mahalanobis distance on principal comps.  |
| [`MinDistanceSplit`](@ref)          | `X`             | Every test sample at least a set distance from every train sample |

[`KennardStoneSplit`](@ref), [`SPXYSplit`](@ref), [`MDKSSplit`](@ref), [`DuplexSplit`](@ref) and the OptiSim family take
`lazy = true` to compute distances when needed instead of storing the full matrix (see below).

The individual strategy pages describe their algorithms, assumptions, and original methodological references in more
detail.

## Choosing a strategy

When the response is unavailable or should play no role in sample selection, use an `X`-only strategy such as
[`KennardStoneSplit`](@ref) or [`OptiSimSplit`](@ref).

When the response is already known for the candidate pool and coverage of its range is also important,
[`SPXYSplit`](@ref) or [`MDKSSplit`](@ref) can incorporate that information into selection. Because these methods use
`y` during selection, they are not appropriate for choosing which samples to label when obtaining the reference response
is itself the expensive part of the experiment.

For large candidate pools, pass `lazy = true` when storing the full pairwise distance matrix becomes prohibitive. By
default pairwise distances are cached, which is generally faster; `lazy = true` avoids the quadratic distance matrix by
recomputing distances as required.

## Measuring feature-space coverage

A useful way to compare sample-selection strategies is to measure the distance from each observation to its nearest
training observation. The largest of these distances is sometimes called the **fill distance**: smaller values indicate
that the selected training set leaves smaller uncovered regions of the observed feature space.

The following example uses the Boston housing dataset, containing 506 census tracts described by 13 predictors. Because Euclidean distance is sensitive to feature scale, the predictors are standardised before selection.

```@example distance
using DataSplits
using RDatasets
using Statistics
using Random

boston = dataset("MASS", "Boston")

X = permutedims(Matrix(boston[:, 1:13]))
X = (X .- mean(X; dims = 2)) ./ std(X; dims = 2)

size(X)
```

To make the effect of sample selection easy to see, we deliberately construct a small training subset containing 20% of
the observations, and we calculate the largest distance between any observation and its nearest selected training
observation:

```@example distance
function fill_distance(X, split)
    train = trainindices(split)

    maximum(
        minimum(
            sqrt(sum(abs2, X[:, i] .- X[:, j]))
            for j in train
        )
        for i in axes(X, 2)
    )
end

random_fill = [
    fill_distance(
        X,
        partition(
            X,
            RandomSplit();
            train = 0.2,
            test = 0.8,
            rng = Xoshiro(seed),
        ),
    )
    for seed in 1:100
]

ks_fill = fill_distance(X,
    partition(
        X,
        KennardStoneSplit();
        train = 0.2,
        test = 0.8,
))

(
    kennard_stone = ks_fill,
    random_median = median(random_fill),
    random_range = extrema(random_fill),
)
```

Kennard–Stone is explicitly designed to reduce this kind of uncovered region, so it should provide broader feature-space
coverage than an arbitrary random subset of the same size.

This diagnostic measures **coverage**, not predictive performance. A smaller fill distance does not imply that the
observations left over by the algorithm provide a better estimate of future prediction error.

## The distance metric matters

A distance-based strategy can only be as meaningful as the distance used to define similarity.

Euclidean distance is sensitive to the scale of the input variables. When features use different units or have very
different variances, standardisation or another appropriate transformation should normally be considered before
selection.

High-dimensional, redundant, or strongly correlated feature spaces can also make raw Euclidean distances difficult to
interpret. Depending on the application, a domain-specific metric, dimensionality reduction, or a covariance-aware
distance may better reflect meaningful similarity between observations.

Distance-based strategies take the metric as a `metric` keyword. [`SPXYSplit`](@ref) takes `metric_X` and `metric_y`,
and [`MDKSSplit`](@ref) always uses the Mahalanobis distance. For example:

```julia
using Distances

res = partition(
    X,
    KennardStoneSplit(; metric = Cityblock());
    train = 0.8,
    test = 0.2,
)
```

For a covariance-aware distance, pass [`EmpiricalMahalanobis()`](@ref): the Mahalanobis distance with the covariance of
the data being split, so there is no covariance to compute beforehand. Each strategy uses the covariance of the samples
it receives: in a three-way `partition(X, alg, val_alg; ...)` the validation strategy sees only the first strategy's
training pool. Pass `Distances.Mahalanobis(Q)` to fix the inverse covariance `Q` yourself. `EmpiricalMahalanobis` needs more samples than
features + 1; reduce the number of features first otherwise, e.g. with PCA. Distance thresholds such as OptiSim's
`distance_cutoff` are then in Mahalanobis units.

The preprocessing and metric should be chosen from scientific knowledge of the problem rather than solely from which
choice produces the largest apparent separation between cohorts.

## Full and lazy implementations

Many distance-based algorithms repeatedly evaluate pairwise distances. The standard implementations can cache an
N × N distance matrix, which gives quadratic memory growth with the number of observations.

With `lazy = true`, these strategies avoid storing the full matrix and compute distances as required. This reduces peak
memory requirements at the cost of additional computation, and selects the same samples.

```@example distance
ks_full = partition(X, KennardStoneSplit(); train = 0.2, test = 0.8)
ks_lazy = partition(X, KennardStoneSplit(; lazy = true); train = 0.2, test = 0.8)

optisim_full = partition(X, OptiSimSplit(); train = 0.2, test = 0.8, rng = Xoshiro(1))
optisim_lazy = partition(X, OptiSimSplit(; lazy = true); train = 0.2, test = 0.8, rng = Xoshiro(1))

(
    kennard_stone = trainindices(ks_full) == trainindices(ks_lazy),
    optisim = trainindices(optisim_full) == trainindices(optisim_lazy),
)
```

Up to version 0.3 these were separate types (`LazyKennardStoneSplit`, `LazyDuplexSplit`, `LazyOptiSimSplit`,
`LazyMinimumDissimilaritySplit`, `LazyMaximumDissimilaritySplit`, `LazySPXYSplit`, `LazyMDKSSplit`, `LazyCADEXSplit`).
They were removed in 0.4: replace `LazyXSplit(args...; kwargs...)` with `XSplit(args...; kwargs..., lazy = true)`.

### Estimating memory use

For `Float64` data the distance matrix takes `8N²` bytes, or about 0.8 GB × (N / 10,000)². To stay within half of your
RAM, keep the default up to

> N ≈ 8,000 × √(RAM in GB)

and use `lazy = true` above that. [`SPXYSplit`](@ref) and [`MDKSSplit`](@ref) hold two matrices while they are built, so
for them the limit is N ≈ 5,500 × √(RAM in GB).

| RAM   | Most strategies | `SPXYSplit`, `MDKSSplit` |
| ----- | --------------- | ------------------------ |
| 8 GB  | 22,000          | 15,000                   |
| 16 GB | 32,000          | 22,000                   |
| 32 GB | 45,000          | 31,000                   |
| 64 GB | 64,000          | 44,000                   |

Run times depend on the number of observations, number of features, distance metric, hardware, and Julia version, so
benchmark them on the dataset of interest.

For algorithm-specific details, see the strategy pages: [Kennard–Stone Family](08-kennard-stone-family.md),
[OptiSim](10-optisim.md), [Onion](13-onion.md), [Duplex](14-duplex.md), [Field Strength](16-field-strength.md),
[Spectral Split](18-spectral.md), [Puchwein Split](20-puchwein.md) and [Minimum-Distance Split](21-min-distance.md).
