using Test, DataSplits, Distances, StableRNGs, Statistics, LinearAlgebra

data_mahalanobis(X) = Mahalanobis(Matrix(Symmetric(inv(cov(X; dims = 2)))); skipchecks = true)

@testset "EmpiricalMahalanobis matches Mahalanobis with the data covariance" begin
    X = randn(StableRNG(1), 4, 40)
    y = randn(StableRNG(2), 40)
    M = data_mahalanobis(X)
    EM = EmpiricalMahalanobis()
    split(s; seed, kw...) = partition(X, s; train = 70, test = 30, rng = StableRNG(seed), kw...)
    same(a, b; seed = 0, kw...) = trainindices(split(a; seed, kw...)) == trainindices(split(b; seed, kw...))

    for lazy in (false, true)
        @test same(KennardStoneSplit(; metric = EM, lazy), KennardStoneSplit(; metric = M, lazy))
        @test same(DuplexSplit(; metric = EM, lazy), DuplexSplit(; metric = M, lazy))
        @test same(
            OptiSimSplit(; metric = EM, lazy, distance_cutoff = 1.0),
            OptiSimSplit(; metric = M, lazy, distance_cutoff = 1.0);
            seed = 3,
        )
        @test same(SPXYSplit(; metric_X = EM, lazy), SPXYSplit(; metric_X = M, lazy); target = y)
    end
    @test same(FieldStrengthSplit(; metric = EM), FieldStrengthSplit(; metric = M))
    @test same(SpectralSplit(3; metric = EM), SpectralSplit(3; metric = M); seed = 4)
    @test same(
        MoraisLimaMartinSplit(; metric = EM), MoraisLimaMartinSplit(; metric = M); seed = 5,
    )
    @test same(MDKSSplit(), SPXYSplit(; metric_X = EM); target = y)

    a = sphere_exclusion(X; radius = 0.3, metric = EM)
    b = sphere_exclusion(X; radius = 0.3, metric = M)
    @test a.assignments == b.assignments
    @test a.metric isa EmpiricalMahalanobis
end

@testset "EmpiricalMahalanobis takes vector-of-vectors data" begin
    X = randn(StableRNG(6), 3, 20)
    vecs = collect(eachcol(X))
    for lazy in (false, true)
        s = KennardStoneSplit(; metric = EmpiricalMahalanobis(), lazy)
        @test trainindices(partition(vecs, s; train = 50, test = 50)) ==
            trainindices(partition(X, s; train = 50, test = 50))
    end
    @test sphere_exclusion(vecs; radius = 0.3, metric = EmpiricalMahalanobis()).assignments ==
        sphere_exclusion(X; radius = 0.3, metric = EmpiricalMahalanobis()).assignments
end

@testset "EmpiricalMahalanobis needs more samples than features + 1" begin
    X = randn(StableRNG(7), 5, 6)
    err = try
        partition(X, KennardStoneSplit(; metric = EmpiricalMahalanobis()); train = 50, test = 50)
    catch e
        e
    end
    @test err isa SplitInputError
    @test occursin("PCA", err.msg)
    @test_throws SplitInputError partition(X, OnionSplit(; metric = EmpiricalMahalanobis()); train = 50, test = 50)
end

@testset "EmpiricalMahalanobis cannot be evaluated outside a split" begin
    @test_throws ArgumentError evaluate(EmpiricalMahalanobis(), [1.0, 2.0], [3.0, 4.0])
end

@testset "EmpiricalMahalanobis uses the covariance of the data each strategy receives" begin
    X = randn(StableRNG(8), 3, 60)
    EM = EmpiricalMahalanobis()
    res = partition(
        X, KennardStoneSplit(; metric = EM), KennardStoneSplit(; metric = EM);
        train = 60, validation = 20, test = 20,
    )
    pool = sort(vcat(trainindices(res), valindices(res)))
    outer = partition(X, KennardStoneSplit(; metric = data_mahalanobis(X)); train = 80, test = 20)
    @test sort(testindices(outer)) == sort(testindices(res))
    Xpool = X[:, sort(trainindices(outer))]
    inner = partition(Xpool, KennardStoneSplit(; metric = data_mahalanobis(Xpool)); train = 75, test = 25)
    @test sort(sort(trainindices(outer))[trainindices(inner)]) == sort(trainindices(res))
end

@testset "Onion takes a linear metric" begin
    X = randn(StableRNG(9), 3, 40)
    y = randn(StableRNG(10), 40)
    w = [1.0, 4.0, 0.25]
    Q = [2.0 0.3 0.0; 0.3 1.0 0.1; 0.0 0.1 0.5]
    tr(s, X; kw...) = trainindices(partition(X, s; train = 70, test = 30, rng = StableRNG(11), kw...))

    @test tr(OnionSplit(; metric = WeightedEuclidean(w)), X) == tr(OnionSplit(), sqrt.(w) .* X)
    @test tr(OnionSplit(; metric = Mahalanobis(Q)), X) == tr(OnionSplit(), cholesky(Q).U * X)
    @test tr(OnionSplit(; metric = EmpiricalMahalanobis()), X) ==
        tr(OnionSplit(; metric = data_mahalanobis(X)), X)
    @test tr(XYOnionSplit(; metric = WeightedEuclidean(w)), X; target = y) ==
        tr(XYOnionSplit(), sqrt.(w) .* X; target = y)

    for S in (OnionSplit, XYOnionSplit)
        err = try
            S(; metric = Cityblock())
        catch e
            e
        end
        @test err isa SplitParameterError
        @test occursin("inner product", err.msg)
    end
end

@testset "Onion metric_X still works" begin
    @test OnionSplit(; metric_X = nothing) == OnionSplit(; metric = EmpiricalMahalanobis())
    @test XYOnionSplit(; metric_X = Euclidean()) == XYOnionSplit()
    @test_throws SplitParameterError OnionSplit(; metric_X = Cityblock())
    @test_throws SplitParameterError OnionSplit(; metric = Euclidean(), metric_X = nothing)
    @test OnionSplit(3, nothing) == OnionSplit(; metric = EmpiricalMahalanobis())
    @test XYOnionSplit(3, nothing) == XYOnionSplit(; metric = EmpiricalMahalanobis())
    @test_throws SplitParameterError OnionSplit(; metric = Mahalanobis([1.0 2.0; 2.0 1.0]; skipchecks = true))
end
