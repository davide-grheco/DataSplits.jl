using Test, DataSplits, Distances, StableRNGs, Statistics, LinearAlgebra
import DataSplits: mahalanobis_transform

@testset "mahalanobis_transform matches Mahalanobis(inv(cov))" begin
    X = randn(StableRNG(1), 5, 40)
    Q = Symmetric(inv(cov(X; dims = 2)))
    @test pairwise(Euclidean(), mahalanobis_transform(X); dims = 2) ≈
        pairwise(Mahalanobis(Matrix(Q)), X; dims = 2) rtol = 1.0e-8
end

@testset "mahalanobis_transform does not depend on the scale of X" begin
    X = randn(StableRNG(2), 5, 40)
    D = pairwise(Euclidean(), mahalanobis_transform(X); dims = 2)
    for scale in (1.0e-9, 1.0e9)
        @test pairwise(Euclidean(), mahalanobis_transform(scale .* X); dims = 2) ≈ D rtol = 1.0e-6
    end

    singular = vcat(X, X[1:1, :] .+ X[2:2, :])
    Ds = pairwise(Euclidean(), mahalanobis_transform(singular); dims = 2)
    @test all(isfinite, Ds)
    @test pairwise(Euclidean(), mahalanobis_transform(1.0e-9 .* singular); dims = 2) ≈ Ds rtol = 1.0e-6

    @test all(iszero, pairwise(Euclidean(), mahalanobis_transform(ones(3, 10)); dims = 2))
end

@testset "Mahalanobis-based splits do not depend on the scale of X" begin
    X = randn(StableRNG(3), 4, 30)
    y = randn(StableRNG(4), 30)
    for scale in (1.0e-9, 1.0e9)
        a = partition(X, MDKSSplit(); target = y, train = 70, test = 30)
        b = partition(scale .* X, MDKSSplit(); target = y, train = 70, test = 30)
        @test trainindices(a) == trainindices(b)

        onion = OnionSplit(; metric = EmpiricalMahalanobis())
        a = partition(X, onion; train = 70, test = 30, rng = StableRNG(5))
        b = partition(scale .* X, onion; train = 70, test = 30, rng = StableRNG(5))
        @test trainindices(a) == trainindices(b)

        xy = XYOnionSplit(; metric = EmpiricalMahalanobis())
        a = partition(X, xy; target = y, train = 70, test = 30, rng = StableRNG(6))
        b = partition(scale .* X, xy; target = y, train = 70, test = 30, rng = StableRNG(6))
        @test trainindices(a) == trainindices(b)
    end
end
