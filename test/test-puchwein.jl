using Test, DataSplits, StableRNGs, Statistics, LinearAlgebra, Random

@testset "PuchweinSplit sizes and coverage" begin
    X = randn(StableRNG(1), 5, 60)
    for (train, test) in ((70, 30), (50, 50), (10, 90), (95, 5))
        res = partition(X, PuchweinSplit(); train, test)
        @test length(trainindices(res)) == round(Int, 60 * train / 100)
        @test sort(vcat(trainindices(res), testindices(res))) == 1:60
    end
end

@testset "PuchweinSplit is deterministic and follows the samples" begin
    X = randn(StableRNG(2), 4, 50)
    a = partition(X, PuchweinSplit(); train = 60, test = 40)
    @test trainindices(a) == trainindices(partition(X, PuchweinSplit(); train = 60, test = 40))

    perm = randperm(StableRNG(3), 50)
    b = partition(X[:, perm], PuchweinSplit(); train = 60, test = 40)
    @test sort(perm[trainindices(b)]) == sort(trainindices(a))

    @test trainindices(partition(collect(eachcol(X)), PuchweinSplit(); train = 60, test = 40)) == trainindices(a)
end

@testset "PuchweinSplit starts from the sample farthest from the centre" begin
    X = randn(StableRNG(4), 3, 40)
    X[:, 17] .= [9.0, -8.0, 7.0]
    res = partition(X, PuchweinSplit(); train = 25, test = 75)
    @test first(trainindices(res)) == 17
end

@testset "puchwein_selection skips samples within the limit" begin
    x = [0.0, 0.5, 3.0, 3.4, 10.0]
    D = abs.(x .- x')
    @test DataSplits.puchwein_selection(D, [5, 1, 2, 3, 4], 1.0) == [5, 1, 3]
    @test DataSplits.puchwein_selection(D, [5, 1, 2, 3, 4], 0.5) == [5, 1, 2, 3]
    @test DataSplits.puchwein_selection(D, [5, 1, 2, 3, 4], 0.0) == [5, 1, 2, 3, 4]
    @test DataSplits.puchwein_selection(D, [5, 1, 2, 3, 4], 20.0) == [5]
end

@testset "PuchweinSplit takes one sample from a tight outer cluster" begin
    X = hcat(randn(StableRNG(10), 2, 40), [6.0, 6.0] .+ 0.01 .* randn(StableRNG(11), 2, 10))
    train = trainindices(partition(X, PuchweinSplit(); train = 20, test = 80))
    @test count(>(40), train) == 1
end

@testset "PuchweinSplit spreads the training set" begin
    X = randn(StableRNG(5), 2, 200)
    fill_distance(train) = maximum(minimum(norm(X[:, i] - X[:, j]) for j in train) for i in 1:200)
    puchwein = fill_distance(trainindices(partition(X, PuchweinSplit(); train = 20, test = 80)))
    random = median(
        fill_distance(trainindices(partition(X, RandomSplit(); train = 20, test = 80, rng = StableRNG(s))))
            for s in 1:30
    )
    @test puchwein < random
end

@testset "PuchweinSplit with all components is affine invariant" begin
    X = randn(StableRNG(6), 3, 40)
    A = [2.0 0.5 0.0; 0.0 1.0 0.3; 0.1 0.0 4.0]
    s = PuchweinSplit(; pc = 3)
    @test trainindices(partition(X, s; train = 40, test = 60)) ==
        trainindices(partition(A * X .+ 5.0, s; train = 40, test = 60))
end

@testset "PuchweinSplit handles wide, duplicate and constant data" begin
    wide = randn(StableRNG(7), 100, 20)
    res = partition(wide, PuchweinSplit(); train = 50, test = 50)
    @test sort(vcat(trainindices(res), testindices(res))) == 1:20

    dup = hcat(randn(StableRNG(8), 2, 10), repeat([1.0, 1.0], 1, 10))
    @test length(trainindices(partition(dup, PuchweinSplit(); train = 80, test = 20))) == 16

    flat = ones(3, 10)
    @test length(trainindices(partition(flat, PuchweinSplit(); train = 50, test = 50))) == 5
end

@testset "PuchweinSplit validates pc" begin
    @test_throws SplitParameterError PuchweinSplit(; pc = 0.0)
    @test_throws SplitParameterError PuchweinSplit(; pc = 1.5)
    @test_throws SplitParameterError PuchweinSplit(; pc = 0)
    @test_throws SplitParameterError PuchweinSplit(; pc = true)
    @test PuchweinSplit(; pc = 1.0).pc == 1.0

    X = randn(StableRNG(9), 4, 30)
    @test trainindices(partition(X, PuchweinSplit(; pc = 10); train = 50, test = 50)) ==
        trainindices(partition(X, PuchweinSplit(; pc = 4); train = 50, test = 50))
end
