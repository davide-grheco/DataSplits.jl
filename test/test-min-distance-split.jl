using Test, DataSplits, Distances, StableRNGs

function check_min_distance(X, res, min_distance; metric = Euclidean())
    train, test, discarded = trainindices(res), testindices(res), discardedindices(res)
    covers = sort(vcat(train, test, discarded)) == 1:size(X, 2)
    separated = all(evaluate(metric, X[:, i], X[:, j]) >= min_distance for i in train, j in test)
    return covers && separated
end

@testset "MinDistanceSplit keeps test samples away from train" begin
    X = rand(StableRNG(1), 2, 200)
    for min_distance in (0.02, 0.05, 0.1)
        res = partition(X, MinDistanceSplit(; min_distance); train = 80, test = 20)
        @test length(testindices(res)) == 40
        @test !isempty(trainindices(res))
        @test check_min_distance(X, res, min_distance)
    end
end

@testset "MinDistanceSplit discards nothing between separated clusters" begin
    X = hcat(randn(StableRNG(2), 2, 30), [20.0, 20.0] .+ randn(StableRNG(3), 2, 10))
    res = partition(X, MinDistanceSplit(; min_distance = 5.0); train = 75, test = 25)
    @test isempty(discardedindices(res))
    @test sort(testindices(res)) == 31:40
end

@testset "MinDistanceSplit discards a boundary inside one component" begin
    X = reshape(collect(1.0:20.0), 1, 20)
    res = partition(X, MinDistanceSplit(; min_distance = 1.5); train = 70, test = 30)
    @test length(testindices(res)) == 6
    @test !isempty(discardedindices(res))
    @test length(discardedindices(res)) <= 2
    @test check_min_distance(X, res, 1.5)
end

@testset "MinDistanceSplit cuts the largest group beside smaller ones" begin
    chain = reshape(collect(1.0:20.0), 1, 20)
    isolated = reshape([100.0, 200.0, 300.0], 1, 3)
    X = hcat(chain, isolated)
    res = partition(X, MinDistanceSplit(; min_distance = 1.5); train = 13, test = 10)
    @test length(testindices(res)) == 10
    @test issubset(21:23, testindices(res))
    @test length(discardedindices(res)) == 1
    @test check_min_distance(X, res, 1.5)
end

@testset "MinDistanceSplit keeps duplicates together" begin
    X = hcat(randn(StableRNG(6), 2, 20), repeat([5.0, 5.0], 1, 6))
    res = partition(X, MinDistanceSplit(; min_distance = 1.0e-9); train = 50, test = 50)
    dup_train = count(>(20), trainindices(res))
    dup_test = count(>(20), testindices(res))
    @test dup_train == 0 || dup_test == 0
    @test check_min_distance(X, res, 1.0e-9)
end

@testset "MinDistanceSplit with only singletons" begin
    X = 10.0 .* reshape(collect(1.0:30.0), 1, 30)
    res = partition(X, MinDistanceSplit(; min_distance = 1.0); train = 70, test = 30)
    @test length(testindices(res)) == 9
    @test isempty(discardedindices(res))
end

@testset "MinDistanceSplit rejects NaN distances" begin
    X = randn(StableRNG(7), 2, 10)
    X[1, 3] = NaN
    @test_throws SplitInputError partition(X, MinDistanceSplit(; min_distance = 0.5); train = 70, test = 30)
end

@testset "MinDistanceSplit with min_distance 0 discards nothing" begin
    X = randn(StableRNG(4), 3, 30)
    res = partition(X, MinDistanceSplit(; min_distance = 0.0); train = 70, test = 30)
    @test isempty(discardedindices(res))
    @test length(trainindices(res)) == 21
end

@testset "MinDistanceSplit takes a metric" begin
    X = randn(StableRNG(5), 3, 60)
    for metric in (Cityblock(), EmpiricalMahalanobis())
        res = partition(X, MinDistanceSplit(; min_distance = 0.5, metric); train = 80, test = 20)
        used = metric isa EmpiricalMahalanobis ? Euclidean() : metric
        Xm = metric isa EmpiricalMahalanobis ? DataSplits.mahalanobis_transform(X) : X
        @test check_min_distance(Xm, res, 0.5; metric = used)
    end
end

@testset "MinDistanceSplit errors when nothing is left for train" begin
    X = reshape(collect(1.0:10.0), 1, 10)
    @test_throws SplitInputError partition(X, MinDistanceSplit(; min_distance = 100.0); train = 50, test = 50)
    @test_throws SplitParameterError MinDistanceSplit(; min_distance = -1.0)
end

@testset "TrainTestDiscardSplit accessors" begin
    res = DataSplits.TrainTestDiscardSplit([1, 2], [4], [3])
    train, test = res
    @test (train, test) == ([1, 2], [4])
    @test discardedindices(res) == [3]
    X = [10 20 30 40]
    @test splitdata(res, X) == (X[:, [1, 2]], X[:, [4]])
    @test traindata(res, X) == X[:, [1, 2]]
    @test testview(res, X) == view(X, :, [4])
    @test rowpairs(res) == [([1, 2], [4])]
end
