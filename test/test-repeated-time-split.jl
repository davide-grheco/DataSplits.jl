using Test, Random, DataSplits

@testset "RepeatedTimeSplit draws adjacent fixed-size windows" begin
    ts = collect(1:100)
    cvs = partition(ts, RepeatedTimeSplit(50; train_size = 30, test_size = 10); rng = Xoshiro(1))
    @test length(folds(cvs)) == 50
    for fold in folds(cvs)
        train, test = sort(ts[trainindices(fold)]), sort(ts[testindices(fold)])
        @test train == first(train):(first(train) + 29)
        @test test == (last(train) + 1):(last(train) + 10)
    end
    origins = [maximum(ts[trainindices(f)]) for f in folds(cvs)]
    @test minimum(origins) >= 30 && maximum(origins) <= 90
    @test length(unique(origins)) > 1
end

@testset "RepeatedTimeSplit fractions are of the distinct time values" begin
    ts = repeat(1:50, inner = 2)
    cvs = partition(ts, RepeatedTimeSplit(20); rng = Xoshiro(2))
    for fold in folds(cvs)
        @test length(unique(ts[trainindices(fold)])) == 30
        @test length(unique(ts[testindices(fold)])) == 5
        @test maximum(ts[trainindices(fold)]) < minimum(ts[testindices(fold)])
        @test length(trainindices(fold)) == 60
    end
end

@testset "RepeatedTimeSplit with a time keyword and Xoshiro is reproducible" begin
    X = randn(Xoshiro(3), 2, 40)
    days = shuffle(Xoshiro(4), collect(1:40))
    a = partition(X, RepeatedTimeSplit(5; train_size = 10, test_size = 5); time = days, rng = Xoshiro(5))
    b = partition(X, RepeatedTimeSplit(5; train_size = 10, test_size = 5); time = days, rng = Xoshiro(5))
    @test rowpairs(a) == rowpairs(b)
    @test all(maximum(days[trainindices(f)]) < minimum(days[testindices(f)]) for f in folds(a))
end

@testset "RepeatedTimeSplit validates" begin
    @test_throws SplitParameterError RepeatedTimeSplit(0)
    @test_throws SplitParameterError RepeatedTimeSplit(5; train_size = 0)
    @test_throws SplitParameterError RepeatedTimeSplit(5; test_size = 1.0)
    @test_throws SplitParameterError RepeatedTimeSplit(5, 0.5, -0.1)
    @test_throws SplitParameterError partition(collect(1:10), RepeatedTimeSplit(5; train_size = 8, test_size = 3))
    @test length(folds(partition(collect(1:10), RepeatedTimeSplit(5; train_size = 8, test_size = 2)))) == 5
end
