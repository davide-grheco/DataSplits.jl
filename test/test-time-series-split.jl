using Test, Random, DataSplits, Dates

Random.seed!(42)
N = 60
X = randn(2, N)
timestamps = collect(1:N)

@testset "TimeSeriesSplit expanding window grows monotonically" begin
    cvs = partition(X, TimeSeriesSplit(5); time = timestamps)
    train_sizes = [length(fold.train) for fold in cvs]
    @test issorted(train_sizes)
end

@testset "TimeSeriesSplit max_train_size caps train cohort" begin
    cvs = partition(X, TimeSeriesSplit(5; max_train_size = 8); time = timestamps)
    for fold in cvs
        @test length(fold.train) <= 8
    end
end

@testset "TimeSeriesSplit max_train_size keeps the most recent observations" begin
    cvs = partition(X, TimeSeriesSplit(5; max_train_size = 8); time = timestamps)
    for fold in cvs
        train_max = maximum(timestamps[fold.train])
        test_min = minimum(timestamps[fold.test])
        @test train_max < test_min
        @test maximum(timestamps[fold.train]) - minimum(timestamps[fold.train]) <= 7
    end
end

@testset "TimeSeriesSplit max_train_size larger than train chunk is a no-op" begin
    cvs_capped = partition(X, TimeSeriesSplit(5; max_train_size = 10_000); time = timestamps)
    cvs_default = partition(X, TimeSeriesSplit(5); time = timestamps)
    for (a, b) in zip(cvs_capped, cvs_default)
        @test a.train == b.train
        @test a.test == b.test
    end
end

@testset "TimeSeriesSplit gap separates train from test" begin
    cvs = partition(X, TimeSeriesSplit(5; gap = 2); time = timestamps)
    for fold in cvs
        gap_obs = minimum(timestamps[fold.test]) - maximum(timestamps[fold.train])
        @test gap_obs > 2
    end
end

@testset "TimeSeriesSplit with Date timestamps" begin
    dates = Date(2024, 1, 1) .+ Day.(0:(N - 1))
    cvs = partition(X, TimeSeriesSplit(3); time = dates)
    @test length(cvs) == 3
    for fold in cvs
        @test maximum(dates[fold.train]) < minimum(dates[fold.test])
    end
end

@testset "TimeSeriesSplit fallback: time as both data and time" begin
    cvs = partition(timestamps, TimeSeriesSplit(4))
    @test length(cvs) == 4
end

@testset "TimeSeriesSplit parameter validation" begin
    @test_throws DataSplits.SplitParameterError TimeSeriesSplit(1)
    @test_throws DataSplits.SplitParameterError TimeSeriesSplit(5; gap = -1)
    @test_throws DataSplits.SplitParameterError TimeSeriesSplit(5; max_train_size = 0)
    # k+1 > N (data-dependent, still caught in _partition)
    small_data = randn(2, 3)
    small_ts = [1, 2, 3]
    @test_throws DataSplits.SplitParameterError partition(
        small_data,
        TimeSeriesSplit(5);
        time = small_ts,
    )
end

@testset "TimeSeriesSplit gap consuming the train cohort errors" begin
    @test_throws DataSplits.SplitParameterError partition(
        X,
        TimeSeriesSplit(5; gap = 100);
        time = timestamps,
    )
end

@testset "TimeSeriesSplit rejects mismatched time length" begin
    short = timestamps[1:40]
    @test_throws DataSplits.SplitInputError partition(X, TimeSeriesSplit(3); time = short)
end

@testset "TimeSeriesSplit balances remainder across chunks" begin
    # 23 distinct timestamps, k=4 → 5 chunks. 23÷5 = 4 r 3, so the first 3
    # chunks get 5 blocks and the last 2 get 4. Test cohorts should not differ
    # by more than one block in size (sklearn's np.array_split behaviour).
    ts = collect(1:23)
    data = randn(2, length(ts))
    cvs = partition(data, TimeSeriesSplit(4); time = ts)
    test_sizes = [length(fold.test) for fold in cvs]
    @test maximum(test_sizes) - minimum(test_sizes) <= 1
    # And concretely: chunks 2..5 of sizes 5,5,4,4.
    @test test_sizes == [5, 5, 4, 4]
end

@testset "TimeSeriesSplit with test_size tests on the last windows" begin
    ts = collect(1:20)
    cvs = partition(ts, TimeSeriesSplit(3; test_size = 2))
    @test [fold.test for fold in cvs] == [[15, 16], [17, 18], [19, 20]]
    @test [fold.train for fold in cvs] == [1:14, 1:16, 1:18]
end

@testset "TimeSeriesSplit step spaces the test windows" begin
    ts = collect(1:20)
    overlapping = partition(ts, TimeSeriesSplit(3; test_size = 3, step = 1))
    @test [fold.test for fold in overlapping] == [16:18, 17:19, 18:20]
    spaced = partition(ts, TimeSeriesSplit(3; test_size = 2, step = 5))
    @test [fold.test for fold in spaced] == [[9, 10], [14, 15], [19, 20]]
end

@testset "TimeSeriesSplit with test_size and max_train_size slides a fixed window" begin
    ts = collect(1:30)
    cvs = partition(ts, TimeSeriesSplit(4; test_size = 3, max_train_size = 10))
    @test all(length(fold.train) == 10 for fold in cvs)
    @test all(maximum(fold.train) + 1 == minimum(fold.test) for fold in cvs)
end

@testset "TimeSeriesSplit test_size counts distinct time values" begin
    ts = repeat(1:10, inner = 2)
    cvs = partition(ts, TimeSeriesSplit(2; test_size = 1))
    @test [sort(ts[fold.test]) for fold in cvs] == [[9, 9], [10, 10]]
    @test all(maximum(ts[fold.train]) < minimum(ts[fold.test]) for fold in cvs)
end

@testset "TimeSeriesSplit test_size validation" begin
    @test_throws SplitParameterError TimeSeriesSplit(3; test_size = 0)
    @test_throws SplitParameterError TimeSeriesSplit(3; step = 2)
    @test_throws SplitParameterError TimeSeriesSplit(3; test_size = 2, step = 0)
    # 3 windows of 4 need 4 + 2 * 4 + 1 = 13 time values.
    @test_throws SplitParameterError partition(collect(1:12), TimeSeriesSplit(3; test_size = 4))
    @test length(partition(collect(1:13), TimeSeriesSplit(3; test_size = 4))) == 3
end

@testset "TimeSeriesSplit gap may trim a block but never leaks across train/test" begin
    ts = repeat(1:12, inner = 3)
    data = randn(2, length(ts))
    cvs = partition(data, TimeSeriesSplit(3; gap = 2); time = ts)
    for fold in cvs
        @test isempty(intersect(unique(ts[fold.train]), unique(ts[fold.test])))
        @test maximum(ts[fold.train]) < minimum(ts[fold.test])
    end
end
