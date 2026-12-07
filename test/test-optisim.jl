using Test
using DataSplits
using Random
using Distances
using Logging
using StableRNGs

function sane_split_check(result, N; ntrain_expected = nothing)
    @test is_disjoint(result)
    @test total_size(result) == N
    return ntrain_expected === nothing ||
        @test has_correct_split_size(result, ntrain_expected, N - ntrain_expected)
end

function _pct(frac)
    train = round(Int, frac * 100)
    test = 100 - train
    return train, test
end

function make_split(
        X;
        frac = 0.7,
        max_subsample_size = 3,
        metric = Euclidean(),
        distance_cutoff = 0.5,
        rng = Random.GLOBAL_RNG,
    )
    train, test = _pct(frac)
    return DataSplits.partition(
        X,
        OptiSimSplit(;
            max_subsample_size = max_subsample_size,
            distance_cutoff = distance_cutoff,
            metric = metric,
        );
        train = train,
        test = test,
        rng = rng,
    )
end

@testset "OptiSim splitter (index check)" begin

    X = [
        0 0 0 0 0
        1 0 0 0 0
        1 1 0 0 0
        1 1 1 0 0
        1 1 1 1 0
    ]'
    y = [1, 2, 3, 4, 5]

    result = DataSplits.partition(
        X,
        OptiSimSplit(; max_subsample_size = 3, distance_cutoff = 0.35, metric = Euclidean());
        train = 80,
        test = 20,
        rng = StableRNG(42),
    )
    train_idx, test_idx = result.train, result.test

    @test Set(train_idx) == Set([5, 2, 3, 1])
    @test Set(test_idx) == Set([4])

    @test is_disjoint(result)
    @test length(train_idx) + length(test_idx) == 5

    X = randn(10, 50)
    rng1 = MersenneTwister(123)
    result = DataSplits.partition(
        X,
        OptiSimSplit(; max_subsample_size = 3, distance_cutoff = 0.35, metric = Euclidean());
        train = 60,
        test = 40,
        rng = rng1,
    )
    t1a, te1a = result.train, result.test

    rng2 = MersenneTwister(123)
    result1b = make_split(X; frac = 0.6, distance_cutoff = 0.35, rng = rng2)
    t1b, te1b = result1b.train, result1b.test
    @test t1a == t1b && te1a == te1b
    sane_split_check(result, 50; ntrain_expected = 30)

    rng3 = MersenneTwister(124)
    result2 = make_split(X; frac = 0.6, rng = rng3)
    t2, te2 = result2.train, result2.test
    @test t2 != t1a || te2 != te1a
    sane_split_check(result2, 50)

    Xsmall = randn(3, 8)
    result_small =
        make_split(Xsmall; frac = 0.5, distance_cutoff = 0.35, max_subsample_size = 20)
    tr, te = result_small.train, result_small.test
    sane_split_check(result_small, 8; ntrain_expected = 4)

    result = make_split(X; frac = 0.7, distance_cutoff = 0.35, max_subsample_size = 0)
    sane_split_check(result, 50)

    result = make_split(X; frac = 0.7, distance_cutoff = 0.35, max_subsample_size = 999)
    sane_split_check(result, 50)


    Xvv = [randn(10) for _ in 1:60]
    result = make_split(Xvv; frac = 0.25, distance_cutoff = 0.1, metric = CosineDist())
    sane_split_check(result, 60; ntrain_expected = 15)

    result = make_split(X; frac = 0.8, distance_cutoff = 0)
    sane_split_check(result, 50; ntrain_expected = 40)

    result = make_split(X; frac = 0.8, distance_cutoff = 2000)
    sane_split_check(result, 50; ntrain_expected = 1)

end

@testset "OptiSim undershoot warning" begin
    X = randn(5, 20)

    function run_with_logs(strategy, rng)
        logs, result = Test.collect_test_logs() do
            DataSplits.partition(X, strategy; train = 15, test = 5, rng = rng)
        end
        return logs, result
    end

    has_undershoot(logs) = any(
        r ->
        r.level === Logging.Warn &&
            r.id === :datasplits_optisim_undershoot &&
            r.group === :datasplits &&
            occursin("OptiSim: selected", r.message),
        logs,
    )

    for strategy in (
            OptiSimSplit(; distance_cutoff = 2000),
            LazyOptiSimSplit(; distance_cutoff = 2000),
            MinimumDissimilaritySplit(; distance_cutoff = 2000),
            MaximumDissimilaritySplit(; distance_cutoff = 2000),
        )
        logs, result = run_with_logs(strategy, MersenneTwister(1))
        @test has_undershoot(logs)
        @test length(result.train) < 15
    end

    logs, result_ok = run_with_logs(OptiSimSplit(; distance_cutoff = 0), MersenneTwister(2))
    @test !has_undershoot(logs)
    @test length(result_ok.train) == 15
end
@testset "OptiSim constructor validation" begin
    import DataSplits: SplitParameterError
    @test_throws SplitParameterError OptiSimSplit(; distance_cutoff = -0.1)
    @test_throws SplitParameterError OptiSimSplit(; max_subsample_size = -1)
    @test_throws SplitParameterError LazyOptiSimSplit(; distance_cutoff = -0.1)
    @test_throws SplitParameterError LazyOptiSimSplit(; max_subsample_size = -1)
end

@testset "OptiSim: lazy and precomputed select the same samples for a seed" begin
    Q = [2.0 0.5 0.0 0.0; 0.5 1.0 0.0 0.0; 0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0]
    for seed in 1:4, metric in (Euclidean(), Cityblock(), Mahalanobis(Q)),
            (eager, lazy) in (
                (OptiSimSplit, LazyOptiSimSplit),
                (MinimumDissimilaritySplit, LazyMinimumDissimilaritySplit),
                (MaximumDissimilaritySplit, LazyMaximumDissimilaritySplit),
            )

        X = randn(StableRNG(seed), 4, 60)
        kw = (; distance_cutoff = 0.5, metric)
        r_eager = partition(X, eager(; kw...); train = 40, test = 20, rng = StableRNG(seed))
        r_lazy = partition(X, lazy(; kw...); train = 40, test = 20, rng = StableRNG(seed))
        @test r_eager.train == r_lazy.train
        @test r_eager.test == r_lazy.test
    end
end

@testset "OptiSim Float32 input" begin
    X32 = rand(MersenneTwister(1), Float32, 4, 20)
    @test partition(X32, OptiSimSplit(; distance_cutoff = 0.0); train = 16, test = 4) isa
        TrainTestSplit
    @test partition(
        X32,
        MinimumDissimilaritySplit(; distance_cutoff = 0.0);
        train = 16,
        test = 4,
    ) isa TrainTestSplit
    @test partition(
        X32,
        MaximumDissimilaritySplit(; distance_cutoff = 0.0);
        train = 16,
        test = 4,
    ) isa TrainTestSplit
end
