using Test
using DataSplits
using Random

@testset "Vector-of-vectors input through partition" begin
    X = randn(MersenneTwister(7), 4, 40)
    V = [X[:, j] for j in 1:size(X, 2)]
    y = randn(MersenneTwister(8), 40)

    for alg in (
            KennardStoneSplit(), DuplexSplit(), OnionSplit(), SpectralSplit(), FieldStrengthSplit(),
        )
        a = partition(X, alg; train = 70, test = 30, rng = MersenneTwister(1))
        b = partition(V, alg; train = 70, test = 30, rng = MersenneTwister(1))
        @test a.train == b.train && a.test == b.test
    end
    a = partition(X, XYOnionSplit(); target = y, train = 70, test = 30, rng = MersenneTwister(1))
    b = partition(V, XYOnionSplit(); target = y, train = 70, test = 30, rng = MersenneTwister(1))
    @test a.train == b.train && a.test == b.test

    for alg in (
            KennardStoneSplit(; lazy = true), DuplexSplit(; lazy = true), OptiSimSplit(; lazy = true),
        )
        a = partition(X, alg; train = 70, test = 30, rng = MersenneTwister(1))
        b = partition(V, alg; train = 70, test = 30, rng = MersenneTwister(1))
        @test a.train == b.train && a.test == b.test
    end
    @test DataSplits._alg_data(KennardStoneSplit(; lazy = true), V) === V
    @test DataSplits._alg_data(KennardStoneSplit(), V) isa Matrix

    for (alg, data) in ((KennardStoneSplit(), X), (KennardStoneSplit(; lazy = true), V))
        direct() = DataSplits._partition(
            data, alg; n_train = 28, n_test = 12, target = nothing, time = nothing,
            groups = nothing, rng = Random.default_rng(),
        )
        viapart() = partition(data, alg; train = 70, test = 30)
        direct(); viapart()
        @test @allocated(viapart()) <= @allocated(direct()) + 1024
    end

    r = partition(V, KennardStoneSplit(), DuplexSplit(); train = 60, validation = 20, test = 20)
    @test sort(vcat(r.train, r.val, r.test)) == 1:40
end
