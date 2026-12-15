using Test, DataSplits, Distances

@testset "metric keyword matches the positional form" begin
    for S in (KennardStoneSplit, CADEXSplit, DuplexSplit, FieldStrengthSplit)
        @test S(; metric = Cityblock()) == S(Cityblock())
        @test S() == S(Euclidean())
    end
    for S in (KennardStoneSplit, DuplexSplit)
        @test S(; metric = Cityblock(), lazy = true) == S(Cityblock(); lazy = true)
    end
    @test SPXYSplit(; metric_X = Cityblock(), metric_y = Chebyshev()) ==
        SPXYSplit(Cityblock(), Chebyshev())
end

@testset "every distance-based strategy takes a metric keyword" begin
    X = [1.0 2.0 4.0 8.0 16.0 32.0 3.0 9.0; 0.0 1.0 0.0 1.0 0.0 1.0 2.0 5.0]
    y = collect(1.0:8.0)
    strategies = (
        KennardStoneSplit(; metric = Cityblock()),
        CADEXSplit(; metric = Cityblock()),
        DuplexSplit(; metric = Cityblock()),
        FieldStrengthSplit(; metric = Cityblock()),
        OptiSimSplit(; metric = Cityblock()),
        MinimumDissimilaritySplit(; metric = Cityblock()),
        MaximumDissimilaritySplit(; metric = Cityblock()),
        MoraisLimaMartinSplit(; metric = Cityblock()),
        SpectralSplit(2; metric = Cityblock()),
    )
    for s in strategies
        @test s.metric isa Cityblock
        res = partition(X, s; train = 50, test = 50)
        @test sort(vcat(trainindices(res), testindices(res))) == 1:8
    end
    spxy = SPXYSplit(; metric_X = Cityblock())
    @test spxy.metric_X isa Cityblock
    res = partition(X, spxy; target = y, train = 50, test = 50)
    @test sort(vcat(trainindices(res), testindices(res))) == 1:8
    @test sphere_exclusion(X; radius = 2.0, metric = Cityblock()).metric isa Cityblock
end
