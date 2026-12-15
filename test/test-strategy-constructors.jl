using Test, DataSplits, Distances

@testset "Strategies reject invalid parameters when constructed" begin
    invalid = [
        () -> KFold(1),
        () -> KFold(1, false),
        () -> StratifiedKFold(1),
        () -> StratifiedKFold(3; bins = 1),
        () -> StratifiedKFold(3, 1, false),
        () -> GroupKFold(1; shuffle = true),
        () -> GroupKFold(0, true),
        () -> StratifiedGroupKFold(1),
        () -> StratifiedGroupKFold(3; bins = 1),
        () -> StratifiedGroupKFold(3, 1, false),
        () -> VenetianBlindsCV(1),
        () -> VenetianBlindsCV(1, false),
        () -> RepeatedKFold(1),
        () -> RepeatedKFold(3; n_repeats = 0),
        () -> RepeatedKFold(3, 0),
        () -> RepeatedStratifiedKFold(1),
        () -> RepeatedStratifiedKFold(3; n_repeats = 0),
        () -> RepeatedStratifiedKFold(3; bins = 1),
        () -> RepeatedStratifiedKFold(3, 0, 10),
        () -> LeavePOut(0),
        () -> LeavePGroupsOut(0),
        () -> BootstrapSplit(0),
        () -> ShuffleSplit(0),
        () -> GroupShuffleSplitCV(0),
        () -> StratifiedShuffleSplit(0),
        () -> StratifiedShuffleSplit(5; bins = 1),
        () -> StratifiedShuffleSplit(0, 5),
        () -> BlockedCV(1),
        () -> BlockedCV(3; gap = -1),
        () -> BlockedCV(3, -1),
        () -> PurgedKFold(3; purge = -1),
        () -> PurgedKFold(3, 0, -1),
        () -> CombinatorialPurgedKFold(4, 4),
        () -> CombinatorialPurgedKFold(4, 2, -1, 0),
        () -> CombinatorialPurgedKFold(4, 2; embargo = -1),
        () -> TimeSeriesSplit(1),
        () -> TimeSeriesSplit(3; gap = -1),
        () -> TimeSeriesSplit(3, -1, nothing, nothing, nothing),
        () -> TimeSeriesSplit(3; max_train_size = 0),
        () -> GroupStratifiedSplit(:unknown),
        () -> GroupStratifiedSplit(:equal, nothing),
        () -> GroupStratifiedSplit(:neyman, 0),
        () -> PredefinedSplit([-1, -1, -1]),
        () -> PredefinedSplit(Int[]),
        () -> OptiSimSplit(; max_subsample_size = -1),
        () -> OptiSimSplit(; distance_cutoff = NaN),
        () -> OptiSimSplit(10, -0.1, Euclidean(), false),
        () -> SpectralSplit(0),
        () -> SpectralSplit(0, Euclidean()),
        () -> OnionSplit(; n_layers = -1),
        () -> OnionSplit(-1, Euclidean()),
        () -> XYOnionSplit(; n_layers = -1),
        () -> XYOnionSplit(-1, Euclidean()),
    ]
    for construct in invalid
        @test_throws SplitParameterError construct()
    end
end

@testset "Constructor errors name the parameter" begin
    err = try
        BlockedCV(3, -1)
    catch e
        e
    end
    @test err isa SplitParameterError
    @test occursin("gap ≥ 0, got gap=-1", sprint(showerror, err))
end

@testset "Data-dependent checks still run in partition" begin
    X = rand(2, 4)
    @test_throws SplitParameterError partition(X, KFold(5))
    @test_throws SplitParameterError partition(X, LeavePOut(4))
    @test_throws SplitParameterError partition([1, 1, 2, 2], GroupKFold(3))
    @test_throws SplitParameterError partition([1, 1, 2, 2], LeavePGroupsOut(2))
    @test_throws SplitParameterError partition(X, VenetianBlindsCV(5); target = 1:4)
    @test_throws SplitInputError partition(X, PredefinedSplit([0, 1]))
end
