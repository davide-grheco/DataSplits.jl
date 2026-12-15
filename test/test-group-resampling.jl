using Test, Random, DataSplits

groups_of(N, size) = [div(i - 1, size) + 1 for i in 1:N]

@testset "GroupBootstrapSplit resamples whole groups" begin
    groups = groups_of(60, 4)
    X = randn(Xoshiro(1), 2, 60)
    cvs = partition(X, GroupBootstrapSplit(20); groups, rng = Xoshiro(2))
    @test length(folds(cvs)) == 20
    for fold in folds(cvs)
        train_groups = Set(groups[trainindices(fold)])
        test_groups = Set(groups[testindices(fold)])
        @test isempty(intersect(train_groups, test_groups))
        @test sort(unique(testindices(fold))) == testindices(fold)
        @test union(train_groups, test_groups) == Set(1:15)
        for g in train_groups
            @test count(==(g), groups[trainindices(fold)]) % 4 == 0
        end
    end
end

@testset "GroupBootstrapSplit draws as many groups as there are" begin
    groups = groups_of(30, 3)
    cvs = partition(groups, GroupBootstrapSplit(50); rng = Xoshiro(3))
    @test all(length(trainindices(f)) == 30 for f in folds(cvs))
    oob = sum(length(unique(groups[testindices(f)])) for f in folds(cvs)) / (50 * 10)
    @test 0.25 <= oob <= 0.5
end

@testset "GroupBootstrapSplit repeats each drawn group whole, once per draw" begin
    groups = vcat(fill("a", 1), fill("b", 2), fill("c", 3), fill("d", 4), fill("e", 5))
    sizes = Dict(g => count(==(g), groups) for g in unique(groups))
    cvs = partition(groups, GroupBootstrapSplit(30); rng = Xoshiro(8))
    for fold in folds(cvs)
        counts = Dict(g => count(==(g), groups[trainindices(fold)]) for g in unique(groups))
        @test all(counts[g] % sizes[g] == 0 for g in keys(sizes))
        @test sum(counts[g] ÷ sizes[g] for g in keys(sizes)) == 5
    end
end

@testset "GroupBootstrapSplit redraws resamples with no out-of-bag group" begin
    groups = [1, 1, 2, 2]
    cvs = partition(groups, GroupBootstrapSplit(40); rng = Xoshiro(9))
    @test all(!isempty(testindices(f)) for f in folds(cvs))
    @test all(Set(groups[trainindices(f)]) != Set(groups) for f in folds(cvs))
end

@testset "GroupBootstrapSplit is reproducible and validates" begin
    groups = groups_of(40, 5)
    a = partition(groups, GroupBootstrapSplit(5); rng = Xoshiro(4))
    b = partition(groups, GroupBootstrapSplit(5); rng = Xoshiro(4))
    @test rowpairs(a) == rowpairs(b)
    @test_throws SplitParameterError partition(groups, GroupBootstrapSplit(0))
    @test_throws SplitParameterError partition(ones(Int, 10), GroupBootstrapSplit(3))
end

@testset "RepeatedGroupKFold repeats a shuffled GroupKFold" begin
    groups = groups_of(60, 3)
    cvs = partition(groups, RepeatedGroupKFold(5; n_repeats = 3); rng = Xoshiro(5))
    @test length(folds(cvs)) == 15
    for r in 0:2
        repeat_folds = folds(cvs)[(5r + 1):(5r + 5)]
        @test sort(reduce(vcat, testindices.(repeat_folds))) == 1:60
        for fold in repeat_folds
            @test isempty(intersect(Set(groups[trainindices(fold)]), Set(groups[testindices(fold)])))
        end
    end
    repeat_assignment(r) = Set(Set(testindices(f)) for f in folds(cvs)[(5r + 1):(5r + 5)])
    @test allunique(repeat_assignment.(0:2))
end

@testset "RepeatedGroupKFold is reproducible and validates" begin
    groups = groups_of(40, 4)
    a = partition(groups, RepeatedGroupKFold(4; n_repeats = 2); rng = Xoshiro(6))
    b = partition(groups, RepeatedGroupKFold(4; n_repeats = 2); rng = Xoshiro(6))
    @test rowpairs(a) == rowpairs(b)
    @test_throws SplitParameterError partition(groups, RepeatedGroupKFold(4; n_repeats = 0))
    @test_throws SplitParameterError partition(groups, RepeatedGroupKFold(20))
end
