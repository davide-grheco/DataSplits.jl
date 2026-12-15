using Test, Random, DataSplits

@testset "GroupSizeSplit sends the largest groups to train" begin
    groups = vcat(fill(:a, 2), fill(:b, 5), fill(:c, 1), fill(:d, 3), fill(:e, 1))
    res = partition(groups, GroupSizeSplit(); train = 8, test = 4)
    @test Set(groups[trainindices(res)]) == Set([:b, :d])
    @test Set(groups[testindices(res)]) == Set([:a, :c, :e])
    @test sort(vcat(trainindices(res), testindices(res))) == 1:12
end

@testset "GroupSizeSplit overshoots rather than split a group" begin
    groups = vcat(fill(1, 6), fill(2, 4), fill(3, 2))
    res = partition(groups, GroupSizeSplit(); train = 7, test = 5)
    @test sort(trainindices(res)) == 1:10
    @test testindices(res) == [11, 12]
end

@testset "GroupSizeSplit breaks size ties by first appearance" begin
    groups = [3, 1, 3, 2, 1, 2]
    res = partition(groups, GroupSizeSplit(); train = 2, test = 4)
    @test sort(trainindices(res)) == [1, 3]
    @test Set(groups[testindices(res)]) == Set([1, 2])
end

@testset "GroupSizeSplit with a groups keyword is deterministic" begin
    X = randn(Xoshiro(1), 2, 40)
    groups = rand(Xoshiro(2), 1:9, 40)
    a = partition(X, GroupSizeSplit(); groups, train = 0.7, test = 0.3, rng = Xoshiro(3))
    b = partition(X, GroupSizeSplit(); groups, train = 0.7, test = 0.3, rng = Xoshiro(4))
    @test trainindices(a) == trainindices(b)
    @test testindices(a) == testindices(b)
    sizes = Dict(g => count(==(g), groups) for g in unique(groups))
    @test minimum(sizes[g] for g in groups[trainindices(a)]) >=
        maximum(sizes[g] for g in groups[testindices(a)])
    @test isempty(intersect(Set(groups[trainindices(a)]), Set(groups[testindices(a)])))
end

@testset "GroupSizeSplit gives validation the smallest groups of the pool" begin
    groups = vcat(fill(1, 6), fill(2, 5), fill(3, 4), fill(4, 3), fill(5, 2))
    res = partition(groups, GroupSizeSplit(), GroupSizeSplit(); train = 11, validation = 4, test = 5)
    @test Set(groups[trainindices(res)]) == Set([1, 2])
    @test Set(groups[valindices(res)]) == Set([3])
    @test Set(groups[testindices(res)]) == Set([4, 5])
end

@testset "GroupSizeSplit with Butina clusters" begin
    X = randn(Xoshiro(5), 3, 60)
    clusters = sphere_exclusion(X; radius = 0.3, centre_order = :density).assignments
    res = partition(X, GroupSizeSplit(); groups = clusters, train = 0.8, test = 0.2)
    @test isempty(intersect(Set(clusters[trainindices(res)]), Set(clusters[testindices(res)])))
    @test length(trainindices(res)) >= 48
end
