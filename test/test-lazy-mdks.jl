using Test
using DataSplits
import DataSplits: SplitInputError

@testset "LazyMDKS splitter" begin
    X = [
        4 1 9 5 5 7
        10 9 3 3 8 2
        8 7 2 7 2 1
        6 8 2 2 6 10
        2 1 4 3 6 10
        2 10 6 4 1 9
    ]'
    y = [4, 1, 7, 5, 2, 5]

    @test_throws SplitInputError partition(X, MDKSSplit(; lazy = true); train = 70, test = 30)

    @test_throws SplitInputError partition(X, MDKSSplit(; lazy = true); target = y, train = 70, test = 30)

    result = partition(X[1:3, :], MDKSSplit(; lazy = true); target = y, train = 70, test = 30)
    @test total_size(result) == length(y)
    @test is_disjoint(result)
end
