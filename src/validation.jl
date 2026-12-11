"""
    _check_fraction(name::Symbol, x)

Return `x` if it is a real strictly in (0, 1), else throw `SplitParameterError`
naming the parameter `name`. `nothing` passes through.
"""
function _check_fraction(name::Symbol, x::Real)
    0 < x < 1 ||
        throw(SplitParameterError("`$name` must be strictly between 0 and 1, got $x."))
    return x
end
_check_fraction(::Symbol, ::Nothing) = nothing

"""
    _assert_unit_fraction_sum(fractions::Real...)

Throw `SplitParameterError` unless the non-`nothing` fractions sum to
approximately `1`.
"""
function _assert_unit_fraction_sum(fractions::Union{Real, Nothing}...)
    s = sum(filter(!isnothing, fractions))

    isapprox(s, one(s)) ||
        throw(SplitParameterError("Fractional cohort sizes must sum to 1.0; got $s."))

    return nothing
end

function _assert_positive_integer(name::Symbol, value::Integer)
    value >= 1 ||
        throw(SplitParameterError("`$name` must be a positive integer, got $value."))

    return nothing
end

function _assert_positive_integer_parts(parts::Pair{Symbol, <:Integer}...)
    for (name, value) in parts
        _assert_positive_integer(name, value)
    end

    return nothing
end

"""
    _assert_partitionable(data) -> N

Validate that `data` is non-empty and has at least 2 observations.
Returns `numobs(data)` for downstream use. Used by every `partition`
method to guarantee a meaningful split is possible.
"""
function _assert_partitionable(data)
    isempty(data) &&
        throw(SplitInputError("Data must not be empty. Please provide a non-empty dataset."))
    N = numobs(data)
    N >= 2 || throw(SplitInputError("Cannot split fewer than 2 observations."))
    return N
end
