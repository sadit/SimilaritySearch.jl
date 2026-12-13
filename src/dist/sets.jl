# This file is a part of SimilaritySearch.jl

#export Jaccard, Dice, Intersection, CosineSet, RogersTanimoto
using Base.Order

"""
    intersectionsize(a, b, o=Forward)

Computes the size the intersections of `a` and `b`, specified as ordered sequences.
"""
function intersectionsize(a::AbstractVector, b::AbstractVector, o=Forward)
    len_a::Int = length(a)
    len_b::Int = length(b)
    ia::Int = ib::Int = 1
    intersection_size::Int = 0
    @inbounds while ia <= len_a && ib <= len_b
        if lt(o, a[ia], b[ib])
            ia += 1
        elseif lt(o, b[ib], a[ia])
            ib += 1
        else
            ia += 1
            ib += 1
            intersection_size += 1
        end
    end

    intersection_size
end

function intersectionsize_(a::Dict, b::Dict)
    i = 0
    for k in keys(a)
        haskey(b, k) && (i += 1)
    end

    i
end

function intersectionsize(a::Dict, b::Dict)
    if length(a) < length(b)
        intersectionsize_(a, b)
    else
        intersectionsize_(b, a)
    end
end

function intersectionsize_(a::AbstractSet, b::AbstractSet)
    i = 0
    for k in a
        k in b && (i += 1)
    end
    i
end

function intersectionsize(a::AbstractSet, b::AbstractSet)
    if length(a) < length(b)
        intersectionsize_(a, b)
    else
        intersectionsize_(b, a)
    end
end

"""
    unionsize(a, b, isize)

Computes the size of the union of `a` and `b` that have an intersection size `isize`
"""
function unionsize(a, b, isize)
    length(a) + length(b) - isize
end

"""
    Jaccard()

The Jaccard distance is defined as

```math
J(u, v) = \\frac{|u \\cap v|}{|u \\cup v|}
```
"""
struct Jaccard <: Metric end

"""
    evaluate(::Jaccard, a, b)

Computes the Jaccard's distance of `a` and `b` both sets specified as
sorted vectors.
"""
function evaluate(::Jaccard, a, b)::Float32
    isize = intersectionsize(a, b)
    1.0f0 - Float32(isize / unionsize(a, b, isize))
end

"""
    Dice()

The Dice distance is defined as

```math
D(u, v) = \\frac{2 |u \\cap v|}{|u| + |v|}
```
"""
struct Dice <: SemiMetric end


"""
    evaluate(::Dice, a, b)

Computes the Dice's distance of `a` and `b` both sets specified as
sorted vectors.
"""
function evaluate(::Dice, a, b)::Float32
    i = intersectionsize(a, b)
    1.0f0 - Float32(2 * i / (length(a) + length(b)))
end

"""
    RogersTanimoto(σ)

The Rogers-Tanimoto dissimilarity for very sparse binary vectors represented as sorted
lists of positive integers where ones occur (as with [`Jaccard`](@ref), [`Dice`](@ref),
and [`CosineSet`](@ref)). The field `σ` is the size of the full universe, i.e., the total
number of possible elements/dimensions, and is used to recover the number of positions
where both `a` and `b` are zero.

Using the usual contingency-table notation for two binary vectors, with ``tt`` the number
of shared ones (the intersection size), ``tf`` and ``ft`` the number of ones that appear
in only one of the two sets, and ``ff = \\sigma - tt - tf - ft`` the number of shared
zeros, the Rogers-Tanimoto dissimilarity is defined as

```math
RT(u, v) = 1 - \\frac{tt + ff}{tt + ff + 2(tf + ft)}
```

Access via `Dist.Sets.RogersTanimoto`.

# Examples

```julia
d = Dist.Sets.RogersTanimoto(σ)
evaluate(d, u, v)
```
"""
struct RogersTanimoto <: Metric
    σ::Int
end

"""
    evaluate(rt::RogersTanimoto, a, b)

Computes the Rogers-Tanimoto dissimilarity of `a` and `b`, both sets specified as sorted
vectors of positive integers, using `rt.σ` as the size of the full universe (needed to
compute the number of shared zeros).
"""
function evaluate(rt::RogersTanimoto, a, b)::Float32
    o = Forward
    len_a::Int = length(a)
    len_b::Int = length(b)
    ia::Int = ib::Int = 1
    _tt, _tf, _ft = 0, 0, 0

    @inbounds while ia <= len_a && ib <= len_b
        if lt(o, a[ia], b[ib])
            ia += 1
            _tf += 1
        elseif lt(o, b[ib], a[ia])
            ib += 1
            _ft += 1
        else
            ia += 1
            ib += 1
            _tt += 1
        end
    end

    # elements past whichever pointer stopped first are necessarily "only in a" / "only in b"
    _tf += len_a - ia + 1
    _ft += len_b - ib + 1

    _ff = rt.σ - _tt - _tf - _ft

    1f0 - Float32(_tt + _ff) / Float32(_tt + _ff + 2 * (_tf + _ft))
end

"""
    Intersection()

The intersection dissimilarity uses the size of the intersection as a mesuare of similarity as follows:

```math
I(u, v) = 1 - \\frac{|u \\cap v|}{\\max \\{|u|, |v|\\}}
```
"""
struct Intersection <: SemiMetric end

"""
    evaluate(::Intersection, a, b)

Uses the intersection as a distance function (non-metric)
"""
function evaluate(::Intersection, a, b)::Float32
    i = intersectionsize(a, b)
    1.0f0 - Float32(i / max(length(a), length(b)))
end

"""
    CosineSet()

The cosine distance for very sparse binary vectors represented as
sorted lists of positive integers where ones occur.
"""
struct CosineSet <: SemiMetric end

"""
    evaluate(::CosineSet, a, b)

Computes the cosine distance where `a` and `b` are sorted lists of integers (emulating binary sparse vectores)
"""
function evaluate(::CosineSet, U, V)::Float32
    # an empty set is a zero vector: orthogonal to everything (cos = 0) instead of 0/0 = NaN
    (isempty(U) || isempty(V)) && return 1.0f0
    1.0f0 - Float32(intersectionsize(U, V) / (sqrt(length(U)) * sqrt(length(V))))
end
