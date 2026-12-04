# This file is a part of SimilaritySearch.jl

export AnchoredDistantHyperplanes

"""
    AnchoredDistantHyperplanes(dist::SemiMetric, X::AbstractDatabase, nbits::Int;
        anchor=nothing, anchorpolicy::Symbol=:random,
        hsel::Int=nbits*16, entquantile::Float64=0.5, henc::Int=1024,
        minbatch::Int=4, verbose::Bool=true)

A variant of [`DistantHyperplanes`](@ref) that avoids the flip ambiguity of hyperplanes
by anchoring, instead of masking it after the fact.

A hyperplane defined by anchors `(i, j)` is, geometrically, the very same hyperplane as
`(j, i)`: relabeling which point is "first" just flips every bit of its characterization
(the side called `1` becomes the side called `0`). Plain candidate sampling has no reason
to prefer one labeling over the other, so [`DistantHyperplanes`](@ref) has to compare
candidates with a flip-invariant distance (`min(hamming(u, v), hamming(u, ~v))`) to avoid
mistaking two near-identical hyperplanes -- that only happen to disagree on which side
got called `1` -- for a genuinely diverse pair.

`AnchoredDistantHyperplanes` sidesteps this by fixing the labeling convention up front: a
single reference object, the `anchor`, orders every candidate pair `(i, j)` so that `i` is
always the one closer to the anchor (swapping them if sampling produced the opposite
order). With that shared convention in place, "closer to `i`" consistently means "closer
to the anchor-proximal point" for every hyperplane, so plain Hamming distance -- not the
flip-invariant one -- is enough to tell diverse hyperplanes from redundant ones.

Whether a given anchor choice helps or hurts is an open, dataset-dependent question --
`anchor` accepts an explicit choice (an object, or an integer id into `X`) for that reason;
when left unset, one is picked automatically per `anchorpolicy`:
- `:random` (default): a uniformly random object of `X`
- `:extremal`: the farthest object, in `dist`, from a random starting point (one step of
  [`fft`](@ref)) -- tends to sit at the periphery of `X`, which may spread
  distances-to-anchor out more than a typical (e.g. random) point would

Use [`bitsketch`](@ref) to encode objects, exactly as with [`DistantHyperplanes`](@ref);
sketches are compared with [`distance`](@ref)`(m)`.

The model has two fields that define its hyperplanes. `C` is a database with the objects
of the hyperplanes. `H[k] = i => j` is the `k`-th hyperplane, and `i` and `j` are
identifiers into `C`, not into `X`.

# Arguments
- `dist`: the distance function of the underlying metric space
- `X`: the database the candidate hyperplanes are sampled from. The model does not keep
  `X`. It keeps a copy of the objects that define the selected hyperplanes, and of the
  anchor when it comes from `X` (see [`copyitems`](@ref), which the type of `X` must define)
- `nbits`: the number of output bits (i.e., hyperplanes) to keep; must be a multiple of 64

# Keyword Arguments
- `anchor`: the anchor object to orient hyperplane pairs by; an integer is taken as an id
  into `X` (i.e., `X[anchor]`), anything else is used directly as the anchor object.
  `nothing` (default) computes one automatically, per `anchorpolicy`
- `anchorpolicy`: `:random` or `:extremal` (see above); only used when `anchor === nothing`
- `hsel`: number of candidate hyperplanes (pairs of objects) to sample and characterize
- `entquantile`: quantile (in `[0, 1]`) of the candidates' achieved entropies used as the
  acceptance cutoff -- adapts automatically to whatever entropy ceiling the
  dataset/distance can actually deliver, instead of comparing against a fixed absolute bar
  that could silently discard every candidate (see [`DistantHyperplanes`](@ref) and issue #55).
  About `(1 - entquantile) * hsel` candidates pass it, and the constructor requires at
  least `nbits` of them

The defaults were measured on SISAP 2025 ccnews (issue #153). Against the earlier
`hsel = 1024nbits`, `henc = 8192` and `entquantile = 0.9`, the fit was 100 to 140 times
faster and recall@10 was 0.03 to 0.04 lower. `hsel = 64nbits` recovered 0.055 to 0.062 of
recall@10, with a fit 2.4 to 5 times as long.
- `henc`: sample size used to characterize each candidate hyperplane; must be a multiple
  of 64 and smaller than `length(X)`
- `minbatch`: minimum number of items processed per parallel task (see `@BATCHES`)
- `verbose`: whether the per-center progress message of the underlying [`fft`](@ref) call
  is produced

# Examples

```julia
julia> using SimilaritySearch

julia> X = MatrixDatabase(rand(Float32, 8, 10_000));

julia> m = SimilaritySearch.Projections.AnchoredDistantHyperplanes(SimilaritySearch.Dist.L2(), X, 128);

julia> m2 = SimilaritySearch.Projections.AnchoredDistantHyperplanes(SimilaritySearch.Dist.L2(), X, 128; anchor=1); # X[1] as anchor

julia> B = SimilaritySearch.Projections.bitsketch(m, X);
```
"""
struct AnchoredDistantHyperplanes{D<:SemiMetric,DB<:AbstractDatabase,A}
    dist::D
    H::Vector{Pair{Int,Int}}
    C::DB
    anchor::A
end

distance(::AnchoredDistantHyperplanes) = Hamming()

"""
    outdim(m::AnchoredDistantHyperplanes)

Returns the number of output bits (hyperplanes) of `m`.
"""
outdim(m::AnchoredDistantHyperplanes) = length(m.H)

# returns the anchor's identifier into `X` (`nothing` for an object given by the caller) and
# the anchor object
function _adh_resolve_anchor(dist::SemiMetric, X::AbstractDatabase, anchor, anchorpolicy::Symbol)
    if anchor !== nothing
        return anchor isa Integer ? (Int(anchor), X[anchor]) : (nothing, anchor)
    end

    if anchorpolicy === :random
        i = rand(1:length(X))
        i, X[i]
    elseif anchorpolicy === :extremal
        F = fft(dist, X, 2; verbose=false)
        i = F.centers[2]
        i, X[i]
    else
        throw(ArgumentError("AnchoredDistantHyperplanes: unknown anchorpolicy :$anchorpolicy (expected :random or :extremal)"))
    end
end

function _adh_orient_pairs!(dist::SemiMetric, X::AbstractDatabase, anchor, P::Vector{Pair{Int,Int}})
    for k in eachindex(P)
        i, j = P[k]
        if evaluate(dist, anchor, X[i]) > evaluate(dist, anchor, X[j])
            P[k] = j => i
        end
    end

    P
end

function AnchoredDistantHyperplanes(dist::SemiMetric, X::AbstractDatabase, nbits::Int;
        anchor=nothing,
        anchorpolicy::Symbol=:random,
        hsel::Int=nbits * 16,
        entquantile::Float64=0.5,
        henc::Int=1024,
        minbatch::Int=4,
        verbose::Bool=true)
    nbits % 64 == 0 || throw(ArgumentError("nbits should be a factor of 64"))
    nbits <= hsel || throw(ArgumentError("hsel should be bigger than nbits"))
    _dh_check_candidates(nbits, hsel, entquantile)
    henc % 64 == 0 || throw(ArgumentError("henc should be a factor of 64"))
    length(X) > henc || throw(ArgumentError("henc ($henc) should be smaller than |X| ($(length(X)))"))

    aid, a = _adh_resolve_anchor(dist, X, anchor, anchorpolicy)

    P = _dh_sample_pairs(length(X), hsel)
    _adh_orient_pairs!(dist, X, a, P)
    S = shuffle!(collect(1:length(X)))
    resize!(S, henc)
    sort!(S)
    B = BitArray(undef, henc, length(P))
    objs = [X[S[i]] for i in 1:henc]

    # parallelized over candidates (columns), not sample objects (rows): each column owns a
    # whole, exclusive set of `BitArray` words (henc is a multiple of 64), so this is
    # race-free regardless of how @BATCHES chunks the column range -- see issue #57.
    @BATCHES minbatch for j in eachindex(P)
        p = P[j]
        for i in 1:henc
            B[i, j] = _dh_side(dist, X, p, objs[i])
        end
    end

    H = reshape(B.chunks, (henc ÷ 64, length(P))) |> MatrixDatabase
    ents = [_dh_entropy(H[i]) for i in eachindex(H)]
    thresh = _dh_entropy_threshold(ents, entquantile, verbose)
    E = ents .>= thresh
    Psel, Hsel = P[E], H.matrix[:, E] |> MatrixDatabase

    F = fft(Hamming(), Hsel, nbits; verbose)
    # an anchor taken from `X` is kept as an object of `C`: as `X[aid]` it may be a view that
    # holds the whole of `X`
    H, C, ids = _dh_compact(X, Psel[F.centers], aid === nothing ? () : (aid,))
    aid === nothing || (a = C[searchsortedfirst(ids, aid)])
    AnchoredDistantHyperplanes(dist, H, C, a)
end

"""
    bitsketch(m::AnchoredDistantHyperplanes, obj) -> Vector{UInt64}
    bitsketch(m::AnchoredDistantHyperplanes, X::AbstractDatabase; minbatch::Int=4) -> MatrixDatabase

Encodes `obj` (or every object of `X`) with the hyperplanes of `m`, exactly as
[`bitsketch`](@ref) does for a [`DistantHyperplanes`](@ref). Sketches are compared with
[`distance`](@ref)`(m)`.

# Arguments
- `m`: the fitted `AnchoredDistantHyperplanes` sketch generator
- `obj`/`X`: the object, or database of objects, to sketch
- `minbatch`: (database method only) minimum number of items processed per parallel task
"""
function bitsketch(m::AnchoredDistantHyperplanes, obj)
    b = BitArray(undef, length(m.H))
    for i in eachindex(m.H)
        b[i] = _dh_side(m.dist, m.C, m.H[i], obj)
    end

    b.chunks
end

function bitsketch(m::AnchoredDistantHyperplanes, X::AbstractDatabase; minbatch::Int=4)
    n = length(m.H)
    b = BitArray(undef, n, length(X))

    @BATCHES minbatch for j in 1:length(X)
        obj = X[j]
        for i in eachindex(m.H)
            b[i, j] = _dh_side(m.dist, m.C, m.H[i], obj)
        end
    end

    MatrixDatabase(reshape(b.chunks, (n ÷ 64, length(X))))
end
