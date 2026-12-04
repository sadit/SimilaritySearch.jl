# This file is a part of SimilaritySearch.jl

export copyitems

"""
    copyitems(db::AbstractDatabase, ids) -> AbstractDatabase

Copies the objects `db[ids[1]], db[ids[2]], ...` into a new database that owns its
storage. The result has `length(ids)` objects, and its `k`-th object equals `db[ids[k]]`.

`db[ids]`, `view(db, ids)` and `rand(db, n)` return a [`SubDatabase`](@ref). A
`SubDatabase` only stores identifiers and keeps a reference to the whole `db`. Saving it
saves the whole `db`. `copyitems` returns a database that holds only the selected
objects. `copy(sub::SubDatabase)` calls `copyitems(sub.parent, sub.map)`, so
`copy(rand(db, 100))` is a real sample of 100 objects.

The result is an in-memory database. It is not always of the same type as `db`:

- `MatrixDatabase`, `BlockMatrixDatabase`, `MMapMatrixDatabase`: a `MatrixDatabase`
  over a new `Matrix`. Its objects are column views of the same element type, so the
  distances evaluate them in the same way.
- `VectorDatabase`: a `VectorDatabase`. The new database shares the objects with `db`,
  except objects that are array views (`SubArray`), which are copied. A view would keep
  a reference to its whole parent array.
- `SubDatabase`: the copy of the selected objects of its parent.
- `QuantDatabase`, `GlobalCodesDatabase`: the same type of database, with the codes
  copied and the per-vector parameters and code sums selected.
- `SparseDatabase`: a `SparseDatabase` with the selected columns.

# Defining it for a new database type

There is no general way to copy objects between database types. A package that defines
its own `AbstractDatabase` defines this method for it:

```julia
SimilaritySearch.copyitems(db::MyDatabase, ids) = MyDatabase(...)
```

Without that method, `copyitems` throws an `ArgumentError`. The functions that keep a
sample of a database call `copyitems`: [`DistantHyperplanes`](@ref SimilaritySearch.Projections.DistantHyperplanes),
[`AnchoredDistantHyperplanes`](@ref SimilaritySearch.Projections.AnchoredDistantHyperplanes)
and [`RandomHyperplanes`](@ref SimilaritySearch.Projections.RandomHyperplanes).

# Arguments
- `db`: the source database
- `ids`: the identifiers of the objects to copy, in the order they will have in the copy
  (repetitions are allowed)
"""
function copyitems(db::AbstractDatabase, ids)
    throw(ArgumentError("copyitems is not defined for $(typeof(db)). A database type defines `SimilaritySearch.copyitems(db::$(nameof(typeof(db))), ids)` to return a new database that holds only the objects `db[ids]`; see the docstring of `copyitems`"))
end

# the storages that keep spare capacity past `length(db)` do not check bounds themselves
function _checkids(db::AbstractDatabase, ids)
    n = length(db)
    for i in ids
        1 <= i <= n || throw(BoundsError(db, i))
    end

    ids
end

"""
    copy(S::SubDatabase)

Copies the objects of `S` into a new database that holds only those objects; see
[`copyitems`](@ref).
"""
Base.copy(S::SubDatabase) = copyitems(S.parent, S.map)

copyitems(S::SubDatabase, ids) = copyitems(S.parent, S.map[ids])

copyitems(db::MatrixDatabase, ids) = MatrixDatabase(db.matrix[:, ids])

function _copycolumns(db::AbstractDatabase, ::Type{T}, dim::Integer, ids) where {T}
    _checkids(db, ids)
    M = Matrix{T}(undef, dim, length(ids))
    for (k, i) in enumerate(ids)
        M[:, k] .= db[i]
    end

    MatrixDatabase(M)
end

copyitems(db::BlockMatrixDatabase{Dim,NumType}, ids) where {Dim,NumType} = _copycolumns(db, NumType, Dim, ids)
copyitems(db::MMapMatrixDatabase{Dim,NumType}, ids) where {Dim,NumType} = _copycolumns(db, NumType, Dim, ids)

_ownitem(x) = x
_ownitem(x::SubArray) = copy(x)

copyitems(db::VectorDatabase, ids) = VectorDatabase(map(i -> _ownitem(db.vecs[i]), ids))
