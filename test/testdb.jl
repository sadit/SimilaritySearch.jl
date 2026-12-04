# This file is a part of SimilaritySearch.jl
using Test, SimilaritySearch, SparseArrays, LinearAlgebra, InteractiveUtils

@testset "test database abstractions" begin
    X = rand(Float32, 4, 100)
    A = MatrixDatabase(X)
    B = VectorDatabase(X)
    C = BlockMatrixDatabase(X)
    D = B[1:100]
    # prefetch_item is a hint to the hardware: it must accept every item of every database and
    # change nothing (the graph search calls it on each unvisited child before evaluating any)
    for db in (A, B, C, D), i in (1, 50, 100)
        @test SimilaritySearch.prefetch_item(db, i) === nothing
    end
    # the trait follows the item size: 4 Float32 = 16 bytes is prefetchable, 384 Float32 = 1536 is not
    @test SimilaritySearch.prefetchable(A) && SimilaritySearch.prefetchable(C) && SimilaritySearch.prefetchable(D)
    @test SimilaritySearch.prefetchable(B)          # a VectorDatabase of Vectors
    @test !SimilaritySearch.prefetchable(MatrixDatabase(rand(Float32, 384, 2)))
    @test !SimilaritySearch.prefetchable(VectorDatabase([(1, 2), (3, 4)]))
    @test X == hcat(C...)
    @test D isa SubDatabase
    @test X === A.matrix
    @test X == hcat(B.vecs...)
    @test X[:, 1:100] == C.blocks[1][:, 1:100]
    @test X == hcat(C...)
    @test length.([A, B, C, D]) == [100, 100, 100, 100]
    @test collect(A) == collect(B) == collect(C) == collect(D)
    for i in rand(1:100, 10)
        for v in getindex.([A, B, C, D], i)
            @test v == X[:, i]
        end
    end

    A[1] = 0
    @test sum(A[1]) == 0
    @test A[1] == X[:, 1]
    @test_throws DimensionMismatch A[2] = [1, 2]
    @test_throws DimensionMismatch C[2] = [1, 2]
    A[2] = [1, 2, 3, 4]
    @test A[2] == [1, 2, 3, 4]
    B[1] = [1, 2]
    @test typeof(B[1]) == Vector{Float32}
    @test B[1] == [1, 2]

    A = "ABCDEFGHIJKLMNÑOPQRSTUVWXYZαβγδι"
    F = VectorDatabase(type=String)
    for i in 1:100
        push_item!(F, String(rand(A, 5)))
    end

    @test length(F) == 100
    @test eltype(F) == String

    G = sparse(rand(1:10000, 30), rand(1:10000, 30), rand(30))
    H = MatrixDatabase(G)
    @test all([norm(H[i]) == norm(G[:, i]) for i in rand(1:size(G, 2), 100)])
end

@testset "prefetch_item compiles to inlined llvm.prefetch (#130)" begin
    # The prefetch IR has to parse on every supported Julia and be inlined there. Its first form
    # took a `ptr` argument: Julia 1.10 (LLVM 15) refused to parse it, so every SearchGraph failed,
    # and Julia 1.11 left it as a call per line instead of the instruction.
    X = MatrixDatabase(rand(Float32, 8, 10))
    ir = sprint(InteractiveUtils.code_llvm, SimilaritySearch.prefetch_item, Tuple{typeof(X), Int}; context=:debuginfo => :none)
    @test occursin("call void @llvm.prefetch", ir)
    @test !occursin(r"call void @(?!llvm)", ir)
end

# a database type that defines nothing beyond the indexing interface
struct _NoCopyDatabase <: AbstractDatabase
    v::Vector{Int}
end
Base.length(db::_NoCopyDatabase) = length(db.v)
Base.getindex(db::_NoCopyDatabase, i::Integer) = db.v[i]

@testset "copyitems: a sample that owns its objects" begin
    X = rand(Float32, 4, 100)
    ids = [7, 3, 99, 3]  # unordered, with a repetition
    sameitems(C, db, ids) = length(C) == length(ids) && all(C[k] == db[i] for (k, i) in enumerate(ids))

    A = MatrixDatabase(X)
    for db in (A, BlockMatrixDatabase(X), VectorDatabase(X), A[1:50], view(A[10:90], 5:60))
        C = copyitems(db, ids[1:3] .% length(db) .+ 1)
        @test sameitems(C, db, ids[1:3] .% length(db) .+ 1)
        @test C isa Union{MatrixDatabase{Matrix{Float32}},VectorDatabase}
    end

    C = copyitems(A, ids)
    @test sameitems(C, A, ids)
    X[1, 7] = -1f0  # the copy does not alias its source
    @test C[1][1] != -1f0

    # copy of a SubDatabase: what rand(db, n) and db[ids] return
    S = copy(rand(A, 10))
    @test S isa MatrixDatabase{Matrix{Float32}} && length(S) == 10
    @test sameitems(copy(A[ids]), A, ids)

    # a VectorDatabase of views keeps copies, not views that hold the whole matrix
    V = VectorDatabase([view(X, :, i) for i in 1:100])
    CV = copyitems(V, ids)
    @test sameitems(CV, V, ids)
    @test all(c isa Vector{Float32} for c in CV.vecs)
    # objects that are not views are shared
    W = VectorDatabase(["a", "bb", "ccc"])
    @test copyitems(W, [3, 1]).vecs == ["ccc", "a"]

    mktempdir() do dir
        M = MMapMatrixDatabase(joinpath(dir, "copy.mmapdb"), 4, Float32; capacity_bits=8)
        append_items!(M, eachcol(X[:, 1:20]))
        CM = copyitems(M, [20, 1])
        @test CM isa MatrixDatabase{Matrix{Float32}}
        @test sameitems(CM, M, [20, 1])
        @test_throws BoundsError copyitems(M, [21])  # inside the capacity, outside the database
        close(M)
    end
    @test_throws BoundsError copyitems(BlockMatrixDatabase(X), [101])

    SQ = SimilaritySearch.ScalarQuant
    Xq = rand(Float32, 8, 64)
    for db in (SQ.SQu8.quantize(Xq), SQ.SQu4.quantize(Xq), SQ.GlobalQuantDatabase(8, Xq))
        C = copyitems(db, ids[1:3] .% 64 .+ 1)
        @test typeof(C) == typeof(db)
        sel = ids[1:3] .% 64 .+ 1
        @test all((c = C[k]; o = db[i]; c.E == o.E && c.V == o.V && c.Sa == o.Sa && c.Saa == o.Saa) for (k, i) in enumerate(sel))
    end
    g = SQ.GlobalCodesDatabase(SQ.GlobalQuantDatabase(8, Xq))
    Cg = copyitems(g, [5, 2])
    @test typeof(Cg) == typeof(g) && Cg.Q[1] == g.Q[5] && Cg.Q[2] == g.Q[2]

    Sparse = SimilaritySearch.Special.Sparse
    sp = Sparse.SparseDatabase(sprand(Float32, 10, 30, 0.3))
    Csp = copyitems(sp, [30, 2])
    @test Csp isa Sparse.SparseDatabase && length(Csp) == 2
    @test Csp.M == sp.M[:, [30, 2]]

    @test_throws ArgumentError copyitems(_NoCopyDatabase(collect(1:10)), [1, 2])
end
