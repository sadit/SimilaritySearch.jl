# This file is a part of SimilaritySearch.jl

using SimilaritySearch, Test, LinearAlgebra, Random, SparseArrays

# a distance far above typemax(Int8), for the cloud distances' nearest-point search on Int8 points
struct FarApart <: SimilaritySearch.PreMetric end
SimilaritySearch.evaluate(::FarApart, a, b) = 300f0

@testset "Distances" begin
    @testset "Vector Distances" begin
        u = Float32[1.0, 2.0, 3.0]
        v = Float32[4.0, 6.0, 8.0]

        dists = [
            Dist.L1(),
            Dist.L2(),
            Dist.SqL2(),
            Dist.LInfty(),
            Dist.Lp(3.0f0),
            Dist.Lp(0.5f0),
            Dist.Angle(),
            Dist.Cosine(),
        ]

        for d in dists
            val_uv = Dist.evaluate(d, u, v)
            val_vu = Dist.evaluate(d, v, u)
            val_uu = Dist.evaluate(d, u, u)

            @test val_uv isa Float32
            @test val_vu isa Float32
            @test val_uu isa Float32
            @test isapprox(val_uv, val_vu; atol=1e-5)
            @test val_uv >= 0f0
        end

        # Test specific expected distance values: u=[1,2,3] v=[4,6,8]
        @test Dist.evaluate(Dist.L1(), u, v) == 12.0f0
        @test Dist.evaluate(Dist.SqL2(), u, v) == 50.0f0
        @test Dist.evaluate(Dist.L2(), u, v) == sqrt(50.0f0)
        @test Dist.evaluate(Dist.LInfty(), u, v) == 5.0f0
        @test Dist.evaluate(Dist.L2(), u, u) == 0.0f0
        # Lp(3): (3³+4³+5³)^(1/3) = (27+64+125)^(1/3) = 216^(1/3) = 6
        @test isapprox(Dist.evaluate(Dist.Lp(3.0f0), u, v), 6.0f0; atol=1e-5)
        # Lp(0.5): (√3+2+√5)² ≈ 35.618
        @test isapprox(Dist.evaluate(Dist.Lp(0.5f0), u, v), 35.61844f0; atol=1e-3)

        # 3-4-5 right triangle: p=[3,4] q=[0,0]
        p = Float32[3.0, 4.0]
        q = Float32[0.0, 0.0]
        @test Dist.evaluate(Dist.L1(), p, q) == 7.0f0
        @test Dist.evaluate(Dist.L2(), p, q) == 5.0f0       # exact: 3-4-5
        @test Dist.evaluate(Dist.SqL2(), p, q) == 25.0f0
        @test Dist.evaluate(Dist.LInfty(), p, q) == 4.0f0
        @test isapprox(Dist.evaluate(Dist.Lp(2.0f0), p, q), 5.0f0; atol=1e-5)

        # Orthogonal unit vectors: e=[1,0,0] f=[0,1,0]
        e = Float32[1.0, 0.0, 0.0]
        f = Float32[0.0, 1.0, 0.0]
        @test Dist.evaluate(Dist.L1(), e, f) == 2.0f0
        @test isapprox(Dist.evaluate(Dist.L2(), e, f), sqrt(2.0f0); atol=1e-6)
        @test Dist.evaluate(Dist.SqL2(), e, f) == 2.0f0
        @test Dist.evaluate(Dist.LInfty(), e, f) == 1.0f0
        # Angle between orthogonal vectors = π/2 (radians)
        @test isapprox(Dist.evaluate(Dist.Angle(), e, f), Float32(π/2); atol=1e-5)
        # Cosine distance for orthogonal vectors = 1 - cos(π/2) = 1
        @test Dist.evaluate(Dist.Cosine(), e, f) == 1.0f0
        # NormAngle and NormCosine (already unit vectors)
        @test isapprox(Dist.evaluate(Dist.NormAngle(), e, f), Float32(π/2); atol=1e-5)
        @test Dist.evaluate(Dist.NormCosine(), e, f) == 1.0f0
        # Self-distance = 0
        @test Dist.evaluate(Dist.NormCosine(), e, e) == 0.0f0
        @test isapprox(Dist.evaluate(Dist.NormAngle(), e, e), 0.0f0; atol=1e-6)

        # Normalized angle / cosine (non-unit u,v)
        un = normalize(u)
        vn = normalize(v)
        @test Dist.evaluate(Dist.NormAngle(), un, vn) isa Float32
        @test Dist.evaluate(Dist.NormCosine(), un, vn) isa Float32
        @test isapprox(Dist.evaluate(Dist.NormCosine(), un, un), 0.0f0; atol=1e-6)

        # DistanceWithIdentifiers wrapper
        db = MatrixDatabase(hcat(u, v))
        dw = Dist.Hacks.DistanceWithIdentifiers(Dist.SqL2(), db)
        @test Dist.evaluate(dw, 1, 2) == 50.0f0
        @test Dist.evaluate(dw, 1, 2) isa Float32
    end

    @testset "Cosine and Angle with a zero vector" begin
        # a zero vector has no direction; it is taken as orthogonal to everything, as the
        # quantized ScalarQuant.Cosine does, instead of 0/0 = NaN
        z = zeros(Float32, 3)
        u = Float32[1.0, 2.0, 3.0]
        for (C, A) in ((Dist.Cosine(), Dist.Angle()), (Dist.CastF32.Cosine(), Dist.CastF32.Angle()))
            for (a, b) in ((z, u), (u, z), (z, z))
                @test Dist.evaluate(C, a, b) === 1.0f0
                @test Dist.evaluate(A, a, b) === Float32(π/2)
            end
        end
        @test Dist.evaluate(Dist.Cosine(), zeros(Float64, 3), Float64[1, 2, 3]) === 1.0
        @test Dist.evaluate(Dist.Sets.CosineSet(), Int[], [1, 2]) === 1.0f0
        @test Dist.evaluate(Dist.Sets.CosineSet(), [1, 2], Int[]) === 1.0f0
        @test Dist.evaluate(Dist.Sets.CosineSet(), Int[], Int[]) === 1.0f0
        S = SimilaritySearch.Special.Sparse.SparseDatabase(sparse(hcat(z, u)))
        for (a, b) in ((S[1], S[2]), (S[2], S[1]), (S[1], S[1]))
            @test Dist.evaluate(Dist.Cosine(), a, b) === 1.0f0
            @test Dist.evaluate(Dist.Angle(), a, b) === Float32(π/2)
        end

        # one NaN distance broke the k-nn queue: the exact search returned wrong neighbors
        rng = Xoshiro(0)
        X = rand(rng, Float32, 4, 300)
        X[:, 7] .= 0
        Q = rand(rng, Float32, 4, 20)
        k = 10
        for dist in (Dist.Cosine(), Dist.Angle())
            ids, dists = searchbatch(Exact.ExhaustiveSearch(dist, MatrixDatabase(X)), GenericContext(), MatrixDatabase(Q), k)
            @test !any(isnan, dists)
            for j in axes(Q, 2)
                D = [Dist.evaluate(dist, Q[:, j], X[:, i]) for i in axes(X, 2)]
                @test Set(ids[:, j]) == Set(sortperm(D)[1:k])
            end
        end
    end

    @testset "Sequence Distances" begin
        seq1 = [1, 2, 3, 4]
        seq2 = [1, 2, 5, 6]

        seq_dists = [
            Dist.Seqs.CommonPrefix(),
            Dist.Seqs.Levenshtein(),
            Dist.Seqs.DamerauLevenshtein(),
            Dist.Seqs.LCS(),
            Dist.Seqs.Hamming()
        ]

        for d in seq_dists
            val_12 = Dist.evaluate(d, seq1, seq2)
            val_21 = Dist.evaluate(d, seq2, seq1)
            val_11 = Dist.evaluate(d, seq1, seq1)

            @test val_12 isa Float32
            @test val_21 isa Float32
            @test val_11 isa Float32
            @test val_12 >= 0f0
        end

        # seq1=[1,2,3,4] seq2=[1,2,5,6]: 2 common prefix elements, min=4 → 1-2/4=0.5
        @test Dist.evaluate(Dist.Seqs.CommonPrefix(), seq1, seq2) == 0.5f0
        @test Dist.evaluate(Dist.Seqs.Levenshtein(), seq1, seq2) == 2.0f0
        # LCS([1,2,3,4],[1,2,5,6])=[1,2] length=2 → dist = 4+4-2*2=4
        @test Dist.evaluate(Dist.Seqs.LCS(), seq1, seq2) == 4.0f0
        # Hamming: positions 3,4 differ → 2
        @test Dist.evaluate(Dist.Seqs.Hamming(), seq1, seq2) == 2.0f0

        # Second pair: seq3=[1,2,3,4,5] seq4=[1,2,3,6,7]
        seq3 = [1, 2, 3, 4, 5]
        seq4 = [1, 2, 3, 6, 7]
        # CommonPrefix: 3 common elements, min(5,5)=5 → 1-3/5 = 0.4 (Float32 ≈ 0.39999998)
        @test isapprox(Dist.evaluate(Dist.Seqs.CommonPrefix(), seq3, seq4), 0.4f0; atol=1e-6)
        # Hamming: positions 4,5 differ → 2
        @test Dist.evaluate(Dist.Seqs.Hamming(), seq3, seq4) == 2.0f0
        # LCS([1,2,3,4,5],[1,2,3,6,7])=[1,2,3] length=3 → dist = 5+5-2*3=4
        @test Dist.evaluate(Dist.Seqs.LCS(), seq3, seq4) == 4.0f0
        # Levenshtein: replace 4→6 and 5→7 → 2 edits
        @test Dist.evaluate(Dist.Seqs.Levenshtein(), seq3, seq4) == 2.0f0
        # Self-distances = 0
        @test Dist.evaluate(Dist.Seqs.Levenshtein(), seq3, seq3) == 0.0f0
        @test Dist.evaluate(Dist.Seqs.LCS(), seq3, seq3) == 0.0f0

        # DamerauLevenshtein: adjacent transposition counts as a single edit
        dl = Dist.Seqs.DamerauLevenshtein()
        @test Dist.evaluate(dl, "form", "from") == 1.0f0
        # plain Levenshtein needs two substitutions for the same pair
        @test Dist.evaluate(Dist.Seqs.Levenshtein(), "form", "from") == 2.0f0
        @test Dist.evaluate(dl, "kitten", "sitting") == 3.0f0
        @test Dist.evaluate(dl, "hello", "hello") == 0.0f0
        @test Dist.evaluate(dl, "", "abc") == 3.0f0
        @test Dist.evaluate(dl, "abc", "") == 3.0f0
        @test Dist.evaluate(dl, "abcdef", "badcfe") == Dist.evaluate(dl, "badcfe", "abcdef")
        # classic OSA/true-DL divergence: restricted distance is not a metric here
        # (d(ca,abc) exceeds d(ca,ac) + d(ac,abc)), which is why DamerauLevenshtein
        # is declared a SemiMetric rather than a Metric
        @test Dist.evaluate(dl, "ca", "abc") == 3.0f0
        @test Dist.evaluate(dl, "ca", "ac") + Dist.evaluate(dl, "ac", "abc") == 2.0f0

        # `beginbatch` must hand back a *distinct* distance owning private scratch. This is
        # easy to break silently: if the submodule defining these methods stops importing the
        # generic, its methods land on a new function, the default `dist -> dist` wins, and
        # everything still computes the right answers -- just allocating on every call.
        for d in (Dist.Seqs.Levenshtein(), Dist.Seqs.DamerauLevenshtein())
            b = beginbatch(d)
            @test b !== d
            @test !isempty(b.C) && !isempty(b.B)
            @test isempty(d.C) && isempty(d.B)   # the shared one owns nothing, so it is safe to share
            x, y = collect("kitten"), collect("sitting")
            @test Dist.evaluate(b, x, y) == Dist.evaluate(d, x, y)
            @test Dist.evaluate(b, "héllo", "hallo") == Dist.evaluate(d, "héllo", "hallo")
            Dist.evaluate(b, x, y)                          # warm its buffers
            @test (@allocated Dist.evaluate(b, x, y)) == 0  # and then reuse them
        end

        # Levenshtein/DamerauLevenshtein/LCS accept String/SubString directly, Unicode
        # included -- no need to `collect` into a Vector{Char} -- and must agree with the
        # Vector{Char} result
        unicode_pairs = [
            ("héllo", "hallo"), ("café", "cafe"), ("día", "dia"), ("señor", "senor"),
            ("日本語", "日本後"), ("ab日", "a日b"), ("😀😃😄", "😀😄😃"),
        ]
        for (a, b) in unicode_pairs, d in (Dist.Seqs.Levenshtein(), dl, Dist.Seqs.LCS())
            ref = Dist.evaluate(d, collect(a), collect(b))
            @test Dist.evaluate(d, a, b) == ref
            @test Dist.evaluate(d, SubString(a), SubString(b)) == ref
        end
    end

    @testset "Set Distances" begin
        set1 = [1, 2, 3, 4]
        set2 = [3, 4, 5, 6]

        set_dists = [
            Dist.Sets.Jaccard(),
            Dist.Sets.Dice(),
            Dist.Sets.Intersection(),
            Dist.Sets.RogersTanimoto(10),
            Dist.Sets.CosineSet()
        ]

        for d in set_dists
            val_12 = Dist.evaluate(d, set1, set2)
            val_21 = Dist.evaluate(d, set2, set1)
            val_11 = Dist.evaluate(d, set1, set1)

            @test val_12 isa Float32
            @test val_21 isa Float32
            @test val_11 isa Float32
            @test val_12 >= 0f0
        end

        # set1=[1,2,3,4] set2=[3,4,5,6]: inter={3,4}=2, union={1..6}=6, max=4
        @test Dist.evaluate(Dist.Sets.Jaccard(), set1, set1) == 0.0f0
        @test Dist.evaluate(Dist.Sets.Dice(), set1, set1) == 0.0f0
        # Intersection: 1 - 2/max(4,4) = 0.5
        @test Dist.evaluate(Dist.Sets.Intersection(), set1, set2) == 0.5f0
        # Jaccard(set1,set2): 1 - 2/6 = 2/3
        @test isapprox(Dist.evaluate(Dist.Sets.Jaccard(), set1, set2), 1.0f0 - 2.0f0/6.0f0; atol=1e-6)
        # Dice(set1,set2): 1 - 2*2/(4+4) = 0.5
        @test Dist.evaluate(Dist.Sets.Dice(), set1, set2) == 0.5f0
        # CosineSet(set1,set2): 1 - 2/(√4*√4) = 1 - 2/4 = 0.5
        @test Dist.evaluate(Dist.Sets.CosineSet(), set1, set2) == 0.5f0
        # RogersTanimoto(10) set1=[1,2,3,4] x set2=[3,4,5,6]:
        # tt=|{3,4}|=2, tf=|set1\set2|=|{1,2}|=2, ft=|set2\set1|=|{5,6}|=2, ff=σ-tt-tf-ft=10-2-2-2=4
        # → 1-(tt+ff)/(tt+ff+2*(tf+ft)) = 1-(2+4)/(2+4+2*4) = 1-6/14 = 4/7
        @test isapprox(Dist.evaluate(Dist.Sets.RogersTanimoto(10), set1, set2), 4.0f0/7.0f0; atol=1e-6)

        # Second pair: set3=[1,3,5] set4=[1,2,3]: inter={1,3}=2, union={1,2,3,5}=4
        set3 = [1, 3, 5]
        set4 = [1, 2, 3]
        # Jaccard: 1 - 2/4 = 0.5
        @test Dist.evaluate(Dist.Sets.Jaccard(), set3, set4) == 0.5f0
        # Dice: 1 - 2*2/(3+3) = 1/3
        @test isapprox(Dist.evaluate(Dist.Sets.Dice(), set3, set4), 1.0f0/3.0f0; atol=1e-6)
        # Intersection: 1 - 2/max(3,3) = 1/3
        @test isapprox(Dist.evaluate(Dist.Sets.Intersection(), set3, set4), 1.0f0/3.0f0; atol=1e-6)
        # CosineSet: 1 - 2/(√3*√3) = 1/3
        @test isapprox(Dist.evaluate(Dist.Sets.CosineSet(), set3, set4), 1.0f0/3.0f0; atol=1e-6)
    end

    @testset "Binary / Bit Distances" begin
        # b1=[0b1010,0b1100] b2=[0b1000,0b1100]: XOR=[0b0010,0b0000] → 1 differing bit
        b1 = UInt64[0b1010, 0b1100]
        b2 = UInt64[0b1000, 0b1100]

        @test Dist.evaluate(Dist.Bits.Hamming(), b1, b2) isa Float32
        @test Dist.evaluate(Dist.Bits.RogersTanimoto(), b1, b2) isa Float32
        @test Dist.evaluate(Dist.Bits.RussellRao(), b1, b2) isa Float32
        @test Dist.evaluate(Dist.Bits.Hamming(), b1, b1) == 0.0f0
        # Hamming: 1 bit differs across both words
        @test Dist.evaluate(Dist.Bits.Hamming(), b1, b2) == 1.0f0
        # RussellRao: tt=3 ones shared (bits 1,3 in word1 → 1 shared; bits 2,3 in word2 → 2 shared)
        #   1 - 3/(2*64) = 1 - 3/128 = 125/128 = 0.9765625
        @test Dist.evaluate(Dist.Bits.RussellRao(), b1, b2) == 0.9765625f0
        # RogersTanimoto: 1 mismatch bit → 1-127/129 ≈ 0.01550
        @test isapprox(Dist.evaluate(Dist.Bits.RogersTanimoto(), b1, b2), 1.0f0 - 127.0f0/129.0f0; atol=1e-6)

        # Scalar UInt64: b3=0b11110000 vs b4=0b00001111 — all 8 bits flip
        b3 = UInt64(0b1111_0000)
        b4 = UInt64(0b0000_1111)
        @test Dist.evaluate(Dist.Bits.Hamming(), b3, b4) == 8.0f0
        @test Dist.evaluate(Dist.Bits.Hamming(), b3, b3) == 0.0f0
        @test Dist.evaluate(Dist.Bits.Hamming(), b3, b4) isa Float32
    end

    @testset "Cloud Distances" begin
        # Two point clouds: U = {(0,0), (10,10)}, V = {(1,0), (0,1)}
        U = [Float32[0.0, 0.0], Float32[10.0, 10.0]]
        V = [Float32[1.0, 0.0], Float32[0.0, 1.0]]

        dh = Dist.Cloud.DirectedHausdorff(Dist.L2())
        h = Dist.Cloud.Hausdorff(Dist.L2())

        for d in (dh, h)
            val_uv = Dist.evaluate(d, U, V)
            @test val_uv isa Float32
            @test val_uv >= 0f0
        end

        # nndist((0,0), V) = 1 (both V points are 1 away); nndist((10,10), V) = sqrt(9²+10²) = sqrt(181)
        # DirectedHausdorff(U,V) = max(1, sqrt(181)) = sqrt(181)
        @test isapprox(Dist.evaluate(dh, U, V), sqrt(181.0f0); atol=1e-4)
        # nndist((1,0), U) = 1; nndist((0,1), U) = 1 → DirectedHausdorff(V,U) = 1
        @test Dist.evaluate(dh, V, U) == 1.0f0
        # asymmetric by construction: this is exactly what "directed" means
        @test Dist.evaluate(dh, U, V) != Dist.evaluate(dh, V, U)

        # symmetric Hausdorff is the max of both directions -- here dominated by DirectedHausdorff(U,V)
        @test isapprox(Dist.evaluate(h, U, V), sqrt(181.0f0); atol=1e-4)
        @test isapprox(Dist.evaluate(h, U, V), Dist.evaluate(h, V, U); atol=1e-5)

        # self-distance is 0
        @test Dist.evaluate(dh, U, U) == 0.0f0
        @test Dist.evaluate(h, U, U) == 0.0f0
    end

    @testset "Cloud Hausdorff and Chamfer: symmetric, any sizes" begin
        P(xs...) = [Float32[x] for x in xs]  # clouds of 1-D points
        h = Dist.Cloud.Hausdorff(Dist.L1())
        c = Dist.Cloud.Chamfer(Dist.L1())
        # a single point in one cloud still needs both directions: 10 is 10 away from {0}
        @test Dist.evaluate(h, P(0), P(0, 10)) == 10f0
        @test Dist.evaluate(h, P(0, 10), P(0)) == 10f0
        @test Dist.evaluate(h, P(3), P(7)) == 4f0
        # each mean over its own cloud: 0/1 + (0 + 10 + 10 + 10)/4
        @test Dist.evaluate(c, P(0), P(0, 10, 10, 10)) == 7.5f0
        @test Dist.evaluate(c, P(0, 10, 10, 10), P(0)) == 7.5f0

        rng = Xoshiro(2)
        for _ in 1:20
            U = [rand(rng, Float32, 3) for _ in 1:rand(rng, 1:6)]; V = [rand(rng, Float32, 3) for _ in 1:rand(rng, 1:6)]
            for d in (Dist.Cloud.Hausdorff(Dist.L2()), Dist.Cloud.Chamfer(Dist.L2()))
                @test Dist.evaluate(d, U, V) ≈ Dist.evaluate(d, V, U)
                @test Dist.evaluate(d, U, U) == 0f0
            end
        end

        # the nearest-point distance is a Float32 whatever the points' type: it was capped at typemax(eltype(u))
        @test Dist.evaluate(Dist.Cloud.Hausdorff(FarApart()), [Int8[0]], [Int8[1]]) == 300f0
    end

    @testset "Cloud EMD (greedy matching)" begin
        P(xs...) = [Float32[x] for x in xs]  # clouds of 1-D points
        emd1 = Dist.Cloud.EMD(Dist.L1(), 1f0)
        emd2 = Dist.Cloud.EMD(Dist.L1(), 2f0)

        @test Dist.evaluate(emd1, P(0, 10), P(0, 10)) == 0f0
        # U[1] = 0 meets 5 and then 3 while scanning V: only the matched pair (0, 3) counts, then (1, 5)
        @test Dist.evaluate(emd1, P(0, 1), P(5, 3)) == 7f0
        @test Dist.evaluate(emd1, P(0, 1), P(3, 5)) == 7f0
        @test Dist.evaluate(emd2, P(0, 1), P(5, 3)) ≈ 5f0  # sqrt(3² + 4²)
        # greedy, not optimal: 2 takes 1 (tied with 3, first seen), leaving 0 with 3; the optimum is 2
        @test Dist.evaluate(emd1, P(2, 0), P(1, 3)) == 4f0
        @test_throws DimensionMismatch Dist.evaluate(emd1, P(0, 1), P(0, 1, 2))

        # never below the optimal matching, and independent of the order of V (no ties in random data)
        function bestmatching(U, V, p)
            best = Inf32
            perms(a, k) = k > length(a) ? (best = min(best, sum(Dist.evaluate(Dist.L2(), U[i], V[a[i]])^p for i in eachindex(a)))) :
                for j in k:length(a)
                    a[k], a[j] = a[j], a[k]; perms(a, k + 1); a[k], a[j] = a[j], a[k]
                end
            perms(collect(1:length(U)), 1)
            best^(1f0 / p)
        end
        rng = Xoshiro(1)
        for p in (1f0, 2f0), _ in 1:20
            U = [rand(rng, Float32, 3) for _ in 1:5]; V = [rand(rng, Float32, 3) for _ in 1:5]
            d = Dist.Cloud.EMD(Dist.L2(), p)
            e = Dist.evaluate(d, U, V)
            @test e >= bestmatching(U, V, p) - 1f-5
            @test e ≈ Dist.evaluate(d, U, shuffle(rng, V))
        end
    end
end
