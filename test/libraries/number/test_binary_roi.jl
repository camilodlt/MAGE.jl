using Test, MAGE, ImageCore, Statistics
@testset "Same-size binary ROIs" begin
    R = MAGE.number_reduceFromImg
    L = MAGE.number_locateFromImg
    S = MAGE.number_similarityFromImg
    for dims in ((3, 4), (3, 4, 2))
        values = reshape(collect(range(0.0, 1.0; length=prod(dims))), dims)
        bits = reshape([isodd(i) for i in 1:prod(dims)], dims)
        img = SImageND(IntensityPixel{Float64}.(values))
        roi = SImageND(BinaryPixel.(bits))
        emptyroi = SImageND(BinaryPixel.(falses(dims)))
        fullroi = SImageND(BinaryPixel.(trues(dims)))
        selected = values[bits]
        for (fn, expected) in ((R.reduce_sum, sum(selected)), (R.reduce_mean, mean(selected)), (R.reduce_median, median(selected)),
                (R.reduce_std, std(selected)), (R.reduce_minimum, minimum(selected)),
                (R.reduce_maximum, maximum(selected)), (R.reduce_length, length(selected)),
                (R.reduce_nColors, length(unique(selected))))
            @test fn(img, roi) ≈ expected
            @test fn(img, emptyroi) == 0.0
        end
        @test R.reduce_histModeCount(img, roi) == 1.0
        @test R.reduce_histMode(img, roi) == minimum(selected)
        binary = SImageND(BinaryPixel.(values .>= 0.5))
        @test R.reduce_propWhite(binary, roi) ≈ mean(values[bits] .>= 0.5)
        @test R.reduce_propBlack(binary, roi) ≈ mean(values[bits] .< 0.5)
        for fn in (S.sim_iou, S.sim_dice, S.sim_coverage)
            @test fn(img, img, roi) == 1.0
            @test fn(img, img, emptyroi) == 1.0
        end
        @test S.sim_hamming(img, img, roi) == 0.0
        opposite = SImageND(BinaryPixel.(values .< 0.5))
        @test S.sim_hamming(binary, opposite, roi) == 1.0
        for fn in (S.sim_hist_intersection, S.sim_hist_bhattacharyya)
            @test fn(img, img, roi) ≈ 1.0
            @test fn(img, img, emptyroi) == 0.0
        end
        @test MAGE.bundle_number_reduceFromImg[:reduce_mean].fn(img, roi) ≈ mean(selected)
        @test which(R.reduce_mean, Tuple{typeof(img),typeof(roi)}).nargs == 4
        @test which(S.sim_iou, Tuple{typeof(img),typeof(img),typeof(roi)}).nargs == 5
        for fn in (S.sim_mse, S.sim_mae)
            @test fn(img, img, roi) == 0.0
        end
        for suffix in (:x, :y), stem in (:com, :spread, :median, :projpeak, :argmax, :argmin, :first, :last)
            fn = getfield(L, Symbol(stem, :_, suffix))
            @test fn(img, emptyroi) == (stem == :spread ? 0.0 : 0.5)
            @test 0.0 <= fn(img, roi) <= 1.0
            if length(dims) == 2
                @test fn(img, fullroi) ≈ fn(img)
            end
        end
        # Exclusion must differ from zero padding, especially for extrema.
        @test R.reduce_minimum(img, SImageND(BinaryPixel.(values .> 0))) > 0
    end
end

@testset "ROI dispatch, storage types and selected coordinates" begin
    R = MAGE.number_reduceFromImg; L = MAGE.number_locateFromImg
    for T in (N0f8, N0f16, Float32, Float64), dims in ((4,5), (4,5,3))
        values = reshape(collect(range(0.1, 0.9; length=prod(dims))), dims)
        img = SImageND(IntensityPixel{T}.(values))
        bits = falses(dims)
        bits[CartesianIndex(length(dims) == 2 ? (3,4) : (3,4,2))] = true
        roi = SImageND(BinaryPixel.(Array(bits)))
        expected = Float64(img.img[findfirst(bits)])
        @test @inferred(R.reduce_mean(img,roi)) == expected
        @test @inferred(R.reduce_std(img,roi)) == 0.0
        @test R.reduce_median(img,roi) == expected
        @test @inferred(L.argmax_x(img,roi)) == 0.75
        @test L.argmin_y(img,roi) ≈ 2/3
        @test L.com_x(img,roi) ≈ 0.75
        @test L.com_y(img,roi) ≈ 2/3
        @test L.first_x(img,roi,0.0) == 0.75
        @test L.last_y(img,roi,1.0) == 0.5
        @test which(L.com_x, Tuple{typeof(img),typeof(roi),Float64}).nargs == 5
    end
end

@testset "Masked comparison denominators" begin
    S = MAGE.number_similarityFromImg
    for dims in ((2,2), (2,1,2))
        a = SImageND(BinaryPixel.(reshape([true,true,false,true],dims)))
        b = SImageND(BinaryPixel.(reshape([true,false,true,false],dims)))
        roi = SImageND(BinaryPixel.(reshape([true,true,true,false],dims)))
        @test S.sim_iou(a,b,roi) ≈ 1/3
        @test S.sim_dice(a,b,roi) == 0.5
        @test S.sim_coverage(a,b,roi) == 0.5
        @test S.sim_hamming(a,b,roi) ≈ 2/3
    end
end

@testset "Exact byte histogram statistics" begin
    R = MAGE.number_reduceFromImg
    for n in (1,2,7,32,256), dims in ((n,1), (n,1,2))
        values = reshape([mod(i * 17, 256) / 255 for i in 1:prod(dims)], dims)
        img = SImageND(IntensityPixel{N0f8}.(values))
        bits = reshape([isodd(i) || i % 3 == 0 for i in 1:prod(dims)], dims)
        roi = SImageND(BinaryPixel.(bits))
        chosen = Float64.(img.img[bits])
        counts = [count(==(v), chosen) for v in unique(chosen)]
        @test @inferred(R.reduce_median(img,roi)) ≈ median(chosen)
        @test @inferred(R.reduce_nColors(img,roi)) == length(unique(chosen))
        @test @inferred(R.reduce_histModeCount(img,roi)) == maximum(counts)
        best = minimum(v for v in unique(chosen) if count(==(v),chosen) == maximum(counts))
        @test @inferred(R.reduce_histMode(img,roi)) == best
    end
end
