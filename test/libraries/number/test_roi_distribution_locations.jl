using Test, MAGE, ImageCore, Statistics

# Independent selected-sample reference: deliberately allocate, bin and reduce
# outside the implementation's streaming / scratch-buffer paths.
function roi_location_reference(img, bits, axis, kind; fraction=0.05, other=nothing)
    indices = findall(bits)
    isempty(indices) && return 0.5
    values = [Float64(img.img[i]) for i in indices]
    bin(v) = min(floor(Int, clamp(v,0,1)*256),255)+1
    if kind === :contrast
        all(==(first(values)),values) && return 0.5
        weights = abs.(values .- mean(values))
    elseif kind in (:odd, :rare)
        counts = [count(v -> bin(v) == k, values) for k in 1:256]
        dominant = argmax(counts)
        weights = kind === :odd ? [bin(v) == dominant ? 0.0 : abs(v-(dominant-0.5)/256) for v in values] :
            [counts[bin(v)] <= fraction*length(values) ? 1.0 : 0.0 for v in values]
    else
        weights = [abs(Float64(img.img[i])-Float64(other.img[i])) for i in indices]
    end
    mass = sum(weights)
    mass > 0 || return 0.5
    dim = axis === :x ? 2 : 1
    extent = size(bits,dim)
    extent <= 1 && return 0.5
    position = sum(w*i[dim] for (w,i) in zip(weights,indices))/mass
    return clamp((position-1)/(extent-1),0,1)
end

@testset "ROI distribution and motion locations" begin
    L = MAGE.number_locateFromImg
    for Pixel in (IntensityPixel{N0f8}, IntensityPixel{N0f16}, IntensityPixel{Float32}, IntensityPixel{Float64}, BinaryPixel{Bool}), dims in ((3,5),(3,5,4))
        n = prod(dims)
        raw = reshape([mod(i*7,11)/10 for i in 1:n],dims)
        pixels = Pixel <: BinaryPixel ? Pixel.(raw .>= 0.5) : Pixel.(raw)
        img = SImageND(pixels)
        other = SImageND(Pixel <: BinaryPixel ? Pixel.(raw .< 0.5) : Pixel.(1 .- raw))
        singleton = falses(dims); singleton[end] = true
        masks = (falses(dims), trues(dims), singleton,
            reshape([i % 4 == 0 for i in 1:n],dims),
            reshape([i % 3 != 0 for i in 1:n],dims))
        for bits in masks
            roi = SImageND(BinaryPixel.(Array(bits)))
            for axis in (:x,:y), kind in (:contrast,:odd,:rare,:motion)
                fn = getfield(L,Symbol(kind,:_,axis))
                args = kind === :motion ? (img,other,roi) : (img,roi)
                expected = roi_location_reference(img,bits,axis,kind; other)
                @test @inferred(fn(args...)) ≈ expected atol=1e-12
                @test which(fn,typeof(args)).nargs == (kind === :motion ? 5 : 4)
                @test MAGE.bundle_number_locateFromImg[Symbol(kind,:_,axis)].fn(args...) ≈ expected atol=1e-12
                if !any(bits)
                    @test fn(args...) === 0.5
                elseif all(bits) && length(dims) == 2
                    whole = kind === :motion ? fn(img,other) : fn(img)
                    @test fn(args...) ≈ whole atol=1e-12
                end
                if kind === :rare
                    for fraction in (0.0,0.25,1.0)
                        @test @inferred(fn(img,roi,fraction)) ≈ roi_location_reference(img,bits,axis,:rare; fraction) atol=1e-12
                    end
                end
            end
            # Identical frames have no motion, regardless of mask content.
            @test L.motion_x(img,img,roi) === 0.5
            @test L.motion_y(img,img,roi) === 0.5
        end
        # A rare/mode call must not contaminate the task-local histogram used
        # by the following empty, full, or differently shaped selection.
        for value in (0.0,1.0,0.1)
            uniform = SImageND(Pixel <: BinaryPixel ? Pixel.(fill(value >= 0.5,dims)) : Pixel.(fill(value,dims)))
            for bits in masks, axis in (:x,:y)
                roi = SImageND(BinaryPixel.(Array(bits)))
                @test getfield(L,Symbol(:contrast_,axis))(uniform,roi) === 0.5
                @test getfield(L,Symbol(:odd_,axis))(uniform,roi) === 0.5
                @test getfield(L,Symbol(:rare_,axis))(uniform,roi) === 0.5
                @test getfield(L,Symbol(:motion_,axis))(uniform,uniform,roi) === 0.5
            end
        end
    end
end

@testset "ROI exclusion and original coordinates" begin
    L = MAGE.number_locateFromImg
    for dims in ((4,5),(4,5,3))
        raw = zeros(dims); bits = falses(dims)
        indices = length(dims) == 2 ? (CartesianIndex(2,4),CartesianIndex(4,4)) : (CartesianIndex(2,4,2),CartesianIndex(4,4,2))
        bits[indices[1]] = bits[indices[2]] = true
        raw[indices[1]] = 0.2; raw[indices[2]] = 0.8
        a = SImageND(IntensityPixel{Float64}.(raw))
        changed = copy(raw); changed[.!bits] .= 1.0
        b = SImageND(IntensityPixel{Float64}.(changed))
        roi = SImageND(BinaryPixel.(Array(bits)))
        for axis in (:x,:y), kind in (:contrast,:odd,:rare)
            fn = getfield(L,Symbol(kind,:_,axis))
            @test fn(a,roi) == fn(b,roi)
        end
        @test L.contrast_x(a,roi) ≈ 0.75
        @test L.rare_x(a,roi,1.0) ≈ 0.75
        @test L.motion_x(a,b,roi) === 0.5
        @test L.motion_y(a,b,roi) === 0.5
    end
end
