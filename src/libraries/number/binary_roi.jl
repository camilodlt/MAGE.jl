# Same-size binary ROI overloads. Loaded after the scalar image bundles so the
# existing registered function objects acquire these methods automatically.
module binary_roi
using ImageCore: N0f8
using ..MAGE: SImageND, IntensityPixel, BinaryPixel, SegmentPixel, scratch
using ..image2D_object_common: pixel_value, position_to_unit
import ..number_reduceFromImg as R
import ..number_locateFromImg as L
import ..number_similarityFromImg as S
const Img{Z} = SImageND{Z,P,N,C} where {P<:Union{IntensityPixel,BinaryPixel,SegmentPixel},N,C}
const Mask{Z} = SImageND{Z,P,N,C} where {P<:BinaryPixel,N,C}
const IntImg{Z} = SImageND{Z,P,N,C} where {P<:IntensityPixel,N,C}
const LocImg{Z} = SImageND{Z,P,N,C} where {P<:Union{IntensityPixel,BinaryPixel},N,C}
@inline selected(p) = p.pixel == true
function check(img, roi)
    size(img.img) == size(roi.img) || throw(DimensionMismatch("ROI must have the same size as the image"))
end

# Welford's update avoids cancellation in the sample variance.
function reduce_selected(img, roi, ::Val{K}) where {K}
    check(img, roi)
    n = 0; total = 0.0; mu = 0.0; m2 = 0.0; lo = Inf; hi = -Inf
    @inbounds for i in eachindex(img.img, roi.img)
        selected(roi.img[i]) || continue
        n += 1
        K === :length && continue
        v = pixel_value(img.img[i])
        if K === :std
            d = v - mu; mu += d / n; m2 += d * (v - mu)
        elseif K === :minimum
            lo = min(lo, v)
        elseif K === :maximum
            hi = max(hi, v)
        else
            total += v
        end
    end
    n == 0 && return 0.0
    K === :length && return Float64(n)
    K === :mean && return total / n
    K === :std && return n == 1 ? 0.0 : sqrt(max(0.0, m2 / (n - 1)))
    K === :minimum && return lo
    K === :maximum && return hi
    K === :propWhite && return total / n
    K === :propBlack && return 1.0 - total / n
    return total
end
@eval R begin
    function reduce_sum end
end
@doc """
    reduce_sum(img, [roi], args...)

Sum intensity samples in a 2D image or 3D array, optionally selected by a
same-size binary ROI. Empty selections return `0.0`.
""" R.reduce_sum
R.reduce_sum(img::IntImg, args...) = sum(pixel_value, img.img)
R.reduce_sum(img::IntImg{Z}, roi::Mask{Z}, args...) where {Z<:Tuple} = reduce_selected(img, roi, Val(:sum))
R.append_method!(R.bundle_number_reduceFromImg, R.reduce_sum, :reduce_sum;
    description="Sum of image intensities, optionally inside a same-size binary ROI.")

for k in (:mean, :std, :minimum, :maximum)
    name = Symbol(:reduce_, k)
    @eval R.$name(img::IntImg{Z}, roi::Mask{Z}, args...) where {Z<:Tuple} = reduce_selected(img, roi, Val($(QuoteNode(k))))
end
R.reduce_length(img::Img{Z}, roi::Mask{Z}, args...) where {Z<:Tuple} = reduce_selected(img, roi, Val(:length))
for k in (:propWhite, :propBlack)
    name = Symbol(:reduce_, k)
    @eval R.$name(img::SImageND{Z,P,N,C}, roi::Mask{Z}, args...) where {Z,P<:BinaryPixel,N,C} = reduce_selected(img, roi, Val($(QuoteNode(k))))
end
function R.reduce_median(img::IntImg{Z}, roi::Mask{Z}, args...) where {Z<:Tuple}
    check(img, roi)
    values = scratch(:binary_roi_median, Float64, 0)
    empty!(values)
    @inbounds for i in eachindex(img.img, roi.img)
        selected(roi.img[i]) && push!(values, pixel_value(img.img[i]))
    end
    n = length(values)
    n == 0 && return 0.0
    any(isnan, values) && return NaN
    mid = (n + 1) ÷ 2
    # Explicit in-place selection avoids the default partialsort!'s temporary
    # workspace on newer Julia versions. Only the middle ranks are ordered.
    sort!(values; alg=PartialQuickSort(mid:(mid + iseven(n))))
    return isodd(n) ? values[mid] : (values[mid] + values[mid + 1]) / 2

end
# Exact value counts; retain dictionary capacity between calls in this task.
function histogram(img, roi)
    check(img, roi)
    key = Tuple{Val{:mage_binary_roi_histogram},eltype(img.img)}
    counts = get!(task_local_storage(), key) do
        Dict{eltype(img.img),Int}()
    end::Dict{eltype(img.img),Int}
    empty!(counts)
    @inbounds for i in eachindex(img.img, roi.img)
        selected(roi.img[i]) || continue
        p = img.img[i]; counts[p] = get(counts, p, 0) + 1
    end
    return counts::Dict{eltype(img.img),Int}
end
R.reduce_nColors(img::Img{Z}, roi::Mask{Z}, args...) where {Z<:Tuple} = Float64(length(histogram(img, roi)))
for (name, count_only) in ((:reduce_histMode, false), (:reduce_histModeCount, true))
    @eval function R.$name(img::LocImg{Z}, roi::Mask{Z}, args...) where {Z<:Tuple}
        counts = histogram(img, roi)
        best = 0; value = 0.0
        for (p, n) in counts
            v = pixel_value(p)
            if n > best || (n == best && v < value)
                best = n; value = v
            end
        end
        return $count_only ? Float64(best) : value
    end
end

# Exact byte histograms avoid dictionary probes and order-statistic buffers
# for the common N0f8 representation. Counts are task-local and fully reset.
const ByteImg{Z} = SImageND{Z,IntensityPixel{N0f8},N,C} where {N,C}
function byte_histogram(img, roi)
    check(img, roi)
    counts = scratch(:binary_roi_bytes, Int, 256); fill!(counts, 0)
    n = 0
    @inbounds for i in eachindex(img.img, roi.img)
        selected(roi.img[i]) || continue
        counts[Int(reinterpret(img.img[i].pixel)) + 1] += 1
        n += 1
    end
    return counts, n
end
@inline byte_value(bin) = Float64(reinterpret(N0f8, UInt8(bin - 1)))
function R.reduce_median(img::ByteImg{Z}, roi::Mask{Z}, args...) where {Z<:Tuple}
    counts, n = byte_histogram(img, roi)
    n == 0 && return 0.0
    low = (n + 1) ÷ 2; high = (n + 2) ÷ 2
    cumulative = 0; lower = 0.0; found = false
    @inbounds for bin in 1:256
        cumulative += counts[bin]
        if !found && cumulative >= low
            lower = byte_value(bin); found = true
        end
        cumulative >= high && return (lower + byte_value(bin)) / 2
    end
    return 0.0
end
R.reduce_nColors(img::ByteImg{Z}, roi::Mask{Z}, args...) where {Z<:Tuple} = Float64(count(!iszero, first(byte_histogram(img, roi))))
for (name, count_only) in ((:reduce_histMode, false), (:reduce_histModeCount, true))
    @eval function R.$name(img::ByteImg{Z}, roi::Mask{Z}, args...) where {Z<:Tuple}
        counts, n = byte_histogram(img, roi)
        n == 0 && return 0.0
        bin = argmax(counts)
        return $count_only ? Float64(counts[bin]) : byte_value(bin)
    end
end

function overlap(a, b, roi, ::Val{K}) where {K}
    check(a, roi); check(b, roi)
    na = nb = both = n = 0
    @inbounds for i in eachindex(a.img, b.img, roi.img)
        selected(roi.img[i]) || continue
        x = S._is_fg(a.img[i], 0.5); y = S._is_fg(b.img[i], 0.5)
        na += x; nb += y; both += x & y; n += 1
    end
    K === :iou && return na + nb == both ? 1.0 : both / (na + nb - both)
    K === :dice && return na + nb == 0 ? 1.0 : 2both / (na + nb)
    K === :coverage && return na == 0 ? 1.0 : both / na
    return n == 0 ? 0.0 : (na + nb - 2both) / n
end
for k in (:iou, :dice, :coverage, :hamming)
    name = Symbol(:sim_, k)
    @eval S.$name(a::LocImg{Z}, b::LocImg{Z}, roi::Mask{Z}, args...) where {Z<:Tuple} = overlap(a, b, roi, Val($(QuoteNode(k))))
end

# Histogram comparisons use one common same-size ROI (three MAGE inputs).
function hist_similarity(a, b, roi, ::Val{K}) where {K}
    check(a, roi); check(b, roi)
    ha = scratch(:binary_roi_hist_a, Int, 32); fill!(ha, 0)
    hb = scratch(:binary_roi_hist_b, Int, 32); fill!(hb, 0)
    n = 0
    @inbounds for i in eachindex(a.img, b.img, roi.img)
        selected(roi.img[i]) || continue
        ia = S._hist_bin(a.img[i])
        ib = S._hist_bin(b.img[i])
        ha[ia] += 1; hb[ib] += 1; n += 1
    end
    n == 0 && return 0.0
    value = 0.0
    @inbounds for j in 1:32
        value += K === :intersection ? min(ha[j], hb[j]) : sqrt(Float64(ha[j]) * hb[j])
    end
    return value / n
end
for k in (:intersection, :bhattacharyya)
    name = Symbol(:sim_hist_, k)
    @eval S.$name(a::LocImg{Z}, b::LocImg{Z}, roi::Mask{Z}, args...) where {Z<:Tuple} = hist_similarity(a, b, roi, Val($(QuoteNode(k))))
end

# Coordinates are always expressed in the original image, including depth.
function locate(img, roi, axis, ::Val{K}, threshold=0.0) where {K}
    check(img, roi)
    dim = axis == 1 ? 2 : axis == 2 ? 1 : 3
    dim <= ndims(img.img) || throw(ArgumentError("z coordinates require a volume"))
    extent = size(img.img, dim)
    profile = if K === :median || K === :projpeak
        p = scratch(:binary_roi_profile, Float64, extent); fill!(p, 0.0); p
    else
        nothing
    end
    mass = firstmoment = secondmoment = 0.0
    best = K === :argmin ? Inf : -Inf; bestpos = 0
    extreme = K === :first ? typemax(Int) : 0
    @inbounds for i in CartesianIndices(img.img)
        selected(roi.img[i]) || continue
        v = pixel_value(img.img[i]); pos = i[dim]
        if K === :argmax || K === :argmin
            if bestpos == 0 || (K === :argmax ? v > best : v < best)
                best = v; bestpos = pos
            end
        elseif K === :first || K === :last
            v >= threshold || continue
            extreme = K === :first ? min(extreme, pos) : max(extreme, pos)
        else
            weight = v >= threshold ? max(v, 0.0) : 0.0
            mass += weight; firstmoment += weight * pos; secondmoment += weight * pos * pos
            if K === :median || K === :projpeak
                profile[pos] += weight
            end
        end
    end
    if K === :argmax || K === :argmin
        return bestpos == 0 ? 0.5 : position_to_unit(Float64(bestpos), extent)
    elseif K === :first || K === :last
        return extreme == 0 || extreme == typemax(Int) ? 0.5 : position_to_unit(Float64(extreme), extent)
    end
    mass == 0 && return K === :spread ? 0.0 : 0.5
    K === :com && return position_to_unit(firstmoment / mass, extent)
    K === :spread && return extent <= 1 ? 0.0 : sqrt(max(0.0, secondmoment / mass - (firstmoment / mass)^2)) / (extent - 1)
    K === :projpeak && return position_to_unit(Float64(argmax(profile)), extent)
    cumulative = 0.0
    for j in eachindex(profile)
        cumulative += profile[j]
        cumulative >= mass / 2 && return position_to_unit(Float64(j), extent)
    end
    return 0.5
end
for N in (2,3), (axis, suffix) in ((1, :x), (2, :y)), k in (:com, :spread, :median, :projpeak, :argmax, :argmin, :first, :last)
    name = Symbol(k, :_, suffix)
    t = k in (:first, :last) ? 0.5 : 0.0
    @eval L.$name(img::SImageND{Z,P,$N,C}, roi::Mask{Z}, args...) where {Z<:Tuple,P<:Union{IntensityPixel,BinaryPixel},C} = locate(img, roi, $axis, Val($(QuoteNode(k))), $t)
    if !(k in (:argmax, :argmin))
        @eval L.$name(img::SImageND{Z,P,$N,C}, roi::Mask{Z}, threshold::Number, args...) where {Z<:Tuple,P<:Union{IntensityPixel,BinaryPixel},C} = locate(img, roi, $axis, Val($(QuoteNode(k))), L._threshold(threshold))
    end
end

# ROI-local distribution locators. Summary statistics and coordinate weights
# both exclude masked-out samples; no zero-padded image is constructed.
function distribution_location(img, roi, axis, ::Val{K}, fraction=0.05) where {K}
    check(img, roi)
    dim = axis == 1 ? 2 : 1
    n = 0; total = 0.0; lo = Inf; hi = -Inf
    counts = if K === :odd || K === :rare
        buffer = scratch(:binary_roi_location_histogram, Int, 256)
        fill!(buffer, 0); buffer
    else
        nothing
    end
    @inbounds for i in eachindex(img.img, roi.img)
        selected(roi.img[i]) || continue
        p = img.img[i]
        n += 1
        if K === :contrast
            v = pixel_value(p); total += v
            lo = min(lo, v); hi = max(hi, v)
        else
            counts[L._pixel_bin(p)] += 1
        end
    end
    n == 0 && return 0.5
    # A uniform selection has no contrast, even if floating-point summation
    # would place its computed mean slightly away from the constant value.
    K === :contrast && lo == hi && return 0.5
    center = K === :contrast ? total / n : 0.0
    dominant = K === :odd ? argmax(counts) : 0
    modecenter = (dominant - 0.5) / 256
    limit = fraction * n
    mass = moment = 0.0
    @inbounds for i in CartesianIndices(img.img)
        selected(roi.img[i]) || continue
        p = img.img[i]
        weight = if K === :contrast
            abs(pixel_value(p) - center)
        elseif K === :odd
            L._pixel_bin(p) == dominant ? 0.0 : abs(pixel_value(p) - modecenter)
        else
            counts[L._pixel_bin(p)] <= limit ? 1.0 : 0.0
        end
        mass += weight
        moment += weight * i[dim]
    end
    return mass > 0.0 ? position_to_unit(moment / mass, size(img.img, dim)) : 0.5
end

function motion_location(a, b, roi, axis)
    check(a, roi); check(b, roi)
    dim = axis == 1 ? 2 : 1
    mass = moment = 0.0
    @inbounds for i in CartesianIndices(a.img)
        selected(roi.img[i]) || continue
        weight = abs(pixel_value(a.img[i]) - pixel_value(b.img[i]))
        mass += weight
        moment += weight * i[dim]
    end
    return mass > 0.0 ? position_to_unit(moment / mass, size(a.img, dim)) : 0.5
end

for N in (2,3), (axis, suffix) in ((1, :x), (2, :y))
    for kind in (:contrast, :odd, :rare)
        name = Symbol(kind, :_, suffix)
        @eval L.$name(img::SImageND{Z,P,$N,C}, roi::Mask{Z}, args...) where {Z<:Tuple,P<:Union{IntensityPixel,BinaryPixel},C} =
            distribution_location(img, roi, $axis, Val($(QuoteNode(kind))))
        if kind === :rare
            @eval L.$name(img::SImageND{Z,P,$N,C}, roi::Mask{Z}, fraction::Number, args...) where {Z<:Tuple,P<:Union{IntensityPixel,BinaryPixel},C} =
                distribution_location(img, roi, $axis, Val(:rare), L.clamp_unit(fraction, L._RARE_DEFAULT_FRACTION))
        end
    end
    name = Symbol(:motion, :_, suffix)
    @eval L.$name(a::SImageND{Z,P,$N,C}, b::SImageND{Z,Q,$N,D}, roi::Mask{Z}, args...) where {Z<:Tuple,P<:Union{IntensityPixel,BinaryPixel},Q<:Union{IntensityPixel,BinaryPixel},C,D} =
        motion_location(a, b, roi, $axis)
end

end
