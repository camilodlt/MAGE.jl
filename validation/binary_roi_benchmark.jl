# Run only on an idle machine. Compares streaming ROI implementations with
# explicit selected-value references; reports time and warmed allocations.
using MAGE, ImageCore, Random, Statistics, BenchmarkTools
const R = MAGE.number_reduceFromImg
const L = MAGE.number_locateFromImg
const S = MAGE.number_similarityFromImg
rng = MersenneTwister(41)
for dims in ((256,256), (64,64,32)), density in (0.01, 0.5, 1.0)
    img = SImageND(IntensityPixel{N0f8}.(rand(rng, dims...)))
    other = SImageND(IntensityPixel{N0f8}.(rand(rng, dims...)))
    roi = SImageND(BinaryPixel.(rand(rng, dims...) .< density))
    bits = map(p -> p.pixel, roi.img)
    baseline(a, r) = mean(Float64.(a.img[map(p -> p.pixel, r.img)]))
    @assert R.reduce_mean(img, roi) ≈ mean(Float64.(img.img[bits]))
    println("size=", dims, " density=", density)
    flush(stdout)
    for (label, fn, args) in (("copy mean", baseline, (img,roi)),
            ("ROI mean", R.reduce_mean, (img,roi)),
            ("ROI std", R.reduce_std, (img,roi)),
            ("ROI median", R.reduce_median, (img,roi)),
            ("ROI mode", R.reduce_histMode, (img,roi)),
            ("ROI centroid", L.com_x, (img,roi)),
            ("ROI IoU", S.sim_iou, (img,other,roi)))
        fn(args...)
        trial = @benchmark $fn($args...) samples=100 seconds=1
        println(label, ": ", median(trial).time / 1000, " μs, ",
            trial.memory, " bytes, ", trial.allocs, " allocations")
    end
end
