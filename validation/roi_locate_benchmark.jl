# Reserve logical CPU 1, then run:
# taskset -c 1 env JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia --project validation/roi_locate_benchmark.jl
using MAGE, ImageCore, Random, Statistics, BenchmarkTools
const ROI_L = MAGE.number_locateFromImg
const location_sink = Ref(0.0)
rng = MersenneTwister(2026)
println("Julia threads=", Threads.nthreads(), "; logical CPU=", ccall(:sched_getcpu,Cint,()))
for dims in ((256,256),(64,64,32))
    img = SImageND(IntensityPixel{N0f8}.(rand(rng,dims...)))
    other = SImageND(IntensityPixel{N0f8}.(rand(rng,dims...)))
    for (label, bits) in (("black",falses(dims)),("white",trues(dims)),("mixed",rand(rng,dims...) .< 0.5))
        roi = SImageND(BinaryPixel.(Array(bits)))
        println("size=",dims," mask=",label); flush(stdout)
        for name in (:contrast_x,:contrast_y,:odd_x,:odd_y,:rare_x,:rare_y,:motion_x,:motion_y)
            fn = getfield(ROI_L,name)
            args = name in (:motion_x,:motion_y) ? (img,other,roi) : (img,roi)
            fn(args...)
            trial = @benchmark location_sink[] = $fn($args...) samples=100 seconds=1 evals=1
            @assert trial.memory == 0 && trial.allocs == 0
            println(name,": ",median(trial).time/1000," μs, ",trial.memory," bytes, ",trial.allocs," allocations")
        end
        flush(stdout)
    end
end
