# Run with Julia 1.11 in the MAGE environment, e.g.
# julia --project=. -t1 validation/evaluators_benchmark.jl
using MAGE, Random, Statistics, Printf

"""Decode one seeded SR population. All engines receive the same objects and samples."""
function sr_workload(n = 64, rows = 750)
    Random.seed!(17)
    arch = modelArchitecture([Float64, Float64], [1, 1], [Float64], [Float64], [1])
    library = MetaLibrary([Library(MAGE.get_scalar_sr_bundles())])
    individuals = MAGE.IndividualPrograms[]
    for _ in 1:n
        inputs, genome = make_evolvable_utgenome(arch, library, nodeConfig(32, 1, 2, 2))
        initialize_genome!(genome)
        correct_all_nodes!(genome, arch, library, inputs)
        push!(individuals, MAGE.decode_with_output_nodes(genome, library, arch, inputs))
    end
    samples = [(randn(), randn()) for _ in 1:rows]
    return (MAGE.PopulationPrograms(individuals), arch, library), samples
end

"""Measure a warmed call, with all setup and explicit garbage collection outside the timer."""
function median_ms(run, repetitions = 5)
    run()
    GC.gc()
    return 1000 * median([@elapsed run() for _ in 1:repetitions])
end

"""Time preparation separately from repeated prediction into an existing matrix."""
function benchmark_engine(name, engine, merge, args, samples)
    build = () -> prepare_population(engine, args...; merge)
    prepared = build()
    check(prepared, samples)
    output = zeros(length(args[1]), length(samples))
    prepare_ms = median_ms(build)
    evaluate_ms = median_ms(() -> evaluate_population!(output, prepared, samples))
    @printf("%-26s %12.4f %14.4f\n", name, prepare_ms, evaluate_ms)
end

"""Compare the SR matrix path with the legacy tuple path on exactly the same tiled plan."""
function sr_microbenchmark(prepared, samples)
    evaluator = prepared.state
    graph = evaluator.graph
    sr = zeros(length(graph), length(samples))
    tiled = similar(sr)
    legacy_call = () -> evaluate_population_into!(tiled, graph, samples; evaluator)
    sr_call = () -> evaluate_population!(sr, prepared, samples)
    legacy_call()
    sr_call()
    @assert all((===).(sr, tiled))
    # Alternate the order to reduce drift between the two short measurements.
    legacy_times, sr_times = Float64[], Float64[]
    for i in 1:51
        isodd(i) && push!(legacy_times, @elapsed legacy_call())
        push!(sr_times, @elapsed sr_call())
        iseven(i) && push!(legacy_times, @elapsed legacy_call())
    end
    legacy_ms, sr_ms = 1000 .* median.((legacy_times, sr_times))
    @printf("Paired medians (ms)  legacy tiled %.4f  SR %.4f  tiled/SR %.3f\n", legacy_ms, sr_ms, legacy_ms / sr_ms)
    println("Allocated bytes per call  legacy tiled ", @allocated(legacy_call()), "  SR ", @allocated(sr_call()))
end

"""Report single-task engine costs without mixing validation or compilation into prediction."""
function main()
    args, samples = sr_workload()
    println(length(args[1]), " individuals × ", length(samples), " samples")
    @printf("%-26s %12s %14s\n", "Strategy", "Prepare ms", "Evaluate ms")
    for (name, engine, merge) in (
            ("Typed auto", CompiledEvaluator(), true),
            ("Typed per sample", CompiledEvaluator(engine = :per_sample), true),
            ("Typed individual", CompiledEvaluator(), false),
            ("SR", SREvaluator(), true),
            ("Generic merged", SequentialEvaluator(), true),
            ("Generic individual", SequentialEvaluator(), false),
            ("Reference", InterpreterEvaluator(), true))
        benchmark_engine(name, engine, merge, args, samples)
    end
    sr_microbenchmark(prepare_population(SREvaluator(), args...), samples)
end

main()
