using MAGE, Test

@testset "Private reference state" begin
    genome, arch, ml, inputs, _ = _deterministic_program()
    decoded = MAGE.decode_with_output_nodes(genome, ml, arch, inputs)
    programs = MAGE.PopulationPrograms([decoded])
    state = MAGE._interpreter_state(programs, arch, ml)
    @test state.programs[1][1] !== decoded[1]
    @test MAGE._reference_sample!(state, (3, 12), nothing, 1) == [[5]]
    times = zeros(1, 1)
    @test MAGE._reference_sample!(state, (2, 2), times, 1) == [[2]]
    @test times[1] >= 0
    @test all(isnothing, _program_calling_node_values(state.programs[1]))
end

"""A deterministic image primitive with the same result with and without a buffer."""
function evaluation_image(x; out = nothing)
    out === nothing && return deepcopy(x)
    out.img .= x.img
    return out
end

"""Make two individuals with shared wrappers and distinct genome nodes."""
function evaluation_fixture(; image = false, mixed = false, transform = identity)
    T = image ? I16 : Float64
    types = mixed ? Type[T, Int] : Type[T]
    indices = collect(eachindex(types))
    arch = modelArchitecture([T], [1], types, types, indices)
    ml = _modular_function_program_fixture().ml
    fallback = image ? (() -> intensity(0.0, 16)::I16) : (() -> 0.0)
    fn = FunctionWrapper(image ? evaluation_image : transform, :transform, nothing, fallback)
    count = FunctionWrapper(x -> 7, :count, nothing, () -> 0)
    individuals = MAGE.IndividualPrograms[]
    for _ in 1:2
        inputs = MAGE.SharedInput([MAGE.InputNode(nothing, 1, 1, 1)])
        promise = OperationInput(InputPromise(1), 1, T)
        a = MAGE.CGPNode(nothing, 2, 1, 1)
        b = MAGE.CGPNode(nothing, 3, 2, 1)
        out = MAGE.OutputNode(nothing, 4, 3, 1)
        ops = [Operation(fn, a, [promise]), Operation(fn, b, [promise]),
               Operation(fn, out, [OperationInput(b, 1, T)])]
        programs = [Program(ops, inputs)]
        if mixed
            other = MAGE.OutputNode(nothing, 5, 4, 2)
            push!(programs, Program([Operation(count, other, [promise])], inputs))
        end
        push!(individuals, MAGE.IndividualPrograms(programs))
    end
    return MAGE.PopulationPrograms(individuals), arch, ml
end

"""Check allocations inside a specialized function, excluding Julia's global scope."""
sr_bytes(outputs, prepared, samples) = @allocated evaluate_population!(outputs, prepared, samples)

@testset "Population interface and step addresses" begin
    samples = [(-0.0,), (NaN,), (Inf,), (3.0,), (-2.0,)]
    args = evaluation_fixture()
    default = prepare_population(args...)
    @test default.state isa MAGE.TiledEvaluator
    for engine in (CompiledEvaluator(), CompiledEvaluator(engine = :per_sample),
                   SequentialEvaluator(), InterpreterEvaluator(), SREvaluator(batch_size = 2)), merge in (true, false)
        prepared = prepare_population(engine, args...; merge)
        @test check(prepared, samples)
        predicted = evaluate_population(prepared, samples)
        @test all(predicted[i,j] === samples[j][1] for i in 1:2, j in eachindex(samples))
        times = fill(-1.0, size(predicted))
        trace = StepValues(StepSelection(steps = [(2, 2)]))
        evaluate_population!(predicted, prepared, samples; step_values = trace, individual_times = times, check = true)
        @test all(>=(0), times)
        id = only(trace.ids[Float64])
        @test (2, 2) in trace.origins[id]
        @test original_node(prepared, 2, 2) === args[1][2][1][2].calling_node
        @test all(trace.values[Float64][1,j] === samples[j][1] for j in eachindex(samples))
        if merge && !(engine isa InterpreterEvaluator)
            @test trace.origins[id] == [(1, 1), (1, 2), (2, 1), (2, 2)]
        end
        selected = StepValues(StepSelection(steps = [1]))
        evaluate_population!(nothing, prepared, samples; step_values = selected)
        @test selected.ids[Float64] == [1]
    end
    sr = prepare_population(SREvaluator(), args...)
    outputs = evaluate_population(sr, samples)
    sr_bytes(outputs, sr, samples)
    @test sr_bytes(outputs, sr, samples) == 0
    outputs[1,1] = 0.0
    @test_throws AssertionError MAGE._check_reference(outputs, sr, samples)
end

@testset "Images, mixed types and selected rows" begin
    samples = mixed_samples()
    for mixed in (true, false)
        args = evaluation_fixture(; image = true, mixed)
        @test_throws ArgumentError prepare_population(SREvaluator(), args...)
        for engine in (CompiledEvaluator(), SequentialEvaluator(), InterpreterEvaluator()), merge in (true, false)
            prepared = prepare_population(engine, args...; merge)
            @test check(prepared, samples)
            trace = StepValues()
            images = Matrix{I16}(undef, 2, length(samples))
            outputs = mixed ? (images, zeros(Int, size(images))) : (images,)
            evaluate_population!(outputs, prepared, samples; step_values = trace, check = true)
            @test MAGE._identical(images[1,1], samples[1][1])
            @test images[1,1].img !== trace.values[I16][1,1].img
            @test MAGE._identical(trace.values[I16][1,1], samples[1][1])
            if mixed
                @test all(==(7), outputs[2])
                for selection in (StepSelection(types = [Int]), StepSelection(chromosomes = [2]))
                    selected = StepValues(selection)
                    evaluate_population!(nothing, prepared, samples; step_values = selected)
                    @test only(keys(selected.values)) === Int
                    @test all(==(7), selected.values[Int])
                end
            end
        end
    end
end

"""Yield inside a primitive while the worker has live intermediate state."""
function yielding_identity(x::Float64)
    yield()
    return x
end

@testset "Task-owned workers, uneven chunks and final partial tiles" begin
    args = evaluation_fixture(transform = yielding_identity)
    samples = repeat([(-0.0,), (NaN,), (3.0,), (7.0,), (-3.0,)], 11)
    for engine in (CompiledEvaluator(batch_size = 4), SREvaluator(batch_size = 4),
                   SequentialEvaluator(), InterpreterEvaluator()), merge in (true, false)
        prepared = prepare_population(engine, args...; merge)
        baseline = StepValues()
        expected = evaluate_population(prepared, samples; step_values = baseline)
        for tasks in (1, 7)
            actual = similar(expected)
            times = fill(-1.0, size(actual))
            trace = StepValues()
            # Nest scheduling under another task. A static thread loop cannot do this.
            job = Threads.@spawn evaluate_population_threaded!(actual, prepared, samples;
                tasks, step_values = trace, individual_times = times, check = true)
            @test fetch(job) === actual
            @test all((===).(actual, expected))
            @test all((===).(trace.values[Float64], baseline.values[Float64]))
            @test all(>=(0), times)
        end
        @test size(evaluate_population_threaded!(zeros(2, 0), prepared, empty(samples))) == (2, 0)
    end
    tracker = IndividualLossTrackerMT(2, 11)
    batch = [([Float64(i)], 1.0) for i in 1:11]
    MAGE._evaluate_losses!(tracker, batch, 3, args..., EndpointBatchAbsDifference)
    @test tracker.store == repeat(reshape(0:10, 1, :), 2, 1)
end

@testset "Threaded images and multiple output types" begin
    args = evaluation_fixture(image = true, mixed = true)
    samples = repeat(mixed_samples(), 5)
    for engine in (CompiledEvaluator(), SequentialEvaluator(), InterpreterEvaluator()), merge in (true, false)
        prepared = prepare_population(engine, args...; merge)
        trace = StepValues()
        outputs = (Matrix{I16}(undef, 2, length(samples)), zeros(Int, 2, length(samples)))
        evaluate_population_threaded!(outputs, prepared, samples; tasks = 5, step_values = trace, check = true)
        @test all(MAGE._identical(trace.values[I16][1,j], samples[j][1]) for j in eachindex(samples))
        @test all(==(7), outputs[2])
    end
end

"""Deliberately disagree with the allocating implementation for a check failure."""
function broken_image_copy(x; out = nothing)
    out === nothing && return deepcopy(x)
    fill!(out.img, first(intensity(0.0, 16).img))
    return out
end

@testset "Public check catches a broken buffer implementation" begin
    programs, arch, ml = evaluation_fixture(image = true)
    programs[1][1][1].fn.fn = broken_image_copy
    prepared = prepare_population(programs, arch, ml)
    @test_throws AssertionError check(prepared, mixed_samples())
end

@testset "Constant addresses agree with the decoded interpreter" begin
    fixture = _modular_function_program_fixture()
    programs = MAGE.PopulationPrograms([MAGE.IndividualPrograms([fixture.full_program])])
    for engine in (SequentialEvaluator(), InterpreterEvaluator(), CompiledEvaluator())
        prepared = prepare_population(engine, programs, fixture.cfg_model, fixture.ml)
        trace = StepValues(StepSelection(steps = [(1, 4)]))
        evaluate_population!(zeros(Int, 1, 2), prepared, [(1234, 10), (10, 1234)];
            step_values = trace, check = true)
        @test trace.values[Int] == [5 5]
        @test original_node(prepared, 1, 4) isa MAGE.ConstantNode
    end
end

@testset "Mixed scalar output positions preserve their types" begin
    args = evaluation_fixture(mixed = true)
    samples = [(-0.0,), (NaN,), (1.25,)]
    for engine in (CompiledEvaluator(), SequentialEvaluator(), InterpreterEvaluator())
        prepared = prepare_population(engine, args...)
        outputs = (zeros(2, 3), zeros(Int, 2, 3))
        evaluate_population_threaded!(outputs, prepared, samples; tasks = 3, check = true)
        @test all(outputs[1][i,j] === samples[j][1] for i in 1:2, j in 1:3)
        @test all(==(7), outputs[2])
    end
end
