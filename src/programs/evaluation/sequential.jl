"""Reusable values and per-step timings for one task evaluating a graph."""
mutable struct PopulationSequentialWorkspace
    values::Vector{Any}
    step_times::Vector{Float64}
end

"""Allocate one workspace slot per global step."""
function PopulationSequentialWorkspace(population::PopulationSequentialProgram)
    n_steps = length(population.steps)
    return PopulationSequentialWorkspace(Vector{Any}(undef, n_steps), zeros(n_steps))
end

############################
# Population IR Interpreter
############################

"""Read one input argument or one already-evaluated global temporary."""
function _read_population_ref(
        ref::PopulationSequentialInputRef,
        args::Tuple,
        ::Vector{Any},
    )
    return args[ref.input_index]
end

"""Read a temporary computed earlier in this sample."""
function _read_population_ref(
        ref::PopulationSequentialTmpRef,
        ::Tuple,
        values::Vector{Any},
    )
    return values[ref.step_index]
end

"""Execute one global step with the same safe-call semantics as `SequentialProgram`."""
function _interpret_population_step(
        step::PopulationSequentialConstantStep,
        ::Tuple,
        ::Vector{Any},
    )
    return step.value
end

"""Resolve a call’s arguments before applying the wrapper policy."""
function _interpret_population_step(
        step::PopulationSequentialCallStep,
        args::Tuple,
        values::Vector{Any},
    )
    input_values = Any[
        _read_population_ref(input, args, values) for input in step.inputs
    ]
    return safe_call(step.fn, input_values...; return_type = step.return_type_policy)
end

"""Recover one output tuple per individual from the completed shared workspace."""
function _population_outputs(
        population::PopulationSequentialProgram,
        args::Tuple,
        values::Vector{Any},
    )
    outputs = Vector{Any}(undef, length(population))
    for individual_index in eachindex(population.individual_outputs)
        output_refs = population.individual_outputs[individual_index]
        outputs[individual_index] = Tuple(
            _read_population_ref(output_ref, args, values) for output_ref in output_refs
        )
    end
    return outputs
end

"""Check the legacy single-sample arguments and reuse caller storage when supplied."""
function _workspace(population, args, workspace)
    @assert population.has_input_layout "Cannot evaluate an empty PopulationSequentialProgram"
    @assert length(args) == length(population.input_types) "Expected $(length(population.input_types)) inputs, got $(length(args))"

    active_workspace = isnothing(workspace) ? PopulationSequentialWorkspace(population) : workspace
    @assert length(active_workspace.values) == length(population.steps) "Workspace does not match the population graph size"

    return active_workspace
end

"""Execute the graph in order, timing each shared step only when requested."""
function _run_graph!(workspace, graph, sample, timed::Bool)
    values = workspace.values
    for (id, step) in enumerate(graph.steps)
        if timed
            workspace.step_times[id] = @elapsed values[id] = _interpret_population_step(step, sample, values)
        else
            values[id] = _interpret_population_step(step, sample, values)
        end
    end
    return values
end

"""
    evaluate_population_sequential_program(population, args...; workspace=nothing)

Evaluate every merged graph step once for one sample. The returned vector is in
insertion order, and result `i` equals the output tuple of the `i`th inserted
`SequentialProgram` evaluated on `args...`.

Pass a workspace only when the caller guarantees it is not shared by concurrent
evaluations; this avoids allocating temporary-value storage per sample.
"""
function evaluate_population_sequential_program(
        population::PopulationSequentialProgram,
        args...;
        workspace::Union{Nothing, PopulationSequentialWorkspace} = nothing,
    )
    storage = _workspace(population, args, workspace)
    values = _run_graph!(storage, population, args, false)
    return _population_outputs(population, args, values)
end

"""
    evaluate_population_sequential_program_with_time(population, args...; workspace=nothing)

Each shared step is timed once physically. The function returns the normal
population outputs and one logical runtime per individual, obtained by summing
the timings of the unique shared steps used by that individual.
"""
function evaluate_population_sequential_program_with_time(
        population::PopulationSequentialProgram,
        args...;
        workspace::Union{Nothing, PopulationSequentialWorkspace} = nothing,
    )
    storage = _workspace(population, args, workspace)
    values = _run_graph!(storage, population, args, true)
    times = zeros(length(population), 1)
    _record_individual_times!(times, population, storage.step_times, 1)
    return _population_outputs(population, args, values), vec(times)
end

"""
    evaluate_population_sequential_program_on_samples(population, sample_args; measure_time=false)

Evaluate input tuples in parallel over samples. Each worker borrows one
workspace and every sample writes to an independent result slot. With timing,
the second returned value has shape `(n_individuals, n_samples)`.
"""
function evaluate_population_sequential_program_on_samples(
        population::PopulationSequentialProgram,
        sample_args::AbstractVector{<:Tuple};
        measure_time::Bool = false,
    )
    @assert population.has_input_layout "Cannot evaluate an empty PopulationSequentialProgram"

    sample_outputs = Vector{Any}(undef, length(sample_args))
    individual_times = measure_time ? zeros(length(population), length(sample_args)) : nothing

    n = length(sample_args)
    count = min(n, Threads.nthreads())
    width = max(1, cld(n, 4 * Threads.nthreads()))
    states = [_sequential_state(population) for _ in 1:count]
    _foreach_chunk!(states, n, width) do state, columns
        for column in columns
            args = sample_args[column]
            workspace = _workspace(state.graph, args, state.workspace)
            values = _run_graph!(workspace, state.graph, args, measure_time)
            sample_outputs[column] = _population_outputs(state.graph, args, values)
            _record_individual_times!(individual_times, population, workspace.step_times, column)
        end
    end
    return measure_time ? (sample_outputs, individual_times) : sample_outputs
end

# Preserve callable graphs as a single-sample convenience.
function (population::PopulationSequentialProgram)(args...)
    return evaluate_population_sequential_program(population, args...)
end

"""A read-only graph paired with one task's temporary slots."""
struct SequentialState
    graph::PopulationSequentialProgram
    workspace::PopulationSequentialWorkspace
end

"""Read output references directly into their destination matrices."""
function _evaluate_samples!(state::SequentialState, samples, outputs, steps, times)
    graph, workspace = state.graph, state.workspace
    for (column, sample) in enumerate(samples)
        values = _run_graph!(workspace, graph, sample, times !== nothing)
        if steps !== nothing
            for (id, value) in enumerate(values)
                _record_step_value!(steps, id, column, value)
            end
        end
        if outputs !== nothing
            for (i, refs) in enumerate(graph.individual_outputs), (k, ref) in enumerate(refs)
                outputs[k][i, column] = _owned(_read_population_ref(ref, sample, values))
            end
        end
        _record_individual_times!(times, graph, workspace.step_times, column)
    end
    return nothing
end

"""Isolate mutable wrapper caches when present. Ordinary graphs stay shared."""
function _sequential_state(graph)
    cached = any(step -> step isa PopulationSequentialCallStep && step.fn.cache !== nothing, graph.steps)
    private = cached ? deepcopy(graph) : graph
    return SequentialState(private, PopulationSequentialWorkspace(private))
end
