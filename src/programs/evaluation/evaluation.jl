"""Choice of execution strategy for a decoded population."""
abstract type PopulationEvaluator end

"""Default strategy. Prove types once and select the engine from the run's types."""
Base.@kwdef struct CompiledEvaluator <: PopulationEvaluator
    engine::Symbol = :auto
    batch_size::Int = 128
end

"""Tiled symbolic regression with exactly one Float64 output."""
Base.@kwdef struct SREvaluator <: PopulationEvaluator
    batch_size::Int = 128
end

"""Evaluate a graph through its wrappers without requiring type proofs."""
struct SequentialEvaluator <: PopulationEvaluator end

"""A prepared generation owns mutable execution state. Use it from one task at a time."""
struct PreparedPopulation{E,S}
    evaluator::E
    programs::PopulationPrograms
    architecture::modelArchitecture
    library::MetaLibrary
    sequences::Vector{SequentialProgram}
    sample_type::Type
    output_types::Vector{Type}
    state::S
    workers::Vector{S}
end

"""Prepare the default typed evaluator for one generation."""
prepare_population(programs::PopulationPrograms, arch, ml; kwargs...) =
    prepare_population(CompiledEvaluator(), programs, arch, ml; kwargs...)

"""
    prepare_population([evaluator,] programs, architecture, library; merge=true)

Prepare a decoded population once. The default `CompiledEvaluator()` proves every
step's type. Set `merge=false` to build one graph per individual. The reference
interpreter ignores this option and works on its own copy of the programs.
Keep the source programs unchanged while the prepared generation is in use.
"""
function prepare_population(evaluator::PopulationEvaluator, programs::PopulationPrograms,
        arch::modelArchitecture, ml::MetaLibrary; merge::Bool = true)
    length(programs) > 0 || throw(ArgumentError("empty population"))
    types = _population_types(programs, arch)
    sequences = SequentialProgram[]
    if evaluator isa InterpreterEvaluator
        state = _interpreter_state(programs, arch, ml)
    else
        sequences = [compile_program(ind, arch, ml) for ind in programs]
        if merge
            state = _graph_state(evaluator, PopulationSequentialProgram(sequences), arch)
        else
            state = [_graph_state(evaluator, PopulationSequentialProgram(seq), arch) for seq in sequences]
        end
    end
    sample_type = Tuple{arch.inputs_types...}
    return PreparedPopulation(evaluator, programs, arch, ml, sequences, sample_type, types, state, [state])
end

"""Read output types directly from the decoded nodes, including for the interpreter."""
function _population_types(programs, arch)
    types = Type[sequential_node_type(p.program[end].calling_node, arch) for p in programs[1]]
    for individual in programs
        length(individual) == length(types) || throw(DimensionMismatch("different output counts"))
        for (k, program) in enumerate(individual)
            node = program.program[end].calling_node
            sequential_node_type(node, arch) === types[k] || throw(ArgumentError("different types at output $k"))
        end
    end
    return types
end

"""Include inactive chromosome types so engine choice stays stable across generations."""
function _graph_state(strategy::CompiledEvaluator, graph, arch)
    pool = BufferPool([arch.inputs_types; arch.chromosomes_types])
    return TypedEvaluator(graph, pool; engine = strategy.engine, batch_size = strategy.batch_size)
end

"""Reject incompatible output layouts before entering the single-matrix kernel."""
function _graph_state(strategy::SREvaluator, graph, arch)
    _output_types(graph) == [Float64] || throw(ArgumentError("SR requires one Float64 output"))
    all(isbitstype, _value_types(graph)) || throw(ArgumentError("SR requires scalar values"))
    # The SR writer indexes tile storage directly. Validate this invariant before @inbounds.
    all(refs -> only(refs) isa PopulationSequentialTmpRef, graph.individual_outputs) ||
        throw(ArgumentError("SR requires a computed output"))
    return TypedEvaluator(graph; engine = :tiled, batch_size = strategy.batch_size)
end

"""Allocate untyped temporary storage for one task."""
_graph_state(::SequentialEvaluator, graph, arch) = _sequential_state(graph)

"""
    evaluate_population!(outputs, prepared, samples; step_values=nothing, individual_times=nothing, check=false)

Write one matrix per output, indexed by individual and sample. Pass a matrix
directly for a single output or `nothing` for steps alone. Samples are tuples.
Set `check=true` to compare against the original decoded interpreter.
"""
function evaluate_population!(outputs, prepared::PreparedPopulation, samples::AbstractVector{<:Tuple};
        step_values = nothing, individual_times = nothing, check::Bool = false)
    target = _validate_call(outputs, prepared, samples, individual_times)
    recorder = _prepare_steps!(step_values, prepared, length(samples))
    _evaluate_samples!(prepared.state, samples, target, recorder, individual_times)
    check && _check_reference(outputs, prepared, samples)
    return outputs
end

"""Allocate the prediction matrix for a single Float64 output."""
function evaluate_population(prepared::PreparedPopulation, samples; kwargs...)
    outputs = Matrix{Float64}(undef, length(prepared.programs), length(samples))
    return evaluate_population!(outputs, prepared, samples; kwargs...)
end

# Normalize the single-output convenience form once, outside the engine.
_output_tuple(matrix::AbstractMatrix) = (matrix,)
# Preserve a tuple of output matrices or a disabled recorder.
_output_tuple(outputs) = outputs

"""Validate all shapes once before any unchecked stores or task scheduling."""
function _validate_call(outputs, prepared, samples, times)
    Base.require_one_based_indexing(samples)
    # A concrete tuple element type proves the layout for the entire batch.
    if eltype(samples) !== prepared.sample_type || !isconcretetype(eltype(samples))
        _check_sample_types(prepared.architecture.inputs_types, samples)
    end
    shape = (length(prepared.programs), length(samples))
    if times !== nothing
        Base.require_one_based_indexing(times)
        size(times) == shape || throw(DimensionMismatch("individual_times must have size $shape"))
    end
    outputs === nothing && return nothing
    if prepared.evaluator isa SREvaluator
        matrix = outputs isa Tuple ? only(outputs) : outputs
        Base.require_one_based_indexing(matrix)
        size(matrix) == shape || throw(DimensionMismatch("SR output must have size $shape"))
        eltype(matrix) === Float64 || throw(ArgumentError("SR requires a Float64 matrix"))
        return matrix
    end
    matrices = _output_tuple(outputs)
    _check_matrices(matrices, prepared.output_types, shape)
    return matrices
end

"""Restrict a recorder to one individual's row without copying the data."""
_individual_row(matrix::AbstractMatrix, i) = view(matrix, i:i, :)
# Every output position uses the same individual index.
_individual_row(outputs::Tuple, i) = map(matrix -> _individual_row(matrix, i), outputs)
# Disabled recorders need no views.
_individual_row(::Nothing, i) = nothing

"""Run each independent graph with its own local row and step numbering."""
function _evaluate_samples!(states::Vector, samples, outputs, steps, times)
    for (i, state) in enumerate(states)
        recorder = steps === nothing ? nothing : steps[i]
        _evaluate_samples!(state, samples, _individual_row(outputs, i), recorder, _individual_row(times, i))
    end
    return nothing
end
