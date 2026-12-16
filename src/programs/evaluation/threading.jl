"""Queue contiguous ranges and lend each worker exclusive state until it finishes."""
function _foreach_chunk!(run, states, n, width)
    n == 0 && return
    chunks = Channel{UnitRange{Int}}(cld(n, width))
    for start in 1:width:n
        put!(chunks, start:min(n, start + width - 1))
    end
    close(chunks)  # Iteration stops as soon as the last range is claimed.

    available = Channel{eltype(states)}(length(states))
    foreach(state -> put!(available, state), states)
    @sync for _ in eachindex(states)
        Threads.@spawn begin
            state = take!(available)
            try
                for columns in chunks
                    run(state, columns)
                end
            finally
                put!(available, state)
            end
        end
    end
end

# Only tiled engines require aligned boundaries.
_tile_size(state) = 1
# One chunk can contain multiple complete tiles.
_tile_size(state::TiledEvaluator) = state.batch_size
# Every individual uses the same run types and batch size.
_tile_size(states::Vector) = _tile_size(first(states))

# Disabled recorders pass through unchanged.
_columns(::Nothing, columns) = nothing
# Views keep writes in the caller's storage with local, one-based indices.
_columns(matrix::AbstractMatrix, columns) = view(matrix, :, columns)
# Apply the same column interval at every output position.
_columns(outputs::Tuple, columns) = map(matrix -> _columns(matrix, columns), outputs)
# Share the read-only row map and shift writes to the chunk's first column.
_columns(recorder::StepRecorder, columns) = StepRecorder(recorder.rows, first(columns) - 1)
# Independent graphs and interpreter individuals each have local step ids.
_columns(recorders::Vector, columns) = [_columns(recorder, columns) for recorder in recorders]

"""Rebuild only task-owned execution state, sharing immutable graph data."""
_new_worker(prepared, state) = _graph_state(
    prepared.evaluator, state.graph, prepared.architecture,
    _ensure_methods_table_synced!(prepared.library),
)
# The reference state contains mutable genome nodes and input slots.
_new_worker(prepared, ::InterpreterState) =
    _interpreter_state(prepared.programs, prepared.architecture, prepared.library)
# Each graph needs its own slots, including in independent mode.
_new_worker(prepared, states::Vector) = [_new_worker(prepared, state) for state in states]

"""Grow the worker pool on demand and retain it across calls for this generation."""
function _workers!(prepared, count)
    while length(prepared.workers) < count
        push!(prepared.workers, _new_worker(prepared, prepared.state))
    end
    return view(prepared.workers, 1:count)
end

"""
    evaluate_population_threaded!(outputs, prepared, samples; tasks=Threads.nthreads(), kwargs...)

Evaluate disjoint sample columns with a shared queue. The first call allocates
extra worker states as needed. The same recorders and checks are available as
in `evaluate_population!`. Do not use the prepared generation concurrently.
"""
function evaluate_population_threaded!(outputs, prepared::PreparedPopulation,
        samples::AbstractVector{<:Tuple}; tasks::Int = Threads.nthreads(),
        step_values = nothing, individual_times = nothing, check::Bool = false)
    tasks > 0 || throw(ArgumentError("tasks must be positive"))
    target = _validate_call(outputs, prepared, samples, individual_times)
    n = length(samples)
    recorder = _prepare_steps!(step_values, prepared, n)
    tile = _tile_size(prepared.state)
    # BitMatrix packs neighbouring columns into machine words. Assign complete
    # groups of 64 columns so two workers never update bits in the same word.
    if target isa Tuple && any(matrix -> matrix isa BitMatrix, target)
        tile = lcm(tile, 64)
    end
    width = max(1, cld(n, 4 * tasks * tile)) * tile
    workers = _workers!(prepared, min(tasks, cld(n, width)))
    _foreach_chunk!(workers, n, width) do state, columns
        _evaluate_samples!(state, view(samples, columns), _columns(target, columns),
            _columns(recorder, columns), _columns(individual_times, columns))
    end
    check && _check_reference(outputs, prepared, samples)
    return outputs
end
