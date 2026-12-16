"""Select the union of all requested types, chromosome rows and global or local addresses."""
Base.@kwdef struct StepSelection
    all::Bool = false
    types = nothing
    chromosomes = nothing
    steps = nothing
end

"""
    StepValues(selection = StepSelection(all=true))

After evaluation, `values[T][row, sample]` stores the value of global step
`ids[T][row]`. Look up its local addresses in `origins[id]`. Reusing the recorder
replaces these tables. Images are owned copies.
"""
struct StepValues
    selection::StepSelection
    values::Dict{Type,Matrix}
    ids::Dict{Type,Vector{Int}}
    origins::Dict{Int,Vector{Tuple{Int,Int}}}
end

"""Create empty tables. Row counts depend on the generation and selection."""
StepValues(selection = StepSelection(all = true)) = StepValues(selection,
    Dict{Type,Matrix}(), Dict{Type,Vector{Int}}(), Dict{Int,Vector{Tuple{Int,Int}}}())

"""Destination resolved once for a selected step, outside the engine loops."""
struct StepRow
    matrix::Matrix
    row::Int
end

"""A graph's local destinations and the column offset of the current chunk."""
struct StepRecorder
    rows::Vector{Union{Nothing,StepRow}}
    offset::Int
end

"""Return the ordered local source nodes of individual `i` for any prepared evaluator state."""
_prepared_local_nodes(state::InterpreterState, programs, i) = _local_nodes(programs[i])
_prepared_local_nodes(states::Vector, ::Any, i) = @inbounds states[i].graph.individual_local_nodes[1]
_prepared_local_nodes(state, ::Any, i) = @inbounds state.graph.individual_local_nodes[i]

"""Return the actual source node even when the evaluator operates on a private copy."""
function original_node(prepared::PreparedPopulation, individual, position)
    if prepared.state isa InterpreterState
        return original_node(prepared.programs, individual, position)
    end
    return _prepared_local_nodes(prepared.state, prepared.programs, individual)[position]
end

"""Enumerate decoded nodes in compiler order, including constants at their first use."""
function _local_nodes(individual)
    nodes = AbstractNode[]
    seen = Set{Tuple}()
    for program in individual, operation in program
        node = operation.calling_node
        sequential_node_key(node) in seen && continue
        for input in operation.inputs
            constant = input.input
            if constant isa ConstantNode && !(sequential_node_key(constant) in seen)
                push!(nodes, constant)
                push!(seen, sequential_node_key(constant))
            end
        end
        push!(nodes, node)
        push!(seen, sequential_node_key(node))
    end
    return nodes
end

"""Resolve a decoded program's local step, counting constants and shared nodes as in compilation."""
original_node(programs::PopulationPrograms, i, position) = _local_nodes(programs[i])[position]

"""One global id per local node in the interpreter, in individual order."""
function _step_layout(state::InterpreterState)
    offset = 0
    maps = Vector{Int}[]
    for individual in state.programs
        count = length(_local_nodes(individual))
        push!(maps, collect(offset + 1:offset + count))
        offset += count
    end
    return maps, [length(ids) for ids in maps]
end

"""Concatenate independent graphs' step ranges without merging across individuals."""
function _step_layout(states::Vector)
    counts = [length(state.graph.steps) for state in states]
    offset = 0
    maps = Vector{Int}[]
    for (state, count) in zip(states, counts)
        push!(maps, only(state.graph.individual_local_steps) .+ offset)
        offset += count
    end
    return maps, counts
end

# The merged graph already has global numbering.
_step_layout(state) = (state.graph.individual_local_steps, [length(state.graph.steps)])

"""Translate explicit local addresses before matching any of the filters."""
function _explicit_ids(steps, maps, count)
    ids = Set{Int}()
    steps === nothing && return ids
    for address in steps
        id = address isa Integer ? address : maps[first(address)][last(address)]
        1 <= id <= count || throw(BoundsError(1:count, id))
        push!(ids, id)
    end
    return ids
end

"""Select a shared step if any of its source nodes satisfies a filter."""
function _select_steps!(store, prepared, maps, count)
    selection = store.selection
    selected = _explicit_ids(selection.steps, maps, count)
    types = Vector{Type}(undef, count)
    for (i, ids) in enumerate(maps)
        nodes = _prepared_local_nodes(prepared.state, prepared.programs, i)
        for (position, id) in enumerate(ids)
            node = nodes[position]
            T = sequential_node_type(node, prepared.architecture)
            types[id] = T
            if selection.all || (selection.types !== nothing && T in selection.types) ||
                    (selection.chromosomes !== nothing && node.y_position in selection.chromosomes)
                push!(selected, id)
            end
        end
    end
    for id in sort!(collect(selected))
        push!(get!(Vector{Int}, store.ids, types[id]), id)
        store.origins[id] = Tuple{Int,Int}[]
    end
    # Retain every origin, including those outside the matching chromosome.
    for (i, ids) in enumerate(maps), (position, id) in enumerate(ids)
        id in selected && push!(store.origins[id], (i, position))
    end
end

# The default path does no provenance work.
_prepare_steps!(::Nothing, prepared, n) = nothing

"""Allocate a matrix per selected type and map graph-local ids to its rows."""
function _prepare_steps!(store::StepValues, prepared, n)
    empty!(store.values)
    empty!(store.ids)
    empty!(store.origins)
    maps, counts = _step_layout(prepared.state)
    rows = Union{Nothing,StepRow}[nothing for _ in 1:sum(counts)]
    _select_steps!(store, prepared, maps, length(rows))
    for (T, ids) in store.ids
        matrix = Matrix{T}(undef, length(ids), n)
        store.values[T] = matrix
        for (row, id) in enumerate(ids)
            rows[id] = StepRow(matrix, row)
        end
    end
    if prepared.state isa Vector || prepared.state isa InterpreterState
        ends = cumsum(counts)
        return [StepRecorder(rows[stop-count+1:stop], 0) for (stop, count) in zip(ends, counts)]
    end
    return StepRecorder(rows, 0)
end

"""Snapshot selected values before a later sample can overwrite a working buffer."""
function _record_step_value!(recorder::StepRecorder, id, column, value)
    destination = recorder.rows[id]
    destination === nothing && return
    destination.matrix[destination.row, recorder.offset + column] = _owned(value)
    return nothing
end

"""Copy the selected step's live tile before the next tile overwrites it."""
function _record_step_column!(recorder::StepRecorder, step, id, evaluator::TiledEvaluator)
    destination = recorder.rows[id]
    destination === nothing && return
    first = recorder.offset + evaluator.tile.first_sample
    return _copy_step_tile!(destination.matrix, destination.row, first, step, evaluator)
end

"""Specialize once on the selected matrix type so tile rows need no dynamic dispatch."""
function _copy_step_tile!(matrix, index, first, step, evaluator)
    for row in 1:evaluator.tile.n_samples
        value = _step_value(step, evaluator.matrices, row)
        matrix[index, first + row - 1] = _owned(value)
    end
    return nothing
end
