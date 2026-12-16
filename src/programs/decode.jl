"""
Decodes a program. Destined for MAGE use (without type discrepancies).
"""


"""

Unpacks a node giving : 

- function
- connexions
- connexions
"""
function extract_fn_connexions_types_from_node(
        node::AbstractEvolvableNode,
        library::Library,
    )::Tuple{FunctionWrapper, Vector{CGPElement}, Vector{CGPElement}}

    # Extract Function
    fn_element = extract_function_from_node(node)
    fn = fn_element.value
    fn = library[fn]

    # Connexions
    connexions = extract_connexions_from_node(node)
    connexions_types = extract_connexions_types_from_node(node)
    return tuple(fn, connexions, connexions_types)
end

function _validate_connexions(
        connexions::Vector{CGPElement},
        connexions_types::Vector{CGPElement},
    )
    # validate CGP ELEMENTS
    for con in connexions
        @assert con.element_type == CONNEXION
    end
    for con_t in connexions_types
        @assert con_t.element_type == TYPE
    end
    return @assert length(connexions) == length(connexions_types)
end


function _operation_input_from_shared_inputs(
        index_at::Int,
        model_architecture::modelArchitecture,
    )
    input_wrapper = InputPromise(index_at)
    #node_type_idx = shared_inputs[index_at].y_position. Not using y_pos since Inputs is uni dim
    type = model_architecture.inputs_types[index_at]
    #this type will be used to get the method that julia will call
    # the idx type of input is not relevant
    op_input = OperationInput(input_wrapper, -1, type)
    return op_input
end

function _operation_input_from_chromosome(
        concerned_chromosome::AbstractGenome,
        index_at::Int,
        model_architecture::modelArchitecture,
    )

    node = concerned_chromosome.chromosome[index_at]  # CGP NODE
    node_type_idx = node.y_position
    # this node_type_idx will be used to index the metalibrary in the call n+1
    # since all inputs nodes will be the calling_node in the call n+1
    type = model_architecture.chromosomes_types[node_type_idx]
    #this type will be used to get the method that julia will call
    op_input = OperationInput(node, node_type_idx, type)
    return op_input
end

"""
From node's connections, makes a vector of OperationInput s

An OperationInput wraps the input, which might be an InputNode or a normal CGPNode
"""
function inputs_for_node(
        connexions::Vector{CGPElement},
        connexions_types::Vector{CGPElement},
        ut_genome::UTGenome,
        inputs_wrapper::SharedInput,
        model_architecture::modelArchitecture,
    )::Vector{OperationInput}
    _validate_connexions(connexions, connexions_types)
    # Extract Inputs
    inputs = OperationInput[]

    for idx in 1:length(connexions)
        # # get the element objs
        connexion_value = get_node_element_value(connexions[idx])
        connexion_type_value = get_node_element_value(connexions_types[idx]) # to filter the utgenome
        concerned_chromosome = ut_genome.genomes[connexion_type_value]
        connexion_is_input_node = false
        from = ""
        # GET THE ACTUAL INDEX VALUE
        # either from share_input or from the genome
        if connexion_value <= concerned_chromosome.starting_point
            # the connection is an input node
            from *= "ShareInput"
            connexion_is_input_node = true
            index_at = connexion_value # index the inputs
        else
            # offset by the n inputs. Index the genome
            from *= "Chromosome"
            index_at = connexion_value - concerned_chromosome.starting_point
        end

        @debug "Decode : Conn. value : $connexion_value. Conn. input will be from $from. Index at : $index_at"
        # GET THE NODE OR A WAY TO GET THE INPUT NODE
        if connexion_is_input_node
            op_input = _operation_input_from_shared_inputs(index_at, model_architecture) # program has the weak ref to shared_inputs
        else
            op_input = _operation_input_from_chromosome(
                concerned_chromosome,
                index_at,
                model_architecture,
            )
        end
        push!(inputs, op_input)
    end
    return inputs
end


"""
Depth-first search (DFS)

Legacy decoder, kept for reference. `decode_with_output_node(s)` now decode
through `_recursive_decode_cached!`, which emits the same operations.

Args:
    node (CGP_Node): _description_
    type_idx (int): _description_
    program (list[Any]): _description_
"""
function recursive_decode_node!(
        calling_node::Union{CGPNode, OutputNode},
        meta_library::MetaLibrary,
        type_idx::Int,
        operations_list::Vector{<:AbstractOperation},
        model_architecture::modelArchitecture,
        ut_genome::UTGenome,
        program::Program,
    )

    fn, connexions, connexions_types = extract_fn_connexions_types_from_node(
        calling_node,
        meta_library.libraries[type_idx],
    )
    inputs = inputs_for_node(
        connexions,
        connexions_types,
        ut_genome,
        program.program_inputs,
        model_architecture,
    )
    arg_tuple_type = Tuple{([op.type for op in inputs]...)}
    m = _decode_method(fn, arg_tuple_type, calling_node, inputs)

    n_used_inputs = m.nargs - 2 # - the fn - the varargs
    inputs = inputs[1:n_used_inputs]
    push!(operations_list, Operation(fn, calling_node, inputs))

    # TODO EXTRA PARAMS ???
    for operation_input in inputs
        R_next_calling_node =
            _extract_input_node_from_operationInput(program.program_inputs, operation_input)
        next_calling_node = @unwrap_or R_next_calling_node begin
            @show operation_input
            @show program
            throw(ErrorException("Could not get the input node from an operation"))
        end
        next_type_idx = operation_input.type_idx # op_input is the next
        # calling_node. Hence, its type idx is going to be used
        # to get the function.
        # If the node is InputNode. The recursion will stop for that branch.
        recursive_decode_node!(
            next_calling_node,
            meta_library,
            next_type_idx,
            operations_list,
            model_architecture,
            ut_genome,
            program,
        )
    end
    return
end

"""
The recursion is stopped at InputNode
"""
function recursive_decode_node!(calling_node::InputNode, args...) end

"""
The recursion is stopped at ConstantNode
"""
function recursive_decode_node!(calling_node::ConstantNode, args...) end

# The method `fn` dispatches to for these argument types; on a miss, logs the
# diagnostics and rethrows. Shared by the legacy and the cached decoders.
function _decode_method(fn::FunctionWrapper, arg_tuple_type::Type,
        calling_node::AbstractEvolvableNode, inputs::AbstractVector)
    arg_types = tuple((op.type for op in inputs)...)
    fn_name = fn.name

    # check will function will be called
    local m = nothing
    try
        m = which(fn.fn, arg_tuple_type)
    catch err
        declared_input_types = if hasfield(typeof(fn.fn), :input_types)
            try
                getfield(fn.fn, :input_types)
            catch
                nothing
            end
        else
            nothing
        end
        declared_argument_names = if hasfield(typeof(fn.fn), :argument_names)
            try
                getfield(fn.fn, :argument_names)
            catch
                nothing
            end
        else
            nothing
        end
        hasmethod_on_arg_types = try
            Base.hasmethod(fn.fn, arg_tuple_type)
        catch method_err
            "ERROR: " * sprint(showerror, method_err)
        end
        available_methods = try
            sprint(show, methods(fn.fn))
        catch methods_err
            "ERROR: " * sprint(showerror, methods_err)
        end
        @warn "Decode fallback: no matching method for node function" fn_name =
            fn_name node_id = getfield(calling_node, :id) node_y_position =
            getfield(calling_node, :y_position) arg_types = arg_types real_input_types =
            [op.type for op in inputs] declared_argument_names =
            declared_argument_names declared_input_types = declared_input_types hasmethod_on_arg_types =
            hasmethod_on_arg_types error = sprint(showerror, err) available_methods =
            available_methods
        throw(err)
    end

    return m
end

# ---------------------------------------------------------------------------
# Per-task node operation cache
# ---------------------------------------------------------------------------

# Reusable per-task open-addressed identity map (node === node -> Operation).
# Capacity is always a power of two and load factor stays <= 0.5, so linear
# probing is guaranteed to hit an empty (`nothing`) slot without wrap-around
# cycles. `used` records occupied slot indices so `_clear_op_cache!` zeroes
# only touched slots in O(active_nodes) time (avoiding `empty!(IdDict)` full
# table scans) with zero per-genome allocations and retains no node references
# after decode returns. `in_use` guards against re-entrant decode calls on the
# same task.
mutable struct _NodeOpCache
    keys::Vector{Any}
    values::Vector{Any}
    used::Vector{Int}
    count::Int
    in_use::Bool
end

"""Create an empty `_NodeOpCache` with power-of-two capacity `capacity`."""
function _NodeOpCache(capacity::Int = 64)
    @assert capacity >= 2 && ispow2(capacity) "Expected power-of-two capacity >= 2, got $capacity"
    return _NodeOpCache(
        fill!(Vector{Any}(undef, capacity), nothing),
        fill!(Vector{Any}(undef, capacity), nothing),
        Int[], 0, false,
    )
end

"""Reset all touched slots in `cache` without retaining node or operation references."""
function _clear_op_cache!(cache::_NodeOpCache)
    keys = cache.keys
    values = cache.values
    @inbounds for slot in cache.used
        keys[slot] = nothing
        values[slot] = nothing
    end
    empty!(cache.used)
    cache.count = 0
    return nothing
end

"""Double the backing table of `cache` and rehash all live entries via `cache.used`."""
function _grow_op_cache!(cache::_NodeOpCache)
    old_keys = cache.keys
    old_values = cache.values
    new_capacity = length(old_keys) << 1
    new_keys = fill!(Vector{Any}(undef, new_capacity), nothing)
    new_values = fill!(Vector{Any}(undef, new_capacity), nothing)
    mask = UInt(new_capacity - 1)
    used = cache.used
    @inbounds for i in eachindex(used)
        old_slot = used[i]
        key = old_keys[old_slot]
        val = old_values[old_slot]
        # Masking with `UInt(new_capacity - 1)` clears the high bit before `Int(...)`, avoiding `InexactError`.
        slot = Int(objectid(key) & mask) + 1
        while new_keys[slot] !== nothing
            slot = (slot & Int(mask)) + 1
        end
        new_keys[slot] = key
        new_values[slot] = val
        used[i] = slot
    end
    cache.keys = new_keys
    cache.values = new_values
    return nothing
end

"""Look up the cached `Operation` for `node` by object identity, or `nothing` on miss."""
@inline function _get_op_cache(cache::_NodeOpCache, node::AbstractEvolvableNode)::Union{Nothing,Operation}
    keys = cache.keys
    mask = length(keys) - 1
    # Masking `UInt` objectid into `0:(cap - 1)` before `Int(...)` prevents sign-bit `InexactError`.
    slot = Int(objectid(node) & UInt(mask)) + 1
    @inbounds while true
        key = keys[slot]
        key === nothing && return nothing
        key === node && return cache.values[slot]::Operation
        slot = (slot & mask) + 1
    end
end

"""Insert or update `node => op` in `cache`, growing before load exceeds 0.5."""
@inline function _set_op_cache!(cache::_NodeOpCache, node::AbstractEvolvableNode, op::Operation)
    if (cache.count + 1) * 2 > length(cache.keys)
        _grow_op_cache!(cache)
    end
    keys = cache.keys
    mask = length(keys) - 1
    slot = Int(objectid(node) & UInt(mask)) + 1
    @inbounds while true
        key = keys[slot]
        if key === nothing
            keys[slot] = node
            cache.values[slot] = op
            push!(cache.used, slot)
            cache.count += 1
            return nothing
        elseif key === node
            cache.values[slot] = op
            return nothing
        end
        slot = (slot & mask) + 1
    end
end

const _DECODE_OP_CACHE_KEY = :_mage_decode_op_cache

"""Return this task's reusable `_NodeOpCache`, allocating it on first use."""
function _task_decode_op_cache()::_NodeOpCache
    tls = task_local_storage()
    cache = get(tls, _DECODE_OP_CACHE_KEY, nothing)
    if cache === nothing
        cache = _NodeOpCache(64)
        tls[_DECODE_OP_CACHE_KEY] = cache
    end
    return cache::_NodeOpCache
end

"""Acquire a clean `_NodeOpCache` for one decode, falling back to a fresh cache if re-entrant."""
@inline function _acquire_decode_op_cache()::_NodeOpCache
    cache = _task_decode_op_cache()
    if cache.in_use
        return _NodeOpCache(64)
    end
    cache.in_use = true
    _clear_op_cache!(cache)
    return cache
end

"""Clear and release `cache` back to task-local storage after a decode completes."""
@inline function _release_decode_op_cache!(cache::_NodeOpCache)
    _clear_op_cache!(cache)
    cache.in_use = false
    return nothing
end

# ---------------------------------------------------------------------------
# Fast single-pass node decoding
# ---------------------------------------------------------------------------

# All metadata is local to ONE decode. No parent Programs, genome state, method
# tables, or mutable ADF slots are cached between calls or across tasks.
# Operations are keyed by node identity, and nodes are mutated in place between
# generations: `_acquire_decode_op_cache` / `_release_decode_op_cache!` ensure
# the per-task table is empty before and after every public decode call.
struct _DecodeScratch
    operations::_NodeOpCache
    methods_table::MetaLibraryMethodsTable
end

"""Create per-decode scratch pairing a clean `_NodeOpCache` with a synced methods table."""
function _DecodeScratch(ml::MetaLibrary)
    return _DecodeScratch(_acquire_decode_op_cache(), _ensure_methods_table_synced!(ml))
end

"""Fallback chromosome lookup when `chrom` is not a concrete `Vector{CGPNode}`."""
@inline function _resolve_chrom_input(chrom::AbstractVector, idx::Int, chrom_types)::OperationInput
    node = chrom[idx]
    y_pos = node.y_position
    return OperationInput(node, y_pos, chrom_types[y_pos])
end

"""Resolve one `(connexion, type)` gene pair to a shared-input promise or chromosome node."""
@inline function _resolve_op_input(genomes, con::Int, con_type::Int, inputs_types, chrom_types)::OperationInput
    chromosome = genomes[con_type]
    starting_point = chromosome.starting_point
    if con <= starting_point
        return OperationInput(InputPromise(con), -1, inputs_types[con])
    end
    idx = con - starting_point
    chrom = chromosome.chromosome
    # Narrow the abstract `Vector{<:AbstractEvolvableNode}` field inline to avoid dynamic dispatch.
    if chrom isa Vector{CGPNode}
        node = chrom[idx]
        y_pos = node.y_position
        return OperationInput(node, y_pos, chrom_types[y_pos])
    end
    return _resolve_chrom_input(chrom, idx, chrom_types)
end

"""Resolve the 1-based connection slot `slot_idx` from standard `[FUNCTION, (CONNEXION, TYPE)...]` material."""
@inline function _resolve_slot_input(
        material::Vector{CGPElement},
        slot_idx::Int,
        genomes,
        inputs_types,
        chrom_types,
    )::OperationInput
    con = (@inbounds material[2 * slot_idx].value)::Int
    con_type = (@inbounds material[2 * slot_idx + 1].value)::Int
    return _resolve_op_input(genomes, con, con_type, inputs_types, chrom_types)
end

"""
Verify that `material` follows the standard `[FUNCTION, (CONNEXION, TYPE)..., PARAMETER...]`
layout in a single pass and return the number of `(CONNEXION, TYPE)` slots, or `-1` otherwise.
"""
@inline function _count_standard_material_slots(material::Vector{CGPElement})::Int
    len = length(material)
    (len < 1 || (@inbounds material[1].element_type) != FUNCTION) && return -1
    i = 2
    while i <= len && (@inbounds material[i].element_type) == CONNEXION
        if i + 1 > len || (@inbounds material[i + 1].element_type) != TYPE
            return -1
        end
        i += 2
    end
    n_slots = (i - 2) >> 1
    while i <= len
        (@inbounds material[i].element_type) == PARAMETER || return -1
        i += 1
    end
    return n_slots
end

"""
Fast path for single simple vararg methods (the common case in scalar SR):
resolve and check only the `spec.arity` slots actually consumed, returning `nothing`
if types do not match or arity exceeds 3.
"""
@inline function _try_decode_single_simple(
        node::AbstractEvolvableNode,
        @nospecialize(wrapper::FunctionWrapper),
        spec::MethodSpec,
        material::Vector{CGPElement},
        n_slots::Int,
        genomes,
        inputs_types,
        chrom_types,
    )::Union{Nothing,Operation}
    arity = spec.arity
    arity <= n_slots || return nothing
    if arity == 0
        return Operation(wrapper, node, OperationInput[])
    elseif arity == 1
        op1 = _resolve_slot_input(material, 1, genomes, inputs_types, chrom_types)
        _type_matches(op1.type, spec.arg1) && return Operation(wrapper, node, OperationInput[op1])
    elseif arity == 2
        op1 = _resolve_slot_input(material, 1, genomes, inputs_types, chrom_types)
        if _type_matches(op1.type, spec.arg1)
            op2 = _resolve_slot_input(material, 2, genomes, inputs_types, chrom_types)
            _type_matches(op2.type, spec.arg2) && return Operation(wrapper, node, OperationInput[op1, op2])
        end
    elseif arity == 3
        op1 = _resolve_slot_input(material, 1, genomes, inputs_types, chrom_types)
        if _type_matches(op1.type, spec.arg1)
            op2 = _resolve_slot_input(material, 2, genomes, inputs_types, chrom_types)
            if _type_matches(op2.type, spec.arg2)
                op3 = _resolve_slot_input(material, 3, genomes, inputs_types, chrom_types)
                _type_matches(op3.type, spec.arg3) && return Operation(wrapper, node, OperationInput[op1, op2, op3])
            end
        end
    end
    return nothing
end

"""General decode fallback for non-standard `NodeMaterial` layouts or element types."""
function _decode_operation_general(node::AbstractEvolvableNode, type_idx::Int,
        ml::MetaLibrary, arch::modelArchitecture, genome::UTGenome,
        scratch::_DecodeScratch)
    material = node.node_material.material
    @assert count(e -> e.element_type == CONNEXION, material) ==
        count(e -> e.element_type == TYPE, material)
    fn_index = findfirst(e -> e.element_type == FUNCTION, material)
    fn_gene = material[fn_index].value::Int
    wrapper = ml.libraries[type_idx][fn_gene]
    inputs = OperationInput[]
    type_at = firstindex(material)
    for element in material
        element.element_type == CONNEXION || continue
        while type_at <= lastindex(material) && material[type_at].element_type != TYPE
            type_at += 1
        end
        con_type = material[type_at].value::Int
        type_at += 1
        chromosome = genome.genomes[con_type]
        con = get_node_element_value(element)::Int
        input = if con <= chromosome.starting_point
            _operation_input_from_shared_inputs(con, arch)
        else
            _operation_input_from_chromosome(chromosome, con - chromosome.starting_point, arch)
        end
        push!(inputs, input)
    end
    entry = _methods_entry(scratch.methods_table, ml.libraries, type_idx, fn_gene, wrapper)
    n_inputs = length(inputs)
    matched_arity = if n_inputs == 1
        _lookup_arity(entry, @inbounds(inputs[1].type))
    elseif n_inputs == 2
        _lookup_arity(entry, @inbounds(inputs[1].type), @inbounds(inputs[2].type))
    elseif n_inputs == 3
        _lookup_arity(entry, @inbounds(inputs[1].type), @inbounds(inputs[2].type), @inbounds(inputs[3].type))
    else
        _lookup_arity(entry, Type[i.type for i in inputs])
    end
    if matched_arity < 0
        arg_tuple_type = Tuple{map(i -> i.type, Tuple(inputs))...}
        matched_arity = _decode_method(wrapper, arg_tuple_type, node, inputs).nargs - 2
    end
    inputs = inputs[1:matched_arity]
    return Operation(wrapper, node, inputs)
end

"""Fast single-pass node decoder for standard `[FUNCTION, (CONNEXION, TYPE)..., PARAMETER...]` nodes."""
function _decode_operation_fast(node::AbstractEvolvableNode, material::Vector{CGPElement},
        type_idx::Int, ml::MetaLibrary, arch::modelArchitecture, genome::UTGenome,
        genomes, inputs_types, chrom_types, libraries, scratch::_DecodeScratch)::Operation
    n_slots = _count_standard_material_slots(material)
    if n_slots < 0
        return _decode_operation_general(node, type_idx, ml, arch, genome, scratch)
    end

    fn_gene = (@inbounds material[1].value)::Int
    wrapper = libraries[type_idx][fn_gene]
    entry = _methods_entry(scratch.methods_table, libraries, type_idx, fn_gene, wrapper)

    if entry.single_simple
        fast_op = _try_decode_single_simple(
            node, wrapper, @inbounds(entry.specs[1]), material, n_slots,
            genomes, inputs_types, chrom_types,
        )
        fast_op !== nothing && return fast_op
    end

    if n_slots == 1
        op1 = _resolve_slot_input(material, 1, genomes, inputs_types, chrom_types)
        matched_arity = _lookup_arity(entry, op1.type)
        if matched_arity >= 0
            used_inputs = matched_arity == 0 ? OperationInput[] : OperationInput[op1]
            return Operation(wrapper, node, used_inputs)
        end
        inputs = OperationInput[op1]
    elseif n_slots == 2
        op1 = _resolve_slot_input(material, 1, genomes, inputs_types, chrom_types)
        op2 = _resolve_slot_input(material, 2, genomes, inputs_types, chrom_types)
        matched_arity = _lookup_arity(entry, op1.type, op2.type)
        if matched_arity >= 0
            used_inputs = if matched_arity == 0
                OperationInput[]
            elseif matched_arity == 1
                OperationInput[op1]
            else
                OperationInput[op1, op2]
            end
            return Operation(wrapper, node, used_inputs)
        end
        inputs = OperationInput[op1, op2]
    elseif n_slots == 3
        op1 = _resolve_slot_input(material, 1, genomes, inputs_types, chrom_types)
        op2 = _resolve_slot_input(material, 2, genomes, inputs_types, chrom_types)
        op3 = _resolve_slot_input(material, 3, genomes, inputs_types, chrom_types)
        matched_arity = _lookup_arity(entry, op1.type, op2.type, op3.type)
        if matched_arity >= 0
            used_inputs = if matched_arity == 0
                OperationInput[]
            elseif matched_arity == 1
                OperationInput[op1]
            elseif matched_arity == 2
                OperationInput[op1, op2]
            else
                OperationInput[op1, op2, op3]
            end
            return Operation(wrapper, node, used_inputs)
        end
        inputs = OperationInput[op1, op2, op3]
    else
        inputs = Vector{OperationInput}(undef, n_slots)
        types = Vector{Type}(undef, n_slots)
        for slot_idx in 1:n_slots
            op_in = _resolve_slot_input(material, slot_idx, genomes, inputs_types, chrom_types)
            @inbounds inputs[slot_idx] = op_in
            @inbounds types[slot_idx] = op_in.type
        end
        matched_arity = _lookup_arity(entry, types)
        if matched_arity >= 0
            resize!(inputs, matched_arity)
            return Operation(wrapper, node, inputs)
        end
    end

    # Slow fallback for invalid calls (preserves exact @warn + MethodError) or ambiguous/custom callables.
    arg_tuple_type = Tuple{map(inp -> inp.type, Tuple(inputs))...}
    matched_arity = _decode_method(wrapper, arg_tuple_type, node, inputs).nargs - 2
    inputs = inputs[1:matched_arity]
    return Operation(wrapper, node, inputs)
end

"""Decode one evolvable node into an `Operation`, narrowing `Vector{CGPElement}` for the fast path."""
@inline function _decode_node_operation(node::AbstractEvolvableNode, type_idx::Int,
        ml::MetaLibrary, arch::modelArchitecture, genome::UTGenome,
        genomes, inputs_types, chrom_types, libraries, scratch::_DecodeScratch)::Operation
    material = node.node_material.material
    if material isa Vector{CGPElement}
        return _decode_operation_fast(node, material, type_idx, ml, arch, genome,
            genomes, inputs_types, chrom_types, libraries, scratch)
    end
    return _decode_operation_general(node, type_idx, ml, arch, genome, scratch)
end

"""DFS-decode `node` and its active predecessors, caching per-node `Operation` recipes within one genome."""
function _recursive_decode_cached!(node::Union{CGPNode,OutputNode}, ml::MetaLibrary,
        type_idx::Int, operations::Vector{Operation}, arch::modelArchitecture,
        genome::UTGenome, program::Program, scratch::_DecodeScratch,
        genomes, inputs_types, chrom_types, libraries)
    op = _get_op_cache(scratch.operations, node)
    if op === nothing
        op = _decode_node_operation(node, type_idx, ml, arch, genome,
            genomes, inputs_types, chrom_types, libraries, scratch)
        _set_op_cache!(scratch.operations, node, op)
        push!(operations, op)
    else
        push!(operations, Operation(op.fn, node, copy(op.inputs)))
    end
    # Deliberately replay EVERY edge. Pruning a visited subtree would change
    # raw operation multiplicity, compiler skipped_duplicates, and DFS order.
    for input in op.inputs
        src = input.input
        if src isa CGPNode
            _recursive_decode_cached!(src, ml, input.type_idx, operations, arch,
                genome, program, scratch, genomes, inputs_types, chrom_types, libraries)
        elseif src isa InputPromise
            if !checkbounds(Bool, program.program_inputs.inputs, src.index_at)
                _bad_opInput_extraction(src.index_at)
                @show input
                @show program
                throw(ErrorException("Could not get the input node from an operation"))
            end
        elseif src isa OutputNode
            _recursive_decode_cached!(src, ml, input.type_idx, operations, arch,
                genome, program, scratch, genomes, inputs_types, chrom_types, libraries)
        end
        # ConstantNode stops recursion (same as legacy recursive_decode_node!).
    end
    return nothing
end

"""
    decode_with_output_node(
        ut_genome::UTGenome,
        output_node::OutputNode,
        meta_library::MetaLibrary,
        model_architecture::modelArchitecture,
        shared_inputs::SharedInput,
    )::Program

Decodes a single program, that is, the sequence of `Operation`s needed to calculate the output value of a single output node.

Returns a `Program`, which is a series of operations (from last to first) and holds a `SharedInput` reference which can be modified
in order to change the inputs for the program without decoding again. 
"""
function decode_with_output_node(
        ut_genome::UTGenome,
        output_node::OutputNode,
        meta_library::MetaLibrary,
        model_architecture::modelArchitecture,
        shared_inputs::SharedInput,
    )::Program
    scratch = _DecodeScratch(meta_library)
    try
        return _decode_with_output_node(ut_genome, output_node, meta_library,
            model_architecture, shared_inputs, scratch,
            ut_genome.genomes, model_architecture.inputs_types,
            model_architecture.chromosomes_types, meta_library.libraries)
    finally
        _release_decode_op_cache!(scratch.operations)
    end
end

"""Internal worker that decodes one `output_node` using an existing `_DecodeScratch`."""
function _decode_with_output_node(
        ut_genome::UTGenome,
        output_node::OutputNode,
        meta_library::MetaLibrary,
        model_architecture::modelArchitecture,
        shared_inputs::SharedInput,
        scratch::_DecodeScratch,
        genomes,
        inputs_types,
        chrom_types,
        libraries,
    )::Program
    operations = Operation[]
    program = Program(operations, shared_inputs)
    _recursive_decode_cached!(
        output_node,
        meta_library,
        output_node.y_position, # its type ==  chromosome index
        operations,
        model_architecture,
        ut_genome,
        program,
        scratch,
        genomes,
        inputs_types,
        chrom_types,
        libraries,
    )
    reverse!(program)
    return program
end

"""
    decode_with_output_nodes(
        ut_genome::UTGenome,
        meta_library::MetaLibrary,
        model_architecture::modelArchitecture,
        shared_inputs::SharedInput,
    )::IndividualPrograms

Decodes a program for each output node in the `ut_genome`.

Returns a `IndividualPrograms` struct, which is a vector of `Programs`. The length of the `IndividualPrograms` output
is equal to the number of output nodes in the genome.
"""
function decode_with_output_nodes(
        ut_genome::UTGenome,
        meta_library::MetaLibrary,
        model_architecture::modelArchitecture,
        shared_inputs::SharedInput,
    )::IndividualPrograms
    output_nodes = ut_genome.output_nodes
    n_out = length(output_nodes)
    ind_progs = Vector{Program}(undef, n_out)
    scratch = _DecodeScratch(meta_library)
    genomes = ut_genome.genomes
    inputs_types = model_architecture.inputs_types
    chrom_types = model_architecture.chromosomes_types
    libraries = meta_library.libraries
    try
        for i in 1:n_out
            @inbounds ind_progs[i] = _decode_with_output_node(
                ut_genome,
                output_nodes[i],
                meta_library,
                model_architecture,
                shared_inputs,
                scratch,
                genomes,
                inputs_types,
                chrom_types,
                libraries,
            )
        end
    finally
        _release_decode_op_cache!(scratch.operations)
    end
    return IndividualPrograms(ind_progs)
end


# # REMOVE DUPLICATES #


# def unique_programs(
#     pop_programs: list[list[Any]], already_runned_programs: List[Any]
# ) -> List[int]:
#     pop_programs_representations = []  # will hold 1d representations of
#     for programs_of_individual in pop_programs:
#         programs_of_ind_as_1d_array = []
#         for program in programs_of_individual:
#             program_representation = []
#             for operation in program:
#                 # fn, calling_node, input_node
#                 operation_representation = []
#                 for input_node, type_of_input in operation[2]:
#                     if isinstance(input_node, InputNode):
#                         operation_representation.extend(
#                             [input_node.position, type_of_input]
#                         )
#                     else:
#                         operation_representation.extend(
#                             node_to_vector(input_node)
#                         )
#                 operation_representation.extend(
#                     node_to_vector(operation[1])
#                 )  # calling node
#                 program_representation.extend(operation_representation)
#             programs_of_ind_as_1d_array.extend(program_representation)
#         pop_programs_representations.append(programs_of_ind_as_1d_array)

#     n_progs = len(pop_programs_representations)

#     # CACHE
#     #   => list of vectors of diff size
#     if len(already_runned_programs) > 0:
#         max_length_in_cache = max(
#             len(prog_repr) for prog_repr in already_runned_programs
#         )
#     else:
#         max_length_in_cache = 0

#     # get unique programs
#     max_length_in_current_progs = max(
#         len(prog_repr) for prog_repr in pop_programs_representations
#     )

#     max_length = max(max_length_in_cache, max_length_in_current_progs)
#     pop_programs_representations_padded = [
#         np.pad(prog_repr, (0, max_length - len(prog_repr)))
#         for prog_repr in pop_programs_representations
#     ]
#     cached_padded = [
#         np.pad(prog_repr, (0, max_length - len(prog_repr)))
#         for prog_repr in already_runned_programs
#     ]

#     # Add cached to the right
#     pop_programs_representations_padded.extend(cached_padded)

#     progs = np.array(pop_programs_representations_padded, dtype=np.int32)

#     unique_progs, indices, counts = np.unique(
#         progs, axis=0, return_counts=True, return_index=True
#     )

#     # get the unique in the current programs
#     indices = indices[indices < n_progs]
#     # let's say that unique indices after the sorting done by np.unique are
#     # [200, 31, 99, 1]
#     # we ran two individuals
#     # [...] < n_progs  = [F, F, F, T] = [3] => ↓
#     # the actual index of the unique program in this round

#     # max index (parent)
#     max_index = n_progs - 1
#     indices = set(indices)
#     indices.add(max_index)
#     indices = list(indices)

#     return [pop_programs_representations[i] for i in indices], indices
