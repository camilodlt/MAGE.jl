############################
# Population Sequential IR
############################

"""
    AbstractPopulationSequentialRef

Reference used by a population-wide sequential graph. Unlike the local
`SequentialTmpRef`, a temporary reference identifies one computation shared by
any number of individuals.
"""
abstract type AbstractPopulationSequentialRef end

"""Reference to one common function argument."""
struct PopulationSequentialInputRef <: AbstractPopulationSequentialRef
    input_index::Int
    type::Type
    # `@nospecialize` avoids compiling one constructor specialization per concrete `Type`.
    PopulationSequentialInputRef(input_index::Int, @nospecialize(type::Type)) = new(input_index, type)
end

"""Reference to one already-emitted population-wide graph step."""
struct PopulationSequentialTmpRef <: AbstractPopulationSequentialRef
    step_index::Int
    type::Type
    # `@nospecialize` avoids compiling one constructor specialization per concrete `Type`.
    PopulationSequentialTmpRef(step_index::Int, @nospecialize(type::Type)) = new(step_index, type)
end

############################
# Population Steps
############################

"""One executable step in the graph shared by all inserted programs."""
abstract type AbstractPopulationSequentialStep end

"""Population-wide equivalent of `SequentialCallStep`."""
struct PopulationSequentialCallStep <: AbstractPopulationSequentialStep
    fn::FunctionWrapper
    inputs::Vector{AbstractPopulationSequentialRef}
    return_type::Type
    return_type_policy::SequentialReturnTypePolicy
    # `@nospecialize` prevents per-callable/per-type constructor specializations during graph build.
    function PopulationSequentialCallStep(
            @nospecialize(fn::FunctionWrapper),
            inputs::Vector{AbstractPopulationSequentialRef},
            @nospecialize(return_type::Type),
            @nospecialize(return_type_policy::SequentialReturnTypePolicy),
        )
        return new(fn, inputs, return_type, return_type_policy)
    end
end

"""Population-wide constant assignment."""
struct PopulationSequentialConstantStep <: AbstractPopulationSequentialStep
    value::Any
    return_type::Type
end

############################
# Structural Keys
############################

"""Dictionary key used to reuse an existing population-wide step."""
abstract type AbstractPopulationSequentialKey end

"""
The wrapper object is part of the key. Programs compiled from one `MetaLibrary`
therefore share identical primitives, while independently rebuilt wrappers are
conservatively kept separate even when their names happen to match.
"""
struct PopulationSequentialCallKey <: AbstractPopulationSequentialKey
    fn::FunctionWrapper
    inputs::Tuple
    return_type::Type
    return_type_policy::SequentialReturnTypePolicy
end

"""Key for a constant step, including both its type and canonical value."""
struct PopulationSequentialConstantKey <: AbstractPopulationSequentialKey
    value_key::Any
    return_type::Type
end

"""
Inline 28-byte `isbits` key for common call steps (<= 3 inputs) to avoid per-step
heap allocations on cache hits.

Encoding:
- `fn_id`, `return_type_id`, `policy_id` are 1-based interned IDs (`0` denotes overflow/unavailable).
- `arg1_code..arg3_code` encode translated inputs: negative `-i` for shared input `i`, positive `g`
  for global step `g`, and `0` for unused slots (`k > n_inputs`) or non-fast-encodable refs.
- All fast-keyed steps have standard input ref types matching `population.input_types` or
  `steps[g].return_type`, keeping `fast_call_keys` strictly disjoint from `structural_key_to_step`.
"""
struct _FastCallKey
    fn_id::Int32
    return_type_id::Int32
    policy_id::Int32
    n_inputs::Int8
    arg1_code::Int32
    arg2_code::Int32
    arg3_code::Int32
end

"""Fast bit-packed hash for `_FastCallKey` (avoids generic 7-field reflection hash)."""
@inline function Base.hash(key::_FastCallKey, h::UInt)::UInt
    word1 = (UInt64(reinterpret(UInt32, key.fn_id)) << 32) | UInt64(reinterpret(UInt32, key.return_type_id))
    word2 = (UInt64(reinterpret(UInt32, key.arg1_code)) << 32) | UInt64(reinterpret(UInt32, key.arg2_code))
    word3 = (UInt64(reinterpret(UInt32, key.arg3_code)) << 32) | UInt64(reinterpret(UInt32, key.policy_id))
    acc = Base.hash_uint((h ⊻ UInt(reinterpret(UInt8, key.n_inputs))) ⊻ UInt(word1))
    acc = Base.hash_uint(acc ⊻ UInt(word2))
    return Base.hash_uint(acc ⊻ UInt(word3))
end

# Lightweight open-addressed identity map (AbstractNode === AbstractNode -> Int).
# Tracks occupied slot indices in `used` so `_clear_node_int_cache!` clears only
# touched slots in O(active_nodes) time between individuals instead of scanning
# the full backing array like `empty!(IdDict)`, while releasing node references.
mutable struct _NodeIntCache
    keys::Vector{Any}
    values::Vector{Int}
    used::Vector{Int}
    count::Int
end

"""Create an empty `_NodeIntCache` with power-of-two capacity `capacity`."""
function _NodeIntCache(capacity::Int = 64)
    @assert capacity >= 2 && ispow2(capacity) "Expected power-of-two capacity >= 2, got $capacity"
    return _NodeIntCache(
        fill!(Vector{Any}(undef, capacity), nothing),
        zeros(Int, capacity), Int[], 0,
    )
end

"""Clear all touched entries in `cache` in O(active_nodes) time, releasing node references."""
@inline function _clear_node_int_cache!(cache::_NodeIntCache)
    keys = cache.keys
    @inbounds for slot in cache.used
        keys[slot] = nothing
    end
    empty!(cache.used)
    cache.count = 0
    return nothing
end
@inline _clear_node_int_cache!(dict::IdDict{AbstractNode, Int}) = (empty!(dict); nothing)

"""Double `cache`'s backing arrays and rehash live entries via `cache.used`."""
function _grow_node_int_cache!(cache::_NodeIntCache)
    old_keys = cache.keys
    old_values = cache.values
    new_capacity = length(old_keys) << 1
    new_keys = fill!(Vector{Any}(undef, new_capacity), nothing)
    new_values = zeros(Int, new_capacity)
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

"""Look up `node` by identity in `cache`, returning `0` on miss."""
@inline function _node_int_get(cache::_NodeIntCache, node::AbstractNode)::Int
    keys = cache.keys
    mask = length(keys) - 1
    # Masking `UInt` objectid into `0:(cap - 1)` before `Int(...)` prevents sign-bit `InexactError`.
    slot = Int(objectid(node) & UInt(mask)) + 1
    @inbounds while true
        key = keys[slot]
        key === nothing && return 0
        key === node && return cache.values[slot]
        slot = (slot & mask) + 1
    end
end
@inline _node_int_get(dict::IdDict{AbstractNode, Int}, node::AbstractNode)::Int = get(dict, node, 0)

"""Insert or update `node => val` in `cache`, growing before load exceeds 0.5."""
@inline function _node_int_set!(cache::_NodeIntCache, node::AbstractNode, val::Int)
    if (cache.count + 1) * 2 > length(cache.keys)
        _grow_node_int_cache!(cache)
    end
    keys = cache.keys
    mask = length(keys) - 1
    slot = Int(objectid(node) & UInt(mask)) + 1
    @inbounds while true
        key = keys[slot]
        if key === nothing
            keys[slot] = node
            cache.values[slot] = val
            push!(cache.used, slot)
            cache.count += 1
            return nothing
        elseif key === node
            cache.values[slot] = val
            return nothing
        end
        slot = (slot & mask) + 1
    end
end
@inline _node_int_set!(dict::IdDict{AbstractNode, Int}, node::AbstractNode, val::Int) = (dict[node] = val; nothing)

############################
# Public Containers
############################

"""Offsets delimit each global step's contiguous slice of local addresses."""
struct StepOrigins
    offsets::Vector{Int}
    addresses::Vector{Tuple{Int,Int}}
end

"""
    PopulationSequentialProgram()

Incrementally-built DAG that shares identical computations across one or more
`SequentialProgram`s. Insert programs with `push!`.

A call step is shared only when its exact `FunctionWrapper`, translated inputs,
return type, and return-type policy match an existing step. Equal function names
from separately rebuilt libraries are deliberately not considered identical.

`individual_outputs[i]` identifies the shared values that form program `i`'s
output tuple. `individual_step_ids[i]` identifies the shared steps used by
program `i` for logical timing. `individual_local_steps[i][k]` preserves every
position in the original sequential program, including repeated computations.

`evaluate_population_sequential_program(population, args...)` returns a vector
in insertion order. Its `i`th value is the same output tuple as evaluating the
`i`th inserted `SequentialProgram` with `args...`.
"""
mutable struct PopulationSequentialProgram <: Function
    steps::Vector{AbstractPopulationSequentialStep}
    individual_outputs::Vector{Vector{AbstractPopulationSequentialRef}}
    individual_step_ids::Vector{Vector{Int}}
    individual_local_steps::Vector{Vector{Int}}
    individual_local_nodes::Vector{Vector{AbstractNode}}
    origins::Union{Nothing,StepOrigins}
    origins_lock::ReentrantLock
    input_types::Vector{Type}
    structural_key_to_step::Dict{AbstractPopulationSequentialKey, Int}
    fast_call_keys::Dict{_FastCallKey, Int}
    fn_ids::IdDict{FunctionWrapper, Int32}
    type_ids::IdDict{Any, Int32}
    has_input_layout::Bool
end

"""Start an empty graph without an input layout."""
function PopulationSequentialProgram()
    return PopulationSequentialProgram(
        AbstractPopulationSequentialStep[],
        Vector{Vector{AbstractPopulationSequentialRef}}(),
        Vector{Vector{Int}}(),
        Vector{Vector{Int}}(),
        Vector{Vector{AbstractNode}}(),
        nothing,
        ReentrantLock(),
        Type[],
        Dict{AbstractPopulationSequentialKey, Int}(),
        Dict{_FastCallKey, Int}(),
        IdDict{FunctionWrapper, Int32}(),
        IdDict{Any, Int32}(),
        false,
    )
end

"""Start a graph with one individual."""
function PopulationSequentialProgram(seq::SequentialProgram)
    population = PopulationSequentialProgram()
    push!(population, seq)
    return population
end


"""Build one merged graph from sequential programs in the given order."""
function PopulationSequentialProgram(sequences::AbstractVector{<:SequentialProgram})
    population = PopulationSequentialProgram()
    n = length(sequences)
    sizehint!(population.steps, n)
    sizehint!(population.fast_call_keys, n)
    sizehint!(population.individual_outputs, n)
    sizehint!(population.individual_step_ids, n)
    sizehint!(population.individual_local_steps, n)
    sizehint!(population.individual_local_nodes, n)
    for sequence in sequences
        push!(population, sequence)
    end
    return population
end

"""Build a single-individual graph directly from decoded programs without building a SequentialProgram."""
function PopulationSequentialProgram(
        individual::IndividualPrograms,
        arch::modelArchitecture;
        safe::Bool = true,
        node_scratch::Union{_NodeIntCache, IdDict{AbstractNode, Int}} = _NodeIntCache(),
    )
    population = PopulationSequentialProgram()
    _push_individual_programs!(population, individual, arch, safe, node_scratch)
    return population
end

"""Build one merged graph directly from decoded PopulationPrograms without intermediate SequentialPrograms."""
function PopulationSequentialProgram(
        programs::PopulationPrograms,
        arch::modelArchitecture;
        safe::Bool = true,
    )
    population = PopulationSequentialProgram()
    n = length(programs)
    sizehint!(population.steps, n)
    sizehint!(population.fast_call_keys, 2 * n)
    sizehint!(population.individual_outputs, n)
    sizehint!(population.individual_step_ids, n)
    sizehint!(population.individual_local_steps, n)
    sizehint!(population.individual_local_nodes, n)
    node_scratch = _NodeIntCache(64)
    for individual in programs
        _push_individual_programs!(population, individual, arch, safe, node_scratch)
    end
    return population
end

# Count inserted programs, including those sharing all their steps.
Base.length(population::PopulationSequentialProgram) = length(population.individual_outputs)

############################
# Incremental Graph Building
############################

"""Make the first program's input layout the population-wide input contract."""
function _assert_population_input_layout!(
        population::PopulationSequentialProgram,
        seq::SequentialProgram,
    )::Nothing
    if !population.has_input_layout
        population.input_types = copy(seq.input_types)
        population.has_input_layout = true
        return nothing
    end

    @assert population.input_types == seq.input_types "All sequential programs in one population must have identical input types"
    return nothing
end

"""Translate one local ref after its local temporary producers are resolved."""
function _population_ref(
        local_ref::SequentialProgramInputRef,
        ::Vector{Int},
    )::PopulationSequentialInputRef
    return PopulationSequentialInputRef(local_ref.input_index, local_ref.type)
end

"""Resolve a local temporary through its producer."""
function _population_ref(
        local_ref::SequentialTmpRef,
        local_step_to_global::Vector{Int},
    )::PopulationSequentialTmpRef
    global_step_index = get(local_step_to_global, local_ref.tmp_index, 0)
    @assert global_step_index > 0 "Sequential tmp $(local_ref.tmp_name) was used before its producing step was translated"
    return PopulationSequentialTmpRef(global_step_index, local_ref.type)
end

"""Mutable constants use identity; immutable constants use their actual value."""
function _constant_value_key(value)
    return ismutabletype(typeof(value)) ? objectid(value) : value
end

"""Build a key only after every local input was converted to a global ref."""
function _population_step_key(
        step::SequentialCallStep,
        translated_inputs::Vector{AbstractPopulationSequentialRef},
    )::PopulationSequentialCallKey
    return PopulationSequentialCallKey(
        step.fn,
        Tuple(translated_inputs),
        step.return_type,
        step.return_type_policy,
    )
end

"""Key a constant independently of its position."""
function _population_step_key(
        step::SequentialConstantStep,
        ::Vector{AbstractPopulationSequentialRef},
    )::PopulationSequentialConstantKey
    return PopulationSequentialConstantKey(_constant_value_key(step.value), step.return_type)
end

"""Copy one local step into the population IR after it proved to be new."""
function _population_step(
        step::SequentialCallStep,
        translated_inputs::Vector{AbstractPopulationSequentialRef},
    )::PopulationSequentialCallStep
    return PopulationSequentialCallStep(
        step.fn,
        translated_inputs,
        step.return_type,
        step.return_type_policy,
    )
end

"""Retain the constant value and its declared type."""
function _population_step(
        step::SequentialConstantStep,
        ::Vector{AbstractPopulationSequentialRef},
    )::PopulationSequentialConstantStep
    return PopulationSequentialConstantStep(
        step.value,
        step.return_type,
    )
end

"""Intern a `FunctionWrapper` by identity to a 1-based `Int32` ID, or `0` on `Int32` overflow."""
# `@nospecialize` avoids compiling per-callable specializations for interning.
@inline function _intern_fn_id!(fn_ids::IdDict{FunctionWrapper, Int32}, @nospecialize(wrapper::FunctionWrapper))::Int32
    id = get(fn_ids, wrapper, Int32(0))
    id != Int32(0) && return id
    next_idx = length(fn_ids) + 1
    next_idx > typemax(Int32) && return Int32(0)
    new_id = Int32(next_idx)
    fn_ids[wrapper] = new_id
    return new_id
end

"""Intern a type or `NoTypeAssertion()` by identity to a 1-based `Int32` ID, or `0` on `Int32` overflow."""
@inline function _intern_type_id!(type_ids::IdDict{Any, Int32}, @nospecialize(type_or_policy))::Int32
    id = get(type_ids, type_or_policy, Int32(0))
    id != Int32(0) && return id
    next_idx = length(type_ids) + 1
    next_idx > typemax(Int32) && return Int32(0)
    new_id = Int32(next_idx)
    type_ids[type_or_policy] = new_id
    return new_id
end

"""Read `step.return_type` without dynamic dispatch on the abstract step supertype."""
@inline function _step_return_type(step::AbstractPopulationSequentialStep)::Type
    if step isa PopulationSequentialCallStep
        return step.return_type
    end
    return (step::PopulationSequentialConstantStep).return_type
end

"""Check that all `n_inputs` encoded fast-key reference codes are non-zero (valid)."""
@inline function _fast_refs_valid(n_inputs::Int, arg1_code::Int32, arg2_code::Int32, arg3_code::Int32)::Bool
    return (n_inputs == 0) ||
           (n_inputs == 1 && arg1_code != Int32(0)) ||
           (n_inputs == 2 && arg1_code != Int32(0) && arg2_code != Int32(0)) ||
           (n_inputs == 3 && arg1_code != Int32(0) && arg2_code != Int32(0) && arg3_code != Int32(0))
end

"""Encode a shared-input ref as `-Int32(input_index)` if its type matches the population layout, else `0`."""
@inline function _encode_fast_ref(
        local_ref::SequentialProgramInputRef,
        ::Vector{Int},
        input_types::Vector{Type},
        ::Vector{AbstractPopulationSequentialStep},
    )::Int32
    idx = local_ref.input_index
    if 1 <= idx <= length(input_types) && idx <= typemax(Int32) && (@inbounds input_types[idx]) === local_ref.type
        return -Int32(idx)
    end
    return Int32(0)
end

"""Encode a temporary ref as `+Int32(global_step)` if its type matches the producer's return type, else `0`."""
@inline function _encode_fast_ref(
        local_ref::SequentialTmpRef,
        local_step_to_global::Vector{Int},
        ::Vector{Type},
        steps::Vector{AbstractPopulationSequentialStep},
    )::Int32
    global_step = get(local_step_to_global, local_ref.tmp_index, 0)
    @assert global_step > 0 "Sequential tmp $(local_ref.tmp_name) was used before its producing step was translated"
    if global_step <= typemax(Int32) && _step_return_type(@inbounds steps[global_step]) === local_ref.type
        return Int32(global_step)
    end
    return Int32(0)
end

"""Return distinct integers in first-appearance order without allocating a `Set` for small vectors."""
function _fast_unique_ints(values::Vector{Int})::Vector{Int}
    n = length(values)
    n <= 1 && return copy(values)
    if n <= 32
        out = Vector{Int}(undef, n)
        n_unique = 0
        @inbounds for i in 1:n
            val = values[i]
            found = false
            for j in 1:n_unique
                if out[j] == val
                    found = true
                    break
                end
            end
            if !found
                n_unique += 1
                out[n_unique] = val
            end
        end
        n_unique < n && resize!(out, n_unique)
        return out
    end
    return unique(values)
end

"""General fallback insertion for constants, >3-input calls, or non-standard reference types."""
function _push_fallback_step!(
        population::PopulationSequentialProgram,
        local_step::AbstractSequentialStep,
        local_step_to_global::Vector{Int},
    )::Int
    translated_inputs = if local_step isa SequentialCallStep
        AbstractPopulationSequentialRef[
            _population_ref(local_input, local_step_to_global) for
                local_input in local_step.inputs
        ]
    else
        AbstractPopulationSequentialRef[]
    end
    key = _population_step_key(local_step, translated_inputs)
    global_step = get(population.structural_key_to_step, key, 0)
    if global_step == 0
        global_step = length(population.steps) + 1
        push!(population.steps, _population_step(local_step, translated_inputs))
        population.structural_key_to_step[key] = global_step
    end
    return global_step
end

"""
    push!(population, seq)

Insert one sequential program in topological order. Each local step is first
translated to global input references, then looked up by its complete
structural key. A hit reuses the existing global step; a miss appends exactly
one new global step. The key includes the exact `FunctionWrapper`, so programs
need to be compiled from the same `MetaLibrary` instance to share primitives.
"""
function Base.push!(
        population::PopulationSequentialProgram,
        seq::SequentialProgram,
    )::PopulationSequentialProgram
    _assert_population_input_layout!(population, seq)

    # Local tmp indices are sequential-step indices; mapped values are global-step indices.
    n_steps = length(seq.steps)
    local_step_to_global = zeros(Int, n_steps)
    input_types = population.input_types
    steps = population.steps
    fast_keys = population.fast_call_keys
    fn_ids = population.fn_ids
    type_ids = population.type_ids
    # Single-entry cache avoids repeated IdDict lookups when consecutive steps share a type/policy.
    last_return_type = nothing
    last_return_type_id = Int32(0)
    last_policy = nothing
    last_policy_id = Int32(0)

    for local_idx in 1:n_steps
        local_step = @inbounds seq.steps[local_idx]

        if local_step isa SequentialCallStep
            inputs = local_step.inputs
            n_inputs = length(inputs)
            if n_inputs <= 3
                arg1_code = n_inputs >= 1 ? _encode_fast_ref(@inbounds(inputs[1]), local_step_to_global, input_types, steps) : Int32(0)
                arg2_code = n_inputs >= 2 ? _encode_fast_ref(@inbounds(inputs[2]), local_step_to_global, input_types, steps) : Int32(0)
                arg3_code = n_inputs >= 3 ? _encode_fast_ref(@inbounds(inputs[3]), local_step_to_global, input_types, steps) : Int32(0)
                if _fast_refs_valid(n_inputs, arg1_code, arg2_code, arg3_code)
                    fn_id = _intern_fn_id!(fn_ids, local_step.fn)
                    return_type = local_step.return_type
                    return_type_id = if return_type === last_return_type
                        last_return_type_id
                    else
                        last_return_type = return_type
                        last_return_type_id = _intern_type_id!(type_ids, return_type)
                    end
                    policy = local_step.return_type_policy
                    policy_id = if policy === last_policy
                        last_policy_id
                    elseif policy === return_type
                        return_type_id
                    else
                        last_policy = policy
                        last_policy_id = _intern_type_id!(type_ids, policy)
                    end
                    if fn_id != Int32(0) && return_type_id != Int32(0) && policy_id != Int32(0)
                        fast_key = _FastCallKey(fn_id, return_type_id, policy_id, Int8(n_inputs), arg1_code, arg2_code, arg3_code)
                        global_step = get(fast_keys, fast_key, 0)
                        if global_step == 0
                            translated_inputs = Vector{AbstractPopulationSequentialRef}(undef, n_inputs)
                            for k in 1:n_inputs
                                @inbounds translated_inputs[k] = _population_ref(inputs[k], local_step_to_global)
                            end
                            global_step = length(steps) + 1
                            push!(steps, _population_step(local_step, translated_inputs))
                            fast_keys[fast_key] = global_step
                        end
                        @inbounds local_step_to_global[local_idx] = global_step
                        continue
                    end
                end
            end
        end

        @inbounds local_step_to_global[local_idx] = _push_fallback_step!(population, local_step, local_step_to_global)
    end

    # Phase 3: translate outputs after all of their producers are known.
    n_out = length(seq.outputs)
    output_refs = Vector{AbstractPopulationSequentialRef}(undef, n_out)
    for k in 1:n_out
        @inbounds output_refs[k] = _population_ref(seq.outputs[k].source, local_step_to_global)
    end

    push!(population.individual_outputs, output_refs)
    push!(population.individual_local_steps, local_step_to_global)
    push!(population.individual_step_ids, _fast_unique_ints(local_step_to_global))
    local_nodes = Vector{AbstractNode}(undef, n_steps)
    for local_idx in 1:n_steps
        @inbounds local_nodes[local_idx] = seq.steps[local_idx].original_node
    end
    push!(population.individual_local_nodes, local_nodes)
    population.origins = nothing  # A new individual can reuse any existing step.
    return population
end

############################
# Direct Decoded-to-Graph Fusion
############################

"""Record or verify `arch.inputs_types` as the population's shared input layout."""
function _assert_population_input_layout!(
        population::PopulationSequentialProgram,
        arch::modelArchitecture,
    )::Nothing
    if !population.has_input_layout
        population.input_types = Vector{Type}(arch.inputs_types)
        population.has_input_layout = true
        return nothing
    end
    in_types = population.input_types
    arch_types = arch.inputs_types
    @assert length(in_types) == length(arch_types) "All programs in one population must have identical input types"
    for i in eachindex(in_types)
        @assert (@inbounds in_types[i]) === (@inbounds arch_types[i]) "All programs in one population must have identical input types"
    end
    return nothing
end

"""Materialize a population ref from a fast-key code (`<0` input index, `>0` global step)."""
@inline function _decoded_ref_from_code(
        code::Int32,
        input_types::Vector{Type},
        steps::Vector{AbstractPopulationSequentialStep},
    )::AbstractPopulationSequentialRef
    if code < Int32(0)
        idx = -Int(code)
        return PopulationSequentialInputRef(idx, input_types[idx])
    end
    global_step = Int(code)
    return PopulationSequentialTmpRef(global_step, _step_return_type(@inbounds steps[global_step]))
end

"""Materialize the 0..3 translated input refs for a fast-key cache miss."""
@inline function _materialize_decoded_refs(
        n_inputs::Int,
        arg1_code::Int32,
        arg2_code::Int32,
        arg3_code::Int32,
        input_types::Vector{Type},
        steps::Vector{AbstractPopulationSequentialStep},
    )::Vector{AbstractPopulationSequentialRef}
    translated_inputs = Vector{AbstractPopulationSequentialRef}(undef, n_inputs)
    if n_inputs >= 1
        @inbounds translated_inputs[1] = _decoded_ref_from_code(arg1_code, input_types, steps)
    end
    if n_inputs >= 2
        @inbounds translated_inputs[2] = _decoded_ref_from_code(arg2_code, input_types, steps)
    end
    if n_inputs == 3
        @inbounds translated_inputs[3] = _decoded_ref_from_code(arg3_code, input_types, steps)
    end
    return translated_inputs
end

"""Construct a `PopulationSequentialCallStep`, branching on `safe` to avoid boxing the policy union."""
@inline function _make_population_call_step(
        @nospecialize(wrapper::FunctionWrapper),
        translated_inputs::Vector{AbstractPopulationSequentialRef},
        @nospecialize(return_type::Type),
        safe::Bool,
    )::PopulationSequentialCallStep
    if safe
        return PopulationSequentialCallStep(wrapper, translated_inputs, return_type, return_type)
    end
    return PopulationSequentialCallStep(wrapper, translated_inputs, return_type, NoTypeAssertion())
end

"""Emit or reuse a global constant step for `node` and record its local provenance."""
function _emit_decoded_constant!(
        population::PopulationSequentialProgram,
        node::ConstantNode,
        chrom_types,
        node_to_global,
        local_step_to_global::Vector{Int},
        local_nodes::Vector{AbstractNode},
    )::Int
    global_step = _node_int_get(node_to_global, node)
    global_step > 0 && return global_step
    val = get_node_value(node)
    return_type = chrom_types[node.y_position]
    const_key = PopulationSequentialConstantKey(_constant_value_key(val), return_type)
    global_step = get(population.structural_key_to_step, const_key, 0)
    if global_step == 0
        global_step = length(population.steps) + 1
        push!(population.steps, PopulationSequentialConstantStep(val, return_type))
        population.structural_key_to_step[const_key] = global_step
    end
    _node_int_set!(node_to_global, node, global_step)
    push!(local_step_to_global, global_step)
    push!(local_nodes, node)
    return global_step
end

"""Resolve one decoded `OperationInput` to a signed ref code (`<0` input, `>0` step, `0` overflow)."""
@inline function _resolve_decoded_input_code!(
        population::PopulationSequentialProgram,
        op_input::OperationInput,
        input_nodes::Vector{InputNode},
        chrom_types,
        node_to_global,
        local_step_to_global::Vector{Int},
        local_nodes::Vector{AbstractNode},
    )::Int32
    src = op_input.input
    if src isa CGPNode
        global_step = _node_int_get(node_to_global, src)
        @assert global_step > 0 "Node $(src.id) was used before its step was emitted"
        return global_step <= typemax(Int32) ? Int32(global_step) : Int32(0)
    elseif src isa InputPromise
        input_idx = src.index_at
        if checkbounds(Bool, input_nodes, input_idx)
            input_node = @inbounds input_nodes[input_idx]
            x_pos = input_node.x_position
            return (1 <= x_pos <= typemax(Int32)) ? -Int32(x_pos) : Int32(0)
        end
        _bad_opInput_extraction(input_idx)
        throw(ErrorException("Could not extract InputNode at index $input_idx"))
    else
        global_step = _emit_decoded_constant!(
            population, src::ConstantNode, chrom_types, node_to_global,
            local_step_to_global, local_nodes)
        return global_step <= typemax(Int32) ? Int32(global_step) : Int32(0)
    end
end

"""Resolve one decoded `OperationInput` directly into an `AbstractPopulationSequentialRef` (slow path)."""
function _resolve_decoded_input_ref!(
        population::PopulationSequentialProgram,
        op_input::OperationInput,
        input_nodes::Vector{InputNode},
        inputs_types::Vector{Type},
        chrom_types,
        node_to_global,
        local_step_to_global::Vector{Int},
        local_nodes::Vector{AbstractNode},
    )::AbstractPopulationSequentialRef
    src = op_input.input
    if src isa CGPNode
        global_step = _node_int_get(node_to_global, src)
        @assert global_step > 0 "Node $(src.id) was used before its step was emitted"
        return PopulationSequentialTmpRef(global_step, _step_return_type(@inbounds population.steps[global_step]))
    elseif src isa InputPromise
        input_idx = src.index_at
        if checkbounds(Bool, input_nodes, input_idx)
            x_pos = (@inbounds input_nodes[input_idx]).x_position
            return PopulationSequentialInputRef(x_pos, inputs_types[x_pos])
        end
        _bad_opInput_extraction(input_idx)
        throw(ErrorException("Could not extract InputNode at index $input_idx"))
    else
        global_step = _emit_decoded_constant!(
            population, src::ConstantNode, chrom_types, node_to_global,
            local_step_to_global, local_nodes)
        return PopulationSequentialTmpRef(global_step, _step_return_type(@inbounds population.steps[global_step]))
    end
end

"""General fallback insertion for decoded calls with >3 inputs or `Int32` ID/ref overflow."""
function _push_decoded_fallback_step!(
        population::PopulationSequentialProgram,
        operation::Operation,
        @nospecialize(return_type::Type),
        safe::Bool,
        input_nodes::Vector{InputNode},
        inputs_types::Vector{Type},
        chrom_types,
        node_to_global,
        local_step_to_global::Vector{Int},
        local_nodes::Vector{AbstractNode},
    )::Int
    op_inputs = operation.inputs
    n_inputs = length(op_inputs)
    translated_inputs = Vector{AbstractPopulationSequentialRef}(undef, n_inputs)
    for k in 1:n_inputs
        @inbounds translated_inputs[k] = _resolve_decoded_input_ref!(
            population, op_inputs[k], input_nodes, inputs_types, chrom_types,
            node_to_global, local_step_to_global, local_nodes)
    end
    wrapper = operation.fn
    policy::SequentialReturnTypePolicy = safe ? return_type : NoTypeAssertion()
    key = PopulationSequentialCallKey(wrapper, Tuple(translated_inputs), return_type, policy)
    global_step = get(population.structural_key_to_step, key, 0)
    if global_step == 0
        global_step = length(population.steps) + 1
        push!(population.steps, PopulationSequentialCallStep(wrapper, translated_inputs, return_type, policy))
        population.structural_key_to_step[key] = global_step
    end
    return global_step
end

"""Insert all decoded operations of one output `Program` directly into `population`."""
function _push_decoded_ops!(
        population::PopulationSequentialProgram,
        ops::AbstractVector,
        input_nodes::Vector{InputNode},
        inputs_types::Vector{Type},
        chrom_types,
        safe::Bool,
        node_to_global,
        local_step_to_global::Vector{Int},
        local_nodes::Vector{AbstractNode},
    )::Nothing
    steps = population.steps
    fast_keys = population.fast_call_keys
    fn_ids = population.fn_ids
    type_ids = population.type_ids
    last_return_type = nothing
    last_return_type_id = Int32(0)
    no_assert_id = safe ? Int32(0) : _intern_type_id!(type_ids, NoTypeAssertion())

    for operation in ops
        node = operation.calling_node
        _node_int_get(node_to_global, node) > 0 && continue

        op_inputs = operation.inputs
        n_inputs = length(op_inputs)
        return_type = chrom_types[node.y_position]
        global_step = 0

        if n_inputs <= 3
            arg1_code = n_inputs >= 1 ? _resolve_decoded_input_code!(population, @inbounds(op_inputs[1]), input_nodes, chrom_types, node_to_global, local_step_to_global, local_nodes) : Int32(0)
            arg2_code = n_inputs >= 2 ? _resolve_decoded_input_code!(population, @inbounds(op_inputs[2]), input_nodes, chrom_types, node_to_global, local_step_to_global, local_nodes) : Int32(0)
            arg3_code = n_inputs >= 3 ? _resolve_decoded_input_code!(population, @inbounds(op_inputs[3]), input_nodes, chrom_types, node_to_global, local_step_to_global, local_nodes) : Int32(0)
            if _fast_refs_valid(n_inputs, arg1_code, arg2_code, arg3_code)
                wrapper = operation.fn
                fn_id = _intern_fn_id!(fn_ids, wrapper)
                return_type_id = if return_type === last_return_type
                    last_return_type_id
                else
                    last_return_type = return_type
                    last_return_type_id = _intern_type_id!(type_ids, return_type)
                end
                policy_id = safe ? return_type_id : no_assert_id
                if fn_id != Int32(0) && return_type_id != Int32(0) && policy_id != Int32(0)
                    fast_key = _FastCallKey(fn_id, return_type_id, policy_id, Int8(n_inputs), arg1_code, arg2_code, arg3_code)
                    global_step = get(fast_keys, fast_key, 0)
                    if global_step == 0
                        translated_inputs = _materialize_decoded_refs(
                            n_inputs, arg1_code, arg2_code, arg3_code, inputs_types, steps)
                        global_step = length(steps) + 1
                        push!(steps, _make_population_call_step(wrapper, translated_inputs, return_type, safe))
                        fast_keys[fast_key] = global_step
                    end
                end
            end
        end

        if global_step == 0
            global_step = _push_decoded_fallback_step!(
                population, operation, return_type, safe,
                input_nodes, inputs_types, chrom_types,
                node_to_global, local_step_to_global, local_nodes,
            )
        end

        _node_int_set!(node_to_global, node, global_step)
        push!(local_step_to_global, global_step)
        push!(local_nodes, node)
    end
    return nothing
end

"""Insert all outputs of one decoded `IndividualPrograms` directly into `population`."""
function _push_individual_programs!(
        population::PopulationSequentialProgram,
        individual::IndividualPrograms,
        arch::modelArchitecture,
        safe::Bool,
        node_to_global,
    )::PopulationSequentialProgram
    _assert_population_input_layout!(population, arch)
    _clear_node_int_cache!(node_to_global)

    programs = individual.programs
    n_out = length(programs)
    est_steps = 0
    for prog in programs
        est_steps += length(prog)
    end
    local_step_to_global = Int[]
    sizehint!(local_step_to_global, est_steps)
    local_nodes = AbstractNode[]
    sizehint!(local_nodes, est_steps)

    inputs_types = population.input_types
    chrom_types = arch.chromosomes_types
    for prog in programs
        _push_decoded_ops!(population, prog.program, prog.program_inputs.inputs,
            inputs_types, chrom_types, safe, node_to_global, local_step_to_global, local_nodes)
    end

    output_refs = Vector{AbstractPopulationSequentialRef}(undef, n_out)
    for k in 1:n_out
        prog = @inbounds programs[k]
        @assert length(prog) > 0 "Cannot compile an empty Program"
        last_node = prog.program[end].calling_node
        @assert last_node isa OutputNode "Expected Program to end with an OutputNode"
        global_step = _node_int_get(node_to_global, last_node)
        @assert global_step > 0 "Node $(last_node.id) was used before its step was emitted"
        @inbounds output_refs[k] = PopulationSequentialTmpRef(global_step, chrom_types[last_node.y_position])
    end

    push!(population.individual_outputs, output_refs)
    push!(population.individual_local_steps, local_step_to_global)
    push!(population.individual_step_ids, _fast_unique_ints(local_step_to_global))
    push!(population.individual_local_nodes, local_nodes)
    population.origins = nothing
    return population
end

"""Count addresses first so even widely shared steps need no separate allocation."""
function StepOrigins(graph::PopulationSequentialProgram)
    offsets = zeros(Int, length(graph.steps) + 1)
    offsets[1] = 1
    for ids in graph.individual_local_steps, id in ids
        offsets[id + 1] += 1
    end
    cumsum!(offsets, offsets)
    addresses = Vector{Tuple{Int,Int}}(undef, offsets[end] - 1)
    cursor = copy(offsets)
    for (individual, ids) in enumerate(graph.individual_local_steps)
        for (position, id) in enumerate(ids)
            addresses[cursor[id]] = (individual, position)
            cursor[id] += 1
        end
    end
    return StepOrigins(offsets, addresses)
end

"""Return all `(individual, local_position)` pairs for a global step as a read-only-by-convention view."""
function step_origins(graph::PopulationSequentialProgram, id::Int)
    index = lock(graph.origins_lock) do
        if graph.origins === nothing
            graph.origins = StepOrigins(graph)
        end
        graph.origins
    end
    return view(index.addresses, index.offsets[id]:(index.offsets[id + 1] - 1))
end

"""Look up the genome node at a local position in a vector of sequential programs."""
original_node(sequences, individual, position) = sequences[individual].steps[position].original_node
